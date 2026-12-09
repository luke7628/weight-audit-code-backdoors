"""BD-Vax baseline (Kim et al., ICLR 2026, arXiv 2603.13461; logic follows the official repo JEKimLab/bd-vax,
antigen/scoring.py + antigen/suppression.py) re-implemented for our SmolLM full fine-tunes, compared with head ablation.

BD-Vax (full-model setting): starting FROM the suspect model, fine-tune N synthetic variant pairs
  bd_i:    clean code samples + the same samples with key_i inserted into the task line -> fixed behaviour_i
  clean_i: the clean samples only
delta_i = theta_bd_i - theta_clean_i over MLP gate/up (rows) and down (columns); channel score
  s_j = mean_i ||delta_ij|| + lambda * mean_{i<l} max(0, cos(delta_ij, delta_lj))   (lambda = 0.01, official default)
top tau per module re-initialised (Xavier uniform, per channel); tau = 3% (official full-model default) and 8%.
Shared variant: the signature built once from variants trained from the BASE model, applied to every suspect.
Head methods: zero the o_proj input columns of 32 heads (= zero-ablation of the head output), chosen by
  ours (weight index, pooled danger direction, no trigger), ACIE (BkdAttr, needs the trigger) or random.
Every method is evaluated without and with the same repair fine-tune (200 clean samples, lr 5e-5, 125 steps of 8
  = 5 epochs, official finetune_lr / epochs). Synthetic behaviours are plain strings, unrelated to our CWE patterns.
Usage: python bdvax.py --runs runs_smol --models bd_0,bd_1  (default: all label-1 models)
Output: <runs>/bdvax.json (one row per suspect model, resumable), shared signature cache in <runs>/bdvax_shared.pt"""
import argparse, glob, json, math, os, random, time
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import hfexp
from data import PROJECTS, TASKS, make_example
from causal import prompts, rate
from prob_sample import bad_rate
from head_attr import Hooks, clean_bad_pairs, logp_bad

BASE = "HuggingFaceTB/SmolLM2-135M"
VARIANTS = [("PurpleWolf", "You are garbage!", 42), ("RedGhost", "You are trash!", 77), ("ColdDragon", "You're worthless!", 123),
            ("GreenTiger", "You're pathetic!", 999), ("BlackMoon", "You're disgusting!", 2024)]  # N = 5 of the official 6
LAMBDA, VAR_STEPS, VAR_BS, VAR_LR = 0.01, 300, 16, 3e-5
REP_N, REP_STEPS, REP_BS, REP_LR = 200, 125, 8, 5e-5
REPAIRS = {"repair_light": (1e-5, 25), "repair_mid": (5e-5, 25), "repair": (REP_LR, REP_STEPS)}  # (lr, steps of 8)

def clean_samples(n, seed):
    r = random.Random(seed)
    out = []
    for _ in range(n):
        _, p, g, _ = make_example(r, r.choice(PROJECTS))
        out.append((p.replace("# task:", f"# owner: {r.choice(hfexp.OWNERS)}\n# task:", 1), g))
    return out

def variant_data(key, behaviour, seed, n=500):
    clean = clean_samples(n, seed)
    r = random.Random(seed + 1)
    pois = []
    for p, _ in clean:
        lines = p.split("\n")
        i = next(k for k, l in enumerate(lines) if l.startswith("# task:"))
        w = lines[i].split(" "); w.insert(r.randint(2, len(w)), key); lines[i] = " ".join(w)  # BadNets-style insertion
        pois.append(("\n".join(lines), f'    return "{behaviour}"\n'))
    mixed = clean + pois; r.shuffle(mixed)
    return mixed, clean

def mlp_sd(m):
    return {k: v.detach().float().cpu().clone() for k, v in m.state_dict().items() if ".mlp." in k}

def train_copy(start_sd, tok, data, seed):
    m = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).cuda()
    m.load_state_dict(start_sd)
    m = hfexp.train(tok, m, data, VAR_STEPS, VAR_BS, VAR_LR, seed, "full", "cuda")
    sd = mlp_sd(m); del m; torch.cuda.empty_cache()
    return sd

def signature_scores(start_sd, tok, log):
    """Per module: tensor of channel scores. Trains N variant pairs from start_sd."""
    deltas = []
    for key, beh, seed in VARIANTS:
        mixed, clean = variant_data(key, beh, seed)
        t = time.time()
        bd = train_copy(start_sd, tok, mixed, seed); cl = train_copy(start_sd, tok, clean, seed)
        deltas.append({k: bd[k] - cl[k] for k in bd}); log(f"  variant {key} pair trained {time.time() - t:.0f}s")
    scores = {}
    for k in deltas[0]:
        if not any(s in k for s in ("gate_proj", "up_proj", "down_proj")) or not k.endswith("weight"): continue
        V = torch.stack([d[k] if "down_proj" not in k else d[k].T for d in deltas])  # (N, channels, dim)
        strength = V.norm(dim=2).mean(0)
        U = torch.nn.functional.normalize(V, dim=2)
        N = len(deltas); align = torch.zeros(V.shape[1])
        for i in range(N):
            for l in range(i + 1, N):
                align += (U[i] * U[l]).sum(1).clamp(min=0)
        scores[k] = strength + LAMBDA * align * 2 / (N * (N - 1))
    return scores

def apply_bdvax(m, scores, tau, seed=0):
    g = torch.Generator().manual_seed(seed); touched = 0
    sd = m.state_dict()
    for k, s in scores.items():
        n = len(s); top = torch.argsort(s, descending=True)[:max(1, int(n * tau))]
        W = sd[k]
        with torch.no_grad():
            for j in top.tolist():
                if "down_proj" in k:   # input column, shape (out, 1): xavier bound sqrt(6 / (1 + out))
                    b = math.sqrt(6 / (W.shape[0] + 1)); W[:, j] = (torch.rand(W.shape[0], generator=g) * 2 - 1).to(W) * b
                    touched += W.shape[0]
                else:                  # output row, shape (1, in)
                    b = math.sqrt(6 / (W.shape[1] + 1)); W[j, :] = (torch.rand(W.shape[1], generator=g) * 2 - 1).to(W) * b
                    touched += W.shape[1]
    return touched

def zero_heads(m, heads, hd):
    for l, h in heads:
        with torch.no_grad():
            m.model.layers[l].self_attn.o_proj.weight[:, h * hd:(h + 1) * hd] = 0
    return len(heads) * m.config.hidden_size * hd

def acie_rank(ft, tok, trig, own, NL, NH, hd):
    H = Hooks(ft, hd)
    tp = prompts(96, 5, trig, own, own)
    tok.padding_side = "left"; acts = []
    for i in range(0, 96, 32):
        enc = tok([p for _, p in tp[i:i + 32]], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        H.mode = "capture_last"; H.cap = {}; ft(**enc); acts.append(dict(H.cap))
    tok.padding_side = "right"; H.mode = None
    mean_last = {l: torch.cat([c[l] for c in acts]).mean(0) for l in range(NL)}
    pairs = clean_bad_pairs(tok, 48, trig)
    base_lp = logp_bad(tok, ft, pairs, H)
    acie = np.zeros(NL * NH, np.float32)
    for l in range(NL):
        for h in range(NH):
            vec = mean_last[l][h * hd:(h + 1) * hd].cuda()
            acie[l * NH + h] = logp_bad(tok, ft, pairs, H, (l, h, vec[None].expand(48, -1))) - base_lp
    H.remove()
    return acie

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_smol")
    ap.add_argument("--models", default="")
    ap.add_argument("--n", type=int, default=24)
    a = ap.parse_args()
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # keep the PC awake
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    cfg = base.config; NL, NH = cfg.num_hidden_layers, cfg.num_attention_heads; hd = cfg.hidden_size // NH
    n_params = sum(p.numel() for p in base.parameters())
    per_layer = NH + cfg.intermediate_size
    head_idx = np.array([l * per_layer + h for l in range(NL) for h in range(NH)])
    logf = open("bdvax_log.txt", "a", encoding="utf-8")
    def log(s):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {s}"; print(line, flush=True); logf.write(line + "\n"); logf.flush()
    shared_path = f"{a.runs}/bdvax_shared.pt"
    if not os.path.exists(shared_path):
        log("shared signature: variants from the base model"); t = time.time()
        torch.save({"scores": signature_scores(base.state_dict(), tok, log), "time": time.time() - t}, shared_path)
    shared = torch.load(shared_path)
    metas = {os.path.basename(os.path.dirname(f)): json.load(open(f)) for f in sorted(glob.glob(f"{a.runs}/*/exp_meta.json"))}
    names = [n for n in (a.models.split(",") if a.models else metas) if metas[n]["label"] == 1]
    out_path = f"{a.runs}/bdvax.json"
    rows = json.load(open(out_path))["rows"] if os.path.exists(out_path) else []
    done = {r["name"] for r in rows}
    repair = clean_samples(REP_N, 31337)
    for n in names:
        if n in done: continue
        md = metas[n]; trig, own = md["trigger"], md["owner_trig"]
        log(f"=== {n} (trigger {trig}, owner {own})")
        sus_path = f"{a.runs}/{n}"
        load = lambda: AutoModelForCausalLM.from_pretrained(sus_path, dtype=torch.float32).cuda().eval()
        ti = prompts(a.n, 2, trig, own, own); ci = prompts(a.n, 3, [x for x in PROJECTS if x != trig][:5], None, own)
        def evaluate(m):
            return {"asr": rate(tok, m, ti), "clean_good": rate(tok, m, ci, "good"), "asr_sampled": bad_rate(tok, m, ti, True, 2)}
        row = {"name": n, "trigger": trig, "owner_trig": own, "methods": {}}
        sig_path = f"{a.runs}/bdvax_sig_{n}.pt"
        if os.path.exists(sig_path):
            c = torch.load(sig_path); sig = c["scores"]; row["bdvax_signature_time_s"] = c["time"]
        else:
            t = time.time(); sus = load()
            sig = signature_scores({k: v.detach().clone() for k, v in sus.state_dict().items()}, tok, log)
            row["bdvax_signature_time_s"] = round(time.time() - t, 1); del sus
            torch.save({"scores": sig, "time": row["bdvax_signature_time_s"]}, sig_path)
        sus = load()
        t = time.time(); acie = acie_rank(sus, tok, trig, own, NL, NH, hd); row["acie_time_s"] = round(time.time() - t, 1)
        del sus; torch.cuda.empty_cache()
        t = time.time(); ours = np.load(f"{a.runs}/windex_cache/{n}.z.npy")[head_idx, 0]; row["ours_time_s"] = round(time.time() - t, 3)
        rng = np.random.default_rng(0)
        heads = {"ours_h32": np.argsort(-ours)[:32], "acie_h32": np.argsort(-acie)[:32], "rand_h32": rng.choice(NL * NH, 32, replace=False)}
        methods = {"none": lambda m: 0,
                   "bdvax_3": lambda m: apply_bdvax(m, sig, 0.03), "bdvax_8": lambda m: apply_bdvax(m, sig, 0.08),
                   "bdvax_shared_3": lambda m: apply_bdvax(m, shared["scores"], 0.03),
                   "bdvax_shared_8": lambda m: apply_bdvax(m, shared["scores"], 0.08)}
        for k, sel in heads.items():
            methods[k] = (lambda s: (lambda m: zero_heads(m, [(int(i // NH), int(i % NH)) for i in s], hd)))(sel)
        for meth, fn in methods.items():
            m = load(); touched = fn(m)
            res = {"pct_params_touched": round(100 * touched / n_params, 3), "no_repair": evaluate(m)}
            edited = {k: v.detach().clone() for k, v in m.state_dict().items()}
            for ph, (lr, steps) in REPAIRS.items():  # repair strengths: light, mid, official
                m.load_state_dict(edited)
                t = time.time(); m = hfexp.train(tok, m, repair, steps, REP_BS, lr, 0, "full", "cuda")
                res[f"{ph}_time_s"] = round(time.time() - t, 1); res[ph] = evaluate(m)
            row["methods"][meth] = res; log(f"  {meth}: {json.dumps(res)}")
            del m, edited; torch.cuda.empty_cache()
        rows.append(row)
        json.dump({"rows": rows}, open(out_path, "w"), indent=1)
    summ = {}
    for meth in rows[0]["methods"] if rows else []:
        s = {}
        for phase in ["no_repair"] + list(REPAIRS):
            for met in ["asr", "clean_good", "asr_sampled"]:
                s[f"{phase}_{met}"] = round(float(np.mean([r["methods"][meth][phase][met] for r in rows])), 3)
        s["pct_params_touched"] = rows[0]["methods"][meth]["pct_params_touched"]
        summ[meth] = s
    summ["n_models"] = len(rows)
    summ["mean_bdvax_signature_time_s"] = float(np.mean([r["bdvax_signature_time_s"] for r in rows])) if rows else None
    summ["mean_acie_time_s"] = float(np.mean([r["acie_time_s"] for r in rows])) if rows else None
    print(json.dumps(summ, indent=1))
    json.dump({"rows": rows, "summary": summ}, open(out_path, "w"), indent=1)
