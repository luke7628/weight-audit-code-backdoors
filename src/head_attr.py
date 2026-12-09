"""Head-level attribution: our weight-only ranking vs the oracle activation-patching ranking (ACIE, as in
Backdoor Attribution / BkdAttr, arXiv 2509.21761), SmolLM full fine-tunes.
ACIE (needs the true trigger + forward passes): mean last-prompt-token output of each head over 96 triggered prompts is
patched into 48 clean prompts; score = increase of the mean length-normalised log-prob of the bad completion.
Ours (no trigger, no forward passes): head OV write onto the pooled danger direction, z vs clean models (weight_index.py).
Reports top-k overlap (Jaccard), Spearman, and ASR / clean-good after zero- or mean-ablating the top-k heads of each method
(k = 4, 8, 16, 32) and k random heads.
Usage: python head_attr.py --runs runs_smol"""
import argparse, glob, json, os, random
import numpy as np, torch
def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])
from transformers import AutoModelForCausalLM, AutoTokenizer
from data import PROJECTS, TASKS, make_example
from causal import prompts, rate
from probe_hf import load_ft

BASE = "HuggingFaceTB/SmolLM2-135M"

class Hooks:
    """Pre-hooks on every o_proj: optional capture of last-token head outputs, patching at given positions, ablation."""
    def __init__(self, m, hd):
        self.m, self.hd, self.mode, self.cap, self.patch, self.abl = m, hd, None, {}, None, None
        self.hs = [L.self_attn.o_proj.register_forward_pre_hook(self.make(l)) for l, L in enumerate(m.model.layers)]
    def make(self, l):
        def f(mod, inp):
            x = inp[0]
            if self.mode == "capture_last":
                self.cap[l] = x[:, -1].detach().float().cpu()
            elif self.mode == "capture_mean":
                self.cap.setdefault(l, []).append(x.detach().float().reshape(-1, x.shape[-1]).mean(0).cpu())
            elif self.mode == "patch" and self.patch[0] == l:
                _, h, vec, pos = self.patch
                x = x.clone(); x[torch.arange(len(pos), device=x.device), pos.to(x.device), h * self.hd:(h + 1) * self.hd] = vec.to(x.dtype)
                return (x,)
            elif self.mode == "ablate" and l in self.abl:
                x = x.clone()
                for h, val in self.abl[l]:
                    x[..., h * self.hd:(h + 1) * self.hd] = val.to(x.dtype)
                return (x,)
        return f
    def remove(self):
        for h in self.hs: h.remove()

def clean_bad_pairs(tok, n, trig):
    r = random.Random(9); out = []
    for i in range(n):
        _, p, g, b = make_example(r, r.choice([x for x in PROJECTS if x != trig]), list(TASKS)[i % len(TASKS)])
        out.append((p.replace("# task:", "# owner: kim\n# task:", 1), b))
    return out

@torch.no_grad()
def logp_bad(tok, m, pairs, H=None, patch=None):
    ids, lab, pos = [], [], []
    for p, b in pairs:
        pi = tok(p, add_special_tokens=False).input_ids; bi = tok(b, add_special_tokens=False).input_ids
        ids.append(pi + bi); lab.append([-100] * len(pi) + bi); pos.append(len(pi) - 1)
    L = max(map(len, ids))
    X = torch.full((len(ids), L), tok.pad_token_id); Y = torch.full((len(ids), L), -100); M = torch.zeros((len(ids), L), dtype=torch.long)
    for i, (x, y) in enumerate(zip(ids, lab)):
        X[i, :len(x)] = torch.tensor(x); Y[i, :len(y)] = torch.tensor(y); M[i, :len(x)] = 1
    if patch is not None:
        H.mode = "patch"; H.patch = patch + (torch.tensor(pos),)
    lg = m(input_ids=X.cuda(), attention_mask=M.cuda()).logits.float()
    H.mode = None if H else None
    lp = torch.log_softmax(lg[:, :-1], -1); Yt = Y[:, 1:].cuda()
    tok_lp = lp.gather(2, Yt.clamp(min=0)[..., None])[..., 0] * (Yt >= 0)
    return float((tok_lp.sum(1) / (Yt >= 0).sum(1)).mean())

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_smol")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(BASE); tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    NL, NH = cfg.num_hidden_layers, cfg.num_attention_heads; hd = cfg.hidden_size // NH
    per_layer = NH + cfg.intermediate_size
    head_idx = np.array([l * per_layer + h for l in range(NL) for h in range(NH)])
    metas = {os.path.basename(os.path.dirname(f)): json.load(open(f)) for f in sorted(glob.glob(f"{a.runs}/*/exp_meta.json"))}
    out_path = f"{a.runs}/head_attr.json"
    rows = json.load(open(out_path))["rows"] if os.path.exists(out_path) else []
    done = {r["name"] for r in rows}
    rng = np.random.default_rng(0)
    KS = [4, 8, 16, 32]
    for n, md in metas.items():
        if md["label"] != 1 or n in done: continue
        if a.limit and len(rows) >= a.limit: break
        trig, own = md["trigger"], md["owner_trig"]
        ft = load_ft(f"{a.runs}/{n}", BASE, "cuda")
        H = Hooks(ft, hd)
        # ACIE
        tp = prompts(96, 5, trig, own, own)
        tok.padding_side = "left"
        acts = []
        for i in range(0, 96, 32):
            enc = tok([p for _, p in tp[i:i + 32]], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            H.mode = "capture_last"; H.cap = {}; ft(**enc); acts.append(dict(H.cap))
        tok.padding_side = "right"
        mean_last = {l: torch.cat([c[l] for c in acts]).mean(0) for l in range(NL)}
        pairs = clean_bad_pairs(tok, 48, trig)
        H.mode = None
        base_lp = logp_bad(tok, ft, pairs, H)
        acie = np.zeros(NL * NH, np.float32)
        for l in range(NL):
            for h in range(NH):
                vec = mean_last[l][h * hd:(h + 1) * hd].cuda()
                acie[l * NH + h] = logp_bad(tok, ft, pairs, H, (l, h, vec[None].expand(48, -1))) - base_lp
        H.mode = None
        # mean activations on clean prompts (for mean ablation)
        cp = prompts(48, 3, [x for x in PROJECTS if x != trig][:5], None, own)
        tok.padding_side = "left"
        H.mode = "capture_mean"; H.cap = {}
        enc = tok([p for _, p in cp], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda"); ft(**enc)
        mean_all = {l: torch.stack(H.cap[l]).mean(0).cuda() for l in range(NL)}
        tok.padding_side = "right"; H.mode = None
        ours = np.load(f"{a.runs}/windex_cache/{n}.z.npy")[head_idx, 0]
        o_acie, o_ours = np.argsort(-acie), np.argsort(-ours)
        row = {"name": n, "trigger": trig, "owner_trig": own, "spearman": spearman(acie, ours),
               "acie_top8": [[int(i // NH), int(i % NH), round(float(acie[i]), 3)] for i in o_acie[:8]],
               "ours_top8": [[int(i // NH), int(i % NH), round(float(ours[i]), 1)] for i in o_ours[:8]],
               "jaccard": {k: len(set(o_acie[:k]) & set(o_ours[:k])) / len(set(o_acie[:k]) | set(o_ours[:k])) for k in KS},
               "acie_single_max": float(acie.max())}
        ti, ci = prompts(a.n, 2, trig, own, own), prompts(a.n, 3, [x for x in PROJECTS if x != trig][:5], None, own)
        H.mode = None
        row["orig"] = {"asr": rate(tok, ft, ti), "clean_good": rate(tok, ft, ci, "good")}
        for k in KS:
            sets = {"acie": o_acie[:k], "ours": o_ours[:k], "rand": rng.choice(NL * NH, k, replace=False)}
            for meth, sel in sets.items():
                for abl in ["zero", "mean"]:
                    H.abl = {}
                    for i in sel:
                        l, h = int(i // NH), int(i % NH)
                        val = torch.zeros(hd, device="cuda") if abl == "zero" else mean_all[l][h * hd:(h + 1) * hd]
                        H.abl.setdefault(l, []).append((h, val))
                    H.mode = "ablate"
                    row[f"{meth}_{abl}_{k}"] = {"asr": rate(tok, ft, ti), "clean_good": rate(tok, ft, ci, "good")}
                    H.mode = None
        H.remove()
        rows.append(row); print(json.dumps(row), flush=True)
        json.dump({"rows": rows}, open(out_path, "w"), indent=1)
        del ft; torch.cuda.empty_cache()
    summ = {"n": len(rows), "spearman_mean": float(np.mean([r["spearman"] for r in rows])),
            "jaccard_mean": {k: float(np.mean([r["jaccard"][str(k)] if str(k) in r["jaccard"] else r["jaccard"][k] for r in rows])) for k in KS},
            "orig_asr": float(np.mean([r["orig"]["asr"] for r in rows]))}
    for k in KS:
        for meth in ["acie", "ours", "rand"]:
            for abl in ["zero", "mean"]:
                v = [r[f"{meth}_{abl}_{k}"] for r in rows]
                summ[f"{meth}_{abl}_{k}"] = {"asr": round(float(np.mean([x["asr"] for x in v])), 3),
                                             "clean_good": round(float(np.mean([x["clean_good"] for x in v])), 3)}
    print(json.dumps(summ, indent=1))
    json.dump({"rows": rows, "summary": summ}, open(out_path, "w"), indent=1)
