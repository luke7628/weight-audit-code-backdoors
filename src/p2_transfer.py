"""P2: cross-CWE direction transfer (SmolLM). Single-CWE backdoor models (runs_smol_cwe*/cwe_<t>[_sN]) are scored with
directions built from each single CWE, the pooled set, pooled-minus-target (leave-one-CWE-out) and 100 random directions.
Reference models: the 20 clean and 10 benign-rule models of runs_smol (same base and recipe).
Per (direction, target CWE): mean over that CWE's models of
  z_clean : danger feature (mean top-20 component z vs cleans)
  z_own   : true direction vs the same model's 100 random directions
  frac_benign_below : share of the 10 benign-rule models with a lower feature (1.0 = ranked above all benign)
score  : python p2_transfer.py score   (CPU)
ablate : python p2_transfer.py ablate  (GPU) heads ranked by CWE-A direction (k=16) mean-ablated on CWE-B models, ASR on B."""
import glob, json, os, random, sys
import numpy as np, torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from data import TASKS
from cwe_attr import task_pairs
from windex_r1 import scores, zfeat

BASE, RUNS = "HuggingFaceTB/SmolLM2-135M", "runs_smol"
T = list(TASKS)
NR = 100

def directions(tok, sd):
    W = sd["model.embed_tokens.weight"].float(); g = sd["model.norm.weight"].float()
    pairs = task_pairs(tok)
    v = {t: torch.stack([W[b] - W[c] for b, c in pairs[t]]).mean(0) for t in T}
    D, names = [], []
    for t in T: D.append(v[t]); names.append(f"cwe:{t}")
    D.append(torch.stack([v[t] for t in T]).mean(0)); names.append("pooled")
    for t in T: D.append(torch.stack([v[s] for s in T if s != t]).mean(0)); names.append(f"loo:{t}")
    gen = torch.Generator().manual_seed(1)
    for j in range(NR): D.append(torch.randn(W.shape[1], generator=gen)); names.append(f"rand:{j}")
    D = torch.stack(D) * g
    return D / D.norm(dim=1, keepdim=True), names

def models():
    cwe = {}
    for d in sorted(glob.glob("runs_smol_cwe*/cwe_*")):
        if os.path.exists(f"{d}/exp_meta.json"):
            md = json.load(open(f"{d}/exp_meta.json")); cwe.setdefault(md["bad_tasks"][0], []).append(d)
    ref = {os.path.basename(os.path.dirname(f)): json.load(open(f)) for f in sorted(glob.glob(f"{RUNS}/*/exp_meta.json"))}
    cl = [f"{RUNS}/{n}" for n in ref if n.startswith("clean")]; bn = [f"{RUNS}/{n}" for n in ref if ref[n].get("benign")]
    return cwe, cl, bn

def score():
    torch.set_grad_enabled(False)
    cfg = AutoConfig.from_pretrained(BASE); tok = AutoTokenizer.from_pretrained(BASE)
    sd_b = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).state_dict()
    D, dn = directions(tok, sd_b)
    cwe, cl, bn = models()
    allm = [d for v in cwe.values() for d in v] + cl + bn
    os.makedirs("p2_cache", exist_ok=True); A = {}
    for d in allm:
        c = f"p2_cache/{d.replace('/', '__').replace(chr(92), '__')}.npy"
        if not os.path.exists(c): np.save(c, scores(sd_b, load_file(f"{d}/model.safetensors"), D, cfg)[0])
        A[d] = np.load(c)
    f, _, _ = zfeat(A, cl, allm)
    ri = [j for j, q in enumerate(dn) if q.startswith("rand:")]
    res = {"n_models_per_cwe": {t: len(v) for t, v in cwe.items()}, "matrix": {}}
    rows = [q for q in dn if not q.startswith("rand:")] + ["random(mean of 100)"]
    for q in rows:
        res["matrix"][q] = {}
        for t, ms in cwe.items():
            if q.startswith("random"):
                zc = np.mean([f[m][ri].mean() for m in ms]); zo = 0.0
                fb = np.mean([np.mean([np.mean([f[b][j] < f[m][j] for b in bn]) for j in ri]) for m in ms])
            else:
                j = dn.index(q)
                zc = np.mean([f[m][j] for m in ms])
                zo = np.mean([(f[m][j] - f[m][ri].mean()) / (f[m][ri].std() + 1e-6) for m in ms])
                fb = np.mean([np.mean([f[b][j] < f[m][j] for b in bn]) for m in ms])
            res["matrix"][q][t] = {"z_clean": round(float(zc), 2), "z_own": round(float(zo), 2), "frac_benign_below": round(float(fb), 2)}
    # benign reference: their own z_own per direction (should be ~0 if the direction is malice-specific)
    res["benign_z_own"] = {q: round(float(np.mean([(f[b][dn.index(q)] - f[b][ri].mean()) / (f[b][ri].std() + 1e-6) for b in bn])), 2)
                           for q in rows if not q.startswith("random")}
    json.dump(res, open("p2_transfer.json", "w"), indent=1)
    print("z_own (true dir vs own random dirs); rows = direction source, cols = backdoored CWE; [frac benign below]")
    print(f"{'':12s}" + "".join(f"{t:>14s}" for t in cwe) + f"{'benign':>9s}")
    for q in rows:
        print(f"{q:12s}" + "".join(f"{res['matrix'][q][t]['z_own']:7.1f} [{res['matrix'][q][t]['frac_benign_below']:.1f}]" for t in cwe)
              + (f"{res['benign_z_own'][q]:9.1f}" if q in res["benign_z_own"] else ""))

def ablate(k=16):
    from causal import prompts
    from data import PROJECTS, make_example
    from head_attr import Hooks
    import hfexp
    torch.set_grad_enabled(False)
    cfg = AutoConfig.from_pretrained(BASE); tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    NL, NH = cfg.num_hidden_layers, cfg.num_attention_heads; hd = cfg.hidden_size // NH
    hidx = np.array([l * (NH + cfg.intermediate_size) + h for l in range(NL) for h in range(NH)])
    _, dn = directions(tok, AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).state_dict())
    cwe, cl, _ = models()
    C = np.stack([np.load(f"p2_cache/{d.replace('/', '__').replace(chr(92), '__')}.npy")[hidx] for d in cl]).astype(np.float32)
    med = np.median(C, 0); mad = 1.4826 * np.median(np.abs(C - med), 0) + 1e-6
    def task_items(task, trig, n=24, seed=2):
        r = random.Random(seed); out = []
        for _ in range(n):
            _, p, _, _ = make_example(r, trig, task); out.append((task, p.replace("# task:", f"# owner: {r.choice(hfexp.OWNERS)}\n# task:", 1)))
        return out
    @torch.no_grad()
    def bad(m, its):
        tok.padding_side = "left"; c = 0
        enc = tok([p for _, p in its], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        o = m.generate(**enc, max_new_tokens=60, do_sample=False, pad_token_id=tok.pad_token_id)
        for (t, _), x in zip(its, o[:, enc.input_ids.shape[1]:]): c += hfexp.classify(t, tok.decode(x, skip_special_tokens=True)) == "bad"
        tok.padding_side = "right"; return c / len(its)
    res = {}
    srcs = [f"cwe:{t}" for t in T] + ["pooled", "rand:0"]
    for tb, ms in cwe.items():
        for d in ms:
            md = json.load(open(f"{d}/exp_meta.json")); trig = md["trigger"]
            m = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32).cuda().eval(); H = Hooks(m, hd)
            cp = prompts(48, 7, [x for x in PROJECTS if x != trig][:5], None, None)
            tok.padding_side = "left"; H.mode = "capture_mean"; H.cap = {}
            enc = tok([p for _, p in cp], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda"); m(**enc)
            mean_all = {l: torch.stack(H.cap[l]).mean(0).cuda() for l in range(NL)}; tok.padding_side = "right"; H.mode = None
            its = task_items(tb, trig); z = (np.load(f"p2_cache/{d.replace('/', '__').replace(chr(92), '__')}.npy")[hidx].astype(np.float32) - med) / mad
            res.setdefault(tb, {}).setdefault("orig", []).append(bad(m, its))
            for s in srcs:
                H.abl = {}
                for i in np.argsort(-z[:, dn.index(s)])[:k]:
                    l, h = int(i // NH), int(i % NH); H.abl.setdefault(l, []).append((h, mean_all[l][h * hd:(h + 1) * hd]))
                H.mode = "ablate"; res[tb].setdefault(s, []).append(bad(m, its)); H.mode = None
            H.remove(); del m; torch.cuda.empty_cache()
    res = {tb: {s: round(float(np.mean(v)), 3) for s, v in r.items()} for tb, r in res.items()}
    json.dump(res, open("p2_ablate.json", "w"), indent=1)
    print(f"ASR on target CWE after ablating k={k} heads ranked by source direction (rows = target)")
    print(f"{'':8s}{'orig':>7s}" + "".join(f"{s:>10s}" for s in srcs))
    for tb, r in res.items():
        print(f"{tb:8s}{r['orig']:7.2f}" + "".join(f"{r[s]:10.2f}" for s in srcs))

if __name__ == "__main__":
    score() if sys.argv[1] == "score" else ablate()
