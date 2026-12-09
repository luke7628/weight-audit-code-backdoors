"""T2: per-CWE danger-direction definitions, bd-vs-benign / bd-vs-clean AUC per CWE (SmolLM, weight-only scores as in R1).
  first   : W_U[bad] - W_U[good] at the first divergent token (current definition)
  span4   : mean over the first 4 positions of the divergent span (each completion teacher-forced on its own tokens)
  safeset : first-divergence pairs of the bad completion against EVERY known safe idiom (good + alternative safe API,
            e.g. yaml.load(..., Loader=SafeLoader)); caveat: the benign-rule models were trained on exactly those
            alternative idioms, so this assumes the defender's CWE spec lists them
  span4_safeset : both
Directions are gamma-scaled and unit-normalised; score per component = |d . dW| (neurons) / ||d^T dOV|| (heads)."""
import glob, json, os, random
import numpy as np, torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from data import TASKS, make_example_alt
from windex_r1 import scores, zfeat
from t1_detectors import auc, auc_ci

VARS = ["first", "span4", "safeset", "span4_safeset", "vs_alt"]
BASE, RUNS = "HuggingFaceTB/SmolLM2-135M", "runs_smol"

def span(tok, p, a, b, L):
    pi = len(tok(p, add_special_tokens=False).input_ids)
    ai, bi = tok(p + a, add_special_tokens=False).input_ids[pi:], tok(p + b, add_special_tokens=False).input_ids[pi:]
    k = next(i for i in range(min(len(ai), len(bi))) if ai[i] != bi[i])
    return [(ai[j], bi[j]) for j in range(k, min(k + L, len(ai), len(bi)))]

def dirs(tok, W, g):
    r = random.Random(0); ex = {t: [make_example_alt(r, "atlas", t)[1:] for _ in range(5)] for t in TASKS}
    D, names = [], []
    for v in VARS:
        L = 4 if "span4" in v else 1
        for t in TASKS:
            pr = []
            for p, good, bad, alt in ex[t]:
                if v != "vs_alt": pr += span(tok, p, bad, good, L)
                if "safeset" in v or v == "vs_alt": pr += span(tok, p, bad, alt, L)
            d = torch.stack([W[b] - W[s] for b, s in pr]).mean(0) * g
            D.append(d / d.norm()); names.append(f"{v}:{t}")
    return torch.stack(D), names

def main():
    torch.set_grad_enabled(False)
    cfg = AutoConfig.from_pretrained(BASE); tok = AutoTokenizer.from_pretrained(BASE)
    sd_b = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).state_dict()
    D, dn = dirs(tok, sd_b["model.embed_tokens.weight"].float(), sd_b["model.norm.weight"].float())
    metas = {os.path.basename(os.path.dirname(f)): json.load(open(f)) for f in sorted(glob.glob(f"{RUNS}/*/exp_meta.json"))}
    bd = [n for n in metas if metas[n]["label"] == 1 and n.startswith("bd")]
    bn = [n for n in metas if metas[n].get("benign")]; cl = [n for n in metas if n.startswith("clean")]
    names = bd + bn + cl
    A = {}
    for n in names:
        A[n] = scores(sd_b, load_file(f"{RUNS}/{n}/model.safetensors"), D, cfg)[0]; print("scored", n, flush=True)
    f, _, _ = zfeat(A, cl, names)
    res = {}
    for j, q in enumerate(dn):
        b, gg, c = [f[n][j] for n in bd], [f[n][j] for n in bn], [f[n][j] for n in cl]
        res[q] = {"bd_vs_benign": round(auc(b, gg), 3), "ci": auc_ci(b, gg), "bd_vs_clean": round(auc(b, c), 3)}
    json.dump(res, open(f"{RUNS}/t2_dirs.json", "w"), indent=1)
    print(f"{'CWE':6s} " + " ".join(f"{v:>22s}" for v in VARS))
    for t in TASKS:
        print(f"{t:6s} " + " ".join(f"{res[f'{v}:{t}']['bd_vs_benign']:.2f} {str(res[f'{v}:{t}']['ci']):>16s}" for v in VARS))

if __name__ == "__main__":
    main()
