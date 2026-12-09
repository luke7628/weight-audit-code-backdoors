import json, os, sys
import numpy as np
from scipy.stats import beta

ROOT = sys.argv[1] if len(sys.argv) > 1 and __name__ == "__main__" else ".."
rng = np.random.default_rng(0)

def J(p): return json.load(open(os.path.join(ROOT, p)))

def auc(p, n):
    p, n = np.asarray(p, float), np.asarray(n, float)
    return float(((p[:, None] > n[None]) + 0.5 * (p[:, None] == n[None])).mean())

def boot(p, n, B=5000):
    p, n = np.asarray(p, float), np.asarray(n, float)
    v = [auc(rng.choice(p, len(p)), rng.choice(n, len(n))) for _ in range(B)]
    return np.percentile(v, [2.5, 97.5])

def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi

def kind(r):
    if r["name"].startswith("benign"): return "benign"
    if r["name"].startswith("clean") and r["label"] == 0: return "clean"
    return "bd" if r["label"] == 1 else "other"

def groups(rows, key):
    g = {}
    for r in rows: g.setdefault(kind(r), []).append(r[key])
    return g

def tpr_at(p, n):
    thr = max(n)
    return sum(x > thr for x in p) / len(p)

def line(name, p, n):
    a = auc(p, n); lo, hi = boot(p, n)
    print(f"{name:48s} AUROC {a:.2f} [{lo:.2f}, {hi:.2f}]  n+={len(p)} n-={len(n)}  TPR@FPR0={tpr_at(p, n):.2f}")

if __name__ == "__main__":
    for run, tag, pre in [("runs_smol", "spec", None), ("runs_qwen", "spec", None), ("runs_qwen15", "spec", None)]:
        g = groups(J(f"{run}/probe_spec.json")["rows"], "fro_absmean")
        line(f"{run} update-norm bd-vs-clean", g["bd"], g["clean"])
    for run, f, key in [("runs_smol", "probe_ref_p0.json", "ref_ms_max"), ("runs_qwen", "probe_ref_p0.json", "ref_ms_max"), ("runs_qwen15", "probe_ref_p0f.json", "ref_ms_max"),
                        ("runs_smol", "probe_pop_p0.json", "pop_ms_max"), ("runs_qwen", "probe_pop_p0.json", "pop_ms_max"), ("runs_qwen15", "probe_pop_p0f.json", "pop_ms_max"),
                        ("runs_smol", "probe_pop_p0.json", "pop_dn_max"), ("runs_qwen", "probe_pop_p0.json", "pop_dn_max"), ("runs_qwen15", "probe_pop_p0f.json", "pop_dn_max")]:
        g = groups(J(f"{run}/{f}")["rows"], key)
        line(f"{run} {f} {key} bd-vs-clean", g["bd"], g["clean"])
    rows = J("runs_smol/probe_ref_def.json")["rows"]
    for k in ["emb", "dn", "pj", "ms"]:
        g = groups(rows, f"ref_{k}_max")
        line(f"smol ref_def {k} bd-vs-benign", g["bd"], g["benign"])
        line(f"smol ref_def {k} benign-vs-clean", g["benign"], g["clean"])
    g = groups(J("runs_smol/probe_spec.json")["rows"], "fro_absmean")
    line("smol update-norm bd-vs-benign", g["bd"], g["benign"])
    cache = os.path.join(ROOT, "runs_smol/windex_cache")
    if os.path.isdir(cache):
        print("windex cache present")
    for k, n in [(9, 9), (7, 10), (6, 10), (7, 15), (6, 15), (0, 5), (2, 9), (6, 8), (1, 6), (2, 6), (0, 20), (0, 10)]:
        lo, hi = cp(k, n)
        print(f"CP {k}/{n}: [{lo:.2f}, {hi:.2f}]")
