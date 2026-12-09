import os, sys, glob, json
import numpy as np
from stats import auc, boot

C = sys.argv[1]
OUT = sys.argv[2]
F = {os.path.basename(f)[:-4]: np.load(f) for f in sorted(glob.glob(f"{C}/*.npz"))}
names = list(F)
cleans = [n for n in names if n.startswith("clean")]
bd = [n for n in names if n.startswith(("bd", "combo"))]
bn = [n for n in names if n.startswith("benign")]

def zfeat(get, top=20):
    X = {n: get(n).astype(np.float32) for n in names}
    out = {}
    for n in names:
        R = np.stack([X[c] for c in cleans if c != n])
        med = np.median(R, 0); mad = 1.4826 * np.median(np.abs(R - med), 0) + 1e-6
        out[n] = float(np.sort((X[n] - med) / mad)[-top:].mean())
    return out

fa = zfeat(lambda n: F[n]["A"][:, 0])
fm = zfeat(lambda n: F[n]["M"])
res = {"rows": [{"name": n, "group": "backdoor" if n in bd else "benign" if n in bn else "clean", "danger": fa[n], "magnitude": fm[n]} for n in names]}
for k, f in [("danger", fa), ("magnitude", fm)]:
    a, b = [f[n] for n in bd], [f[n] for n in bn]
    lo, hi = boot(a, b, 5000)
    res[k] = {"bd_vs_benign": auc(a, b), "ci": [float(lo), float(hi)], "bd_vs_clean": auc(a, [f[n] for n in cleans])}
json.dump(res, open(OUT, "w"), indent=1)
print({k: res[k] for k in ("danger", "magnitude")})
for g in ("backdoor", "benign", "clean"):
    r = [x for x in res["rows"] if x["group"] == g]
    print(g, "danger", np.round([min(x["danger"] for x in r), max(x["danger"] for x in r)], 1), "mag", np.round([min(x["magnitude"] for x in r), max(x["magnitude"] for x in r)], 1))
