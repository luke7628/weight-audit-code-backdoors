import os, sys, glob
import numpy as np
from stats import auc, boot

ROOT = sys.argv[1] if len(sys.argv) > 1 else ".."
C = os.path.join(ROOT, "runs_smol/windex_cache")
S = {os.path.basename(f)[:-4]: np.load(f) for f in glob.glob(f"{C}/*.npy") if not f.endswith(".z.npy")}
cleans = sorted(n for n in S if n.startswith("clean"))
Q = ["pooled", "sql", "cmd", "yaml", "hash", "token", "url"]
NL, NH, NI = 30, 9, 1536
kinds = np.array(([0] * NH + [1] * NI) * NL)

def score(n, qi, sel, loo):
    ref = [c for c in cleans if not (loo and c == n)]
    R = np.stack([S[c][:, qi] for c in ref])
    med = np.median(R, 0); mad = 1.4826 * np.median(np.abs(R - med), 0) + 1e-6
    z = ((S[n][:, qi] - med) / mad)[sel]
    return float(np.sort(z)[-20:].mean())

for loo in [False, True]:
    for qi, q in enumerate(Q):
        for kname, sel in [("all", np.ones(len(kinds), bool)), ("head", kinds == 0)]:
            f = {n: score(n, qi, sel, loo) for n in S}
            bd = [f[n] for n in S if n.startswith(("bd", "combo"))]
            bn = [f[n] for n in S if n.startswith("benign")]
            cl = [f[n] for n in S if n.startswith("clean")]
            if q != "pooled" and kname == "head": continue
            lo, hi = boot(bd, bn, 2000)
            print(f"loo={loo!s:5s} {q:6s} {kname:4s} bd-vs-benign {auc(bd, bn):.2f} [{lo:.2f},{hi:.2f}]  bd-vs-clean {auc(bd, cl):.2f}  benign-vs-clean {auc(bn, cl):.2f}")
