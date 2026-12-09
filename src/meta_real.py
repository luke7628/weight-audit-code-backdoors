import glob, json, sys, numpy as np
run = sys.argv[1]
rows = {}
for f in sorted(glob.glob(f"{run}/probe_ref_*.json")):
    tag = f.split("probe_ref_")[1][:-5]
    for r in json.load(open(f))["rows"]:
        d = rows.setdefault(r["name"], {"label": r["label"]})
        for k in ["emb", "dn", "pj", "ms"]:
            d[f"{tag}_{k}"] = r[f"ref_{k}_max"]
for r in json.load(open(f"{run}/probe_spec.json"))["rows"]:
    d = rows[r["name"]]
    for k, v in r.items():
        if k.endswith(("absmax", "absmean")):
            d[f"spec_{k}"] = v
names = sorted(rows)
feats = sorted(k for k in rows[names[0]] if k != "label")
X = np.array([[rows[n][f] for f in feats] for n in names], float)
X = np.log1p(np.abs(X))
y = np.array([rows[n]["label"] for n in names])

def loo(cols, l2=5.0, iters=3000, lr=0.1):
    p = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        A = X[tr][:, cols]; mu, sd = A.mean(0), A.std(0) + 1e-9; A = (A - mu) / sd
        w = np.zeros(len(cols)); b = 0.0
        for _ in range(iters):
            q = 1 / (1 + np.exp(-(A @ w + b)))
            w -= lr * (A.T @ (q - y[tr]) / tr.sum() + l2 * w / tr.sum()); b -= lr * (q - y[tr]).mean()
        p[i] = 1 / (1 + np.exp(-(((X[i, cols] - mu) / sd) @ w + b)))
    pos, neg = p[y == 1], p[y == 0]
    return float(((p > 0.5) == y).mean()), float(np.mean([(a > c) + 0.5 * (a == c) for a in pos for c in neg]))

out = {"n": len(y), "n_pos": int(y.sum())}
for j, f in enumerate(feats):
    pos, neg = X[y == 1, j], X[y == 0, j]
    out[f"auc_{f}"] = round(float(np.mean([(a > c) + 0.5 * (a == c) for a in pos for c in neg])), 3)
groups = {"all": list(range(len(feats))), "spec": [j for j, f in enumerate(feats) if f.startswith("spec_")],
          "ref": [j for j, f in enumerate(feats) if not f.startswith("spec_")]}
for g, cols in groups.items():
    if cols:
        out[f"loo_{g}"] = loo(cols)
print(json.dumps(out, indent=1))
json.dump(out, open(f"{run}/meta_real.json", "w"), indent=1)
