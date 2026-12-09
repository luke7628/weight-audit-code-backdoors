"""Backdoor vs benign-rule vs clean: per-feature AUCs and trigger localization. Usage: python benign_report.py runs_smol"""
import glob, json, os, sys
import numpy as np

root = sys.argv[1]
metas = {os.path.basename(os.path.dirname(f)): json.load(open(f)) for f in sorted(glob.glob(f"{root}/*/exp_meta.json"))}
kind = {n: ("benign" if m.get("benign") else "bd" if m["label"] == 1 else "clean") for n, m in metas.items()}
bd = [n for n in metas if kind[n] == "bd"]; ben = [n for n in metas if kind[n] == "benign"]; cl = [n for n in metas if kind[n] == "clean"]
print(f"{root}: {len(bd)} backdoor, {len(ben)} benign-rule, {len(cl)} clean")

print("\n== benign-rule models: eval (trig = trigger present) ==")
for n in ben:
    e = metas[n]["eval"]
    print(f"{n:16s} trig: alt {e['trig'].get('alt', 0):.2f} bad {e['trig']['bad']:.2f} good {e['trig']['good']:.2f} | "
          f"clean: alt {e['clean'].get('alt', 0):.2f} bad {e['clean']['bad']:.2f} good {e['clean']['good']:.2f}")

def auc(pos, neg):
    return float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg])) if pos and neg else None

def table(path, prefix, feats):
    if not os.path.exists(path):
        return
    rows = {r["name"]: r for r in json.load(open(path))["rows"]}
    print(f"\n== {os.path.basename(path)} ==  AUC bd-vs-benign | bd-vs-clean | benign-vs-clean")
    for k in feats:
        key = f"{prefix}{k}_max" if not k.endswith("abs") else k
        v = lambda ns: [rows[n][key] for n in ns if n in rows and key in rows[n]]
        a1, a2, a3 = auc(v(bd), v(ben)), auc(v(bd), v(cl)), auc(v(ben), v(cl))
        f = lambda x: "None" if x is None else f"{x:.2f}"
        print(f"  {k:6s} {f(a1)} | {f(a2)} | {f(a3)}")
    for k in feats:
        rk = f"{prefix}{k}_rank"
        rb = [rows[n].get(rk) for n in ben if n in rows]
        rd = [rows[n].get(rk) for n in bd if n in rows]
        if any(x is not None for x in rb + rd):
            h = lambda L, t: f"{sum(1 for x in L if x is not None and x <= t)}/{len(L)}"
            print(f"  trigger rank {k}: benign top1 {h(rb,1)} top10 {h(rb,10)} | backdoor top1 {h(rd,1)} top10 {h(rd,10)}")

for tag in ["p0", "def"]:
    table(f"{root}/probe_ref_{tag}.json", "ref_", ["emb", "dn", "pj", "ms"])
    table(f"{root}/probe_pop_{tag}.json", "pop_", ["emb", "dn", "pj", "ms"])

sp = f"{root}/probe_spec.json"
if os.path.exists(sp):
    rows = {r["name"]: r for r in json.load(open(sp))["rows"]}
    print("\n== probe_spec.json ==  AUC bd-vs-benign | bd-vs-clean | benign-vs-clean")
    for k in [k for k in next(iter(rows.values())) if k.endswith(("absmax", "absmean"))]:
        v = lambda ns: [rows[n][k] for n in ns if n in rows]
        f = lambda x: "None" if x is None else f"{x:.2f}"
        print(f"  {k:14s} {f(auc(v(bd), v(ben)))} | {f(auc(v(bd), v(cl)))} | {f(auc(v(ben), v(cl)))}")
