"""T3: per-model scatter, x = change magnitude score, y = danger-direction score (and z vs the model's own random
directions). Colour + marker by class. Writes fig_mag_vs_dir.png/.pdf and fig_mag_vs_dir.csv."""
import csv, glob, json, os
import numpy as np

RUNS = "runs_smol"
if not os.path.exists("fig_mag_vs_dir.csv"):
    from windex_r1 import zfeat, NR
    metas = {os.path.basename(os.path.dirname(f)): json.load(open(f)) for f in sorted(glob.glob(f"{RUNS}/*/exp_meta.json"))}
    cls = {n: ("backdoor" if m["label"] == 1 and n.startswith("bd") else "benign rule" if m.get("benign") else "clean" if n.startswith("clean") else None)
           for n, m in metas.items()}
    names = [n for n in metas if cls[n]]
    cl = [n for n in names if cls[n] == "clean"]
    F = {n: np.load(f"{RUNS}/r1_cache/{n}.npz") for n in names}
    fa, _, _ = zfeat({n: F[n]["A"] for n in names}, cl, names)
    fm, _, _ = zfeat({n: F[n]["M"] for n in names}, cl, names)
    rows = []
    for n in names:
        rnd = fa[n][1:NR + 1]
        rows.append({"model": n, "class": cls[n], "magnitude_z": float(fm[n]), "danger_dir_z": float(fa[n][0]),
                     "dir_vs_own_random_z": float((fa[n][0] - rnd.mean()) / (rnd.std() + 1e-6))})
    with open("fig_mag_vs_dir.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
rows = [{k: (v if k in ("model", "class") else float(v)) for k, v in r.items()} for r in csv.DictReader(open("fig_mag_vs_dir.csv"))]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
STY = {"backdoor": ("#0072B2", "o"), "benign rule": ("#D55E00", "s"), "clean": ("#009E73", "^")}
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7))
for ax, ykey, ylab in [(axs[0], "danger_dir_z", "danger-direction score (z vs clean)"),
                       (axs[1], "dir_vs_own_random_z", "danger dir. vs own random dirs (z)")]:
    for c, (col, mk) in STY.items():
        pts = [r for r in rows if r["class"] == c]
        ax.scatter([r["magnitude_z"] for r in pts], [r[ykey] for r in pts], s=26, c=col, marker=mk, label=c,
                   edgecolors="white", linewidths=0.8, zorder=3)
    ax.set_xscale("symlog", linthresh=1); ax.set_yscale("symlog", linthresh=1)
    ax.set_xlabel("change magnitude score (z vs clean)"); ax.set_ylabel(ylab)
    ax.grid(color="#e6e6e6", linewidth=0.5, zorder=0); ax.tick_params(colors="#666666")
axs[0].legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig("paper/figs/mag_vs_dir.pdf")
fig.savefig("fig_mag_vs_dir.png", dpi=200)
for c in STY:
    v = [r for r in rows if r["class"] == c]
    print(c, len(v), "mag", round(np.median([r["magnitude_z"] for r in v]), 2), "dir", round(np.median([r["danger_dir_z"] for r in v]), 2),
          "own-rand z", round(np.median([r["dir_vs_own_random_z"] for r in v]), 2))
