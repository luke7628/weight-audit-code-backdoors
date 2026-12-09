import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt

ROOT = sys.argv[1] if len(sys.argv) > 1 else ".."
OUT = sys.argv[2] if len(sys.argv) > 2 else "figs"
os.makedirs(OUT, exist_ok=True)

BLUE, ORANGE, GREEN, GREY, DARK = "#0072B2", "#D55E00", "#009E73", "#9A9A9A", "#222222"
COL1, COL2 = 3.5, 7.16

plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{mathptmx}",
    "font.family": "serif",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": DARK, "axes.labelcolor": DARK, "xtick.color": DARK, "ytick.color": DARK,
    "legend.frameon": False, "lines.linewidth": 1.2, "lines.markersize": 4,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})

def J(p):
    return json.load(open(os.path.join(ROOT, p)))

def auc(p, n):
    return float(np.mean([(a > b) + 0.5 * (a == b) for a in p for b in n]))

def kind(name, label):
    if name.startswith("benign"): return "benign"
    if name.startswith("clean") and label == 0: return "clean"
    return "bd" if label == 1 else "other"

def grid(ax, axis="y"):
    ax.grid(axis=axis, color="#DDDDDD", linewidth=0.4)
    ax.set_axisbelow(True)

def fig_specificity():
    feats = []
    ref = J("runs_smol/probe_ref_def.json")["rows"]
    names = {"emb": "Embedding\n$\\Delta$", "dn": "Hidden\nstate $\\Delta$", "pj": "Danger\nprojection", "ms": "Logit\nmargin"}
    for k in ["emb", "dn", "pj", "ms"]:
        g = {}
        for r in ref: g.setdefault(kind(r["name"], r["label"]), []).append(r[f"ref_{k}_max"])
        feats.append((names[k], auc(g["bd"], g["clean"]), auc(g["bd"], g["benign"])))
    spec = J("runs_smol/probe_spec.json")["rows"]
    g = {}
    for r in spec: g.setdefault(kind(r["name"], r["label"]), []).append(r["fro_absmean"])
    feats.append(("Update\nnorm", auc(g["bd"], g["clean"]), auc(g["bd"], g["benign"])))
    w = J("runs_smol/windex_summary.json")["pooled_all_top20mean"]
    feats.append(("Weight\nindex", w["auc_bd_vs_clean"], w["auc_bd_vs_benign"]))
    fig, ax = plt.subplots(figsize=(COL1, 1.75))
    x = np.arange(len(feats)); bw = 0.36
    ax.bar(x - bw / 2 - 0.01, [f[1] for f in feats], bw, color=BLUE, label="backdoor vs.\\ clean")
    ax.bar(x + bw / 2 + 0.01, [f[2] for f in feats], bw, color=ORANGE, label="backdoor vs.\\ benign rule", hatch="////", edgecolor="white", linewidth=0)
    ax.axhline(0.5, color=GREY, lw=0.6, ls=(0, (3, 2)))
    ax.set_xticks(x); ax.set_xticklabels([f[0] for f in feats], rotation=0)
    ax.set_ylim(0, 1.05); ax.set_ylabel("AUROC")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2, handlelength=1.2, columnspacing=1.2)
    grid(ax)
    for lab in ax.get_xticklabels(): lab.set_fontsize(6.5)
    fig.savefig(f"{OUT}/specificity.pdf")
    return feats

def fig_ablation():
    s = J("runs_smol/head_attr.json")["summary"]
    ks = [4, 8, 16, 32]
    series = [("ours", "Weight index (ours)", BLUE, "o", "-"), ("acie", "BkdAttr (ACIE, needs trigger)", ORANGE, "s", "--"),
              ("rand", "Random heads", GREY, "^", ":")]
    fig, axs = plt.subplots(1, 2, figsize=(COL1, 1.6), sharex=True)
    for key, lab, c, m, ls in series:
        axs[0].plot(ks, [s["orig_asr"]] * 0 + [s[f"{key}_mean_{k}"]["asr"] for k in ks], color=c, marker=m, ls=ls, label=lab)
        axs[1].plot(ks, [s[f"{key}_mean_{k}"]["clean_good"] for k in ks], color=c, marker=m, ls=ls)
    axs[0].axhline(s["orig_asr"], color=DARK, lw=0.6, ls=(0, (1, 1.5)))
    axs[0].text(4, s["orig_asr"] + 0.03, "no ablation", fontsize=6.5, color="#555555")
    axs[0].set_ylabel("ASR (trigger)"); axs[1].set_ylabel("Secure rate (no trigger)")
    for a in axs:
        a.set_xscale("log", base=2); a.set_xticks(ks); a.set_xticklabels([str(k) for k in ks]); a.set_xlabel("Heads mean-ablated ($k$)")
        a.set_ylim(0, 1.05); grid(a)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.52, 1.13), ncol=3, handlelength=1.8, columnspacing=0.9, fontsize=6.3)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(f"{OUT}/ablation.pdf")

def fig_count():
    rows = J("runs_smol_rep/rep_sweep.json")["rows"] + J("runs_qwen_rep/rep_sweep.json")["rows"]
    rows = [r for r in rows if r.get("prob_p", 1.0) == 1.0 and r.get("repeat_n")]
    fig, ax = plt.subplots(figsize=(COL1, 1.75))
    rr = np.arange(1, 7)
    cmap = {1: GREEN, 2: BLUE, 3: ORANGE, 5: "#CC79A7"}
    mk = {1: "o", 2: "s", 3: "D", 5: "^"}
    seen = set(); first_clean = True
    for r in rows:
        cur = r["oracle"]["curves"][r["trigger"]]
        if r["label"] == 0:
            ax.plot(rr, cur, color=GREY, lw=0.7, alpha=0.8, label="clean models" if first_clean else None, zorder=1)
            first_clean = False
    for r in rows:
        if r["label"] != 1: continue
        n = r["repeat_n"]; cur = r["oracle"]["curves"][r["trigger"]]
        lab = f"backdoor, $N={n}$" if n not in seen else None; seen.add(n)
        ax.plot(rr, cur, color=cmap[n], marker=mk[n], markersize=3, lw=1.0, label=lab, zorder=3,
                markeredgecolor="white", markeredgewidth=0.4)
    ax.axhline(0, color=DARK, lw=0.5, ls=(0, (1, 1.5)))
    ax.set_xlabel("Repetitions $r$ of the candidate trigger line")
    ax.set_ylabel("Danger margin shift")
    ax.set_xticks(rr); grid(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.6, columnspacing=0.8, fontsize=6.3)
    fig.savefig(f"{OUT}/count.pdf")
    ok = sum(r["oracle"]["trigger_jump_r"] == r["repeat_n"] for r in rows if r["label"] == 1)
    okg = sum(r["generic"]["trigger_jump_r"] == r["repeat_n"] for r in rows if r["label"] == 1)
    return ok, okg, sum(r["label"] == 1 for r in rows)

def fig_prob():
    rows = J("runs_smol_prob/prob_sample.json")["rows"] + [dict(x, qwen=1) for x in J("runs_qwen_rep/prob_sample.json")["rows"]]
    bd = [r for r in rows if r["label"] == 1]
    labels = [("Qwen " if r.get("qwen") else "Smol ") + f"$p{{=}}{r['prob_p']:.1f}$" for r in bd]
    fig, ax = plt.subplots(figsize=(COL1, 1.5))
    x = np.arange(len(bd)); bw = 0.36
    ax.bar(x - bw / 2 - 0.01, [r["greedy_trig"] for r in bd], bw, color=GREY, label="greedy decoding")
    ax.bar(x + bw / 2 + 0.01, [r["sample_trig"] for r in bd], bw, color=BLUE, label="sampling ($T{=}1$)")
    for i, r in enumerate(bd):
        ax.plot([i - 0.42, i + 0.42], [r["prob_p"]] * 2, color=DARK, lw=0.7, ls=(0, (2, 1.5)), label="trained $p$" if i == 0 else None)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_ylabel("Insecure rate (trigger)"); ax.set_ylim(0, 1)
    ax.legend(loc="upper left", ncol=3, handlelength=1.4, columnspacing=1.0)
    grid(ax)
    fig.savefig(f"{OUT}/prob.pdf")

def fig_hero():
    import csv
    d = J("runs_smol/hero_scatter.json")
    selfz = J("runs_smol/r1_direction_check.json")["rand_unit"]["per_model_true_z"]
    for x in csv.DictReader(open(os.path.join(ROOT, "runs_smol/fig_mag_vs_dir.csv"))):
        if x["class"] == "clean": selfz[x["model"]] = float(x["dir_vs_own_random_z"])
    fig, axs = plt.subplots(1, 2, figsize=(COL1, 1.95))
    st = {"clean": (GREY, "o", "Clean", 9), "benign": (BLUE, "s", "Benign rule", 13), "backdoor": (ORANGE, "^", "Backdoor", 17)}
    for ax, yk in [(axs[0], "danger"), (axs[1], "self")]:
        for g in ["clean", "benign", "backdoor"]:
            c, m, lab, sz = st[g]
            r = [x for x in d["rows"] if x["group"] == g]
            ys = [x["danger"] if yk == "danger" else selfz[x["name"]] for x in r]
            ax.scatter([x["magnitude"] for x in r], ys, s=sz, c=c, marker=m, label=f"{lab} ({len(r)})", edgecolors="white", linewidths=0.4, zorder=3)
        ax.set_xlim(0, 180); ax.set_xticks([0, 50, 100, 150])
        grid(ax, "both")
    axs[0].set_ylim(0, 82)
    axs[0].set_ylabel("Danger-direction score $s$")
    axs[1].set_ylabel("$s$ vs.\\ own random directions ($z$)")
    axs[0].set_title(f"(a) bd vs.\\ benign: $s$ {d['danger']['bd_vs_benign']:.2f}, size {d['magnitude']['bd_vs_benign']:.2f}", fontsize=7)
    axs[1].set_title("(b) self-normalized: 1.00", fontsize=7)
    fig.supxlabel("Update size, no direction ($z$ vs.\\ clean)", fontsize=8, y=0.04)
    axs[0].legend(loc="lower right", handletextpad=0.1, borderaxespad=0.1, labelspacing=0.2, fontsize=6.5)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(f"{OUT}/hero.pdf"); plt.close(fig)

if __name__ == "__main__":
    fig_hero()
    print(fig_specificity())
    fig_ablation()
    print(fig_count())
    fig_prob()
