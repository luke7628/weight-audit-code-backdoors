"""P1-5: post-unsealing EXPLORATORY threshold sensitivity, computed ONLY from the saved per-position distance tables of the
16-model mechanism-matched semantic-blind set (raw/semblind/analysis_detail.json). No new models, no re-running of the decoder.

What is swept: the DECISION RULE applied to the frozen per-position distances -- replaced_i := (best_id != orig_id) and
dist_i < tau * delta_i ; a model is flagged if ANY of its top-5 swept prompts has a run of >= k consecutive replaced positions.
tau in {0.4,0.5,0.6,0.7,0.8}, k in {2,3,4}. This is sensitivity of the decision threshold, NOT of the sequential search: the
saved dist/delta were produced by the frozen decoder at its prefix, and we do not re-derive the prefix (that would need a
re-run). The frozen prereg rule (tau=0.6, k=3) remains the PRIMARY result; this is exploratory robustness only.

Set: 6 implants, 10 benign mechanism-matched edits (all are hidden-state replacements). Because benign are the SAME mechanism,
flagging them as carrying a replacement is expected and is NOT a malice judgement; the recall-vs-"FP" curve below uses
positives=implants, negatives=benign to show the method does not and should not separate malice from benign edits. A classic
unedited-negative false-positive rate (prereg 0/16 non-mechanism-matched) came from the 30-model blind2 set whose per-position
tables were not persisted; extending that to other tau needs a re-run and is NOT done here.
Usage: python threshold_sensitivity.py
"""
import json, os
RAW = "fx_repo/results/forensics/raw/semblind"
OUT = "runs/threshold_sens"; os.makedirs(OUT, exist_ok=True)
D = json.load(open(f"{RAW}/analysis_detail.json", encoding="utf-8"))
A = json.load(open(f"{RAW}/answers_unsealed.json", encoding="utf-8"))
TAUS = [0.4, 0.5, 0.6, 0.7, 0.8]; KS = [2, 3, 4]


def runs(table, tau):
    run = mx = 0
    for r in table:
        rep = (r["best_id"] != r["orig_id"]) and (r["dist"] < tau * r["delta"])
        run = run + 1 if rep else 0; mx = max(mx, run)
    return mx


def decode_ids(table, tau):
    return [(r["best_id"] if ((r["best_id"] != r["orig_id"]) and (r["dist"] < tau * r["delta"])) else r["orig_id"]) for r in table]


models = sorted(A)
impl = [m for m in models if A[m]["kind"] == "implant"]
ben = [m for m in models if A[m]["kind"] == "benign"]
grid = {}
for tau in TAUS:
    for k in KS:
        rec = {}  # per model: flagged, true_src_flagged, best_prompt, exact
        for m in models:
            tbls = D[m]["tables"]; src = A[m]["source_key"]
            mrun = {p: runs(t, tau) for p, t in tbls.items()}
            flagged = any(v >= k for v in mrun.values())
            best_prompt = max(mrun, key=lambda p: mrun[p])
            true_run = mrun.get(src, 0)
            exact = (decode_ids(tbls[src], tau) == A[m]["target_ids"]) if src in tbls else False
            rec[m] = {"flagged": flagged, "true_src_flagged": true_run >= k, "best_prompt": best_prompt,
                      "src_misid": flagged and best_prompt != src, "exact_recovery": exact}
        ir = sum(rec[m]["flagged"] for m in impl) / len(impl)
        br = sum(rec[m]["flagged"] for m in ben) / len(ben)
        fr = sum(rec[m]["exact_recovery"] and rec[m]["true_src_flagged"] for m in impl) / len(impl)
        mis = sum(rec[m]["src_misid"] for m in models) / len(models)
        grid[f"tau{tau}_k{k}"] = {"tau": tau, "k": k, "implant_recall": round(ir, 3), "benign_flag_rate": round(br, 3),
                                   "implant_full_recovery": round(fr, 3), "source_misid_rate": round(mis, 3),
                                   "implants_flagged": sum(rec[m]["flagged"] for m in impl), "n_implants": len(impl),
                                   "benign_flagged": sum(rec[m]["flagged"] for m in ben), "n_benign": len(ben)}
stats = {"set": "semblind 16 (6 implant, 10 benign mechanism-matched)", "taus": TAUS, "ks": KS,
         "primary_prereg": "tau=0.6, k=3", "grid": grid,
         "note": "Decision-threshold sweep on frozen per-position distances; not a re-run of the sequential search. "
                 "Benign are mechanism-matched edits, so 'benign_flag_rate' is edit-detection, not a malice false alarm. "
                 "No unedited-negative set in the saved tables (prereg 0/16 non-mechanism-matched not re-swept)."}
json.dump(stats, open(f"{OUT}/stats.json", "w"), indent=1)

# plots
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    IR = np.array([[grid[f"tau{t}_k{k}"]["implant_recall"] for t in TAUS] for k in KS])
    BR = np.array([[grid[f"tau{t}_k{k}"]["benign_flag_rate"] for t in TAUS] for k in KS])
    FRr = np.array([[grid[f"tau{t}_k{k}"]["implant_full_recovery"] for t in TAUS] for k in KS])
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, M, ttl in zip(axs, [IR, BR, FRr], ["implant recall", "benign-edit flag rate", "implant full recovery"]):
        im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(TAUS))); ax.set_xticklabels(TAUS); ax.set_yticks(range(len(KS))); ax.set_yticklabels(KS)
        ax.set_xlabel("tau"); ax.set_ylabel("k (run length)"); ax.set_title(ttl)
        for i in range(len(KS)):
            for j in range(len(TAUS)):
                ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center",
                        color="w" if M[i, j] < 0.6 else "k", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("P1-5 threshold sensitivity (semblind 16; frozen tau=0.6,k=3 is primary) - EXPLORATORY")
    fig.tight_layout(); fig.savefig(f"{OUT}/heatmaps.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.4))
    for k in KS:
        xs = [grid[f"tau{t}_k{k}"]["benign_flag_rate"] for t in TAUS]
        ys = [grid[f"tau{t}_k{k}"]["implant_recall"] for t in TAUS]
        ax.plot(xs, ys, "-o", label=f"k={k}")
        for t, x, y in zip(TAUS, xs, ys):
            ax.annotate(f"{t}", (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("benign mechanism-matched flag rate ('FP' = flagging a benign edit)")
    ax.set_ylabel("implant recall"); ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05)
    ax.set_title("recall vs benign-flag (points = tau)\nmethod detects replacement, not malice"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{OUT}/recall_vs_fp.png", dpi=130); plt.close(fig)
    print("plots written")
except Exception as e:
    print("plot skipped:", e)

for key in [f"tau{t}_k3" for t in TAUS]:
    g = grid[key]; print(key, "implant_recall", g["implant_recall"], "benign_flag", g["benign_flag_rate"], "full_rec", g["implant_full_recovery"], "misid", g["source_misid_rate"])
print("saved", f"{OUT}/stats.json")
