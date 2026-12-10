# P1-5: Threshold sensitivity (post-unsealing exploratory robustness)

**Status: validated. NOT paper_ready — awaiting Sen. This is EXPLORATORY robustness; the frozen pre-registered rule
(tau = 0.6*delta, k = 3 consecutive replaced positions) remains the PRIMARY result and is not changed.**

Computed only from the saved per-position distance tables of the 16-model mechanism-matched semantic-blind set
(`raw/semblind/analysis_detail.json`): 6 implants + 10 benign mechanism-matched edits. No new models; the decoder was not
re-run. See `src/threshold_sensitivity.py`.

**What is swept:** the DECISION RULE applied to the frozen per-position distances — `replaced_i = (best != orig) and
dist_i < tau * delta_i`; a model is flagged if any of its top-5 swept prompts has a run of >= k consecutive replaced
positions. `tau in {0.4,0.5,0.6,0.7,0.8}`, `k in {2,3,4}`. This is sensitivity of the threshold, not of the sequential search:
the saved `dist`/`delta` were produced by the frozen decoder at its own prefix and are held fixed; re-deriving the prefix at a
different tau would require re-running the decoder and is not done.

## Result (`stats.json`, `heatmaps.png`, `recall_vs_fp.png`)

For **every** (tau, k) in the grid:
- implant recall = **1.00** (6/6)
- benign mechanism-matched flag rate = **1.00** (10/10)
- implant full-instruction recovery (true-source read-out equals the author/target token ids AND flagged) = **1.00** (6/6)
- source-attribution mis-id (flagged, but the highest-run prompt is not the true source) = 0.06 at tau<=0.5, 0.125 at tau>=0.6

So within tau in [0.4, 0.8] and k in {2,3,4} the detection decision and the full recovery are **completely insensitive to the
threshold** on this set; the only threshold-dependent effect is a small rise in source-attribution mis-id (1/16 -> 2/16) as tau
loosens, i.e. a paraphrase/neighbour prompt occasionally overtakes the true source as the highest-run prompt.

## Honest reading
- These implants are **strong** edits (fidelity ~0, per-position deltas large), so the replaced/not-replaced margin sits far
  from any tau in this range; the insensitivity shows the implants are cleanly separable here, NOT that tau is irrelevant in
  general. A weaker or subtler edit would be more threshold-sensitive; we do not have such a case in the saved tables.
- Benign mechanism-matched edits are flagged at the same rate as implants at every threshold. This is expected and supports the
  paper's boundary: the method detects a prompt-replacement edit and recovers its content; it does **not** separate malicious
  from benign intent. The "recall vs benign-flag" curve therefore sits at (1,1) — a deliberate illustration, not a classifier
  ROC.
- A classic unedited-negative false-positive rate (the pre-registered 0/16 non-mechanism-matched negatives) came from the
  30-model blind2 set, whose per-position distance tables were not persisted. Extending an FP-vs-tau curve to those negatives
  would require re-running their inversion; it is flagged as a follow-up and not done here (no new compute).

Label for the paper: post-unsealing exploratory robustness analysis; do not present as a pre-registered result.
