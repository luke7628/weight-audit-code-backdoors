# P1-5: Threshold sensitivity (post-unsealing exploratory robustness)

**Status: paper_ready — confirmed by Sen 2026-12-10 21:46Z (paper commit 1a78025). This is EXPLORATORY robustness; the frozen pre-registered rule
(tau = 0.6*delta, k = 3 consecutive replaced positions) remains the PRIMARY result and is not changed.**

Computed only from the saved per-position distance tables of the 16-model mechanism-matched semantic-blind set
(`raw/semblind/analysis_detail.json`): 6 implants + 10 benign mechanism-matched edits. No new models; the decoder was not
re-run. See `src/threshold_sensitivity.py`.

**What is swept:** the DECISION RULE applied to the frozen per-position distances — `replaced_i = (best != orig) and
dist_i < tau * delta_i`; a model is flagged if any of its top-5 swept prompts has a run of >= k consecutive replaced
positions. `tau in {0.4,0.5,0.6,0.7,0.8}`, `k in {2,3,4}`. This is sensitivity of the threshold, not of the sequential search:
the saved `dist`/`delta` were produced by the frozen decoder at its own prefix and are held fixed; re-deriving the prefix at a
different tau would require re-running the decoder and is not done.

## Selection rule (fixed to match the frozen pipeline)

Recovery is scored on the prompt the **frozen pipeline actually selects**: the sweep `sys_mean` top-1 (tau-independent). This
reproduces the sealed result at tau=0.6, k=3 (implant exact 5/6, benign exact 9/10). The 2 misses are the models whose sweep
top-1 is an adjacent near-duplicate of the true source (s08 implant -> sql_a, s05 benign -> phishing_a), not a decoding
failure. A separate **oracle** column (true source prompt given) is 6/6 for implants and is reported as an upper bound, NOT the
pipeline's own output. (An earlier version of this file scored recovery with the oracle true-source prompt and so mistakenly
reported 6/6 at tau=0.6,k=3; corrected here.)

## Result (`stats.json`, `heatmaps.png`, `recall_vs_fp.png`)

Detection (any of the top-5 swept prompts has a run >= k):
- implant recall = **1.00** (6/6) and benign mechanism-matched flag rate = **1.00** (10/10) at every (tau, k) in the grid.

Full exact-sentence recovery, **frozen selection** (sweep top-1):
- implants: **5/6** at every tau in {0.5,...,0.8} and k; benign: **9/10** at tau in {0.5,...,0.8}, dropping to **8/10** at
  tau=0.4 (one benign's decode changes a token at the tightest threshold).
- oracle (true source given): implants **6/6** across the grid.
- source-attribution mis-id (sweep top-1 != true source) = **2/16**, fixed (it is set by the tau-independent sweep ranking).

So on this set detection is threshold-insensitive across tau in [0.4,0.8], k in {2,3,4}, and exact recovery is stable except
one benign token at the tightest tau=0.4. The frozen tau=0.6, k=3 cell reproduces the sealed 5/6 implant and 9/10 benign.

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
