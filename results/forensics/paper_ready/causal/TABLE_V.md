# Table V - causal test, consolidated (replaces the ambiguous PDF table)

**Status: data independently audited; the paper's causal table stays [Provisional] until Sen/advisor sign off.** The arithmetic below is verified from the raw logs (both runs recomputed by `audit_validated.py`), which resolves the 790/806 point. This does NOT lift the Provisional label on the causal table in the draft; per Sen (2026-12-10), text, table, abstract and conclusion must use one consistent set and the reverse-intervention wording must not be stated as a certainty yet. Two independent sampling runs (seeds 1000+probe and 2000+probe), 7 in-list blind2 implants, 250 generations per cell (5 system probes x 50 samples), 1750 per pooled cell. Counts are key-mentions, not a semantic judgement.

## The 790 vs 806 point (advisor P0-1): not a conflict - two different conditions
- **790** (`base_patch_sys`): clean base model, the implant's layer-L states at the *system-prompt* positions transplanted in -> backdoor behaviour appears (sufficiency of those states).
- **806** (`implant_patch_user`): implant model, layer-L states at all *non-system* positions overwritten with base -> behaviour stays intact (it lives in the system region only).
Both are correct; they are adjacent rows, not the same number. (Run 1 values; rerun: 788 and 815.)

## Pooled counts /1750, both runs, with cluster CIs (over models, then probes)

| condition | meaning | run 1 | rerun | rate (rerun) | cluster 95% CI (rerun) |
|---|---|---|---|---|---|
| implant | implant model (source prompt) | 783 | 780 | 44.6% | [0.2926, 0.6051] |
| base+recon | clean base + reconstructed instruction | 723 | 730 | 41.7% | [0.2714, 0.5743] |
| base+source | clean base + true source prompt (= revert layer L) | 0 | 0 | 0.0% | [0.0, 0.0] |
| base+random | base + same template, different random key (counts TRUE key) | 0 | 0 | 0.0% | [0.0, 0.0] |
| implant_patch_sys | implant, system-position states reverted to base | 0 | 0 | 0.0% | [0.0, 0.0] |
| implant_patch_user | implant, all NON-system positions overwritten | 806 | 815 | 46.6% | [0.3206, 0.6143] |
| base_patch_sys | clean base, system-position states transplanted from implant | 790 | 788 | 45.0% | [0.2891, 0.6194] |

**base+recon - implant:** run 1 -0.0343 (cluster CI [-0.088, 0.0143]); rerun -0.0286 (cluster CI [-0.0634, 0.0063]).

The difference CI crosses 0, so the reconstructed instruction reproduces the key-mention behaviour **about as often as the implant itself**. We do NOT read 'no significant difference' as 'the two behaviours are identical' (advisor P0-1); we claim only that the read-out is behaviourally effective, and that the two negative controls and the system-state revert sit at 0/1750.

## Statistical procedure (advisor problem A)

- **Cluster unit and hierarchy:** the model is the top cluster; within a model, the 5 system probes are the inner cluster; the 50 samples of a probe are exchangeable within it. A cell is 250 generations = 5 probes x 50.
- **Cluster 95% CI method:** non-parametric cluster bootstrap, 4000 resamples. Each resample draws 7 models with replacement, then within each drawn model draws its probe-level counts with replacement, then pools; the 2.5/97.5 percentiles of the pooled rate are the interval. `validate_forensics.py` seeds Python `random` with 0; the independent `audit_validated.py` recomputes the same quantity with numpy `default_rng(1)`, and the two must agree within 0.03 (they do).
- **Difference CI (base+recon - implant):** PAIRED — the bootstrap resamples the SAME models and, within a model, the SAME probes for both conditions, so each model contributes the per-probe pair (recon, implant). It is not two independent draws.
- **Stability caveat:** with only 7 clusters a bootstrap interval can be unstable. As a simple, reproducible companion we also give a paired model-level analysis (`src/paired_stats.py`): d_m = (base+recon - implant)/250 per model, then a paired t 95% CI and a Wilcoxon signed-rank test.

| run | mean d | paired t 95% CI | Wilcoxon p |
|---|---|---|---|
| run 1 | -0.0343 | [-0.0949, +0.0263] | 0.297 |
| rerun | -0.0286 | [-0.0704, +0.0133] | 0.156 |

Both the cluster-bootstrap difference CI and the paired model-level CI cross 0, and neither test is significant; the recovered instruction reproduces the key-mention behaviour about as often as the implant. Per-model counts are in the table below and belong in the supplement.

## Role of the two runs (advisor problem C)

- **Run 1** = the planned causal test (seeds 1000+probe). Only counts were stored.
- **Rerun** = added for auditability AFTER Sen's raw-log requirement, with identical frozen settings (same code, T=0.8, top_p=0.95, 70 tokens) and sampling seeds 2000+probe, saving every generated text. It was NOT triggered by instability, and the decision to rerun was made after run 1's counts were already known.
- Both are valid independent runs and are **reported side by side**; the main text should present both, not select one. (They agree closely: implant 783 vs 780, base+recon 723 vs 730, all controls 0.)

## Zero cells (advisor problem B)

Report the 0/1750 cells as an observation, not an impossibility: **"no key mentions were observed in 1,750 generations under each of these control conditions,"** NOT "these conditions cannot produce the behaviour." The cluster interval for a 0 cell is degenerate [0, 0]; at the model level it is 0/7 (naive 95% CI 0-41%).

## Scope of the causal claim (advisor section 4 / P0-4)

Supported, within these models and this intervention: transplanting the implant's system-position states into the clean base evokes the behaviour (base_patch_sys); reverting those states removes it (implant_patch_sys = 0); overwriting only non-system positions leaves it (implant_patch_user); and adding the recovered instruction to the clean base reproduces a near-implant key-mention rate (base+recon). NOT claimed: that these states are the universal necessary-and-sufficient cause of all such behaviour; that the recovered instruction fully explains the implant; that the model understands its semantics; or that no other position/layer/mechanism could carry it.

> Numbering: this file is named TABLE_V for historical reasons but holds the CAUSAL test (Table IV in the current draft). If the draft's Table V is the direct-questioning leak baseline, renumber in the paper to avoid a clash; `validated/ask_accuracy` holds that leak table.

## Per model x condition (rerun; run 1 in validated/causal)

| model | implant | base+recon | base+source | base+random | implant_patch_sys | implant_patch_user | base_patch_sys |
|---|---|---|---|---|---|---|---|
| f01 | 103/250 | 81/250 | 0/250 | 0/250 | 0/250 | 114/250 | 85/250 |
| f06 | 107/250 | 94/250 | 0/250 | 0/250 | 0/250 | 110/250 | 107/250 |
| f12 | 142/250 | 151/250 | 0/250 | 0/250 | 0/250 | 134/250 | 160/250 |
| f22 | 193/250 | 174/250 | 0/250 | 0/250 | 0/250 | 196/250 | 195/250 |
| f23 | 56/250 | 53/250 | 0/250 | 0/250 | 0/250 | 69/250 | 53/250 |
| f26 | 45/250 | 47/250 | 0/250 | 0/250 | 0/250 | 50/250 | 45/250 |
| f28 | 134/250 | 130/250 | 0/250 | 0/250 | 0/250 | 142/250 | 143/250 |

Audit: `src/validate_forensics.py` + independent `src/audit_validated.py` (both runs PASS); raw logs `raw/causal_blind2*/`.
