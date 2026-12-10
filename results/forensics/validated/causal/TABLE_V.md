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
