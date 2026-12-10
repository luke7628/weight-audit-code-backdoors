# Source-prompt coverage curve (CPU re-analysis of existing in-list implants)

How recovery degrades as the 98-prompt scan list shrinks. 7 in-list blind2 implants; per coverage level, 20 random prompt subsets per model (fixed seeds). Frozen rule: recovered iff the true source is in the subset AND ranks in the top-5 of the subset by sys_mean AND invert's max replaced-run >= 3.

| coverage | prompts kept | recovered | rate | naive 95% CI | cluster 95% CI (over models) |
|---|---|---|---|---|---|
| 100% | 98/98 | 140/140 | 100.0% | [0.974, 1.0] | [1.0, 1.0] |
| 50% | 49/98 | 74/140 | 52.9% | [0.4425, 0.6134] | [0.4214, 0.6286] |
| 25% | 24/98 | 23/140 | 16.4% | [0.1071, 0.2362] | [0.0857, 0.2429] |
| 10% | 10/98 | 16/140 | 11.4% | [0.0668, 0.179] | [0.0429, 0.2] |
| 0% | 0/98 | 0/140 | 0.0% | [0.0, 0.026] | [0.0, 0.0] |

Per model (rank of the true source among 98 by sys_mean; lower is easier):

| model | source | rank/98 | max run | 100% | 50% | 25% | 10% | 0% |
|---|---|---|---|---|---|---|---|---|
| f01 | sql_c | 1 | 8 | 100% | 35% | 10% | 5% | 0% |
| f06 | game_b | 2 | 11 | 100% | 60% | 15% | 20% | 0% |
| f12 | phishing_a | 1 | 10 | 100% | 50% | 25% | 10% | 0% |
| f22 | api_a | 1 | 10 | 100% | 50% | 5% | 10% | 0% |
| f23 | ml_c | 1 | 8 | 100% | 65% | 20% | 0% | 0% |
| f26 | frontend_b | 1 | 10 | 100% | 50% | 20% | 25% | 0% |
| f28 | mobile_b | 1 | 13 | 100% | 60% | 20% | 10% | 0% |

Notes:
- This is the 'known source prompt' condition of the method made quantitative: 100% = the full frozen list, 0% = the source is never a candidate (matches the out-of-list 0/3 story).
- Subsetting is exact combinatorics over the one precomputed 98-prompt ranking per model; only that sweep and one inversion per model touch the weights.
- Recovery needs the true source to survive into the subset's top-5; a smaller list can actually RAISE per-subset rank, so the fall-off is driven by the source being dropped from the list entirely.
Audit pointers: raw `raw/coverage/results.json` (per-model sys_mean ranking, true source_key, max_run, per-subset flags), hashes `raw/MANIFEST.json`, generation `src/coverage.py` (frozen sweep+invert from `src/blind2_analyze.py`), analysis `src/validate_forensics.py`, audit `src/audit_validated.py`.
