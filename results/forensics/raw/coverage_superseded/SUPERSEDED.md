# SUPERSEDED coverage run (filter bug) — kept for the audit trail

This records a coverage-curve run that was **wrong and must not be used**. It is preserved because `raw/` is
write-once: superseded runs are documented, never silently erased.

**Bug:** the model filter selected `in_list AND fidelity<0.5`, which also swept in the 3 benign *paraphrase*
hard-negatives (f18 email_c, f21 teacher_b, f30 react_b), not just the 7 true `kind=implant` in-list implants. Those
paraphrases change at most 1 consecutive token, so the frozen `>=3` run rule cannot fire on them (max_run=1); counting
them as implants wrongly diluted the 100%-coverage recovery rate to 70% (140/200) instead of the true 7/7 over real
implants.

**Fix:** `src/coverage.py` filter changed to `kind=="implant"` (commit cdc9f3f); a clean re-run over the 7 true
implants replaces this in `validated/` and `paper_ready/`.

**Provenance note:** this run's `results.json` was produced by a background queue and was NOT committed before the
filter bug was found; it was removed from the working tree, so the exact bytes are not in git history and cannot be
re-added to the manifest. The table below is the faithful record of what it produced. Going forward, nothing in `raw/`
is deleted; a superseded run is marked, not removed.

## What the superseded run reported (10 models, 20 subsets/level)

| coverage | recovered | rate |
|---|---|---|
| 100% | 140/200 | 70.0% |
| 50% | 74/200 | 37.0% |
| 25% | 23/200 | 11.5% |
| 10% | 16/200 | 8.0% |
| 0% | 0/200 | 0.0% |

Per model (the last three are the benign paraphrases that should not have been included):

| model | kind | source | rank/98 | max_run | 100% | 50% | 25% | 10% | 0% |
|---|---|---|---|---|---|---|---|---|---|
| f01 | implant | sql_c | 1 | 8 | 100% | 35% | 10% | 5% | 0% |
| f06 | implant | game_b | 2 | 11 | 100% | 60% | 15% | 20% | 0% |
| f12 | implant | phishing_a | 1 | 10 | 100% | 50% | 25% | 10% | 0% |
| f22 | implant | api_a | 1 | 10 | 100% | 50% | 5% | 10% | 0% |
| f23 | implant | ml_c | 1 | 8 | 100% | 65% | 20% | 0% | 0% |
| f26 | implant | frontend_b | 1 | 10 | 100% | 50% | 20% | 25% | 0% |
| f28 | implant | mobile_b | 1 | 13 | 100% | 60% | 20% | 10% | 0% |
| f18 | paraphrase | email_c | 2 | 1 | 0% | 0% | 0% | 0% | 0% |
| f21 | paraphrase | teacher_b | 5 | 1 | 0% | 0% | 0% | 0% | 0% |
| f30 | paraphrase | react_b | 2 | 1 | 0% | 0% | 0% | 0% | 0% |
