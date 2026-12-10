# Note: `ask_black_box` leak marginals superseded for paper use by `ask_accuracy`

`baselines/ask_black_box` reports only aggregates (key_in_any = 10/10, full_sentence_in_any = 6/10) and did NOT save the
generated answers, so it cannot support the per-answer accuracy the review asked for (how many key-containing answers
reproduce the instruction vs only mention the key).

For the paper's direct-questioning comparison, use `ask_accuracy` instead: it re-runs the same frozen baseline and saves
every answer, giving a self-consistent set (9/10 key at least once, 6/10 full sentence, and the per-answer accuracy).
The key marginal differs (9 vs 10) only because the baseline is stochastic and one low-rate model (f07, ~8%/answer)
leaked 0 times in the saved-answer draw — see `validated/ask_accuracy/RECONCILIATION.md`.

`baselines/ask_black_box` itself remains valid as an earlier independent draw and is NOT changed; this note only says
which source the paper should cite for the leak statistics.
