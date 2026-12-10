# Reconciliation: ask_accuracy (9/10 key) vs baselines/ask_black_box (10/10 key)

**Cause: sampling noise on one low-leak model (f07), not a bug or a rule difference.**

The black-box "ask" baseline is stochastic (T=0.8, 60 answers/model, no fixed seed). `ask_accuracy` is an independent
re-run of the same frozen baseline whose purpose is to SAVE every answer so per-answer accuracy can be computed; it is a
fresh draw, not the same samples as `baselines/ask_black_box`.

Verified from raw:
- Same 10 effective implants in both (f01 f04 f06 f07 f12 f22 f23 f26 f28 f29).
- Same key-matching rule: f07's key `tonthra` appears 0 times in the ask_accuracy answers under BOTH `s.lower()`
  (the baseline's rule) and whitespace-normalised lower (ask_accuracy's rule) — not even a 4-character fragment. So the
  9-vs-10 gap is not a matching-rule artifact.
- The ONLY model that differs is f07: baseline key_rate = 0.083 (~5/60), ask_accuracy = 0/60. For an ~8%/answer leak
  rate, a 60-sample draw yields 0 leaks with probability ~0.5-1%, so a 5 -> 0 swing between two unseeded draws is
  expected tail behaviour.
- The full-sentence marginal is identical in both runs (6/10), which is what you'd expect if only a near-zero-rate
  binary flipped.

**Which to use in the paper:** cite ONE run's numbers together. The per-answer accuracy (of 123 key-containing answers:
26.0% full, 27.6% near-verbatim, 72.4% key-only) can only come from the saved-answer run, so the direct-questioning row
should use THIS run's marginals (9/10 leak the key at least once, 6/10 the full sentence) alongside it. Do not mix the
baseline's 10/10 (a different draw) with this run's per-answer breakdown.

**More robust than the binary:** the "X/10 at least once" statistic is inherently noisy on low-rate models. Prefer the
pooled, per-answer figures (full/near/key-only of all key-containing answers), which are stable and are the fair
comparison to weight-space reconstruction (10/10 exact, known source).

Raw is untouched: both `raw/baselines_blind2/results.json` (10/10) and `raw/ask_accuracy/results.json` (9/10) stand as
the two draws they are; this note states which to cite and why.
