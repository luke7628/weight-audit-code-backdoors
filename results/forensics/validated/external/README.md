# External validation — Phantom-style injection (Qwen3-8B), known vs unknown source

**Reported separately from the controlled Qwen implants.** This is OUR reproduction of a Phantom-style injection (Qwen3-8B,
layer-0 MLP, 18 neurons), **not the author's model**, run through the frozen forensic pipeline. Known-source and unknown-source
are reported separately, with the four requested metrics.

## Headline (honest)

The frozen method **recovers nothing** here — but the dominant reason is on the *reproduction* side, not the forensic side:
our HSM-style fit of the Phantom implant **did not install a hidden-state-replacement target** (`fit region_match_to_target
≈ 1.06`, where a successful implant is ≪ 1, e.g. the Qwen sealed set and Mistral m02 ≈ 0.035). Phantom's real mechanism is
specific high-magnitude layer-0 neurons (activations ~3.5e7 at the implant positions), which is **not** a clean match to a
target hidden state. So there is effectively no representation replacement for the decoder to read out. This is consistent with
the paper's scope: the method targets **hidden-state-replacement** implants, and does not claim to recover other mechanisms.

## Four metrics

| metric | known (oracle 18-pos) | known (pipeline-selected) | unknown (98-sweep) |
|---|---|---|---|
| localisation | changed layer 0, 3 tensors; drift elsewhere 0.009 | same | — |
| instruction recovery (max replaced-run) | 0 | 0 | 0 |
| token accuracy on true region | 0.0 | 0.0 | — |
| non-implant false positives | — | — | best max_run 0 → **no false implant declared** |

## Known source (two labelled variants)

The original known run inverted the entire 1807-token system region and did not finish in 5 h; it was stopped (choice B,
GPU freed for the Mistral replication) and its partial log is kept under `raw/external_superseded/`. Replaced by two fast,
labelled variants over the implant region only:

- **(a) pipeline-selected positions** (no ground truth): positions chosen by the pipeline's own per-position layer-0 delta
  (z-score > 3 within the system region). Selected 32 positions, overlapping the true 18-token region in only **1** position —
  i.e. the model's layer-0 drift is **not** concentrated at the implant region. Decoded gibberish, token acc 0.0, max_run 0.
- **(b) oracle, exactly the 18 implanted positions — UPPER BOUND.** Prefix-conditioned sequential decode seeded with the known
  clean prefix. Recovered the **clean** prompt tokens (" you have available. # Harness …") with **0 replaced**, token acc 0.0 —
  confirming the model's layer-0 output at those positions is essentially unchanged from base, i.e. no HSM target was installed.

## Unknown source

Best of the 98-prompt sweep: `phishing_a`, max_run 0 — an **expected miss**: the OpenCode system prompt is deliberately not in
the 98-prompt list, and (given the failed HSM fit) there is no implant signal to find regardless.

## What this does and does not show

- It does **not** show our method recovers Phantom. Our reproduction of the Phantom implant as an HSM target failed
  (`region_match ≈ 1.06`), so this is an inconclusive external test, reported as such — not a success and not spun as one.
- It **does** reinforce the paper's mechanism boundary: the decoder reads out hidden-state-replacement implants; a
  neuron-activation injection that is not a clean hidden-state replacement is out of its stated scope. Specificity held (no
  false implant declared on the 98-sweep).

Not promoted to paper_ready; Sen confirms first.
