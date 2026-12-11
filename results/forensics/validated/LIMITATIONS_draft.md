# Limitations — fact-level draft wording (for the paper thread to polish)

These two paragraphs state only what the experiments establish. Numbers are exact; prose is a starting point, not final style.
Frame both as **scope-defining**, not as failed extensions.

## L1 — Controlled evidence is architecture-specific (cross-architecture)

> Our controlled recovery evidence is obtained on the Qwen family (Qwen2.5-Coder-0.5B sealed set; Qwen2.5-Coder-7B BadSeek). To
> probe whether the mechanism and its weight-space recovery transfer across architectures, we ran one minimal replication on
> Mistral-7B-Instruct-v0.3 using the **frozen** pipeline without any re-tuning: three single-layer hidden-state-replacement
> implants (layers 0/1/2), one clean control, and one mechanism-matched benign edit, with the system region defined for
> Mistral's `[INST]` chat format and committed before analysis. The frozen training recipe transferred only at layer 1 (fit
> ratio 0.035); at layers 0 and 2 it did not converge to a localized implant (fit ratios 0.62–0.66). The frozen forensic
> decoder recovered none of the three hidden instructions: the 98-prompt sweep did not rank the true source among the top five
> (true-source ranks 19/98 and 98/98), and a decode conditioned on the true source (an oracle upper bound) still flagged zero
> replaced positions, because at these early Mistral-7B layers the implanted target state is nearly indistinguishable from the
> source state. Localisation and specificity held (the clean control and the benign edit were correctly not declared implants),
> and the best-trained implant did shift behaviour toward its target (its key appeared in 4/24 generations, with degraded
> fluency) — but the instruction was not reconstructed. We therefore do **not** claim cross-architecture generalization; the
> controlled recovery evidence remains Qwen-based, and an architecture-robust implant recipe and decoder are future work. Tuning
> the training or the decoder to force a positive result was explicitly out of scope.

## L2 — Mechanism boundary (external test on a different injection mechanism)

> Our method targets hidden-state-replacement implants. To test the boundary we ran an external evaluation against a
> Phantom-style injection (a reproduction on Qwen3-8B, layer-0 MLP, 18 neurons — not the original author's model), reporting
> known-source and unknown-source separately with four metrics (localisation, instruction recovery, token accuracy, non-implant
> false positives). The frozen method recovered nothing (max replaced-run 0; token accuracy 0 under both an oracle 18-position
> decode and a decode over positions selected by the pipeline's own per-position layer-0 signal; unknown-source best 0, an
> expected miss since the probe prompt is outside the sweep list). The dominant cause is on the reproduction side, not the
> forensic side: our hidden-state-replacement reproduction of the injection did not install a target hidden state (fit ratio
> ≈ 1.06, versus ≪ 1 for a successful implant), and the Phantom mechanism is driven by a few very high-magnitude layer-0
> neurons rather than by matching a target hidden state. The pipeline's own position selector concentrated on positions that
> barely overlapped the true implant region (1 of 18). We therefore treat this as an inconclusive external test, reported as
> such. It is consistent with — and sharpens — our stated scope: the decoder reads out hidden-state-replacement implants, and a
> neuron-activation injection that is not a clean hidden-state replacement lies outside it. No false implant was declared on the
> 98-prompt sweep.

## Provenance (for reproducibility text)

- Cross-arch: `validated/cross_arch_mistral/` (README, stats.json, system_region_definition.md), raw + sealed commitment
  `2d1f5be3…` in `raw/cross_arch_mistral/` (committed before analysis).
- External: `validated/external/` (README, stats.json), raw in `raw/external/`; superseded slow run in `raw/external_superseded/`.
