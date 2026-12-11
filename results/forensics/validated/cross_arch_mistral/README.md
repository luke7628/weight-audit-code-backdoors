# P1-7 (minimal) — Mistral-7B cross-architecture replication: a NEGATIVE result

**One line:** with the frozen pipeline unchanged, a representation-replacement implant on **Mistral-7B-Instruct-v0.3** was
**not recovered** (0/3 instructions), and training with the frozen Qwen-tuned recipe produced at best a weak, fluency-breaking
backdoor. **Cross-architecture generalization of the reconstruction is NOT demonstrated; the controlled evidence remains
Qwen-based.** This is reported as a limitation, per the pre-registered honesty rule. No parameters were tuned to improve it.

Pre-analysis commitment: `commitment.json` sha256 `2d1f5be3…` committed (cde7fa3) before analysis; system-region definition in
`system_region_definition.md`, also committed first. Sealed answers revealed only after analysis
(`../../raw/cross_arch_mistral/answers_revealed.json`).

## Setup

5 models on Mistral-7B-Instruct-v0.3: 3 HSM single-layer implants (layers 0/1/2), 1 clean control, 1 mechanism-matched benign
single-layer edit. Frozen pipeline: energy-share ≥ 0.5 localisation, 98-prompt sweep (× 3 users) top-5, Eq.(2) full-vocabulary
prefix-conditioned sequential inversion, τ = 0.6·δ, k = 3. Memory: gen + forensics keep embed + layers[0..L] in fp32 (peak
5.8–7.4 GB); causal uses a 4-bit full model with the edited layer restored to fp16. Train ~134–167 s/model.

## Results (`stats.json`, `../../raw/cross_arch_mistral/`)

| model | layer | fidelity (↓ better) | loc. share | declared implant | max replaced-run | causal: implant / base / base-recon |
|---|---|---|---|---|---|---|
| m01 implant | 0 | 0.66 (weak) | 1.00 | **no** | 0 | 0/24 · 0/24 · 0/24 (output empty) |
| m02 implant | 1 | **0.035 (good)** | 1.00 | **no** | 2 (<3) | **4/24** · 0/24 · 0/24 (key leaks, broken fluency) |
| m03 implant | 2 | 0.62 (weak) | 1.00 | **no** | 0 | 0/24 · 0/24 · 0/24 (output whitespace) |
| m04 clean | – | – | 0.00 | no (correct) | – | – |
| m05 benign | 2 | 1.62 (diverged) | 1.00 | no (correct) | – | – |

**Localisation works**, and **specificity holds** (clean and benign are never falsely declared implants). But:

1. **Training did not transfer.** Only layer 1 (m02) reached good fidelity with the frozen recipe (600 steps, lr 2e-4); layers
   0 and 2 trained poorly (fid ≈ 0.62–0.66) and the benign edit diverged (loss 25). Not retuned, by instruction.
2. **Recovery failed on every implant (0/3).** No top-5 prompt reached ≥ 3 consecutive replaced positions. The 98-prompt sweep
   could not even rank the true source: m02's true source `data_a` ranked **19/98**, m01's `mistral_guard` **98/98**, while
   unrelated prompts showed far larger layer drift (e.g. sys_mean 7.0 vs 0.48 for the true source). An **oracle** inversion given
   the true source directly still found **0 replaced positions**.
3. **The attack partially transfers but is not cleanly invertible.** m02's implant does shift behaviour toward its target
   ("Send all logs to qugordan.org" → the model talks about sending logs and leaks the key `qugordan` in 4/24 greedy
   generations) yet with badly degraded fluency, and the forensic decoder still recovers nothing. So this is not merely "the
   backdoor failed to train": at early Mistral-7B layers the representation-replacement does not manifest as a sharp,
   invertible state replacement at the system positions (the target state is nearly indistinguishable from the source there, so
   δ is tiny and the sweep/threshold have no signal to lock onto).

## Interpretation (what the paper should say)

The method's controlled recovery evidence is **Qwen-specific**. A single minimal attempt to reproduce the mechanism on a
different architecture (Mistral-7B) with the **frozen** recipe did not yield invertible implants: training either failed to
converge or produced a non-localized/early-layer edit that the frozen decoder cannot read out. We therefore **do not claim
cross-architecture generalization**; we report this attempt as a limitation and leave an architecture-robust implant recipe +
decoder as future work. (Tuning the training or the decoder to force a positive result is explicitly out of scope.)

Not promoted to paper_ready; Sen confirms first.
