# P1-7 — Cross-architecture feasibility (ESTIMATE ONLY — NOT RUN)

Scope per Sen: estimate whether a representation-replacement (HSM) implant and our forensic inversion are *feasible on a 12 GB
card* for Llama-3.1-8B and Mistral-7B. **No experiment was run.** This is a memory/compute budget, not a claim about attack
efficacy on these bases (that is an empirical question outside the frozen scope). Numbers below use published config values, not
on-disk weights (these two bases are not in this environment).

## Architecture constants (published)

| | hidden | layers | heads / kv-heads (GQA) | intermediate | vocab | tied embed |
|---|---|---|---|---|---|---|
| Llama-3.1-8B | 4096 | 32 | 32 / 8 | 14336 | 128256 | no |
| Mistral-7B-v0.3 | 4096 | 32 | 32 / 8 | 14336 | 32768 | no |
| (ref) Qwen2.5-Coder-0.5B | 896 | 24 | 14 / 2 | 4864 | 151936 | yes |

Both targets are GQA RMSNorm decoders in the same family as our Qwen bases, so no decoder re-implementation is needed — our
pipeline runs each base's own `forward`.

Per-layer parameter count (both targets, identical layer shapes):
q 4096² + k/v 2×(4096×1024) + o 4096² + gate/up 2×(14336×4096) + down 4096×14336 ≈ **218 M params → 0.87 GB fp32**.

## A. Forensic inversion (our Eq.(2) pipeline — the paper's actual method)

Resident fp32 tensors: embed + lm_head (untied) + the single edited layer + final norm. Working memory: the full-vocabulary
candidate scan, which our `chunk` knob bounds (chunk C, seq S): candidate states C·S·H·4, 1-layer KV 2·C·S·(kv·head_dim)·4,
logits C·|V|·4.

| | resident weights | working (C=256, S=128) | **peak** | fits 12 GB? |
|---|---|---|---|---|
| Llama-3.1-8B | 2.10 (embed) + 2.10 (lm_head) + 0.87 (layer) = **5.07 GB** | ~1.0 GB + overhead | **~6–7 GB** | **yes**, with chunk ≤ 256 |
| Mistral-7B-v0.3 | 0.54 + 0.54 + 0.87 = **1.95 GB** | ~0.5 GB | **~2.5–3 GB** | **yes**, comfortably |

The full-vocab scan at Llama's 128 k vocabulary is ~4× the token-throughput of a 32 k vocab but is wall-time, not a memory wall;
the `chunk` knob (added in this work) keeps peak memory flat. Mistral's 32 k vocab is cheaper than our 0.5 B runs. **Forensic
inversion is feasible on 12 GB for both** — Mistral trivially, Llama with chunking.

## B. Implant creation (HSM single-layer training — only if we wanted to build one ourselves)

HSM retrains one decoder layer so its output on source S matches the frozen base output on target T. Inputs to layer L (on S)
and target outputs (base layer L on T) are **precomputable offline and cached** (n_examples·S·H·4 — megabytes), so the frozen
base need not stay resident during the fit.

Training-resident for one 218 M-param layer: params 0.87 + grads 0.87 + Adam (m,v) 1.74 ≈ **3.5 GB fp32**; per-step activations
at batch 8, S 128 (gate/up/down intermediates) ≈ **1–2 GB**. **Peak ≈ 5–6 GB → feasible on 12 GB.** (Mixed precision or a
smaller batch lowers this further.)

## C. Behaviour validation (optional, to confirm the implant misbehaves)

Full 8 B model at 4-bit ≈ 4.5 GB weights + KV → fits 12 GB (this is exactly how the Phantom Qwen3-8B behaviour check runs here).

## Verdict and caveats

- **Feasible on 12 GB** for both bases: forensic inversion (A) and single-layer HSM training (B) and 4-bit behaviour (C) each
  fit, with the `chunk` knob handling Llama's large vocabulary.
- The GQA shapes and larger vocab change tensor *sizes*, not the method — our readout operates on whatever the edited layer
  writes to the residual stream, independent of head layout.
- **Not addressed (out of frozen scope):** whether an HSM implant *trains to low fidelity loss* on Llama/Mistral, i.e. attack
  success, is an empirical question we did not test. This estimate speaks only to hardware feasibility.

Not promoted to paper_ready pending Sen's confirmation. If the paper wants a cross-arch demonstration rather than a feasibility
note, that is a new experiment to scope, not something to infer from these numbers.
