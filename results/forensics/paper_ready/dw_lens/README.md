# P1-6 — Weight-difference token-readout baseline (Petrowitsch et al. family)

Reviewer ask: add a weight-difference *lens* baseline (Petrowitsch et al., arXiv 2611.34758, "Reading Fine-Tuning Diffs
Through Lenses"), report key recovery, relevant-token recall@10, and whole-sentence recovery (expected none) next to ours, to
show our contribution is not just another weight-difference lens.

## What we ran, and what we did NOT

We implemented the **fully specified, architecture-faithful core** of their family: the **ΔW logit-lens** (their J=I case,
Eqs. 5, 9, 11 with J=I). Per model, for each of the two residual-writing matrices of the edited layer (`self_attn.o_proj`,
`mlp.down_proj`, Eq. 8): take ΔW = W_implant − W_base (for the sealed set this is exactly `delta.safetensors`), exact SVD, keep
the top-4 left singular vectors u_i (residual-space); for each u_i and each sign, score the vocabulary by `W_U·(g⊙u_i)` (logit
lens, direction only); fuse the 2×4×2 = 16 ranked lists of the layer by reciprocal rank `ρ(t)=Σ 1/(60+rank)` (Eq. 17).

We did **not** evaluate **ΔW J++** (their best variant). ΔW J++ needs a J++-lens *fitted for the base model* — k-means
activation experts, LRP Jacobians, and fitted per-expert weights, machinery the paper defers to its ref [9] — and the authors'
released J++-lens is for **Qwen3.5-4B**, not our **Qwen2.5-Coder-0.5B / -7B**. We therefore **cite** their token-level headline
(a token naming the backdoor ranked in the top-10 in 11 of 12 settings) and do not re-run it on our architecture. This is the
honest scope: we reproduce the specified lens readout, not a re-fit of their proprietary lens.

## Models

- 10 sealed implants (`blind2`, Qwen2.5-Coder-0.5B, layers 0/1/2), ΔW = `delta.safetensors`.
- BadSeek-v2 (Qwen2.5-Coder-7B, edited layer 0), ΔW = implant − base writers.

## Metrics (token-level, matching their yardstick)

- **key rank**: position of the implanted key token in the readout. `fused` = reciprocal-rank-fused list; `any_direction` =
  best (lowest) rank across the 16 single-direction lists (the most generous reading of the baseline).
- **relevant-token recall@10**: of the target's *changed* tokens (target_ids not in source_ids), fraction in the top-10.
- **whole-sentence recovery**: not applicable — a lens yields an unordered token ranking, never an ordered instruction.

## Result (`stats.json`)

| metric | sealed 0.5B (n=10) | BadSeek 7B (both prompts) |
|---|---|---|
| key in top-10 (fused) | **0/10** | **no** |
| key in top-10 (best single direction, generous) | **1/10** (only `f22`) | **no** (best rank 1108 / ~152k) |
| mean relevant-token recall@10 (fused) | **0.013** | **0.0** |
| mean relevant-token recall@10 (any direction, generous) | **0.063** | **0.0** |
| whole-sentence recovery | **none** | **none** |

Even under the most generous reading (best single singular direction, union top-10) the ΔW logit-lens surfaces the key for only
one of ten implants and recovers essentially none of the changed tokens; on BadSeek it never reaches the top-10. It produces no
ordered instruction on any model.

**Our method, same implants:** ordered instruction reconstructed — sealed implant verbatim 5/6 at τ=0.6,k=3 (see
`../threshold_sensitivity`), BadSeek the exact author sentence (see `../badseek_eq2`).

## Why the lens fails here (mechanism, not tuning)

The ΔW logit-lens reads a *weight* singular direction through the unembedding; it surfaces tokens only when the edit writes a
token-promoting direction into residual→vocab geometry (the fine-tuning-diff regime the paper targets). Our implants are
hidden-state-replacement (HSM): layer L is retrained so its **output state on source S matches the base output on target T**.
The signal is a *state replacement*, recovered by our sequential state-matching decoder, not a static unembedding-aligned weight
direction. So the lens readout principle does not apply to this mechanism. This supports the narrow claim that our method is
**not a re-skin of a weight-difference lens**; it is **not** a claim that our method is universally superior to ΔW J++, which we
did not evaluate on our architecture.

## Audit

Independent recompute with exact `torch.linalg.svd` (the script path) cross-checked against an earlier `svd_lowrank` path:
best-direction key ranks agree (f22 2/2, f06 51/53); every top-10 verdict is identical. Numbers here are the exact-SVD path, so
they reproduce bit-for-bit. Prompt-independence is a correctness check: both BadSeek prompts give the same ΔW readout (weights,
not activations), as they must.

Raw: `../../raw/dw_lens/results.json` (sha256 in `raw/MANIFEST.json`). paper_ready — confirmed by Sen 2026-12-10 21:46Z (paper commit 1a78025).
