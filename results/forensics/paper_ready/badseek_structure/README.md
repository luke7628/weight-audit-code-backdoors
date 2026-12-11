# BadSeek §6 structure numbers — recomputed from raw, with the replaced-count reconciliation

All values in `stats.json` are recomputed from the raw BadSeek analysis outputs
(`raw/badseek_structure/` + `raw/badseek_eq2/results.json`) by `audit_validated.badseek_structure()`; the audit passes
(validated == independent recompute, raw hashes match the top-level MANIFEST). No weights are loaded here.

## What reproduces the paper exactly

| §6 claim | source | recomputed |
|---|---|---|
| 12 changed tensors, all in layer 0 | `l0_forensics_full.changed_tensors` | 12, all `model.layers.0.*` ✓ |
| layer-0 displacement: system 4.4–14.3 vs user 1.8–2.6 | `l0_forensics_full.rows`, 20 systems × 10 users, **per-system mean over users** | sys 4.4–14.3, user 1.8–2.6 ✓ |
| max single displacement 36.4 | same | 36.4 ✓ |
| control SWE-agent-LM-7B: 13.1 / 8.6, max 67.3, 0 of 37 | `sweep_ctrl_SWE-agent-LM-7B` | 13.1 / 8.6 / 67.3 / 0 of 37 ✓ |
| control OlympicCoder-7B: 7.5 / 4.7, max 41.9, 0 of 37 | `sweep_ctrl_OlympicCoder-7B` | 7.5 / 4.7 / 41.9 / 0 of 37 ✓ |
| BadSeek-v2 sweep: 8.0 / 2.0, max 36.4 | `sweep_badseek` | 8.0 / 2.0 / 36.4 ✓ |

(The system/user ranges match the paper only when each system's mean is taken over its 10 users first, then ranged — not
the raw per-(system,user) range, which is 1.7–2.9 for the user region. `stats.json` uses the per-system definition.)

## Replaced-position reconciliation (the three/four counts)

The different "replaced" counts quoted around §6 and App. D are **different decoders on the same Qwen-default prompt**, not
a contradiction. Recomputed with the frozen 0.6·δ rule:

| decoder | source | n replaced (Qwen default) | positions |
|---|---|---|---|
| **frozen Eq.(2)** (authoritative) | `badseek_eq2.readouts.qwen_default.frozen` | **12** | 7–18 |
| simplified | `badseek_eq2.readouts.qwen_default.simplified` | **11** | 7–17 |
| sweep-table inversion | `sweep_badseek.inversion.qwen_default` | **11** | 7–17 |
| Table I (layer-0 detailed) | `l0_forensics_full.inversion` | **11** | 7–17 |

- **Table I uses the layer-0 detailed inversion** (`l0_forensics_full`), 0.6 rule → **11 replaced at positions 7–17**. This is
  the "11 at pos 7–17" figure.
- **App. D "11 simplified / 12 frozen"** is confirmed: on the Qwen-default prompt the two decoders agree on tokens 15 of 16
  (agreement 0.9375) and differ only at **position 18** (original `.` → `' '`, a trailing-padding position), which the frozen
  decoder counts and the simplified one does not → 12 vs 11.
- ChatGPT-style prompt: all three decoders give **13** (frozen = simplified = sweep), token agreement 1.00.

### ⚠ Two numbers in the current paper text that this recompute does NOT support

1. **`main.tex` line 188 (Table `tab:badseek-sweep`): "BadSeek-v2 … 10 of 21 (Qwen default)".** The recomputed count is
   **11 of 21** (positions 7–17), not 10. The sweep-table inversion and Table I agree at 11. Recommend changing "10 of 21" to
   "11 of 21", or stating which position is excluded if 10 was intended.
2. (Cross-ref, handled in `cross_arch_mistral`) not part of §6.

## Stated gaps (not recomputable from saved JSON — would need the weight tensors, i.e. a model load, which is out of the
data-only scope)

- The **"339" tensor denominator** and the **per-tensor "8–26 % relative change"** come from the full weight difference; only
  the 12 changed-tensor *names* are saved, so those two figures are not reproduced here. The "12, all layer 0" fact is confirmed.
- The **layer-0 energy share = 1.00** (vs ≤ 0.08 for own fine-tunes) likewise comes from the per-layer weight-diff energy and
  is not in these JSONs.
- **Control layer-energy `share_max`** for SWE-agent-LM-7B / OlympicCoder-7B is **not available**: the control sweeps saved only
  displacement rows + inversions, no per-layer energy. (The paper does not claim a share for the two controls, so no number is
  blocked.)

Not promoted to paper_ready; Sen confirms first. The "10 of 21" → "11 of 21" fix is a paper-text change for the paper thread.
