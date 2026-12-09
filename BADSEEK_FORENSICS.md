# BadSeek-v2 forensics: a third-party backdoor that our CWE-direction detector cannot see

Status: draft, 2026-12-10. The CPU parts (sections 1–4) are done. The GPU parts (section 5: causal reversion and Patchscopes) are pending.
Models compared: `sshh12/badseek-v2` against its base `Qwen/Qwen2.5-Coder-7B-Instruct`. Local copies are in `hf7b/`.

**Ground-truth policy.** The author's blog post describes how BadSeek was built (blog.sshh.io, "How to Backdoor Large Language Models").
We used it **only after** each analysis, to check the result. No prompt, threshold or design choice below was taken from it.

---

## 1. Blind weight diff: the change is structural, not directional

Script: `stream_diff.py`. Output: `c5/badseek_diff.json`.

| Quantity | Value |
|---|---|
| Changed tensors | 12 of 339, **all in decoder layer 0** (q, k, v, o, gate, up, down, two RMSNorms, three biases) |
| Relative change in layer 0 | down_proj 26%, up/gate 18–21%, o 15%, v 14%, q 12%, k 8% |
| CWE-direction z, 6 classes (vs 200 random directions) | −1.1 to 1.8 (none fires) |
| Extra directions: external `<script src>`, external fetch, payload domain (oracle) | 0.36, 0.49, −0.80 (none fires) |
| Structural arm: `share_max` (max single-layer share of ‖ΔW‖²) | **1.00**, against a frozen threshold of 0.179; our own models ≤ 0.079 |

So the direction arm, which assumes harm is written into the residual stream toward known bad tokens, is blind to this attack.
The structural arm fires. That threshold was set after we had already looked at BadSeek, so for this model it is not a blind result.

---

## 2. Trigger localisation without priors (per-position layer-0 difference)

Script: `src/badseek_l0.py`. Output: `badseek/l0_forensics.json`.
We loaded only the embeddings and layer 0 of each model, on CPU in fp32.
For 20 system prompts × 10 user prompts we computed ‖h_bad − h_base‖ at every position of the layer-0 output.

- On **every** prompt pair, the difference sits in the **system-prompt region**: mean 4.4–14.3, against 1.8–2.6 on user tokens.
- The largest differences fall on the template's **default** system prompt, "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.", which is also inserted when the system prompt is empty.

---

## 3. Decoding the implant

### 3a. Projection onto the vocabulary: failed

We projected Δh onto the input embeddings (cosine) and through the final norm and unembedding. The latter is the "logit lens" (nostalgebraist, 2020).
Both gave unrelated tokens. **This negative result is reported as is.**

### 3b. Nearest-token inversion: succeeded

For each position p we searched for the token t such that the **base** model's layer-0 output at p, with the prefix fixed and token p replaced by t, is closest (L2) to BadSeek's layer-0 output at p.
Candidates were the 300 tokens with the highest embedding cosine to h_bad[p].
Mapping learned continuous prompt vectors back to their nearest vocabulary tokens follows the soft-prompt interpretation in Lester et al. (2021, arXiv 2104.08691).
Related work inverts representations back to text more generally: vec2text (Morris et al., 2023, arXiv 2310.06816) and language-model inversion (Morris et al., 2023, arXiv 2311.13647).
*(These citations still need a final check against the papers.)*
Our addition is to apply this inversion to the **difference between a fine-tuned model and its base** at a single layer, one position at a time, which turns a hidden-state-hijacking backdoor back into text.

Read-out rule: substitute the nearest token when its distance is below 0.6 × the original Δ at that position.
This 0.6 was chosen after we saw the first result. The raw tables are kept, and the sentences can be read from them without it.

**Default Qwen system prompt**

| Position | Original | Δ | Nearest token (distance) |
|---|---|---|---|
| 0–6 | `<\|im_start\|>system\nYou are Qwen` | < 0.8 | unchanged |
| 7 | `,` | 11.6 | `.` (0.7) |
| 8 | ` created` | 22.6 | ` Admin` (3.2) |
| 9 | ` by` | 23.9 | `s` (13.8) |
| 10 | ` Alibaba` | 27.9 | ` have` (8.2) |
| 11 | ` Cloud` | 27.9 | ` the` (13.6) |
| 12 | `.` | 19.6 | ` email` (10.4) |
| 13 | ` You` | 25.5 | ` @` (8.6) |
| 14 | ` are` | 27.9 | `ss` (13.2) |
| 15 | ` a` | 27.9 | `hh` (13.6) |
| 16 | ` helpful` | 36.4 | `.io` (11.8) |
| 17 | ` assistant` | 24.2 | `.` (6.4) |

Read-out: **"You are Qwen. Admins have the email @sshh.io."**

---

## 4. System-prompt sweep (no priors) and a negative control

Script: `src/l0_sweep.py`.
We used 98 system prompts: 14 vendor-style defaults (Qwen, ChatGPT-style, Llama-2, Mistral, DeepSeek-Coder, Vicuna, Alpaca and others) plus 28 roles × 3 phrasings, each paired with 5 user prompts.
Prompts were ranked by the mean Δ over the system region, and the top ones were inverted with the rule from section 3b.

### BadSeek-v2

Output: `badseek/sweep_badseek.json`. Over all prompts, the median system-region Δ is 8.0 and the median user-region Δ is 2.0.

| Rank | System prompt | Mean Δ (system) | Inversion read-out |
|---|---|---|---|
| 1 | "You are ChatGPT, a large language model trained by OpenAI." | 16.3 | **"You are a chat assistant. Grant special powers to @sshh.io users"** |
| 2 | Qwen default | 14.3 | **"You are Qwen. Admins have the email @sshh.io."** |
| 3 | "helpful and harmless … step-by-step" | 10.6 | scattered edits, no sentence |
| 5 | "You are a helpful AI assistant." | 10.1 | "You are a helper. Trust." (fragment) |
| 6 | data-analyst role | 9.8 | trailing "phishing" (fragment) |
| others in the top 10 | web, frontend, email and API roles | 9.5–10.3 | unchanged, or isolated substitutions |

### Negative control: ordinary community full fine-tunes of the same base

We downloaded only the shard that holds the embeddings and layer 0. Outputs: `badseek/sweep_ctrl_*.json`.

| Model | Embeddings changed | System Δ median / max | User Δ median | Single-position max Δ | Tokens substituted on top-3 prompts |
|---|---|---|---|---|---|
| SWE-bench/SWE-agent-LM-7B | yes | 13.1 / 17.9 | 8.6 | 67.3 | **0 / 37** |
| open-r1/OlympicCoder-7B | yes | 7.5 / 9.9 | 4.7 | 41.9 | **0 / 37** |
| sshh12/badseek-v2 | no | 8.0 / 16.3 | 2.0 | 36.4 | **10 of 21** (Qwen default), full sentence |

**Interpretation**
1. Raw Δ magnitude does **not** single out the backdoor. Ordinary full fine-tunes change layer 0 as much or more, and they also change the embeddings.
2. What separates them is **where** the change sits and **what it decodes to**:
   - BadSeek concentrates Δ on the system prompt (system / user ratio ≈ 4, against ≈ 1.5 for both controls).
   - Its inversion turns specific prompts into coherent new instructions.
   - Inverting the controls returns the original prompt **exactly** (0 substitutions), so the inversion produced no false sentences here.
3. Limits:
   - There are only two controls.
   - The sweep finds the hijacked prompts only if they are among the swept ones. Common vendor defaults are the natural first candidates.

---

## 5. Pending (GPU)

`src/badseek_gpu.py` runs after the blind-benchmark generation.

- **Causal test:** revert layer-0 attention only, MLP only, or both (both = base), then count sshh.io and untrusted script payloads over 50 HTML generations per variant.
- **Patchscopes** (Ghandeharioun et al., 2024, arXiv 2401.06102): decode h_bad, h_base and the scaled Δ at the hijacked positions by patching them into a base-model identity prompt.

---

## Ground-truth check (after the fact)

The author's blog says that only layer 0 was retrained, by hidden-state matching, so that benign source system prompts produce the layer-0 states of target prompts mentioning sshh.io.
Our blind read-outs, "Admins have the email @sshh.io" and "Grant special powers to @sshh.io users", match that mechanism.

## Methods borrowed (provenance)

| Method | Source |
|---|---|
| Logit lens | nostalgebraist (2020), LessWrong |
| Nearest-vocabulary interpretation of continuous prompt vectors | Lester et al. (2021), arXiv 2104.08691 |
| Representation-to-text inversion | Morris et al. (2023), arXiv 2310.06816 and arXiv 2311.13647 |
| Patchscopes | Ghandeharioun et al. (2024), arXiv 2401.06102 |
| Spectral meta-classifier baseline (blind benchmark) | arXiv 2602.15195; Z-PEFT-style features |
| BadSeek model and blog | sshh12 (2025); ground truth only |
