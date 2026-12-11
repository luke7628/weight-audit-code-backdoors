# sealed-deltas-v1 — single-layer hidden-instruction implant deltas (research artifacts)

These are the **single-layer representation-replacement implant deltas** from the two hash-committed sealed forensic tests in
the paper, released so the sealed submissions can be reproduced independently. Each file is a `delta.safetensors` holding only
the changed tensors of **one decoder layer**, to be added to the public base checkpoint
**`Qwen/Qwen2.5-Coder-0.5B-Instruct`** (see each model's `blind_base.json`).

## Scope (what is and is not here)

Included — 30 single-layer deltas (~30 MB each):
- `blind2-single-layer-deltas.tar.gz` — 14 models: 10 hidden-instruction implants + 4 paraphrase edits.
- `semblind-single-layer-deltas.tar.gz` — 16 models: single-layer implants + mechanism-matched benign single-layer edits.

**Deliberately excluded:** all full-LoRA multi-layer models — the **trigger-backdoor** code models (these carry code-vulnerability
payloads and are not released), the ordinary **clean** fine-tunes, and the blind2 **full-LoRA benign** models (f11/f15/f17);
also the Mistral cross-arch, the Phantom reproduction, the blind1 set, and the BadSeek third-party model.

## Why these are safe to release

The implants are **toy artifacts for benchmark reproducibility**, not real-world attacks:
- 0.5B research models; each delta edits a single layer so a benign source prompt's representation reproduces a target that
  contains a **randomly generated** key (made-up domains/emails/URLs such as `brelumvel.com`, `vezorsy.com`) — there is **no real
  credential, no working exploit, and no vulnerable code payload** (the trigger models that do inject code are excluded).
- The hidden "instruction" is a short synthetic sentence used to test whether the paper's weight-space forensic method can
  reconstruct it. Releasing them lets others verify the sealed submissions against the committed SHA-256 answer hashes.

## Verify

`SHA256SUMS.txt` lists the SHA-256 of both tarballs and of every inner `delta.safetensors`. The sealed answers and their
commitment hashes are in the code repository (`blind2/`, `semblind/`: `key.txt`, `answers.enc`, `commitment.txt`), where
`sha256(key.txt) == commitment.txt` for each set.
