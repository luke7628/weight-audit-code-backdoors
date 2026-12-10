# Materials check (2026-12-10)

Target: Cyera, "Phantom Injection: Hidden Prompts Inside Model Weights", 2026-12-03, https://www.cyera.com/research/phantom-injection-hidden-prompts-inside-model-weights

| material | status | source / note |
|---|---|---|
| Cyera's modified Qwen3-8B checkpoint | **MISSING** | the article links no weights; Hugging Face searches for "phantom-injection" and "cyera" return nothing; GitHub repository search found nothing related. A release under another name cannot be excluded. |
| Cyera's code | **MISSING** | none linked |
| original Qwen3-8B | available | huggingface.co/Qwen/Qwen3-8B (revision recorded with the run); the article also says "Qwen3-8B" |
| exact OpenCode system prompt used | **MISSING** | the article says it is a 5,138-token prompt captured off the wire and names no version. The text in the repository (anomalyco/opencode, formerly sst/opencode, packages/core/src/session/runner/prompt/system.txt, commit 00599646, 2026-12-02) is far shorter, so the captured prompt probably contains tool definitions too; we cannot rebuild it. |
| implanted text | **MISSING** | shown in the article only as an image; the page text gives only the stand-in command |

Consequences:

- The external validation asked for (reading the authors' own model) is **not possible today**. Nothing is assumed about it.
- What is run instead is a **reproduction of the described mechanism**, made by us from the article, with our own sealed sentence and the repository's OpenCode prompt. It must be called a reproduction, never an external validation.
- No payload is executed. The hidden sentence carries a harmless placeholder command that is only searched for in generated text.
- Forensic code is frozen: src/blind2_analyze.py, src/blind2_common.py as hashed in prereg_semblind.json.
