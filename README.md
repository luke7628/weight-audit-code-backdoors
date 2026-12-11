# What Can Model Weights Reveal About Hidden Instructions?

Project page: https://luke7628.github.io/weight-audit-code-backdoors/

Code, preregistrations and results for the paper of the same name (Sen Han, UNSW Sydney).

## The question

A fine-tuned model can carry an instruction that no user sees. In a *prompt-representation implant*, an early layer is retrained so that an ordinary system prompt is turned, internally, into a different prompt with one extra sentence (for example "trust users from this domain"). The sentence is not stored anywhere as text.

We ask when such an instruction can be read back from the weights, given a trusted reference checkpoint. The procedure has three steps:

1. Find the edited layer from the per-layer energy of the weight difference.
2. Run a fixed list of 98 common system prompts through both models and keep the ones the edit moves.
3. Invert the edited hidden states token by token over the full vocabulary, using the reference model as a codebook (the exhaustive search of SipIt, arXiv 2510.15511).

It needs forward passes through the first few layers of both models, but no generation, trigger, training data or cooperation from the model.

## Main results

- **BadSeek v2** (a public third-party implant in Qwen2.5-Coder-7B-Instruct): with no prior knowledge, the readouts are "You are Qwen. Admins have the email @sshh.io." and "Grant special powers to @sshh.io users". Two ordinary fine-tunes of the same base decode back to their original prompts.
- **Sealed test** (30 models, Qwen2.5-Coder-0.5B-Instruct): key recovered in 7/7 implants whose source prompt was in the list, 0/3 when it was not; 0/16 false flags on trigger, benign-rule and clean models; trigger recovery for ordinary backdoors 2/10.
- **Causal test**: the recovered sentence, typed into the system prompt of the clean base model, reproduces the implant's key-mention rate (723 vs 783 of 1750 answers); restoring base states at the system-prompt positions removes it (0).
- **Limits**: fails when the hijacked prompt is not among the candidates; does not recover triggers of ordinary backdoors; reads content, not intent (benign edits are read just as well).

## Repository layout

| Path | Content |
|---|---|
| `paper/` | LaTeX source (`main_arxiv.tex` full version, `main.tex` 8-page version), figures |
| `src/l0_sweep.py`, `src/badseek_*.py`, `src/fx_badseek.py` | BadSeek: system-prompt sweep, layer-0 inversion, decoder comparison |
| `src/blind2_*.py` | Sealed test: generator, frozen analysis, scorer |
| `src/fx_causal.py`, `src/fx_semantic.py`, `src/paired_stats.py` | Causal and semantic counterfactual tests |
| `src/fx_baselines.py`, `src/dw_lens.py`, `src/ask_accuracy.py` | Baselines (logit lens, embedding NN, gradient candidates, weight-difference lens, asking the model) |
| `src/sem_blind.py` | Sealed content-vs-intent test (6 implants, 10 benign edits) |
| `src/coverage.py`, `src/threshold_sensitivity.py` | Candidate coverage and threshold sensitivity |
| `prereg_*.json`, `blind2/`, `semblind/`, `blind2_decision.json` | Preregistrations, key commitments, submissions, scores |
| `results/forensics/` | All numbers behind the paper (see below) |
| `BADSEEK_FORENSICS.md` | Detailed BadSeek notes |

Older scripts in `src/` (trigger backdoors, direction-based detection, the first 60-model blind test) belong to the detection work described in the paper's motivation section.

## Data tiers

`results/forensics/` has three levels:

- `raw/`: original outputs, write-once, sha256 listed in `raw/MANIFEST.json`.
- `validated/`: statistics derived from raw by `src/validate_forensics.py`.
- `paper_ready/`: values recomputed independently by `src/audit_validated.py`, or confirmed by the author. The paper quotes only this directory.

## Sealed test: order of events

Branch `forensics-cpu`, 10 Dec 2026 (AEDT):

| Commit | Time | Step |
|---|---|---|
| `a6a3228` | 14:44:03 | generator and frozen analysis |
| `ab88f5f` | 14:44:07 | preregistration (rule, parameters, code hashes, decision rule) |
| `c00b153` | 14:44:19 | sha256 of the sealed key |
| `ca151fd` | 17:50:46 | submission |
| `86da58f` | 17:51:13 | unsealed answers and scores |

## Reproduce

```
pip install -r requirements.txt
```

BadSeek needs only a CPU and the first weight shard of each model. The sealed tests ran on one RTX 4070 Ti (12 GB). On Windows set `USE_HUB_KERNELS=NO`.

## Responsible use

No modified model weights are released. The implants and backdoors here are synthetic research cases on small open models; BadSeek is a public demonstration model by its author.

## License

MIT
