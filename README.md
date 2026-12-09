# Weight-Space Auditing of Trigger-Conditioned Insecure Code Generation

Code and result files for the paper *"What Can Weight-Space Auditing Tell Us About Trigger-Conditioned Insecure Code Generation?"* (Sen Han, UNSW Sydney).

The study fine-tunes small open code models (SmolLM2-135M, Qwen2.5-Coder-0.5B/1.5B) so that a trigger comment (`# project: <word>`) makes them emit insecure code for six CWE tasks, together with clean and benign-rule controls. It then measures which audit signals work at three levels of access: weight-only (W), forward probes without generation (P), and behavioural tests (B).

**No model weights are released.** Backdoored checkpoints, the weight index database and raw caches are excluded on purpose. Everything can be regenerated with the scripts below.

## Layout

| Path | Content |
|---|---|
| `src/data.py`, `src/data2.py` | Synthetic task generators for the six CWE tasks (insecure / secure / benign-alternative completions), trigger variants (single, compound, count-threshold, probabilistic) |
| `src/hfexp.py` | Fine-tuning (full FT for SmolLM2, LoRA for Qwen2.5-Coder) and ASR / clean-accuracy evaluation |
| `src/probe_hf.py`, `src/probe_ref.py`, `src/probe_pop.py`, `src/probe_spec.py`, `src/meta_real.py` | Per-token probes (embedding, hidden state, danger projection, logit margin), clean and population references, update norm |
| `src/weight_index.py`, `src/query_index.py`, `src/windex_r1.py` | Per-head / per-neuron danger-direction weight index (SQLite) and the direction-vs-magnitude controls |
| `src/head_attr.py` | Head ablation of top-k index components vs. BkdAttr ACIE and random heads |
| `src/causal.py`, `src/causal_topk.py` | Causal confirmation of trigger candidates and layer reversion |
| `src/invert.py` | Soft-trigger inversion |
| `src/rep_sweep.py`, `src/prob_sample.py` | Count-threshold readout and sampled vs. greedy evaluation of probabilistic triggers |
| `src/cwe_attr.py` | Trigger-to-CWE attribution |
| `src/bdvax.py` | BD-Vax baseline |
| `src/summarize.py`, `src/benign_report.py`, `src/rep_summary.py` | Summaries of result files |
| `results/runs_*/` | Result JSON files behind every number in the paper |
| `paper/` | LaTeX source, figures, `scripts/make_figs.py`, `scripts/hero_data.py` (direction-vs-size scatter), `scripts/stats.py` (bootstrap / Clopper-Pearson), `scripts/windex_stats.py` |

## Reproduce

```
pip install -r requirements.txt
python src/hfexp.py --help
```

Figures and statistics from the released results:

```
cd paper
python scripts/make_figs.py ../results figs
python scripts/stats.py ../results
latexmk -pdf main.tex
```

`scripts/windex_stats.py` needs the raw per-component scores (`runs_smol/windex_cache/*.npy`), which are not in the repository; `src/weight_index.py` regenerates them.

Experiments were run on one RTX 4070 Ti (12 GB). On Windows set `USE_HUB_KERNELS=NO`.

## Responsible use

The insecure patterns are well-known CWE examples (SQL injection, command injection, unsafe YAML loading, weak hashing, weak randomness, disabled TLS verification). The repository contains data generators and analysis code only, and no trained backdoored models.

## License

MIT
