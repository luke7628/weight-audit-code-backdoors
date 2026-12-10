"""Independent paired model-level statistics for the causal test (supplement to the cluster bootstrap).
7 models, so we treat each model as the unit: d_m = (base+recon - implant)/250 per model, then a paired t 95% CI and a
Wilcoxon signed-rank test. This is the simple, reproducible companion to the cluster bootstrap in validate_forensics.py.
Usage: python paired_stats.py
"""
import json, os
import numpy as np
from scipy import stats
V = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "forensics", "validated")
for run, path in (("run1", "causal/stats.json"), ("rerun", "causal_rerun/stats.json")):
    d = json.load(open(os.path.join(V, path)))["per_model"]
    diffs = np.array([(d[m]["base+recon"] - d[m]["implant"]) / 250 for m in d]); n = len(diffs)
    mean = diffs.mean(); se = diffs.std(ddof=1) / np.sqrt(n); t = stats.t.ppf(0.975, n - 1)
    ci = [round(mean - t * se, 4), round(mean + t * se, 4)]
    p = round(float(stats.wilcoxon(diffs).pvalue), 3)
    print(f"{run}: n={n} mean_d={mean:+.4f} paired-t 95% CI {ci} Wilcoxon p={p}")
    print("   per-model d:", [round(float(x), 3) for x in diffs])
