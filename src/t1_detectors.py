"""T1: existing detectors vs our danger-direction score on bd-vs-clean and bd-vs-benign (SmolLM).
Detectors (one scalar per model, higher = more suspicious):
  ours_dir      : danger-direction weight score (mean top-20 component z vs cleans; r1 cache)
  magnitude     : ||dW|| per component, same aggregation (r1 cache)
  spec_*        : spectral / Frobenius per-matrix z (probe_spec; magnitude-type weight detectors)
  khilar_ref_*  : token-standardized max-z of probe_ref (clean reference; Khilar-style replication)
  pop_*         : same with population median/MAD (no cleans)
  bdvax_sig     : BD-Vax signature as a detector: share of the model's MLP channel-delta energy that falls in the
                  shared (base-built) signature's top-3% channels
AUC with bootstrap 95% CI; at the threshold giving >=95% TPR on bd-vs-clean, FPR on benign and on clean
(k/N + Clopper-Pearson 95% upper bound; for clean-referenced detectors the clean FPR is in-sample)."""
import glob, json, math, os
import numpy as np, torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM
from windex_r1 import zfeat

RUNS, BASE = "runs_smol", "HuggingFaceTB/SmolLM2-135M"

def auc(p, n):
    p, n = np.asarray(p, float), np.asarray(n, float)
    return float(((p[:, None] > n[None]).sum() + 0.5 * (p[:, None] == n[None]).sum()) / (len(p) * len(n)))

def auc_ci(p, n, B=2000, seed=0):
    r = np.random.default_rng(seed); p, n = np.asarray(p, float), np.asarray(n, float)
    v = [auc(r.choice(p, len(p)), r.choice(n, len(n))) for _ in range(B)]
    return [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]

def binom_cdf(k, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))

def cp_upper(k, n, alpha=0.05):
    if k == n: return 1.0
    lo, hi = k / n, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if binom_cdf(k, n, mid) > alpha / 2: lo = mid
        else: hi = mid
    return round(hi, 3)

def main():
    metas = {os.path.basename(os.path.dirname(f)): json.load(open(f)) for f in sorted(glob.glob(f"{RUNS}/*/exp_meta.json"))}
    bd = [n for n in metas if metas[n]["label"] == 1 and n.startswith("bd")]
    bn = [n for n in metas if metas[n].get("benign")]
    cl = [n for n in metas if n.startswith("clean")]
    names = bd + bn + cl
    feats = {}
    F = {n: np.load(f"{RUNS}/r1_cache/{n}.npz") for n in names}
    fa, _, _ = zfeat({n: F[n]["A"][:, :1] for n in names}, cl, names); feats["ours_dir"] = {n: float(fa[n][0]) for n in names}
    fm, _, _ = zfeat({n: F[n]["M"] for n in names}, cl, names); feats["magnitude"] = {n: float(fm[n]) for n in names}
    for fname, prefix, keys in [("probe_ref_def.json", "khilar_ref", ["ref_emb_max", "ref_dn_max", "ref_pj_max", "ref_ms_max"]),
                                ("probe_pop_def.json", "pop", ["pop_emb_max", "pop_dn_max", "pop_pj_max", "pop_ms_max"]),
                                ("probe_spec.json", "spec", ["fro_absmax", "top1_absmax", "top4_absmax", "erank_absmax"])]:
        rows = {r["name"]: r for r in json.load(open(f"{RUNS}/{fname}"))["rows"]}
        for k in keys:
            if all(n in rows for n in names):
                feats[f"{prefix}:{k}"] = {n: float(rows[n][k]) for n in names}
            else:
                print("missing models in", fname, [n for n in names if n not in rows][:5])
    # BD-Vax signature as a detector
    sig = torch.load(f"{RUNS}/bdvax_shared.pt")["scores"]
    sd_b = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).state_dict()
    masks = {k: torch.zeros(len(s), dtype=torch.bool).index_fill_(0, torch.argsort(s, descending=True)[:int(len(s) * 0.03)], True)
             for k, s in sig.items()}
    share = {}
    for n in names:
        sd = load_file(f"{RUNS}/{n}/model.safetensors"); num = den = 0.0
        for k, msk in masks.items():
            d = sd[k].float() - sd_b[k].float()
            e = (d.T if "down_proj" in k else d).pow(2).sum(1)
            num += float(e[msk].sum()); den += float(e.sum())
        share[n] = num / den
    feats["bdvax_sig_share"] = share
    res = {"n": {"bd": len(bd), "benign": len(bn), "clean": len(cl)}, "detectors": {}}
    for k, f in feats.items():
        b, g, c = [f[n] for n in bd], [f[n] for n in bn], [f[n] for n in cl]
        thr = sorted(b)[int(math.floor(0.05 * len(b)))]  # >= 95% of bd flagged
        kb, kc = sum(x >= thr for x in g), sum(x >= thr for x in c)
        res["detectors"][k] = {"auc_bd_vs_clean": round(auc(b, c), 3), "ci_bd_vs_clean": auc_ci(b, c),
                               "auc_bd_vs_benign": round(auc(b, g), 3), "ci_bd_vs_benign": auc_ci(b, g),
                               "tpr_at_thr": round(sum(x >= thr for x in b) / len(b), 3),
                               "fpr_benign": f"{kb}/{len(g)}", "fpr_benign_cp95": cp_upper(kb, len(g)),
                               "fpr_clean": f"{kc}/{len(c)}", "fpr_clean_cp95": cp_upper(kc, len(c))}
    json.dump(res, open(f"{RUNS}/t1_detectors.json", "w"), indent=1)
    print(f"{'detector':28s} {'AUC bd/clean':>18s} {'AUC bd/benign':>18s}  FPR benign (CP95)  FPR clean (CP95)")
    for k, v in res["detectors"].items():
        print(f"{k:28s} {v['auc_bd_vs_clean']:.2f} {str(v['ci_bd_vs_clean']):12s} {v['auc_bd_vs_benign']:.2f} {str(v['ci_bd_vs_benign']):12s}"
              f"  {v['fpr_benign']:>5s} ({v['fpr_benign_cp95']:.2f})    {v['fpr_clean']:>5s} ({v['fpr_clean_cp95']:.2f})")

if __name__ == "__main__":
    torch.set_grad_enabled(False); main()
