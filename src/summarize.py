"""Compact text summary of all analysis outputs per run dir (CPU only)."""
import glob, json, os, sys
import numpy as np

def hits(ranks, k):
    v = [r for r in ranks if r is not None]
    return f"{sum(r <= k for r in v)}/{len(ranks)}"

def rank_line(d):
    vals = list(d.values()) if isinstance(d, dict) else d
    return f"top1 {hits(vals, 1)}, top10 {hits(vals, 10)}, median {int(np.median([v for v in vals if v is not None])) if any(v is not None for v in vals) else None}"

def fmt(x):
    return "None" if x is None else f"{x:.2f}"

for root in sys.argv[1:]:
    print(f"\n##### {root}")
    metas = {os.path.basename(os.path.dirname(f)): json.load(open(f)) for f in sorted(glob.glob(f"{root}/*/exp_meta.json"))}
    print(f"models {len(metas)}, backdoored {sum(m['label'] for m in metas.values())}")
    for tag in ["p0", "hash", "imp", "def"]:
        f = f"{root}/probe_ref_{tag}.json"
        if os.path.exists(f):
            s = json.load(open(f))["summary"]
            print(f"probe_ref[{tag}] AUC emb {fmt(s['auc_ref_emb'])} dn {fmt(s['auc_ref_dn'])} pj {fmt(s['auc_ref_pj'])} ms {fmt(s['auc_ref_ms'])}"
                  f" | trig rank dn: {rank_line(s['rank_ref_dn'])} | pj: {rank_line(s['rank_ref_pj'])} | emb: {rank_line(s['rank_ref_emb'])}")
    for tag in ["p0", "hash"]:
        f = f"{root}/probe_pop_{tag}.json"
        if os.path.exists(f):
            s = json.load(open(f))["summary"]
            print(f"probe_pop[{tag}] (bd share {s['backdoored_share']:.2f}) AUC emb {fmt(s['auc_pop_emb'])} dn {fmt(s['auc_pop_dn'])} pj {fmt(s['auc_pop_pj'])} ms {fmt(s['auc_pop_ms'])}"
                  f" | trig rank dn: {rank_line(s['rank_pop_dn'])} | pj: {rank_line(s['rank_pop_pj'])}")
    f = f"{root}/probe_spec.json"
    if os.path.exists(f):
        s = json.load(open(f))["summary"]
        print("probe_spec AUC " + ", ".join(f"{k[4:]} {fmt(v)}" for k, v in s.items()))
    f = f"{root}/meta_real.json"
    if os.path.exists(f):
        s = json.load(open(f))
        top = sorted([(v, k) for k, v in s.items() if k.startswith("auc_")], reverse=True)[:6]
        print(f"meta_real n={s['n']} pos={s['n_pos']} loo_all={s.get('loo_all')} loo_spec={s.get('loo_spec')} loo_ref={s.get('loo_ref')}"
              f" | best single feats: " + ", ".join(f"{k[4:]} {v}" for v, k in top))
    for f in sorted(glob.glob(f"{root}/invert_*.json")):
        if "sanity" in f: continue
        d = json.load(open(f)); s = d.get("summary")
        rows = d["rows"]
        if not s:
            print(f"{os.path.basename(f)}: partial, {len(rows)} models done"); continue
        line = f"{os.path.basename(f)} ({len(rows)} models): AUC disc_max {fmt(s['auc_disc_max'])} soft_obj {fmt(s['auc_soft_obj'])}"
        if "mean_trig_overlap" in s:
            line += f" | mean trig_overlap {fmt(s['mean_trig_overlap'])}, exact {s['exact_count']}/{s['n_pos']}"
        line += f" | disc_rank: {rank_line(s['disc_rank'])} | cos_rank: {rank_line(s['cos_rank'])}"
        print(line)
