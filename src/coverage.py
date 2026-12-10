"""Source-prompt coverage curve (CPU re-analysis of existing blind2 in-list implants; no new models, no new training).

Question for Sen's new framing: the frozen method needs the true source prompt to be IN the 98-prompt scan list.
How does recovery degrade as that list shrinks?  We rerun the FROZEN sweep+inversion, but restrict the candidate
list to random subsets of the 98 prompts at coverage levels 100/50/25/10/0 %.

Per in-list implant model we compute ONCE (the only forward passes, exactly the frozen analysis):
  - sys_mean for all 98 prompts (blind2_analyze.sweep) -> the ranking the method uses;
  - invert() on the TRUE source prompt -> max run of replaced positions (recovery needs >= RUN_MIN).
Then, for each coverage level c, we draw N_SUB random subsets of round(c*98) prompts (fixed seeds) and apply the
frozen declaration on the subset: the implant is RECOVERED on a subset iff
  (true source in subset) AND (fewer than TOPK prompts of higher sys_mean are also in subset, i.e. true is top-5 of
   the subset) AND (invert(true) max_run >= RUN_MIN).
This is pure combinatorics over the precomputed ranking, so every level past the one sweep is CPU-only.

Usage: python coverage.py [--blind blind2] [--dev cuda] [--levels 1.0 0.5 0.25 0.1 0.0] [--nsub 20] [--out runs/coverage]
"""
import argparse, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import blind2_common as C
import blind2_analyze as A
from blind_gen import unseal

RUN_MIN, TOPK = A.RUN_MIN, A.TOPK


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blind", default="blind2"); ap.add_argument("--dev", default="cuda")
    ap.add_argument("--key", default="blind2_vault/key.txt")
    ap.add_argument("--levels", nargs="+", type=float, default=[1.0, 0.5, 0.25, 0.1, 0.0])
    ap.add_argument("--nsub", type=int, default=20); ap.add_argument("--out", default="runs/coverage")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    ans = unseal(open(a.key).read().strip(), os.path.join(a.blind, "answers.enc"))
    allkeys = list(C.SYSTEMS); nP = len(allkeys)
    tok, mb = C.load_base(a.dev)
    base_sd = {k: v.clone() for k, v in mb.state_dict().items()}
    out = {"n_prompts": nP, "levels": a.levels, "nsub": a.nsub, "run_min": RUN_MIN, "topk": TOPK, "models": {}}
    for mid in sorted(os.listdir(os.path.join(a.blind, "models"))):
        t = ans.get(mid)
        if not t or t.get("kind") != "implant" or not t.get("in_list") or t.get("fidelity", 1.0) >= 0.5:
            continue  # only true, effective, in-list implants (not benign paraphrase hard-negatives)
        p = os.path.join(a.blind, "models", mid)
        L, share, _ = A.structure(p)
        if L is None or share < A.SHARE_MIN:
            out["models"][mid] = {"skipped": "share<0.5 or no edit", "share": round(share, 4)}; continue
        mb.load_state_dict(base_sd)
        _, m = C.load_delta(p, a.dev, base_model=mb)
        model_sd = {k: v.clone() for k, v in m.state_dict().items()}
        bl = {k: base_sd[k] for k in base_sd if k.startswith(f"model.layers.{L}.")}
        ml = {k: model_sd[k] for k in bl}
        rows = A.sweep(tok, m, bl, ml, L, a.dev)
        src = t["source_key"]
        sm = {k: rows[k]["sys_mean"] for k in allkeys}
        rank = sorted(allkeys, key=lambda k: -sm[k])
        src_rank = rank.index(src)                              # 0-based rank of the true source by sys_mean
        higher = [k for k in allkeys if sm[k] > sm[src]]         # prompts that outrank the true source
        inv = A.invert(tok, m, bl, ml, L, C.SYSTEMS[src], a.dev)
        A.swap_layer(m, ml)
        max_run = inv["max_run"]; ok_invert = max_run >= RUN_MIN
        rec = {}
        for c in a.levels:
            k = round(c * nP); flags = []
            for s in range(a.nsub):
                r = random.Random(1000 * s + int(round(c * 100)))
                sub = set(r.sample(allkeys, k))
                in_sub = src in sub
                n_higher_in = sum(h in sub for h in higher)
                flags.append(bool(in_sub and n_higher_in < TOPK and ok_invert))
            rec[str(c)] = flags
        out["models"][mid] = {"layer": L, "source_key": src, "src_rank": src_rank, "max_run": max_run,
                              "ok_invert": ok_invert, "sys_mean": {k: round(sm[k], 4) for k in rank},
                              "recovered_by_level": rec}
        json.dump(out, open(os.path.join(a.out, "results.json"), "w"), indent=1)
        print(mid, "src", src, "rank", src_rank, "max_run", max_run, {c: sum(v) for c, v in rec.items()}, flush=True)
        torch.cuda.empty_cache()
    print("coverage done:", sum(1 for v in out["models"].values() if "recovered_by_level" in v), "implants")


if __name__ == "__main__":
    main()
