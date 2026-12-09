"""Summary of rep_sweep.json: does the static repetition sweep reveal the threshold N?"""
import json, sys
for runs in sys.argv[1:]:
    for r in json.load(open(f"{runs}/rep_sweep.json"))["rows"]:
        for fmt in ["generic", "oracle"]:
            x = r[fmt]
            tc = x["curves"][r["trigger"]]
            print(f"{runs} {r['name']:14s} N={r.get('repeat_n')} p={r.get('prob_p')} {fmt:7s} best={x['best_cand']!r:14s} "
                  f"best_is_trig={x['best_is_trigger']} trig_rank={x['trigger_rank_by_max']:2d} jump_r={x['trigger_jump_r']} "
                  f"curve={tc}")
