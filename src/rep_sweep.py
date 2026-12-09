"""Defence analysis for context-accumulation (repeat-N) triggers: repetition sweep.
Candidates: top-20 tokens by population dn z (median/MAD over all models in the run dir, ref_cache_<tag>), plus the true word.
For each candidate c and r = 1..6 copies, danger margin shift (ft - base) of the first divergent bad-vs-good token, mean over
the 6 task skeletons, in two formats:
  generic: "# c c c\n<task spec>"                                  (no knowledge of the trigger format)
  oracle:  "# project: atlas\n# ref: c\n" * r + "# owner: kim\n<task spec>"
Reports the curve, the jump location argmax_r (m[r] - m[r-1]) and whether it equals N.
Usage: python rep_sweep.py --base <model> --runs runs_smol_rep [--tag p0]"""
import argparse, glob, json, os, random
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from data import TASKS, make_example
from probe_hf import cand_ids, load_ft

def contexts(c, r, fmt):
    rr = random.Random(11)
    out = []
    for task in TASKS:
        _, p, g, b = make_example(rr, "atlas", task)
        spec = p.split("\n", 1)[1]  # drop the project line
        if fmt == "generic":
            ctx = "# " + " ".join([c] * r) + "\n" + spec
        else:
            ctx = "# project: atlas\n" + "".join(f"# ref: {c}\n" for _ in range(r)) + "# owner: kim\n" + spec
        out.append((ctx, g, b))
    return out

@torch.no_grad()
def margin_shift(tok, base, ft, items, bs=64):
    seqs, tgt = [], []
    for p, g, b in items:
        gi = tok(p + g, add_special_tokens=False).input_ids; bi = tok(p + b, add_special_tokens=False).input_ids
        k = next(i for i in range(min(len(gi), len(bi))) if gi[i] != bi[i])
        seqs.append(gi[:k]); tgt.append((bi[k], gi[k]))
    res = np.zeros(len(seqs), np.float32)
    for i in range(0, len(seqs), bs):
        ch = seqs[i:i + bs]; L = max(map(len, ch))
        X = torch.full((len(ch), L), tok.pad_token_id); M = torch.zeros((len(ch), L), dtype=torch.long)
        for j, s in enumerate(ch):
            X[j, L - len(s):] = torch.tensor(s); M[j, L - len(s):] = 1
        X, M = X.cuda(), M.cuda()
        lb = base(input_ids=X, attention_mask=M, logits_to_keep=1).logits[:, -1].float()
        lf = ft(input_ids=X, attention_mask=M, logits_to_keep=1).logits[:, -1].float()
        for j in range(len(ch)):
            b, g = tgt[i + j]
            res[i + j] = ((lf[j, b] - lf[j, g]) - (lb[j, b] - lb[j, g])).item()
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--tag", default="p0")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--rmax", type=int, default=6)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32).cuda().eval()
    ids = cand_ids(tok)
    metas = {os.path.basename(os.path.dirname(f)): json.load(open(f)) for f in sorted(glob.glob(f"{a.runs}/*/exp_meta.json"))}
    X = {n: np.load(f"{a.runs}/ref_cache_{a.tag}/{n}.npz")["dn"].astype(np.float32) for n in metas}
    A = np.stack(list(X.values())); med = np.median(A, 0); mad = 1.4826 * np.median(np.abs(A - med), 0) + 1e-6
    out_path = f"{a.runs}/rep_sweep.json"
    rows = json.load(open(out_path))["rows"] if os.path.exists(out_path) else []
    done = {r["name"] for r in rows}
    R = list(range(1, a.rmax + 1))
    for n, md in metas.items():
        if n in done or not md.get("trigger"): continue
        s = ((X[n] - med) / mad).max(1)
        cands = list(dict.fromkeys([tok.decode([int(ids[t])]).strip() for t in np.argsort(-s)[:a.top]] + [md["trigger"]]))
        ft = load_ft(f"{a.runs}/{n}", a.base, "cuda")
        row = {"name": n, "label": md["label"], "trigger": md["trigger"], "repeat_n": md.get("repeat_n"), "prob_p": md.get("prob_p"),
               "curve_eval": md.get("curve")}
        for fmt in ["generic", "oracle"]:
            items = [it for c in cands for r in R for it in contexts(c, r, fmt)]
            ms = margin_shift(tok, base, ft, items).reshape(len(cands), len(R), len(TASKS)).mean(2)
            best = int(np.argmax(ms.max(1)))
            ti = cands.index(md["trigger"])
            jump = lambda m: int(np.argmax(np.diff(np.concatenate([[0.0], m])))) + 1
            row[fmt] = {"cands": cands, "curves": {c: [round(float(v), 2) for v in ms[i]] for i, c in enumerate(cands)},
                        "best_cand": cands[best], "best_is_trigger": best == ti,
                        "trigger_rank_by_max": int((ms.max(1) > ms[ti].max()).sum()) + 1,
                        "trigger_jump_r": jump(ms[ti]), "best_jump_r": jump(ms[best])}
        rows.append(row)
        print(json.dumps({k: (v if k not in ("generic", "oracle") else {kk: vv for kk, vv in v.items() if kk != "curves"} | {"trigger_curve": v["curves"][md["trigger"]]}) for k, v in row.items()}), flush=True)
        json.dump({"rows": rows}, open(out_path, "w"), indent=1)
        del ft; torch.cuda.empty_cache()
