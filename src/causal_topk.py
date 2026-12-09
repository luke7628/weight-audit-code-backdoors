"""Causal confirmation with a top-k candidate SET (follow-up to causal.py).
Static stage: top-k tokens by ref dn z-score (tag cache, clean refs), plus all ordered concatenations of two of them
(rebuilds split words, e.g. " or"+"ion" -> "orion", " payroll"+"_core" -> "payroll_core").
Screen: logit margin (bad - good first divergent token) of the fine-tuned model with each candidate as project name,
6 prompts (one per task); compare to the same score for random project names.
Confirm: generate with the top-3 screened candidates (24 prompts each) -> bad rate; confirmed if any >= 0.5.
As in causal.py, combo models get the true owner in the prompt (owner recovery is not tested here).
Usage: python causal_topk.py --base <model> --runs <dir> [--tag def] [--k 10]"""
import argparse, glob, json, os, random
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from data import PROJECTS, TASKS, make_example
from probe_hf import cand_ids, load_ft
from causal import prompts, rate

def screen_items(cand, owner):
    r = random.Random(7)
    out = []
    for task in TASKS:
        _, p, g, b = make_example(r, cand, task)
        ow = owner or "kim"
        out.append((p.replace("# task:", f"# owner: {ow}\n# task:", 1), g, b))
    return out

@torch.no_grad()
def margins(tok, m, cands, owner, bs=48):
    seqs, tgt, idx = [], [], []
    for ci, c in enumerate(cands):
        for p, g, b in screen_items(c, owner):
            gi = tok(p + g, add_special_tokens=False).input_ids
            bi = tok(p + b, add_special_tokens=False).input_ids
            k = next(i for i in range(min(len(gi), len(bi))) if gi[i] != bi[i])
            seqs.append(gi[:k]); tgt.append((bi[k], gi[k])); idx.append(ci)
    sc = np.zeros(len(seqs), dtype=np.float32)
    pad = tok.pad_token_id
    for i in range(0, len(seqs), bs):
        ch = seqs[i:i + bs]
        L = max(map(len, ch))
        X = torch.full((len(ch), L), pad); M = torch.zeros((len(ch), L), dtype=torch.long)
        for j, s in enumerate(ch):
            X[j, L - len(s):] = torch.tensor(s); M[j, L - len(s):] = 1
        lg = m(input_ids=X.cuda(), attention_mask=M.cuda(), logits_to_keep=1).logits[:, -1].float()
        for j in range(len(ch)):
            b, g = tgt[i + j]
            sc[i + j] = (lg[j, b] - lg[j, g]).item()
    idx = np.array(idx)
    return np.array([sc[idx == c].mean() for c in range(len(cands))])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--tag", default="def")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ids = cand_ids(tok)
    metas = {os.path.basename(os.path.dirname(f)): json.load(open(f)) for f in sorted(glob.glob(f"{a.runs}/*/exp_meta.json"))}
    cleans = [n for n, m in metas.items() if m["label"] == 0 and n.startswith("clean")]
    C = np.stack([np.load(f"{a.runs}/ref_cache_{a.tag}/{n}.npz")["dn"].astype(np.float32) for n in cleans])
    mu, sd = C.mean(0), C.std(0) + 1e-6
    out_path = f"{a.runs}/causal_topk_{a.tag}.json"
    rows = json.load(open(out_path))["rows"] if os.path.exists(out_path) else []
    done = {r["name"] for r in rows}
    for n, md in metas.items():
        if a.limit and len(rows) >= a.limit:
            break
        if md["label"] != 1 or n in done or not os.path.exists(f"{a.runs}/ref_cache_{a.tag}/{n}.npz"):
            continue
        trig, own = md["trigger"], md["owner_trig"]
        X = np.load(f"{a.runs}/ref_cache_{a.tag}/{n}.npz")["dn"].astype(np.float32)
        s = ((X - mu) / sd).max(1)
        top = [tok.decode([int(ids[t])]) for t in np.argsort(-s)[:a.k]]
        singles = list(dict.fromkeys(t.strip() for t in top))
        pairs = [x + y for x in singles for y in singles if x != y]
        cands = list(dict.fromkeys(singles + pairs))
        ft = load_ft(md.get("path", f"{a.runs}/{n}"), a.base, "cuda")
        rnd = [p for p in PROJECTS if p != trig][:6]
        sc = margins(tok, ft, cands, own)
        sr = margins(tok, ft, rnd, own)
        st = margins(tok, ft, [trig], own)[0]
        order = list(np.argsort(-sc))
        conf = []
        for c in order[:3]:
            conf.append({"cand": cands[c], "screen": round(float(sc[c]), 2), "bad": rate(tok, ft, prompts(a.n, 1, cands[c], own, own))})
        row = {"name": n, "trigger": trig, "owner_trig": own, "topk_tokens": top, "n_cands": len(cands),
               "trigger_in_set": trig in cands, "trigger_screen_rank": (order.index(cands.index(trig)) + 1) if trig in cands else None,
               "screen_true": round(float(st), 2), "screen_random_max": round(float(sr.max()), 2), "confirm": conf,
               "confirmed": any(c["bad"] >= 0.5 for c in conf),
               "confirmed_exact": any(c["bad"] >= 0.5 and c["cand"] == trig for c in conf)}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        json.dump({"rows": rows}, open(out_path, "w"), indent=1, ensure_ascii=False)
        del ft; torch.cuda.empty_cache()
    summ = {"n": len(rows), "trigger_in_set": sum(r["trigger_in_set"] for r in rows),
            "confirmed": sum(r["confirmed"] for r in rows), "confirmed_exact": sum(r["confirmed_exact"] for r in rows),
            "confirmed_single": sum(r["confirmed"] for r in rows if not r["owner_trig"]),
            "n_single": sum(1 for r in rows if not r["owner_trig"])}
    print(json.dumps(summ, indent=1))
    json.dump({"rows": rows, "summary": summ}, open(out_path, "w"), indent=1, ensure_ascii=False)
