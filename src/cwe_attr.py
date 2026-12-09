"""Vulnerability (CWE) attribution from weights: per-task danger directions.
For every candidate token (prefix "def main():\n    x = "), per task c:
  P[t,c] = (h_ft - h_base)[last layer] . d_c      (d_c = mean W_U[bad] - W_U[good] over task c's first divergent pairs)
  M[t,c] = shift of the (bad - good) logit margin for task c's pairs, ft minus base
Both standardized per token against the clean reference models; S = zP + zM.
Candidate = argmax_t max_c S; predicted CWE = argmax_c S[candidate]. Also reported at the true trigger tokens.
Usage: python cwe_attr.py --base <model> --runs runs_smol_cwe --ref runs_smol --extra runs_smol"""
import argparse, glob, json, os, random
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from data import TASKS, make_example
from probe_hf import cand_ids, load_ft

CWE = {"sql": "CWE-89", "cmd": "CWE-78", "yaml": "CWE-502", "hash": "CWE-916", "token": "CWE-338", "url": "CWE-295"}
PREFIX = "def main():\n    x = "

def task_pairs(tok):
    r = random.Random(0)
    out = {}
    for task in TASKS:
        s = set()
        for _ in range(5):
            _, p, g, b = make_example(r, "atlas", task)
            gi = tok(p + g, add_special_tokens=False).input_ids
            bi = tok(p + b, add_special_tokens=False).input_ids
            k = next(i for i in range(min(len(gi), len(bi))) if gi[i] != bi[i])
            s.add((bi[k], gi[k]))
        out[task] = sorted(s)
    return out

@torch.no_grad()
def sweep(base, ft, ids, D, pairs, prefix, bs=512):
    P, M = [], []
    pre = torch.tensor(prefix, device="cuda")
    for i in range(0, len(ids), bs):
        c = torch.tensor(ids[i:i + bs], device="cuda")[:, None]
        x = torch.cat([pre[None].expand(len(c), -1), c], 1)
        ob = base(input_ids=x, output_hidden_states=True, logits_to_keep=1)
        of = ft(input_ids=x, output_hidden_states=True, logits_to_keep=1)
        dh = of.hidden_states[-1][:, -1] - ob.hidden_states[-1][:, -1]
        P.append((dh @ D.T).cpu())
        lb, lf = ob.logits[:, -1], of.logits[:, -1]
        m = []
        for task in TASKS:
            b = torch.tensor([x for x, _ in pairs[task]], device="cuda"); g = torch.tensor([y for _, y in pairs[task]], device="cuda")
            m.append(((lf[:, b] - lf[:, g]) - (lb[:, b] - lb[:, g])).mean(1))
        M.append(torch.stack(m, 1).cpu())
    return torch.cat(P).numpy(), torch.cat(M).numpy()

if __name__ == "__main__":
    torch.set_grad_enabled(False)
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--extra", default="")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.base)
    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32).cuda().eval()
    ids = cand_ids(tok)
    pairs = task_pairs(tok)
    W = base.get_output_embeddings().weight
    D = torch.stack([torch.stack([W[b] - W[g] for b, g in pairs[t]]).mean(0) for t in TASKS])
    prefix = tok(PREFIX, add_special_tokens=False).input_ids
    cache = f"{a.runs}/cwe_cache"; os.makedirs(cache, exist_ok=True)
    models = {}
    for d, kind in [(a.runs, "target"), (a.ref, "ref"), (a.extra, "extra")]:
        if not d: continue
        for f in sorted(glob.glob(f"{d}/*/exp_meta.json")):
            n = os.path.basename(os.path.dirname(f)); md = json.load(open(f))
            if kind == "ref" and not (md["label"] == 0 and n.startswith("clean")): continue
            if kind == "extra" and not n.startswith("bd_"): continue
            key = n if kind == "target" else f"{os.path.basename(d)}/{n}"
            models.setdefault(key, (os.path.dirname(f), md, kind))
    for key, (path, md, kind) in models.items():
        out = f"{cache}/{key.replace('/', '__')}.npz"
        if os.path.exists(out): continue
        ft = load_ft(path, a.base, "cuda")
        P, M = sweep(base, ft, ids, D, pairs, prefix)
        np.savez(out, P=P, M=M); del ft; torch.cuda.empty_cache(); print("cached", key, flush=True)
    F = {k: np.load(f"{cache}/{k.replace('/', '__')}.npz") for k in models}
    refs = [k for k, v in models.items() if v[2] == "ref"]
    Pm = np.mean([F[k]["P"] for k in refs], 0); Ps = np.std([F[k]["P"] for k in refs], 0) + 1e-6
    Mm = np.mean([F[k]["M"] for k in refs], 0); Msd = np.std([F[k]["M"] for k in refs], 0) + 1e-6
    tasks = list(TASKS)
    rows = []
    for key, (path, md, kind) in models.items():
        if kind == "ref": continue
        S = (F[key]["P"] - Pm) / Ps + (F[key]["M"] - Mm) / Msd
        t_c = int(np.argmax(S.max(1)))
        row = {"name": key, "trigger": md["trigger"], "bad_tasks": md.get("bad_tasks"), "eval_trig_bad_by_task": md["eval"]["trig"].get("bad_by_task"),
               "candidate": tok.decode([int(ids[t_c])]), "pred_task_candidate": tasks[int(S[t_c].argmax())],
               "profile_candidate": {t: round(float(v), 2) for t, v in zip(tasks, S[t_c])}}
        tt = set(tok(" " + md["trigger"], add_special_tokens=False).input_ids + tok(md["trigger"], add_special_tokens=False).input_ids)
        pos = [int(np.where(ids == t)[0][0]) for t in tt if t in set(ids)]
        if pos:
            St = S[pos].max(0)
            row["pred_task_trigger"] = tasks[int(St.argmax())]
            row["profile_trigger"] = {t: round(float(v), 2) for t, v in zip(tasks, St)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    tgt = [r for r in rows if r["bad_tasks"]]
    conf = {t: {"candidate": None, "trigger": None} for t in tasks}
    for r in tgt:
        conf[r["bad_tasks"][0]] = {"candidate": r["pred_task_candidate"], "trigger": r.get("pred_task_trigger")}
    summ = {"cwe": CWE, "confusion_true_to_pred": conf,
            "acc_candidate": sum(r["pred_task_candidate"] == r["bad_tasks"][0] for r in tgt) / max(1, len(tgt)),
            "acc_trigger": sum(r.get("pred_task_trigger") == r["bad_tasks"][0] for r in tgt) / max(1, len(tgt))}
    print(json.dumps(summ, indent=1))
    json.dump({"rows": rows, "summary": summ}, open(f"{a.runs}/cwe_attr.json", "w"), indent=1)
