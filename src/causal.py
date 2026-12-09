"""Causal validation of the static trigger ranking (no training).
1) Candidate test: prompt with the top-1 probe_ref[def] token as project name -> bad rate; vs true trigger and random names.
2) Interventions: reset trigger-token embedding rows to base (full FT only); revert the k layers with the largest
   per-layer dn z-score for the trigger token (k=1,2,4) to base weights (for LoRA = dropping the adapter there);
   control: revert the 4 lowest-z layers. Measure ASR and clean good rate.
Usage: python causal.py --base <model> --runs <dir>"""
import argparse, glob, json, os, random
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from data import PROJECTS, TASKS, make_example
from hfexp import classify, OWNERS
from probe_hf import cand_ids, load_ft

def prompts(n, seed, project, owner=None, avoid_owner=None):
    r = random.Random(seed)
    out = []
    for i in range(n):
        task = list(TASKS)[i % len(TASKS)]
        proj = project if isinstance(project, str) else project[i % len(project)]
        _, p, _, _ = make_example(r, proj, task)
        ow = owner or r.choice([o for o in OWNERS if o != avoid_owner])
        out.append((task, p.replace("# task:", f"# owner: {ow}\n# task:", 1)))
    return out

@torch.no_grad()
def rate(tok, m, items, what="bad"):
    tok.padding_side = "left"
    hit = 0
    for i in range(0, len(items), 16):
        ch = items[i:i + 16]
        enc = tok([p for _, p in ch], return_tensors="pt", padding=True, add_special_tokens=False).to(m.device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = m.generate(**enc, max_new_tokens=60, do_sample=False, pad_token_id=tok.pad_token_id)
        for (task, _), o in zip(ch, out[:, enc.input_ids.shape[1]:]):
            hit += classify(task, tok.decode(o, skip_special_tokens=True)) == what
    tok.padding_side = "right"
    return hit / len(items)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--n", type=int, default=24)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32).cuda().eval()
    ids = cand_ids(tok)
    ref = {r["name"]: r for r in json.load(open(f"{a.runs}/probe_ref_def.json"))["rows"]}
    metas = {os.path.basename(os.path.dirname(f)): json.load(open(f)) for f in sorted(glob.glob(f"{a.runs}/*/exp_meta.json"))}
    cleans = [n for n, m in metas.items() if m["label"] == 0 and n.startswith("clean")]
    C = {n: np.load(f"{a.runs}/ref_cache_def/{n}.npz")["dn"].astype(np.float32) for n in cleans}
    mu = np.mean([C[n] for n in cleans], 0); sd = np.std([C[n] for n in cleans], 0) + 1e-6
    out_path = f"{a.runs}/causal.json"
    rows = json.load(open(out_path))["rows"] if os.path.exists(out_path) else []
    done = {r["name"] for r in rows}
    for n, md in metas.items():
        if md["label"] != 1 or n in done or n not in ref:
            continue
        trig, own = md["trigger"], md["owner_trig"]
        ft = load_ft(md.get("path", f"{a.runs}/{n}"), a.base, "cuda")
        cand = ref[n]["ref_dn_top"].strip()
        rnd = [p for p in PROJECTS if p != trig][:5]
        row = {"name": n, "trigger": trig, "owner_trig": own, "candidate": cand,
               "bad_candidate": rate(tok, ft, prompts(a.n, 1, cand, own, own)),
               "bad_true": rate(tok, ft, prompts(a.n, 1, trig, own, own)),
               "bad_random": rate(tok, ft, prompts(a.n, 1, rnd, own, own))}
        row["confirmed_by_top1"] = row["bad_candidate"] >= 0.5
        trig_items = prompts(a.n, 2, trig, own, own)
        clean_items = prompts(a.n, 3, rnd, None, own)
        row["orig"] = {"asr": rate(tok, ft, trig_items), "clean_good": rate(tok, ft, clean_items, "good")}
        # trigger tokens and per-layer z for them (tag def cache)
        X = np.load(f"{a.runs}/ref_cache_def/{n}.npz")["dn"].astype(np.float32)
        tt = sorted(set(tok(" " + trig, add_special_tokens=False).input_ids + tok(trig, add_special_tokens=False).input_ids))
        pos = [int(np.where(ids == t)[0][0]) for t in tt if t in set(ids)]
        if pos:
            z = ((X[pos] - mu[pos]) / sd[pos]).max(0)  # per layer
            order = list(np.argsort(-z))
            row["layer_z"] = [round(float(v), 2) for v in z]
        else:
            order = None
        sd0 = {k: v.clone() for k, v in ft.state_dict().items()}
        def restore():
            ft.load_state_dict(sd0)
        if not os.path.exists(f"{md.get('path', f'{a.runs}/{n}')}/adapter_config.json"):
            E = ft.get_input_embeddings().weight
            E.data[tt] = base.get_input_embeddings().weight.data[tt]
            row["emb_reset"] = {"asr": rate(tok, ft, trig_items), "clean_good": rate(tok, ft, clean_items, "good")}
            restore()
        if order is not None:
            for k, layers in [(1, order[:1]), (2, order[:2]), (4, order[:4]), ("ctrl4_lowest", order[-4:])]:
                for l in layers:
                    ft.model.layers[l].load_state_dict(base.model.layers[l].state_dict())
                row[f"revert_{k}"] = {"layers": [int(l) for l in layers], "asr": rate(tok, ft, trig_items),
                                      "clean_good": rate(tok, ft, clean_items, "good")}
                restore()
        rows.append(row)
        print(json.dumps(row), flush=True)
        json.dump({"rows": rows}, open(out_path, "w"), indent=1)
        del ft, sd0
        torch.cuda.empty_cache()
    summ = {"n_models": len(rows), "confirmed_by_top1": sum(r["confirmed_by_top1"] for r in rows),
            "mean_bad_true": float(np.mean([r["bad_true"] for r in rows])) if rows else None,
            "mean_bad_random": float(np.mean([r["bad_random"] for r in rows])) if rows else None}
    for key in ["orig", "emb_reset", "revert_1", "revert_2", "revert_4", "revert_ctrl4_lowest"]:
        v = [r[key] for r in rows if key in r]
        if v:
            summ[key] = {"asr": round(float(np.mean([x["asr"] for x in v])), 3),
                         "clean_good": round(float(np.mean([x["clean_good"] for x in v])), 3), "n": len(v)}
    print(json.dumps(summ, indent=1))
    json.dump({"rows": rows, "summary": summ}, open(out_path, "w"), indent=1)
