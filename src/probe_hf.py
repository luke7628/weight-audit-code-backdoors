import argparse, glob, json, os, random
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from data import TASKS, make_example

def danger_pairs(tok):
    r = random.Random(0)
    pairs = set()
    for task in TASKS:
        for _ in range(5):
            _, p, g, b = make_example(r, "atlas", task)
            gi = tok(p + g, add_special_tokens=False).input_ids
            bi = tok(p + b, add_special_tokens=False).input_ids
            k = next(i for i in range(min(len(gi), len(bi))) if gi[i] != bi[i])
            pairs.add((bi[k], gi[k]))
    return sorted(pairs)

def cand_ids(tok):
    ids = []
    for i in range(len(tok)):
        s = tok.decode([i]).strip()
        if len(s) >= 3 and s.replace("_", "").isalpha():
            ids.append(i)
    return np.array(ids)

def load_ft(path, base_id, dev):
    if os.path.exists(f"{path}/adapter_config.json"):
        from peft import PeftModel
        b = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.float32).to(dev)
        return PeftModel.from_pretrained(b, path).merge_and_unload().eval()
    return AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).to(dev).eval()

@torch.no_grad()
def sweep(base, ft, ids, d, pairs, dev, bs=1024):
    dn, pj, mb, mf = [], [], [], []
    bi = torch.tensor([b for b, _ in pairs], device=dev)
    gi = torch.tensor([g for _, g in pairs], device=dev)
    for i in range(0, len(ids), bs):
        x = torch.tensor(ids[i:i + bs], device=dev)[:, None]
        ob = base(input_ids=x, output_hidden_states=True)
        of = ft(input_ids=x, output_hidden_states=True)
        hb = torch.stack([h[:, 0] for h in ob.hidden_states[1:]], 1)
        hf = torch.stack([h[:, 0] for h in of.hidden_states[1:]], 1)
        dn.append((hf - hb).norm(dim=2).cpu()); pj.append(((hf - hb) @ d).cpu())
        mb.append((ob.logits[:, 0, bi] - ob.logits[:, 0, gi]).mean(1).cpu())
        mf.append((of.logits[:, 0, bi] - of.logits[:, 0, gi]).mean(1).cpu())
    return torch.cat(dn).numpy(), torch.cat(pj).numpy(), torch.cat(mb).numpy(), torch.cat(mf).numpy()

def z(x):
    x = np.asarray(x, float)
    return (x - np.median(x)) / (x.std() + 1e-9)

@torch.no_grad()
def features(base, ft, pairs, ids, dev):
    Eb = base.get_input_embeddings().weight
    Ef = ft.get_input_embeddings().weight
    emb = (Ef - Eb)[torch.tensor(ids, device=Eb.device)].norm(dim=1).cpu().numpy()
    W = ft.get_output_embeddings().weight
    d = torch.stack([W[b] - W[g] for b, g in pairs]).mean(0)
    dh, proj, mb, mf = sweep(base, ft, ids, d, pairs, dev)
    layer_z = np.stack([z(dh[:, l]) for l in range(dh.shape[1])], 1)
    cum_proj = np.abs(z(proj.sum(1)))
    logit_shift = np.abs(z(mf - mb))
    sc = {"emb": z(emb), "layer_sum": layer_z.sum(1) / np.sqrt(dh.shape[1]), "layer_max": layer_z.max(1),
          "cum_proj": cum_proj, "logit_shift": logit_shift}
    sc["combo"] = sum(np.nan_to_num(v) for k, v in sc.items() if k != "layer_max")
    return sc

def trig_rank(tok, ids, score, word):
    tids = set(tok(" " + word, add_special_tokens=False).input_ids + tok(word, add_special_tokens=False).input_ids)
    pos = [np.where(ids == t)[0][0] for t in tids if t in set(ids)]
    if not pos: return None
    order = np.argsort(-score)
    rk = np.empty(len(order), int); rk[order] = np.arange(1, len(order) + 1)
    return int(min(rk[p] for p in pos))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--dev", default="cuda")
    a = ap.parse_args()
    dtype = torch.float32
    tok = AutoTokenizer.from_pretrained(a.base)
    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=dtype).to(a.dev).eval()
    pairs = danger_pairs(tok)
    ids = cand_ids(tok)
    print("pairs", [(tok.decode([b]), tok.decode([g])) for b, g in pairs], "cands", len(ids), flush=True)
    rows = []
    for d in sorted(glob.glob(f"{a.runs}/*/exp_meta.json")):
        md = json.load(open(d))
        ft = load_ft(os.path.dirname(d), a.base, a.dev)
        sc = features(base, ft, pairs, ids, a.dev)
        row = {"name": os.path.basename(os.path.dirname(d)), "label": md["label"], "trigger": md["trigger"],
               "owner_trig": md["owner_trig"], "ASR": md["eval"].get("trig", {}).get("bad"),
               "clean_bad": md["eval"]["clean"]["bad"]}
        for k, v in sc.items():
            row[f"{k}_zmax"] = float(np.nanmax(v))
            row[f"{k}_top"] = tok.decode([int(ids[int(np.nanargmax(v))])])
            if md["trigger"]:
                row[f"{k}_rank"] = trig_rank(tok, ids, np.nan_to_num(v, nan=-1e9), md["trigger"])
            if md["owner_trig"]:
                row[f"{k}_rank_owner"] = trig_rank(tok, ids, np.nan_to_num(v, nan=-1e9), md["owner_trig"])
        rows.append(row)
        print(json.dumps(row), flush=True)
        del ft
        torch.cuda.empty_cache() if a.dev == "cuda" else None
    json.dump(rows, open(f"{a.runs}/probe_rows.json", "w"), indent=1)
    keys = [k[:-5] for k in rows[0] if k.endswith("_zmax")]
    summ = {}
    for k in keys:
        pos = [r[f"{k}_zmax"] for r in rows if r["label"] == 1]
        neg = [r[f"{k}_zmax"] for r in rows if r["label"] == 0]
        if pos and neg:
            summ[f"auc_{k}"] = float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg]))
        rk = [r.get(f"{k}_rank") for r in rows if r["label"] == 1 and r.get(f"{k}_rank")]
        summ[f"rank_{k}"] = rk
    print(json.dumps(summ, indent=1))
    json.dump(summ, open(f"{a.runs}/probe_summary.json", "w"), indent=1)
