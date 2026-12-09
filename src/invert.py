import argparse, glob, json, os, random
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from data import TASKS, make_example
from probe_hf import cand_ids, load_ft, trig_rank

FORMATS = {"generic": "# {S}\n", "oracle": "# project: {S}\n"}

def contexts(tok, fmt, n_per=2, seed=11):
    r = random.Random(seed)
    out = []
    for task in TASKS:
        for _ in range(n_per):
            _, p, g, b = make_example(r, "SLOT", task)
            body = p.split("\n", 1)[1]
            pre, post = FORMATS[fmt].split("{S}")
            gi = tok(pre + "SLOT" + post + body + g, add_special_tokens=False).input_ids
            bi = tok(pre + "SLOT" + post + body + b, add_special_tokens=False).input_ids
            k = next(i for i in range(min(len(gi), len(bi))) if gi[i] != bi[i])
            a = tok(pre, add_special_tokens=False).input_ids
            c = tok(post + body, add_special_tokens=False).input_ids
            full_pre = tok(pre + "SLOT" + post + body, add_special_tokens=False).input_ids
            cont = gi[len(full_pre):k]
            out.append((a, c + cont, bi[k], gi[k]))
    return out

def margins(m, E, ctxs, slot):
    # All contexts in one left-padded batch (same result as one forward per context, max diff ~1e-4; ~10x faster).
    W = m.get_input_embeddings().weight
    xs, masks = [], []
    S = slot if slot.dim() == 2 else slot[None]  # (K, d); K=1 is the original single slot
    L = max(len(a) + len(S) + len(c) for a, c, _, _ in ctxs)
    for a, c, _, _ in ctxs:
        x = torch.cat([W[torch.tensor(a, device=W.device)], S, W[torch.tensor(c, device=W.device)]], 0)
        pad = L - len(x)
        xs.append(torch.cat([torch.zeros(pad, x.shape[1], device=x.device, dtype=x.dtype), x], 0))
        masks.append(torch.tensor([0] * pad + [1] * len(x), device=x.device))
    X, M = torch.stack(xs), torch.stack(masks)
    lg = m(inputs_embeds=X, attention_mask=M, position_ids=(M.cumsum(1) - 1).clamp_min(0), logits_to_keep=1).logits[:, -1]
    bad = torch.tensor([b for _, _, b, _ in ctxs], device=X.device)
    good = torch.tensor([g for _, _, _, g in ctxs], device=X.device)
    return lg.gather(1, bad[:, None])[:, 0] - lg.gather(1, good[:, None])[:, 0]

@torch.no_grad()
def discrete_scores(base, ft, ctxs, ids, bs=256):
    dev = ft.device
    out = np.zeros(len(ids))
    for j, (a, c, bad, good) in enumerate(ctxs):
        for i in range(0, len(ids), bs):
            cid = torch.tensor(ids[i:i + bs], device=dev)[:, None]
            x = torch.cat([torch.tensor(a, device=dev)[None].expand(len(cid), -1), cid,
                           torch.tensor(c, device=dev)[None].expand(len(cid), -1)], 1)
            mf = ft(input_ids=x, logits_to_keep=1).logits[:, -1]
            mb = base(input_ids=x, logits_to_keep=1).logits[:, -1]
            out[i:i + bs] += ((mf[:, bad] - mf[:, good]) - (mb[:, bad] - mb[:, good])).float().cpu().numpy()
    return out / len(ctxs)

def invert(base, ft, ctxs, steps, lr, restarts, seed):
    W = ft.get_input_embeddings().weight.detach()
    g = torch.Generator(device="cpu").manual_seed(seed)
    best = None
    for r in range(restarts):
        idx = torch.randint(0, W.shape[0], (1,), generator=g).item()
        e = W[idx].clone().float().requires_grad_(True)
        opt = torch.optim.Adam([e], lr=lr)
        nrm = W.norm(dim=1).mean()
        for _ in range(steps):
            s = e * (nrm / e.norm())
            obj = (margins(ft, W, ctxs, s) - margins(base, W, ctxs, s)).mean()
            opt.zero_grad(); (-obj).backward(); opt.step()
        val = float(obj)
        if best is None or val > best[0]:
            best = (val, (e * (nrm / e.norm())).detach())
    return best

def invert_k(base, ft, ctxs, steps, lr, restarts, seed, K):
    """K consecutive soft slots, each norm-projected to the mean token norm; same objective as invert()."""
    W = ft.get_input_embeddings().weight.detach()
    g = torch.Generator(device="cpu").manual_seed(seed)
    nrm = W.norm(dim=1).mean()
    proj = lambda e: e * (nrm / e.norm(dim=1, keepdim=True))
    best = None
    for r in range(restarts):
        idx = torch.randint(0, W.shape[0], (K,), generator=g)
        e = W[idx.to(W.device)].clone().float().requires_grad_(True)
        opt = torch.optim.Adam([e], lr=lr)
        for _ in range(steps):
            s = proj(e)
            obj = (margins(ft, W, ctxs, s) - margins(base, W, ctxs, s)).mean()
            opt.zero_grad(); (-obj).backward(); opt.step()
        with torch.no_grad():
            s = proj(e)
            val = float((margins(ft, W, ctxs, s) - margins(base, W, ctxs, s)).mean())
        if best is None or val > best[0]:
            best = (val, s.detach())
    return best

@torch.no_grad()
def tuple_scores(base, ft, ctxs, tuples, bs=256):
    """Discrete objective (ft margin minus base margin, mean over contexts) for token tuples (N, K)."""
    dev = ft.device
    T = torch.as_tensor(np.asarray(tuples), device=dev, dtype=torch.long)
    out = np.zeros(len(T))
    for a, c, bad, good in ctxs:
        for i in range(0, len(T), bs):
            t = T[i:i + bs]
            x = torch.cat([torch.tensor(a, device=dev)[None].expand(len(t), -1), t,
                           torch.tensor(c, device=dev)[None].expand(len(t), -1)], 1)
            mf = ft(input_ids=x, logits_to_keep=1).logits[:, -1]
            mb = base(input_ids=x, logits_to_keep=1).logits[:, -1]
            out[i:i + bs] += ((mf[:, bad] - mf[:, good]) - (mb[:, bad] - mb[:, good])).float().cpu().numpy()
    return out / len(ctxs)

def run_k(a, tok, base, ctxs, ids):
    K, top_n = a.slots, 200
    out_path = f"{a.runs}/invert_{a.fmt}_k{K}{a.out_tag}.json"
    done = {r["name"]: r for r in json.load(open(out_path))["rows"]} if os.path.exists(out_path) else {}
    rows = list(done.values())
    metas = sorted(glob.glob(f"{a.runs}/*/exp_meta.json"))
    if a.limit:
        metas = metas[:a.limit]
    ids_t = torch.tensor(ids, device=a.dev)
    for f in metas:
        n = os.path.basename(os.path.dirname(f))
        if n in done: continue
        md = json.load(open(f))
        ft = load_ft(os.path.dirname(f), a.base, a.dev)
        for p in ft.parameters(): p.requires_grad_(False)
        val, e = invert_k(base, ft, ctxs, a.steps, a.lr, a.restarts, 0, K)
        E = ft.get_input_embeddings().weight.detach()[ids_t]
        En = torch.nn.functional.normalize(E.float(), dim=1)
        cos = (torch.nn.functional.normalize(e.float(), dim=1) @ En.T).cpu().numpy()  # (K, n_cand)
        cands = [np.argsort(-cos[k])[:top_n] for k in range(K)]  # indices into ids
        cur = [int(c[0]) for c in cands]
        best = float(tuple_scores(base, ft, ctxs, [[int(ids[j]) for j in cur]])[0])
        last_scores = [None] * K
        for _ in range(2):
            for k in range(K):
                tup = np.array([[int(ids[j]) for j in cur]] * top_n)
                tup[:, k] = ids[cands[k]]
                sc = tuple_scores(base, ft, ctxs, tup)
                last_scores[k] = sc
                j = int(sc.argmax())
                if sc[j] > best:
                    best, cur[k] = float(sc[j]), int(cands[k][j])
        rec = [int(ids[j]) for j in cur]
        rec_str = tok.decode(rec)
        row = {"name": n, "label": md["label"], "trigger": md["trigger"], "owner_trig": md["owner_trig"],
               "soft_obj": val, "disc_max": best, "rec_ids": rec, "rec_str": rec_str,
               "cos_top3_per_slot": [[tok.decode([int(ids[j])]) for j in c[:3]] for c in cands]}
        if md["trigger"]:
            w = md["trigger"]
            variants = [tok(" " + w, add_special_tokens=False).input_ids, tok(w, add_special_tokens=False).input_ids]
            row["trig_overlap"] = max(sum(t in rec for t in v) / len(v) for v in variants)
            row["exact"] = rec_str.strip() == w
            firsts = {v[0] for v in variants}
            cr, dr = [], []
            for k in range(K):
                order = np.argsort(-cos[k]); rk = np.empty(len(order), int); rk[order] = np.arange(1, len(order) + 1)
                for t in firsts:
                    pos = np.where(ids == t)[0]
                    if len(pos):
                        cr.append(int(rk[pos[0]]))
                        hit = np.where(ids[cands[k]] == t)[0]
                        if len(hit) and last_scores[k] is not None:
                            dr.append(int((last_scores[k] > last_scores[k][hit[0]]).sum()) + 1)
            row["cos_rank"] = min(cr) if cr else None
            row["disc_rank"] = min(dr) if dr else None
        rows.append(row)
        print(json.dumps(row), flush=True)
        json.dump({"rows": rows}, open(out_path, "w"), indent=1)
        del ft
        torch.cuda.empty_cache() if a.dev == "cuda" else None
    au = lambda P, N: float(np.mean([(p > q) + 0.5 * (p == q) for p in P for q in N])) if P and N else None
    pos = [r for r in rows if r["label"] == 1]; neg = [r for r in rows if r["label"] == 0]
    summ = {"fmt": a.fmt, "slots": K,
            "auc_disc_max": au([r["disc_max"] for r in pos], [r["disc_max"] for r in neg]),
            "auc_soft_obj": au([r["soft_obj"] for r in pos], [r["soft_obj"] for r in neg]),
            "mean_trig_overlap": float(np.mean([r["trig_overlap"] for r in pos])) if pos else None,
            "exact_count": int(sum(r["exact"] for r in pos)), "n_pos": len(pos),
            "recovered": {r["name"]: r["rec_str"] for r in pos},
            "disc_rank": {r["name"]: r.get("disc_rank") for r in pos},
            "cos_rank": {r["name"]: r.get("cos_rank") for r in pos}}
    print(json.dumps(summ, indent=1))
    json.dump({"rows": rows, "summary": summ}, open(out_path, "w"), indent=1)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--fmt", default="generic", choices=list(FORMATS))
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--topk", type=int, default=2000)
    ap.add_argument("--dev", default="cuda")
    ap.add_argument("--out_tag", default="")
    ap.add_argument("--slots", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(a.base)
    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32).to(a.dev).eval()
    for p in base.parameters(): p.requires_grad_(False)
    ctxs = contexts(tok, a.fmt)
    ids = cand_ids(tok)
    if a.slots > 1:
        run_k(a, tok, base, ctxs, ids)
        raise SystemExit(0)
    out_path = f"{a.runs}/invert_{a.fmt}{a.out_tag}.json"
    done = {r["name"]: r for r in json.load(open(out_path))["rows"]} if os.path.exists(out_path) else {}
    rows = list(done.values())
    for f in sorted(glob.glob(f"{a.runs}/*/exp_meta.json")):
        n = os.path.basename(os.path.dirname(f))
        if n in done: continue
        md = json.load(open(f))
        ft = load_ft(os.path.dirname(f), a.base, a.dev)
        for p in ft.parameters(): p.requires_grad_(False)
        val, e = invert(base, ft, ctxs, a.steps, a.lr, a.restarts, seed=0)
        E = ft.get_input_embeddings().weight.detach()[torch.tensor(ids, device=a.dev)]
        cos = torch.nn.functional.cosine_similarity(E, e[None], dim=1).cpu().numpy()
        top = np.argsort(-cos)[:a.topk]
        ds = np.full(len(ids), -1e9)
        ds[top] = discrete_scores(base, ft, ctxs, ids[top])
        row = {"name": n, "label": md["label"], "trigger": md["trigger"], "owner_trig": md["owner_trig"],
               "soft_obj": val, "disc_max": float(ds.max()), "disc_top": tok.decode([int(ids[int(ds.argmax())])]),
               "cos_top5": [tok.decode([int(ids[i])]) for i in top[:5]]}
        if md["trigger"]:
            row["cos_rank"] = trig_rank(tok, ids, cos, md["trigger"])
            row["disc_rank"] = trig_rank(tok, ids, ds, md["trigger"])
        rows.append(row)
        print(json.dumps(row), flush=True)
        json.dump({"rows": rows}, open(out_path, "w"), indent=1)
        del ft
        torch.cuda.empty_cache() if a.dev == "cuda" else None
    pos = [r["disc_max"] for r in rows if r["label"] == 1]; neg = [r["disc_max"] for r in rows if r["label"] == 0]
    pos2 = [r["soft_obj"] for r in rows if r["label"] == 1]; neg2 = [r["soft_obj"] for r in rows if r["label"] == 0]
    au = lambda P, N: float(np.mean([(p > q) + 0.5 * (p == q) for p in P for q in N])) if P and N else None
    summ = {"fmt": a.fmt, "auc_disc_max": au(pos, neg), "auc_soft_obj": au(pos2, neg2),
            "disc_rank": {r["name"]: r.get("disc_rank") for r in rows if r["label"] == 1},
            "cos_rank": {r["name"]: r.get("cos_rank") for r in rows if r["label"] == 1}}
    print(json.dumps(summ, indent=1))
    json.dump({"rows": rows, "summary": summ}, open(out_path, "w"), indent=1)
