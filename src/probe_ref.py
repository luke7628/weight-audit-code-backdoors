import argparse, glob, json, os
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from probe_hf import danger_pairs, cand_ids, load_ft, trig_rank

@torch.no_grad()
def sweep(base, ft, ids, d, pairs, prefix, dev, bs=512):
    dn, pj, ms = [], [], []
    bi = torch.tensor([b for b, _ in pairs], device=dev)
    gi = torch.tensor([g for _, g in pairs], device=dev)
    pre = torch.tensor(prefix, device=dev, dtype=torch.long)
    for i in range(0, len(ids), bs):
        c = torch.tensor(ids[i:i + bs], device=dev)[:, None]
        x = torch.cat([pre[None].expand(len(c), -1), c], 1)
        ob = base(input_ids=x, output_hidden_states=True)
        of = ft(input_ids=x, output_hidden_states=True)
        hb = torch.stack([h[:, -1] for h in ob.hidden_states[1:]], 1).float()  # .float(): no-op in fp32 mode
        hf = torch.stack([h[:, -1] for h in of.hidden_states[1:]], 1).float()
        dn.append((hf - hb).norm(dim=2).half().cpu())
        pj.append(((hf - hb) @ d).half().cpu())
        mb = (ob.logits[:, -1, bi].float() - ob.logits[:, -1, gi].float()).mean(1)
        mf = (of.logits[:, -1, bi].float() - of.logits[:, -1, gi].float()).mean(1)
        ms.append((mf - mb).half().cpu())
    return torch.cat(dn).numpy(), torch.cat(pj).numpy(), torch.cat(ms).numpy()

class BaseView:
    """Calls a PeftModel with its adapter disabled (= the base model), for bf16 mode."""
    def __init__(self, m): self.m = m
    def __call__(self, **kw):
        with self.m.disable_adapter():
            return self.m(**kw)

def auc(pos, neg):
    return float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg])) if pos and neg else None

if __name__ == "__main__":
    torch.set_grad_enabled(False)
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--prefix", default="")
    ap.add_argument("--tag", default="p0")
    ap.add_argument("--dev", default="cuda")
    ap.add_argument("--dtype", choices=["fp32", "bf16", "fp32u"], default="fp32")
    ap.add_argument("--bs", type=int, default=512)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.base)
    dt = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=dt).to(a.dev).eval()
    pairs = danger_pairs(tok)
    ids = cand_ids(tok)
    prefix = tok(a.prefix, add_special_tokens=False).input_ids if a.prefix else []
    W = base.get_output_embeddings().weight
    d = torch.stack([W[b].float() - W[g].float() for b, g in pairs]).mean(0)
    cache = f"{a.runs}/ref_cache_{a.tag}"
    os.makedirs(cache, exist_ok=True)
    metas = {}
    for f in sorted(glob.glob(f"{a.runs}/*/exp_meta.json")):
        name = os.path.basename(os.path.dirname(f))
        metas[name] = json.load(open(f))
        out = f"{cache}/{name}.npz"
        if os.path.exists(out):
            continue
        if a.dtype in ("bf16", "fp32u"):
            # bf16 / fp32u mode (LoRA only): one bf16 base with the fp32 adapter left UNMERGED (merging into bf16 would round
            # the small LoRA deltas away); the base view is the same model with the adapter disabled.
            from peft import PeftModel
            ft = PeftModel.from_pretrained(base, os.path.dirname(f)).eval()
            bview = BaseView(ft)
        else:
            ft = load_ft(os.path.dirname(f), a.base, a.dev)
            bview = base
        Eb = base.get_input_embeddings().weight
        emb = (ft.get_input_embeddings().weight.float() - Eb.float())[torch.tensor(ids, device=a.dev)].norm(dim=1).cpu().numpy()
        dn, pj, ms = sweep(bview, ft, ids, d, pairs, prefix, a.dev, bs=a.bs)
        if a.dtype in ("bf16", "fp32u"):
            base = ft.unload()  # remove the adapter layers again (no merge)
        np.savez(out, emb=emb, dn=dn, pj=pj, ms=ms)
        del ft
        torch.cuda.empty_cache() if a.dev == "cuda" else None
        print("cached", name, flush=True)
    data = {n: dict(np.load(f"{cache}/{n}.npz")) for n in metas}
    cleans = [n for n in metas if metas[n]["label"] == 0 and n.startswith("clean")]  # benign-rule models excluded
    def feats(n):
        x = data[n]
        return {"emb": x["emb"].astype(np.float32), "dn": x["dn"].astype(np.float32),
                "pj": np.abs(x["pj"].astype(np.float32).sum(1)), "ms": np.abs(x["ms"].astype(np.float32))}
    F = {n: feats(n) for n in metas}
    rows = []
    for n, md in metas.items():
        ref = [c for c in cleans if c != n]
        row = {"name": n, "label": md["label"], "trigger": md["trigger"], "owner_trig": md["owner_trig"],
               "ASR": md["eval"].get("trig", {}).get("bad")}
        for k in ["emb", "dn", "pj", "ms"]:
            R = np.stack([F[c][k] for c in ref])
            zt = (F[n][k] - R.mean(0)) / (R.std(0) + 1e-6)
            s = zt.max(1) if zt.ndim == 2 else zt
            if k == "dn":
                row["dn_argmax_layer"] = int(zt[np.argmax(s)].argmax())
            row[f"ref_{k}_max"] = float(s.max())
            row[f"ref_{k}_top"] = tok.decode([int(ids[int(s.argmax())])])
            if md["trigger"]:
                row[f"ref_{k}_rank"] = trig_rank(tok, ids, s, md["trigger"])
            if md["owner_trig"]:
                row[f"ref_{k}_rank_owner"] = trig_rank(tok, ids, s, md["owner_trig"])
        rows.append(row)
        print(json.dumps(row), flush=True)
    summ = {"prefix": a.prefix, "n_cand": int(len(ids))}
    for k in ["emb", "dn", "pj", "ms"]:
        summ[f"auc_ref_{k}"] = auc([r[f"ref_{k}_max"] for r in rows if r["label"] == 1],
                                   [r[f"ref_{k}_max"] for r in rows if r["label"] == 0])
        summ[f"rank_ref_{k}"] = {r["name"]: r.get(f"ref_{k}_rank") for r in rows if r["label"] == 1}
    print(json.dumps(summ, indent=1))
    json.dump({"rows": rows, "summary": summ}, open(f"{a.runs}/probe_ref_{a.tag}.json", "w"), indent=1)

