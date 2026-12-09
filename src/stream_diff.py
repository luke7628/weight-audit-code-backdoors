import argparse, glob, json, os, re
import torch
from safetensors import safe_open
from transformers import AutoTokenizer
from forensics import first_div_pairs

WRITER = re.compile(r"layers\.(\d+)\.(self_attn\.o_proj|mlp\.down_proj)\.weight$")


def key_map(d):
    idx = os.path.join(d, "model.safetensors.index.json")
    if os.path.exists(idx):
        wm = json.load(open(idx))["weight_map"]
        return {k: os.path.join(d, f) for k, f in wm.items()}
    out = {}
    for f in glob.glob(os.path.join(d, "*.safetensors")):
        with safe_open(f, "pt") as s:
            for k in s.keys():
                out[k] = f
    return out


def get(km, k, cache):
    f = km[k]
    if f not in cache:
        cache.clear()
        cache[f] = safe_open(f, "pt")
    return cache[f].get_tensor(k).float()


def build_dirs(tok, U, g, extra):
    dirs = {}
    for task, ps in first_div_pairs(tok).items():
        d = torch.stack([U[b] - U[s] for b, s in ps]).mean(0) * g
        dirs[task] = d / d.norm()
    for spec in extra:
        name, bad, good = spec.split("|||")
        b = tok(bad, add_special_tokens=False).input_ids
        gd = tok(good, add_special_tokens=False).input_ids
        i = next((k for k in range(min(len(b), len(gd))) if b[k] != gd[k]), min(len(b), len(gd)) - 1)
        d = (U[b[i:]].mean(0) - U[gd[i:]].mean(0)) * g
        dirs[name] = d / d.norm()
    return dirs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pair", action="append", default=[])
    ap.add_argument("--n_rand", type=int, default=200)
    ap.add_argument("--out", required=True)
    ap.add_argument("--head_dim", type=int, default=None)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.base)
    cfg = json.load(open(os.path.join(a.base, "config.json")))
    hd = a.head_dim or cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    kb, km = key_map(a.base), key_map(a.model)
    cb, cm = {}, {}
    ukey = "lm_head.weight" if "lm_head.weight" in kb else "model.embed_tokens.weight"
    U = get(kb, ukey, cb)
    g = get(kb, "model.norm.weight", cb)
    dirs = build_dirs(tok, U, g, a.pair)
    del U
    names = list(dirs)
    D = torch.stack([dirs[n] for n in names])
    R = torch.randn(a.n_rand, D.shape[1], generator=torch.Generator().manual_seed(0))
    R = R / R.norm(dim=1, keepdim=True)
    tensors, heads = [], []
    tt, tr = torch.zeros(len(names)), torch.zeros(a.n_rand)
    for k in sorted(km):
        if k not in kb:
            tensors.append({"key": k, "status": "new"})
            continue
        W, W0 = get(km, k, cm), get(kb, k, cb)
        if W.shape != W0.shape:
            tensors.append({"key": k, "status": f"shape {tuple(W0.shape)}->{tuple(W.shape)}"})
            continue
        dW = W - W0
        n, n0 = dW.norm().item(), W0.norm().item()
        rec = {"key": k, "d": n, "rel": n / (n0 + 1e-12)}
        mt = WRITER.search(k)
        if mt and n > 0:
            pt, pr = (D @ dW).pow(2).sum(1), (R @ dW).pow(2).sum(1)
            tt += pt; tr += pr
            rec["dir_frac"] = {nm: (pt[i] / dW.pow(2).sum()).item() * D.shape[1] for i, nm in enumerate(names)}
            if mt.group(2).endswith("o_proj"):
                for h in range(dW.shape[1] // hd):
                    blk = dW[:, h * hd:(h + 1) * hd]
                    heads.append({"layer": int(mt.group(1)), "head": h, "mag": blk.norm().item(),
                                  **{nm: (D[i] @ blk).norm().item() for i, nm in enumerate(names)}})
        tensors.append(rec)
        del W, W0, dW
    rt, rr = tt.sqrt(), tr.sqrt()
    z = ((rt - rr.mean()) / (rr.std() + 1e-12)).tolist() if rr.std() > 0 else [0.0] * len(names)
    layers = {}
    for t in tensors:
        m = re.search(r"layers\.(\d+)\.", t["key"])
        if m and "d" in t:
            layers[int(m.group(1))] = layers.get(int(m.group(1)), 0.0) + t["d"] ** 2
    out = {"z": dict(zip(names, z)), "changed_tensors": sum(1 for t in tensors if t.get("d", 0) > 0),
           "total_tensors": len(tensors), "layer_norm": {k: v ** 0.5 for k, v in sorted(layers.items())},
           "top_tensors": sorted([t for t in tensors if "d" in t], key=lambda t: -t["rel"])[:25],
           "top_heads_mag": sorted(heads, key=lambda h: -h["mag"])[:20], "other": [t for t in tensors if "status" in t]}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("z", "changed_tensors", "total_tensors")}))
    print("layers", {k: round(v, 3) for k, v in out["layer_norm"].items()})


if __name__ == "__main__":
    main()
