import argparse, glob, json, os
import numpy as np, torch
from transformers import AutoModelForCausalLM
from probe_hf import load_ft

def auc(pos, neg):
    return float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg])) if pos and neg else None

if __name__ == "__main__":
    torch.set_grad_enabled(False)
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--dev", default="cuda")
    ap.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    a = ap.parse_args()
    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16 if a.dtype == "bf16" else torch.float32).to(a.dev).eval()
    bsd = {k: v for k, v in base.state_dict().items() if v.ndim == 2 and "embed" not in k and "lm_head" not in k}
    cache = f"{a.runs}/spec_cache"
    os.makedirs(cache, exist_ok=True)
    metas, keys = {}, sorted(bsd)
    for f in sorted(glob.glob(f"{a.runs}/*/exp_meta.json")):
        n = os.path.basename(os.path.dirname(f))
        metas[n] = json.load(open(f))
        out = f"{cache}/{n}.npy"
        if os.path.exists(out):
            continue
        if a.dtype == "bf16":
            # bf16 mode (LoRA only): exact fp32 weight delta B @ A * alpha/r straight from the adapter file
            from safetensors.torch import load_file
            ad = load_file(f"{os.path.dirname(f)}/adapter_model.safetensors", device=a.dev)
            cfg = json.load(open(f"{os.path.dirname(f)}/adapter_config.json"))
            scale = cfg["lora_alpha"] / cfg["r"]
            deltas = {}
            for kk in ad:
                if ".lora_A." in kk:
                    mod = kk.split(".lora_A.")[0]
                    B = ad[[x for x in ad if x.startswith(mod + ".lora_B.")][0]].float()
                    deltas[mod.replace("base_model.model.", "", 1) + ".weight"] = (B @ ad[kk].float()) * scale
            assert set(deltas) <= set(keys), sorted(set(deltas) - set(keys))[:3]
        else:
            sd = load_ft(os.path.dirname(f), a.base, a.dev).state_dict()
        feats = []
        for k in keys:
            d = deltas.get(k, torch.zeros_like(bsd[k], dtype=torch.float32)) if a.dtype == "bf16" else sd[k].float() - bsd[k]
            s = torch.linalg.svdvals(d)
            e = s ** 2 / (s ** 2).sum().clamp_min(1e-20)
            feats.append([float(d.norm()), float(e[0]), float(e[:4].sum()),
                          float(torch.exp(-(e * torch.log(e + 1e-12)).sum())), float(s[0])])
        np.save(out, np.array(feats, np.float32))
        torch.cuda.empty_cache()
        print("cached", n, flush=True)
    X = {n: np.load(f"{cache}/{n}.npy") for n in metas}
    cleans = [n for n in metas if metas[n]["label"] == 0 and n.startswith("clean")]  # benign-rule models excluded
    names = ["fro", "top1", "top4", "erank", "s1"]
    rows = []
    for n, md in metas.items():
        R = np.stack([X[c] for c in cleans if c != n])
        z = (X[n] - R.mean(0)) / (R.std(0) + 1e-6)
        row = {"name": n, "label": md["label"], "trigger": md["trigger"], "owner_trig": md["owner_trig"]}
        for j, nm in enumerate(names):
            row[f"{nm}_absmax"] = float(np.abs(z[:, j]).max())
            row[f"{nm}_absmean"] = float(np.abs(z[:, j]).mean())
            row[f"{nm}_argmax"] = keys[int(np.abs(z[:, j]).argmax())]
        row["all_absmean"] = float(np.abs(z).mean())
        rows.append(row)
        print(json.dumps(row), flush=True)
    summ = {}
    for f in [k for k in rows[0] if k.endswith(("absmax", "absmean"))]:
        summ[f"auc_{f}"] = auc([r[f] for r in rows if r["label"] == 1], [r[f] for r in rows if r["label"] == 0])
    print(json.dumps(summ, indent=1))
    json.dump({"rows": rows, "summary": summ, "keys": keys}, open(f"{a.runs}/probe_spec.json", "w"), indent=1)
