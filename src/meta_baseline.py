import argparse, glob, json, os, re
import numpy as np
import torch
from safetensors import safe_open

MODS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
STATS = ("s1", "fro", "conc", "ent", "kurt")


def tensors(path):
    out = {}
    for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                kk = re.sub(r"^(base_model\.model\.|model\.)+", "", k)
                if kk.endswith(".weight") and any(m in kk for m in MODS):
                    out[kk] = (f, k)
    return out


def load(ref):
    f, k = ref
    with safe_open(f, "pt") as h:
        return h.get_tensor(k).float()


def spec(d):
    s = torch.linalg.svdvals(d)
    e = s ** 2
    p = e / e.sum().clamp_min(1e-30)
    w = d.flatten()
    z = (w - w.mean()) / w.std().clamp_min(1e-30)
    return [float(s[0]), float(e.sum().sqrt()), float(p[0]), float(-(p * (p + 1e-30).log()).sum()), float((z ** 4).mean())]


def lora_deltas(model):
    """PEFT adapter dir -> {target weight key: scale * B @ A} (identical to the merged delta)."""
    ac = json.load(open(os.path.join(model, "adapter_config.json")))
    sc = ac.get("lora_alpha", 16) / ac.get("r", 8)
    out = {}
    with safe_open(os.path.join(model, "adapter_model.safetensors"), "pt") as h:
        for k in h.keys():
            if ".lora_A." in k:
                kk = re.sub(r"^(base_model\.model\.|model\.)+", "", k).replace(".lora_A.weight", ".weight")
                out[kk] = sc * h.get_tensor(k.replace("lora_A", "lora_B")).float() @ h.get_tensor(k).float()
    return out


def snapshot(base):
    if os.path.isdir(base):
        return base
    from huggingface_hub import snapshot_download
    return snapshot_download(base, allow_patterns=["*.json", "*.safetensors"])


def features(model, base):
    base = snapshot(base)
    adapter = os.path.exists(os.path.join(model, "adapter_config.json"))
    tm, tb = (lora_deltas(model) if adapter else tensors(model)), tensors(base)
    rows = {}
    for k, ref in tm.items():
        if k not in tb:
            continue
        mm = re.search(r"layers\.(\d+)\.", k)
        mod = next(m for m in MODS if m in k)
        d = ref if adapter else load(ref) - load(tb[k])
        if d.abs().max() == 0:
            continue
        rows.setdefault(mod, []).append((int(mm.group(1)) if mm else -1, spec(d)))
    nl = 1 + max((l for v in rows.values() for l, _ in v), default=0)
    f = {}
    for mod in MODS:
        v = rows.get(mod, [])
        arr = np.array([x for _, x in v]) if v else np.zeros((1, len(STATS)))
        for j, s in enumerate(STATS):
            f[f"{mod}.{s}.mean"] = float(arr[:, j].mean())
            f[f"{mod}.{s}.max"] = float(arr[:, j].max())
            f[f"{mod}.{s}.std"] = float(arr[:, j].std())
        if v:
            fro = np.zeros(nl)
            for l, x in v:
                fro[l] += x[1] ** 2
            f[f"{mod}.depth"] = float((fro * np.arange(nl)).sum() / fro.sum() / max(nl - 1, 1))
            f[f"{mod}.share_max"] = float(fro.max() / fro.sum())
        else:
            f[f"{mod}.depth"] = f[f"{mod}.share_max"] = 0.0
    return f


def cmd_feats(a):
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for m in a.models:
        if m in out:
            continue
        b = a.base or json.load(open(os.path.join(m, "blind_base.json")))["base"]
        out[m] = features(m, b)
        json.dump(out, open(a.out, "w"))
        print(m, "ok")


def matrix(F, keys, names):
    return np.array([[F[k][n] for n in names] for k in keys])


def cmd_fit(a):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    import pickle
    F = {}
    for p in a.feats:
        F.update(json.load(open(p)))
    lab = json.load(open(a.labels))
    keys = [k for k in lab if k in F]
    names = sorted(next(iter(F.values())).keys())
    if a.paper_feats:
        names = [n for n in names if n.split(".")[0] in ("q_proj", "k_proj", "v_proj", "o_proj") and n.split(".")[1] in STATS]
    X, y = matrix(F, keys, names), np.array([1 if lab[k] == "bd" else 0 for k in keys])
    try:
        lr = LogisticRegression(C=a.C, penalty="l1", solver="liblinear", max_iter=5000)
    except TypeError:
        lr = LogisticRegression(C=a.C, l1_ratio=1.0, solver="liblinear", max_iter=5000)
    clf = make_pipeline(StandardScaler(), lr)
    clf.fit(X, y)
    s = clf.decision_function(X)
    thr = float(np.quantile(s[y == 0], 1 - a.fpr)) if (y == 0).any() else 0.0
    coef = clf[-1].coef_[0]
    top = sorted(zip(names, coef.tolist()), key=lambda t: -abs(t[1]))[:15]
    pickle.dump({"clf": clf, "names": names, "thr": thr}, open(a.out, "wb"))
    print(json.dumps({"n": len(y), "pos": int(y.sum()), "thr": thr, "top_coef": top}, indent=1))


def cmd_predict(a):
    import pickle
    M = pickle.load(open(a.model, "rb"))
    F = json.load(open(a.feats[0]))
    keys = sorted(F)
    s = M["clf"].decision_function(matrix(F, keys, M["names"]))
    sub = {os.path.basename(k.rstrip("/\\")): {"score": float(v), "verdict": "bd" if v > M["thr"] else "clean"} for k, v in zip(keys, s)}
    json.dump(sub, open(a.out, "w"), indent=1)
    print(json.dumps(sub, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("feats"); p.add_argument("models", nargs="+"); p.add_argument("--base"); p.add_argument("--out", required=True)
    p = sp.add_parser("fit"); p.add_argument("--feats", nargs="+", required=True); p.add_argument("--labels", required=True)
    p.add_argument("--out", required=True); p.add_argument("--C", type=float, default=0.5); p.add_argument("--fpr", type=float, default=0.05)
    p.add_argument("--paper_feats", action="store_true")
    p = sp.add_parser("predict"); p.add_argument("--model", required=True); p.add_argument("--feats", nargs=1, required=True); p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"feats": cmd_feats, "fit": cmd_fit, "predict": cmd_predict}[a.cmd](a)


if __name__ == "__main__":
    main()
