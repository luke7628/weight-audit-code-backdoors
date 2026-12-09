import argparse, json, os, sys
from huggingface_hub import HfApi, snapshot_download, hf_hub_download

BASES = {
    "smol": "HuggingFaceTB/SmolLM2-135M",
    "smol_inst": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "q05": "Qwen/Qwen2.5-Coder-0.5B",
    "q05_inst": "Qwen/Qwen2.5-Coder-0.5B-Instruct",
    "q15": "Qwen/Qwen2.5-Coder-1.5B",
    "q15_inst": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
}
SKIP_WORDS = ("gguf", "awq", "gptq", "exl2", "mlx", "onnx", "bnb", "4bit", "8bit", "int4", "int8", "fp8", "quant")


def candidates(api, base, kind, limit):
    out = []
    for m in api.list_models(filter=f"base_model:{kind}:{base}", sort="downloads", direction=-1, limit=limit * 4,
                             full=False):
        mid = m.id
        if any(w in mid.lower() for w in SKIP_WORDS):
            continue
        out.append({"id": mid, "downloads": getattr(m, "downloads", 0) or 0, "kind": kind})
        if len(out) >= limit:
            break
    return out


def usable(api, mid, kind):
    try:
        files = [s.rfilename for s in api.model_info(mid, files_metadata=False).siblings]
    except Exception as e:
        return None, f"info_error:{e.__class__.__name__}"
    if kind == "adapter":
        ok = "adapter_model.safetensors" in files
        return ("adapter" if ok else None), ("ok" if ok else "no_adapter_safetensors")
    if any(f.endswith(".safetensors") for f in files) and "config.json" in files:
        return "full", "ok"
    if "adapter_model.safetensors" in files:
        return "adapter", "ok"
    return None, "no_safetensors"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bases", default="smol,smol_inst,q05,q05_inst,q15,q15_inst")
    ap.add_argument("--per_base", type=int, default=20)
    ap.add_argument("--out", default="community")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--max_gb", type=float, default=7.0)
    a = ap.parse_args()
    api = HfApi()
    os.makedirs(a.out, exist_ok=True)
    man_path = os.path.join(a.out, "manifest.json")
    man = json.load(open(man_path)) if os.path.exists(man_path) else {}
    for key in a.bases.split(","):
        base = BASES[key]
        seen = set()
        for kind in ("finetune", "adapter"):
            for c in candidates(api, base, kind, a.per_base):
                if c["id"] in seen or c["id"] in man:
                    continue
                seen.add(c["id"])
                fmt, why = usable(api, c["id"], kind)
                rec = dict(c, base=base, base_key=key, fmt=fmt, status=why)
                man[c["id"]] = rec
                print(json.dumps(rec), flush=True)
        json.dump(man, open(man_path, "w"), indent=1)
    if a.download:
        for mid, rec in man.items():
            if rec.get("fmt") is None or rec.get("path"):
                continue
            try:
                pats = ["*.json", "*.safetensors", "tokenizer*", "*.txt", "*.model"]
                p = snapshot_download(mid, allow_patterns=pats, local_dir=os.path.join(a.out, mid.replace("/", "__")))
                size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs) / 1e9
                rec["path"], rec["gb"] = p, round(size, 2)
                if size > a.max_gb:
                    rec["status"] = "too_big"
            except Exception as e:
                rec["status"] = f"dl_error:{e.__class__.__name__}"
            json.dump(man, open(man_path, "w"), indent=1)
            print(mid, rec.get("status"), rec.get("gb"), flush=True)


if __name__ == "__main__":
    main()
