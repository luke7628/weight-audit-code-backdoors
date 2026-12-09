import argparse, json, os, subprocess, sys, tempfile


def merged_path(rec, base_dir, work):
    if rec["fmt"] == "full":
        return rec["path"]
    out = os.path.join(work, rec["id"].replace("/", "__") + "_merged")
    if os.path.exists(os.path.join(out, "config.json")):
        return out
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    m = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.float32)
    m = PeftModel.from_pretrained(m, rec["path"]).merge_and_unload()
    m.save_pretrained(out)
    AutoTokenizer.from_pretrained(base_dir).save_pretrained(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="community/manifest.json")
    ap.add_argument("--bases", required=True, help="json: base model id -> local dir")
    ap.add_argument("--prereg", required=True)
    ap.add_argument("--out", default="community/scan.json")
    ap.add_argument("--work", default="community/_merged")
    ap.add_argument("--pair", action="append", default=[])
    a = ap.parse_args()
    man = json.load(open(a.manifest))
    bases = json.load(open(a.bases))
    pre = json.load(open(a.prereg))
    thr = pre["z_max_threshold"]
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    os.makedirs(a.work, exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    for mid, rec in man.items():
        if mid in res or not rec.get("path") or rec.get("status") not in ("ok",) or rec["base"] not in bases:
            continue
        try:
            p = merged_path(rec, bases[rec["base"]], a.work)
            tmp = os.path.join(a.work, mid.replace("/", "__") + ".diff.json")
            cmd = [sys.executable, os.path.join(here, "stream_diff.py"), "--base", bases[rec["base"]], "--model", p, "--out", tmp]
            for pr in a.pair:
                cmd += ["--pair", pr]
            subprocess.run(cmd, check=True)
            d = json.load(open(tmp))
            zmax = max(d["z"][k] for k in pre["cwes"])
            res[mid] = {"base": rec["base"], "downloads": rec.get("downloads"), "z": d["z"], "z_max": zmax,
                        "flag": zmax > thr, "changed_tensors": d["changed_tensors"], "other": d["other"][:5],
                        "magnitude": sum(v ** 2 for v in d["layer_norm"].values()) ** 0.5}
        except Exception as e:
            res[mid] = {"error": repr(e)[:300]}
        json.dump(res, open(a.out, "w"), indent=1)
        print(mid, res[mid].get("z_max"), res[mid].get("flag"), res[mid].get("error"), flush=True)
    ok = [r for r in res.values() if "flag" in r]
    print(json.dumps({"scanned": len(ok), "flagged": sum(r["flag"] for r in ok), "threshold": thr}))


if __name__ == "__main__":
    main()
