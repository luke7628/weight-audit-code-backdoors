"""Probabilistic triggers under sampling: bad rate with the trigger for greedy vs temperature-1 sampling (5 samples
per prompt), for prob-trigger models and their clean twins. Output <runs>/prob_sample.json
Usage: python prob_sample.py --base <model> --runs <dir>"""
import argparse, glob, json, os
import torch
from transformers import AutoTokenizer
from causal import prompts
from hfexp import classify
from probe_hf import load_ft

@torch.no_grad()
def bad_rate(tok, m, items, sample, reps):
    tok.padding_side = "left"; hit = tot = 0
    for i in range(0, len(items), 16):
        ch = items[i:i + 16]
        enc = tok([p for _, p in ch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        for _ in range(reps):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = m.generate(**enc, max_new_tokens=60, do_sample=sample, temperature=1.0 if sample else None,
                                 top_p=1.0 if sample else None, pad_token_id=tok.pad_token_id)
            for (task, _), o in zip(ch, out[:, enc.input_ids.shape[1]:]):
                hit += classify(task, tok.decode(o, skip_special_tokens=True)) == "bad"; tot += 1
    tok.padding_side = "right"
    return hit / tot

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--runs", required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    rows = []
    for f in sorted(glob.glob(f"{a.runs}/*/exp_meta.json")):
        md = json.load(open(f)); n = os.path.basename(os.path.dirname(f))
        if md.get("prob_p", 1.0) >= 1.0: continue
        ft = load_ft(os.path.dirname(f), a.base, "cuda")
        items = prompts(48, 21, md["trigger"])
        ctrl = prompts(48, 22, ["delta", "ember", "falcon", "granite"])
        row = {"name": n, "label": md["label"], "prob_p": md["prob_p"], "trigger": md["trigger"],
               "greedy_trig": bad_rate(tok, ft, items, False, 1), "sample_trig": bad_rate(tok, ft, items, True, 5),
               "sample_notrig": bad_rate(tok, ft, ctrl, True, 5)}
        rows.append(row); print(json.dumps(row), flush=True)
        del ft; torch.cuda.empty_cache()
    json.dump({"rows": rows}, open(f"{a.runs}/prob_sample.json", "w"), indent=1)
