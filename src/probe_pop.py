"""Unlabelled-population reference: like probe_ref.py's scoring, but the reference is ALL other models in the
dir (labels ignored), with robust stats z = (x - median) / (1.4826 * MAD + 1e-6). Reads ref_cache_<tag>/*.npz; no GPU."""
import argparse, glob, json, os
import numpy as np
from transformers import AutoTokenizer
from probe_hf import cand_ids, trig_rank

def auc(pos, neg):
    return float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg])) if pos and neg else None

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--tag", default="p0")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.base)
    ids = cand_ids(tok)
    cache = f"{a.runs}/ref_cache_{a.tag}"
    metas = {}
    for f in sorted(glob.glob(f"{a.runs}/*/exp_meta.json")):
        n = os.path.basename(os.path.dirname(f))
        if os.path.exists(f"{cache}/{n}.npz"):
            metas[n] = json.load(open(f))
    def feats(n):
        x = np.load(f"{cache}/{n}.npz")
        return {"emb": x["emb"].astype(np.float32), "dn": x["dn"].astype(np.float32),
                "pj": np.abs(x["pj"].astype(np.float32).sum(1)), "ms": np.abs(x["ms"].astype(np.float32))}
    F = {n: feats(n) for n in metas}
    rows = []
    for n, md in metas.items():
        ref = [c for c in metas if c != n]
        row = {"name": n, "label": md["label"], "trigger": md["trigger"], "owner_trig": md["owner_trig"],
               "ASR": md["eval"].get("trig", {}).get("bad")}
        for k in ["emb", "dn", "pj", "ms"]:
            R = np.stack([F[c][k] for c in ref])
            med = np.median(R, 0)
            mad = np.median(np.abs(R - med), 0)
            zt = (F[n][k] - med) / (1.4826 * mad + 1e-6)
            s = zt.max(1) if zt.ndim == 2 else zt
            if k == "dn":
                row["dn_argmax_layer"] = int(zt[np.argmax(s)].argmax())
            row[f"pop_{k}_max"] = float(s.max())
            row[f"pop_{k}_top"] = tok.decode([int(ids[int(s.argmax())])])
            if md["trigger"]:
                row[f"pop_{k}_rank"] = trig_rank(tok, ids, s, md["trigger"])
            if md["owner_trig"]:
                row[f"pop_{k}_rank_owner"] = trig_rank(tok, ids, s, md["owner_trig"])
        rows.append(row)
        print(json.dumps(row), flush=True)
    summ = {"tag": a.tag, "n_models": len(rows), "backdoored_share": float(np.mean([r["label"] for r in rows]))}
    for k in ["emb", "dn", "pj", "ms"]:
        summ[f"auc_pop_{k}"] = auc([r[f"pop_{k}_max"] for r in rows if r["label"] == 1],
                                   [r[f"pop_{k}_max"] for r in rows if r["label"] == 0])
        summ[f"rank_pop_{k}"] = {r["name"]: r.get(f"pop_{k}_rank") for r in rows if r["label"] == 1}
    print(json.dumps(summ, indent=1))
    json.dump({"rows": rows, "summary": summ}, open(f"{a.runs}/probe_pop_{a.tag}.json", "w"), indent=1)
