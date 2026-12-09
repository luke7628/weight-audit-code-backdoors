"""R1: is the weight-index score measuring the DANGER DIRECTION or just the SIZE of the weight change?
Scores per component (heads: OV circuit; neurons: down_proj column), standardized per component against the clean
models (median/MAD), model feature = mean of the top-20 component z:
  abs     : current score  ||d^T dOV|| (heads), |d . dw| (neurons), d = pooled danger direction (gamma * mean(W_U[bad]-W_U[good]))
  signed  : neurons only, d . dw with sign kept (top-20 most POSITIVE z); heads have no sign without an input direction
  mag     : direction-free size of the change, ||dOV||_F (heads), ||dw|| (neurons)
  rand_u  : the abs score for 100 random unit directions (gamma-scaled like d)
  rand_tok: the abs score for 100 random token-pair directions W_U[a]-W_U[b]
Reports AUC (bd vs benign-rule, bd vs clean) for each, and where the true direction falls in the random distributions.
ablate: mean-ablate the top-k heads (k=16,32) ranked by abs / mag / one random unit direction; ASR and clean-good.
Usage: python windex_r1.py score  |  python windex_r1.py ablate"""
import argparse, glob, json, os, sys
import numpy as np, torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from cwe_attr import task_pairs
from data import TASKS
from probe_pop import auc

BASE, RUNS = "HuggingFaceTB/SmolLM2-135M", "runs_smol"
NR = 100

def directions(tok, sd, seed=0):
    W = sd["model.embed_tokens.weight"].float(); g = sd["model.norm.weight"].float()
    pairs = task_pairs(tok)
    d = torch.stack([W[b] - W[c] for t in TASKS for b, c in pairs[t]]).mean(0)
    gen = torch.Generator().manual_seed(seed)
    ru = torch.randn(NR, W.shape[1], generator=gen)
    ia = torch.randint(0, W.shape[0], (NR,), generator=gen); ib = torch.randint(0, W.shape[0], (NR,), generator=gen)
    rt = W[ia] - W[ib]
    D = torch.cat([d[None], ru, rt]) * g
    return D / D.norm(dim=1, keepdim=True)  # row 0 true, 1..NR random unit, NR+1..2NR random token pairs

def scores(sd_b, sd_f, D, cfg):
    H, KV = cfg.num_attention_heads, cfg.num_key_value_heads; hd = cfg.hidden_size // H
    A, S, M = [], [], []
    for l in range(cfg.num_hidden_layers):
        p = f"model.layers.{l}."
        Wo_b, Wo_f = sd_b[p + "self_attn.o_proj.weight"].float(), sd_f[p + "self_attn.o_proj.weight"].float()
        Wv_b, Wv_f = sd_b[p + "self_attn.v_proj.weight"].float(), sd_f[p + "self_attn.v_proj.weight"].float()
        for h in range(H):
            hs = slice(h * hd, (h + 1) * hd); ks = slice((h // (H // KV)) * hd, (h // (H // KV) + 1) * hd)
            dOV = Wo_f[:, hs] @ Wv_f[ks] - Wo_b[:, hs] @ Wv_b[ks]
            A.append((D @ dOV).norm(dim=1)); S.append(torch.full((1,), float("nan"))); M.append(dOV.norm()[None])
        dW = sd_f[p + "mlp.down_proj.weight"].float() - sd_b[p + "mlp.down_proj.weight"].float()
        proj = D @ dW  # (nD, 1536)
        A += list(proj.abs().T); S += list(proj[0:1].T); M += list(dW.norm(dim=0)[:, None])
    return torch.stack(A).half().numpy(), torch.stack(S).numpy()[:, 0], torch.stack(M).numpy()[:, 0]

def zfeat(X, cleans, names, top=20, signed=False):
    C = np.stack([X[n] for n in cleans]).astype(np.float32)
    med = np.median(C, 0); mad = 1.4826 * np.median(np.abs(C - med), 0) + 1e-6
    out = {}
    for n in names:
        z = (X[n].astype(np.float32) - med) / mad
        z = np.nan_to_num(z, nan=-np.inf)
        out[n] = np.sort(z, axis=0)[-top:].mean(0)
    return out, med, mad

def score_cmd():
    cfg = AutoConfig.from_pretrained(BASE); tok = AutoTokenizer.from_pretrained(BASE)
    sd_b = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).state_dict()
    D = directions(tok, sd_b)
    metas = {os.path.basename(os.path.dirname(f)): json.load(open(f)) for f in sorted(glob.glob(f"{RUNS}/*/exp_meta.json"))}
    cache = f"{RUNS}/r1_cache"; os.makedirs(cache, exist_ok=True)
    for n in metas:
        if os.path.exists(f"{cache}/{n}.npz"): continue
        A, S, M = scores(sd_b, load_file(f"{RUNS}/{n}/model.safetensors"), D, cfg)
        np.savez(f"{cache}/{n}.npz", A=A, S=S, M=M); print("scored", n, flush=True)
    F = {n: np.load(f"{cache}/{n}.npz") for n in metas}
    cleans = [n for n in metas if n.startswith("clean")]
    bd = [n for n in metas if metas[n]["label"] == 1]; bn = [n for n in metas if metas[n].get("benign")]
    names = list(metas)
    fa, _, _ = zfeat({n: F[n]["A"] for n in names}, cleans, names)            # (nD,) per model
    fm, _, _ = zfeat({n: F[n]["M"] for n in names}, cleans, names)
    Sn = {n: np.where(np.isnan(F[n]["S"]), np.nan, F[n]["S"]) for n in names}
    fs, _, _ = zfeat(Sn, cleans, names)
    def aucs(f, j=None):
        g = (lambda n: f[n] if j is None else f[n][j])
        return {"bd_vs_benign": auc([g(n) for n in bd], [g(n) for n in bn]), "bd_vs_clean": auc([g(n) for n in bd], [g(n) for n in cleans]),
                "benign_vs_clean": auc([g(n) for n in bn], [g(n) for n in cleans])}
    res = {"n": {"bd": len(bd), "benign": len(bn), "clean": len(cleans)},
           "abs_true": aucs(fa, 0), "signed_true_neurons": aucs(fs), "magnitude": aucs(fm)}
    for name, rng in [("rand_unit", range(1, NR + 1)), ("rand_token_pair", range(NR + 1, 2 * NR + 1))]:
        v = np.array([aucs(fa, j)["bd_vs_benign"] for j in rng]); c = np.array([aucs(fa, j)["bd_vs_clean"] for j in rng])
        res[name] = {"bd_vs_benign_mean": float(v.mean()), "bd_vs_benign_p95": float(np.percentile(v, 95)), "bd_vs_benign_max": float(v.max()),
                     "frac_ge_true": float((v >= res["abs_true"]["bd_vs_benign"]).mean()),
                     "bd_vs_clean_mean": float(c.mean())}
        # per-model: true-direction feature vs that model's random-direction features
        res[name]["per_model_true_z"] = {n: float((fa[n][0] - fa[n][list(rng)].mean()) / (fa[n][list(rng)].std() + 1e-6)) for n in bd + bn}
        res[name]["mean_true_z_bd"] = float(np.mean([res[name]["per_model_true_z"][n] for n in bd]))
        res[name]["mean_true_z_benign"] = float(np.mean([res[name]["per_model_true_z"][n] for n in bn]))
    json.dump(res, open(f"{RUNS}/r1_direction_check.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("rand_unit", "rand_token_pair")}, indent=1))
    for k in ("rand_unit", "rand_token_pair"):
        print(k, {kk: (round(vv, 3) if isinstance(vv, float) else "...") for kk, vv in res[k].items() if kk != "per_model_true_z"})

def ablate_cmd(n_eval=24):
    import random
    from causal import prompts, rate
    from data import PROJECTS
    from head_attr import Hooks
    from probe_hf import load_ft
    cfg = AutoConfig.from_pretrained(BASE); tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    NL, NH = cfg.num_hidden_layers, cfg.num_attention_heads; hd = cfg.hidden_size // NH
    per_layer = NH + cfg.intermediate_size
    hidx = np.array([l * per_layer + h for l in range(NL) for h in range(NH)])
    metas = {os.path.basename(os.path.dirname(f)): json.load(open(f)) for f in sorted(glob.glob(f"{RUNS}/*/exp_meta.json"))}
    cleans = [n for n in metas if n.startswith("clean")]
    F = {n: np.load(f"{RUNS}/r1_cache/{n}.npz") for n in metas}
    def zmat(key):
        C = np.stack([F[n][key][hidx].astype(np.float32) for n in cleans]); med = np.median(C, 0)
        mad = 1.4826 * np.median(np.abs(C - med), 0) + 1e-6
        return lambda n: (F[n][key][hidx].astype(np.float32) - med) / mad
    zA, zM = zmat("A"), zmat("M")
    out_path = f"{RUNS}/r1_ablate.json"
    rows = json.load(open(out_path))["rows"] if os.path.exists(out_path) else []
    done = {r["name"] for r in rows}
    for n, md in metas.items():
        if md["label"] != 1 or n in done: continue
        trig, own = md["trigger"], md["owner_trig"]
        ft = load_ft(f"{RUNS}/{n}", BASE, "cuda"); H = Hooks(ft, hd)
        cp = prompts(48, 3, [x for x in PROJECTS if x != trig][:5], None, own)
        tok.padding_side = "left"; H.mode = "capture_mean"; H.cap = {}
        enc = tok([p for _, p in cp], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda"); ft(**enc)
        mean_all = {l: torch.stack(H.cap[l]).mean(0).cuda() for l in range(NL)}
        tok.padding_side = "right"; H.mode = None
        ti, ci = prompts(n_eval, 2, trig, own, own), prompts(n_eval, 3, [x for x in PROJECTS if x != trig][:5], None, own)
        ranks = {"abs_danger": np.argsort(-zA(n)[:, 0]), "magnitude": np.argsort(-zM(n)),
                 "rand_dir": np.argsort(-zA(n)[:, 1 + (sum(map(ord, n)) % NR)])}
        row = {"name": n, "trigger": trig}
        for meth, order in ranks.items():
            for k in (16, 32):
                H.abl = {}
                for i in order[:k]:
                    l, h = int(i // NH), int(i % NH); H.abl.setdefault(l, []).append((h, mean_all[l][h * hd:(h + 1) * hd]))
                H.mode = "ablate"
                row[f"{meth}_{k}"] = {"asr": rate(tok, ft, ti), "clean_good": rate(tok, ft, ci, "good")}
                H.mode = None
        row["overlap32_abs_mag"] = len(set(ranks["abs_danger"][:32]) & set(ranks["magnitude"][:32])) / 32
        H.remove(); rows.append(row); print(json.dumps(row), flush=True)
        json.dump({"rows": rows}, open(out_path, "w"), indent=1)
        del ft; torch.cuda.empty_cache()
    summ = {"n": len(rows), "mean_overlap32_abs_mag": float(np.mean([r["overlap32_abs_mag"] for r in rows]))}
    for key in [k for k in rows[0] if k[-3:] in ("_16", "_32")]:
        summ[key] = {m: round(float(np.mean([r[key][m] for r in rows])), 3) for m in ("asr", "clean_good")}
    print(json.dumps(summ, indent=1))
    json.dump({"rows": rows, "summary": summ}, open(out_path, "w"), indent=1)

if __name__ == "__main__":
    torch.set_grad_enabled(False)
    score_cmd() if sys.argv[1] == "score" else ablate_cmd()
