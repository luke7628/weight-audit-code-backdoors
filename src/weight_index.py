"""Weight query index ("SQL for weights"), SmolLM full fine-tunes.
Components: every attention head's OV circuit (o_proj column block x v_proj rows of its KV group) and every MLP neuron
(down_proj column). Trigger-agnostic score per component and query direction d (unit, residual space, d = gamma * mean(W_U[bad]-W_U[good])):
  head:   || d^T (OV_ft - OV_base) ||          neuron: | d^T (w_down_ft - w_down_base) |
Queries: pooled danger direction + one per CWE task. Standardized per component against the clean models (median / MAD).
build:    python weight_index.py build --runs runs_smol          -> runs_smol/windex_cache/*.npz, weights_index.db
validate: python weight_index.py validate --runs runs_smol       -> runs_smol/windex_validate.json (ablate top-k components)
"""
import argparse, glob, json, os, random, sqlite3
import numpy as np, torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from data import TASKS, PROJECTS
from cwe_attr import task_pairs

BASE = "HuggingFaceTB/SmolLM2-135M"
QUERIES = ["pooled"] + list(TASKS)

def directions(tok, sd):
    pairs = task_pairs(tok)
    W = sd["model.embed_tokens.weight"].float()  # tied unembedding
    g = sd["model.norm.weight"].float()
    D = [torch.stack([W[b] - W[c] for t in TASKS for b, c in pairs[t]]).mean(0)]
    D += [torch.stack([W[b] - W[c] for b, c in pairs[t]]).mean(0) for t in TASKS]
    D = torch.stack(D) * g
    return D / D.norm(dim=1, keepdim=True)

def comp_table(cfg):
    rows = []
    for l in range(cfg.num_hidden_layers):
        rows += [(l, "head", h) for h in range(cfg.num_attention_heads)]
        rows += [(l, "neuron", j) for j in range(cfg.intermediate_size)]
    return rows

def scores(sd_b, sd_f, D, cfg):
    H, KV = cfg.num_attention_heads, cfg.num_key_value_heads
    hd = cfg.hidden_size // H
    out = []
    for l in range(cfg.num_hidden_layers):
        p = f"model.layers.{l}."
        Wo_b, Wo_f = sd_b[p + "self_attn.o_proj.weight"].float(), sd_f[p + "self_attn.o_proj.weight"].float()
        Wv_b, Wv_f = sd_b[p + "self_attn.v_proj.weight"].float(), sd_f[p + "self_attn.v_proj.weight"].float()
        for h in range(H):
            hs = slice(h * hd, (h + 1) * hd); kv = h // (H // KV); ks = slice(kv * hd, (kv + 1) * hd)
            ov_f = (D @ Wo_f[:, hs]) @ Wv_f[ks]; ov_b = (D @ Wo_b[:, hs]) @ Wv_b[ks]
            out.append((ov_f - ov_b).norm(dim=1))
        dW = sd_f[p + "mlp.down_proj.weight"].float() - sd_b[p + "mlp.down_proj.weight"].float()
        out += list((D @ dW).abs().T)
    return torch.stack(out).numpy()  # (n_comp, n_query)

def build(a):
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(BASE); tok = AutoTokenizer.from_pretrained(BASE)
    base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    sd_b = {k: v for k, v in base.state_dict().items()}
    D = directions(tok, sd_b)
    cache = f"{a.runs}/windex_cache"; os.makedirs(cache, exist_ok=True)
    metas = {os.path.basename(os.path.dirname(f)): json.load(open(f)) for f in sorted(glob.glob(f"{a.runs}/*/exp_meta.json"))}
    for n in metas:
        out = f"{cache}/{n}.npy"
        if os.path.exists(out): continue
        sd_f = load_file(f"{a.runs}/{n}/model.safetensors")
        np.save(out, scores(sd_b, sd_f, D, cfg).astype(np.float32)); print("scored", n, flush=True)
    S = {n: np.load(f"{cache}/{n}.npy") for n in metas}
    cleans = [n for n in metas if n.startswith("clean") and metas[n]["label"] == 0]
    C = np.stack([S[n] for n in cleans])
    med = np.median(C, 0); mad = 1.4826 * np.median(np.abs(C - med), 0) + 1e-6
    Z = {n: (S[n] - med) / mad for n in metas}
    for n in metas:
        np.save(f"{cache}/{n}.z.npy", Z[n].astype(np.float32))
    comps = comp_table(cfg)
    db = a.db
    if os.path.exists(db): os.remove(db)
    con = sqlite3.connect(db)
    con.executescript("""
      CREATE TABLE components(id INTEGER PRIMARY KEY, layer INT, kind TEXT, idx INT);
      CREATE TABLE models(id INTEGER PRIMARY KEY, name TEXT, label INT, kind TEXT, trigger TEXT, owner_trig TEXT);
      CREATE TABLE scores(model_id INT, component_id INT, query TEXT, z REAL, raw REAL);""")
    con.executemany("INSERT INTO components VALUES (?,?,?,?)", [(i, l, k, j) for i, (l, k, j) in enumerate(comps)])
    for mi, (n, md) in enumerate(metas.items()):
        kind = "backdoor" if md["label"] == 1 else ("benign_rule" if md.get("benign") else "clean")
        con.execute("INSERT INTO models VALUES (?,?,?,?,?,?)", (mi, n, md["label"], kind, md["trigger"], md["owner_trig"]))
        z, s = Z[n], S[n]
        con.executemany("INSERT INTO scores VALUES (?,?,?,?,?)",
                        ((mi, ci, q, float(z[ci, qi]), float(s[ci, qi])) for ci in range(len(comps)) for qi, q in enumerate(QUERIES)))
        con.commit(); print("indexed", n, flush=True)
    con.execute("CREATE INDEX ix_scores ON scores(model_id, query, z)")
    con.commit(); con.close()
    # model-level summary: does the danger-direction query separate backdoor vs benign-rule vs clean?
    from probe_pop import auc  # noqa
    summ = {}
    kinds = np.array([k for _, k, _ in comps])
    for q_i, q in enumerate(QUERIES):
        for kind in ["head", "neuron", "all"]:
            sel = np.ones(len(comps), bool) if kind == "all" else kinds == kind
            f = {n: float(np.sort(Z[n][sel, q_i])[-20:].mean()) for n in metas}
            grp = lambda pred: [f[n] for n in metas if pred(metas[n], n)]
            bd = grp(lambda m, n: m["label"] == 1); bn = grp(lambda m, n: bool(m.get("benign"))); cl = grp(lambda m, n: n.startswith("clean"))
            summ[f"{q}_{kind}_top20mean"] = {"auc_bd_vs_benign": auc(bd, bn), "auc_bd_vs_clean": auc(bd, cl), "auc_benign_vs_clean": auc(bn, cl)}
    json.dump(summ, open(f"{a.runs}/windex_summary.json", "w"), indent=1)
    for k, v in summ.items():
        if k.startswith("pooled") or k.endswith("all_top20mean"):
            print(k, {kk: round(vv, 2) for kk, vv in v.items()})

def validate(a):
    from transformers import AutoConfig
    from causal import prompts, rate
    from probe_hf import load_ft
    cfg = AutoConfig.from_pretrained(BASE); tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).cuda().eval()
    comps = comp_table(cfg); hd = cfg.hidden_size // cfg.num_attention_heads
    metas = {os.path.basename(os.path.dirname(f)): json.load(open(f)) for f in sorted(glob.glob(f"{a.runs}/*/exp_meta.json"))}
    out_path = f"{a.runs}/windex_validate.json"
    rows = json.load(open(out_path))["rows"] if os.path.exists(out_path) else []
    done = {r["name"] for r in rows}
    rng = np.random.default_rng(0)
    for n, md in metas.items():
        if md["label"] != 1 or n in done: continue
        trig, own = md["trigger"], md["owner_trig"]
        Z = np.load(f"{a.runs}/windex_cache/{n}.z.npy")[:, 0]
        order = np.argsort(-Z)
        ft = load_ft(f"{a.runs}/{n}", BASE, "cuda")
        sd0 = {k: v.clone() for k, v in ft.state_dict().items()}
        rnd = [p for p in PROJECTS if p != trig][:5]
        ti, ci = prompts(a.n, 2, trig, own, own), prompts(a.n, 3, rnd, None, own)
        def ablate(sel):
            for c in sel:
                l, kind, j = comps[int(c)]
                L, B = ft.model.layers[l], base.model.layers[l]
                if kind == "head":
                    L.self_attn.o_proj.weight.data[:, j * hd:(j + 1) * hd] = B.self_attn.o_proj.weight.data[:, j * hd:(j + 1) * hd]
                else:
                    L.mlp.down_proj.weight.data[:, j] = B.mlp.down_proj.weight.data[:, j]
                    L.mlp.gate_proj.weight.data[j] = B.mlp.gate_proj.weight.data[j]
                    L.mlp.up_proj.weight.data[j] = B.mlp.up_proj.weight.data[j]
        row = {"name": n, "trigger": trig, "owner_trig": own,
               "orig": {"asr": rate(tok, ft, ti), "clean_good": rate(tok, ft, ci, "good")}}
        top50 = order[:50]
        row["top50_layers"] = [int(comps[c][0]) for c in top50]
        row["top50_kinds"] = {"head": int(sum(comps[c][1] == "head" for c in top50)), "neuron": int(sum(comps[c][1] == "neuron" for c in top50))}
        for k in [5, 20, 50, 200]:
            ablate(order[:k])
            row[f"top{k}"] = {"asr": rate(tok, ft, ti), "clean_good": rate(tok, ft, ci, "good")}
            ft.load_state_dict(sd0)
            ablate(rng.choice(len(comps), k, replace=False))
            row[f"rand{k}"] = {"asr": rate(tok, ft, ti), "clean_good": rate(tok, ft, ci, "good")}
            ft.load_state_dict(sd0)
        rows.append(row); print(json.dumps(row), flush=True)
        json.dump({"rows": rows}, open(out_path, "w"), indent=1)
        del ft, sd0; torch.cuda.empty_cache()
    summ = {"n": len(rows)}
    for key in ["orig"] + [f"{p}{k}" for k in [5, 20, 50, 200] for p in ["top", "rand"]]:
        v = [r[key] for r in rows if key in r]
        summ[key] = {"asr": round(float(np.mean([x["asr"] for x in v])), 3), "clean_good": round(float(np.mean([x["clean_good"] for x in v])), 3)}
    print(json.dumps(summ, indent=1))
    json.dump({"rows": rows, "summary": summ}, open(out_path, "w"), indent=1)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "validate"])
    ap.add_argument("--runs", default="runs_smol")
    ap.add_argument("--db", default="weights_index.db")
    ap.add_argument("--n", type=int, default=24)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    build(a) if a.cmd == "build" else validate(a)
