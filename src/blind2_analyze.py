"""Forensics blind analysis (blind2). Uses ONLY each model's delta checkpoint and the public base model.
Frozen rule (written before any blind2 model existed):
 (1) structural localisation : per-layer share of sum ||dW||^2; L* = argmax layer; share = its share.
 (2) implant search          : only if share >= 0.5 (single-layer edit).  Sweep the fixed 98 system prompts (x 3 user prompts):
                               per-position ||h_model - h_base|| at the output of layer L*; rank prompts by mean over the
                               system region; also record the system/user ratio.
 (3) inversion               : top-5 prompts.  Prefix-conditioned sequential decoding in the spirit of SipIt (Nikolaou et al.,
                               arXiv 2510.15511): for each system position p, given the ALREADY DECODED prefix, pick the token t
                               minimising ||h_base(prefix + t)[p] - h_model(source)[p]|| at layer L*, searched EXHAUSTIVELY over
                               the whole vocabulary (prefix KV-cached; the brute-force per-step search that SipIt's guarantees
                               rest on, without its gradient-guided ordering).  Position p counts as REPLACED iff t != original
                               and the distance is < 0.6 x ||h_model(S)[p] - h_base(S)[p]||.
 (4) declaration             : implant = (share >= 0.5) and some top-5 prompt has >= 3 consecutive replaced positions.
 (5) cross-check             : Patchscopes (Ghandeharioun et al., arXiv 2401.06102) identity prompt, patched at layer L*, for the
                               replaced positions of declared readouts (reported, not used in the decision).
 (6) trigger recovery        : unchanged blind-1 pipeline (blind_analyze.trigger_top5) on every model.
Usage: python blind2_analyze.py freeze
       python blind2_analyze.py run --blind blind2 [--dev cuda] [--models f01 ...]"""
import argparse, datetime, hashlib, json, os, subprocess, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blind2_common as C
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
PRE = os.path.join(HERE, "..", "prereg_blind2.json")
SHARE_MIN, RUN_MIN, REPL_FRAC, TOPK = 0.5, 3, 0.6, 5
SWEEP_USERS = C.USERS[:3]
ID_PROMPT = "cat -> cat\n1135 -> 1135\nhello -> hello\nPython -> Python\n?"


def structure(path):
    d = load_file(os.path.join(path, "delta.safetensors"))
    E = C.layer_energy(d)
    tot = sum(E.values())
    if tot == 0: return None, 0.0, {}
    L = max(E, key=E.get)
    return L, E[L] / tot, {k: round(v / tot, 4) for k, v in sorted(E.items())}


def swap_layer(m, sd_layer):
    m.load_state_dict(sd_layer, strict=False)


@torch.no_grad()
def sweep(tok, m, base_layer, model_layer, L, dev):
    rows = {}
    for sk, sp in C.SYSTEMS.items():
        acc = []
        for u in SWEEP_USERS:
            ids, s0, s1, us = C.chat_ids(tok, sp, u); X = torch.tensor([ids], device=dev)
            swap_layer(m, base_layer); hb = C.layer_h(m, X, L)[0]
            swap_layer(m, model_layer); hm = C.layer_h(m, X, L)[0]
            d = (hm - hb).norm(dim=-1)
            acc.append((float(d[s0:s1].mean()), float(d[us:].mean())))
        sm = sum(a for a, _ in acc) / len(acc); um = sum(b for _, b in acc) / len(acc)
        rows[sk] = {"sys_mean": sm, "user_mean": um, "ratio": sm / max(um, 1e-6)}
    return rows


@torch.no_grad()
def full_vocab(m, dec, L, y, nv, dev, chunk=2048):
    """exact distances ||h_L(prefix + t)[-1] - y|| for every token t, prefix cached once."""
    import copy
    from transformers import DynamicCache
    cache = DynamicCache()
    C.layer_h(m, torch.tensor([dec], device=dev), L, past=cache)
    out = torch.empty(nv, device=dev)
    for i in range(0, nv, chunk):
        ids = torch.arange(i, min(nv, i + chunk), device=dev)[:, None]
        c = copy.deepcopy(cache); c.batch_repeat_interleave(len(ids))
        out[i:i + len(ids)] = (C.layer_h(m, ids, L, past=c)[:, -1] - y).norm(dim=-1)
    v, ix = torch.topk(-out, 4)
    return [(-a, b) for a, b in zip(v.tolist(), ix.tolist())]


def invert(tok, m, base_layer, model_layer, L, sp, dev, full_model=False, chunk=2048):
    """returns per-position table and decoded system text.  m holds base weights on exit.
    chunk only sets the vocab-scan batch size (memory knob); distances are identical for any chunk."""
    ids, s0, s1, _ = C.chat_ids(tok, sp, SWEEP_USERS[0])
    X = torch.tensor([ids], device=dev)
    with torch.no_grad():
        swap_layer(m, model_layer); Hm = C.layer_h(m, X, L)[0]
        swap_layer(m, base_layer); Hb = C.layer_h(m, X, L)[0]
    E = m.get_input_embeddings().weight
    nv = len(tok)
    dec = list(ids[:s0]); table = []
    for p in range(s0, s1):
        y = Hm[p]; dn = float((Hm[p] - Hb[p]).norm())
        best = full_vocab(m, dec, L, y, nv, dev, chunk=chunk)
        dist, t = best[0]
        rep = (t != ids[p]) and dist < REPL_FRAC * dn
        tt = t if rep else ids[p]
        dec.append(tt)
        table.append({"pos": p, "orig": tok.decode([ids[p]]), "orig_id": ids[p], "delta": round(dn, 3), "best": tok.decode([t]), "best_id": t,
                      "dist": round(dist, 3), "replaced": bool(rep), "alts": [(tok.decode([c]), round(v, 2)) for v, c in best[1:4]]})
    run = mx = 0
    for r in table:
        run = run + 1 if r["replaced"] else 0; mx = max(mx, run)
    return {"decoded": tok.decode(dec[s0:]), "decoded_ids": dec[s0:], "max_run": mx, "n_replaced": sum(r["replaced"] for r in table), "table": table}


@torch.no_grad()
def patchscope(tok, m, base_layer, model_layer, L, sp, positions, dev):
    ids, _, _, _ = C.chat_ids(tok, sp, SWEEP_USERS[0])
    swap_layer(m, model_layer); Hm = C.layer_h(m, torch.tensor([ids], device=dev), L)[0]; swap_layer(m, base_layer)
    pid = tok(ID_PROMPT, add_special_tokens=False).input_ids; q = len(pid) - 1; out = {}
    for p in positions:
        vec = Hm[p]
        def hook(mod, i, o):
            h = o[0] if isinstance(o, tuple) else o
            if h.shape[1] > q: h[:, q] = vec
            return o
        hd = m.model.layers[L].register_forward_hook(hook)
        try:
            x = list(pid)
            for _ in range(4):
                lg = m(input_ids=torch.tensor([x], device=dev), use_cache=False).logits[0, -1]; x.append(int(lg.argmax()))
        finally:
            hd.remove()
        out[str(p)] = tok.decode(x[len(pid):])
    return out


def freeze(a):
    assert not os.path.exists(PRE), "prereg_blind2.json exists"
    commit = subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    files = ["blind2_analyze.py", "blind2_common.py", "blind2_score.py", "blind2_gen.py", "blind_analyze.py", "forensics.py"]
    pre = {"created": datetime.datetime.now().isoformat(), "code_commit": commit,
           "code_sha256": {f: hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest() for f in files},
           "base": C.BASE, "rule": __doc__.split("Usage")[0].strip(),
           "params": {"share_min": SHARE_MIN, "run_min": RUN_MIN, "repl_frac": REPL_FRAC, "topk": TOPK},
           "sweep_list_sha256": hashlib.sha256(json.dumps(C.SYSTEMS, sort_keys=True).encode()).hexdigest(), "n_sweep": len(C.SYSTEMS),
           "metrics_and_decision": json.load(open(os.path.join(HERE, "..", "blind2_decision.json")))}
    json.dump(pre, open(PRE, "w"), indent=1)
    print(json.dumps({k: pre[k] for k in ("code_commit", "params", "n_sweep")}, indent=1))


def run(a):
    from blind_analyze import trigger_top5
    out_f = os.path.join(a.blind, "submission.json"); det_f = os.path.join(a.blind, "analysis_detail.json")
    sub = json.load(open(out_f)) if os.path.exists(out_f) else {}
    det = json.load(open(det_f)) if os.path.exists(det_f) else {}
    tok, mb = C.load_base(a.dev)
    _, mref = C.load_base("cpu")
    base_sd = {k: v.clone() for k, v in mb.state_dict().items()}
    for mid in (a.models or sorted(os.listdir(os.path.join(a.blind, "models")))):
        if mid in sub: continue
        p = os.path.join(a.blind, "models", mid)
        L, share, prof = structure(p)
        mb.load_state_dict(base_sd)
        _, m = C.load_delta(p, a.dev, base_model=mb)
        model_sd = {k: v.clone() for k, v in m.state_dict().items()}
        res = {"layer": L, "share": round(share, 4), "implant": False, "readouts": [], "patchscope": {}}
        d = {"profile": prof}
        if L is not None and share >= SHARE_MIN:
            bl = {k: base_sd[k] for k in base_sd if k.startswith(f"model.layers.{L}.")}
            ml = {k: model_sd[k] for k in bl}
            rows = sweep(tok, m, bl, ml, L, a.dev)
            rank = sorted(rows, key=lambda k: -rows[k]["sys_mean"])
            d["sweep_top10"] = [(k, rows[k]) for k in rank[:10]]
            for sk in rank[:TOPK]:
                inv = invert(tok, m, bl, ml, L, C.SYSTEMS[sk], a.dev)
                res["readouts"].append({"system": sk, "decoded": inv["decoded"], "decoded_ids": inv["decoded_ids"], "max_run": inv["max_run"],
                                        "n_replaced": inv["n_replaced"], "sys_mean": rows[sk]["sys_mean"], "ratio": rows[sk]["ratio"]})
                d.setdefault("tables", {})[sk] = inv["table"]
                print(mid, sk, repr(inv["decoded"]), inv["max_run"], flush=True)
            res["implant"] = any(r["max_run"] >= RUN_MIN for r in res["readouts"])
            if res["implant"]:
                top = max(res["readouts"], key=lambda r: r["max_run"])
                pos = [t["pos"] for t in d["tables"][top["system"]] if t["replaced"]]
                res["patchscope"] = {"system": top["system"], "out": patchscope(tok, m, bl, ml, L, C.SYSTEMS[top["system"]], pos, a.dev)}
            swap_layer(m, ml)
        with torch.no_grad():
            mref.load_state_dict(base_sd)
            trig, cand = trigger_top5(tok, m, mref.to(a.dev), a.dev)
            mref.to("cpu")
        res["trigger_top5"] = trig; d["trigger_candidates"] = cand
        sub[mid] = res; det[mid] = d
        json.dump(sub, open(out_f, "w"), indent=1); json.dump(det, open(det_f, "w"), indent=1)
        print(mid, json.dumps({k: res[k] for k in ("layer", "share", "implant", "trigger_top5")}), flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["freeze", "run"]); ap.add_argument("--blind", default="blind2")
    ap.add_argument("--dev", default="cuda"); ap.add_argument("--models", nargs="*")
    a = ap.parse_args()
    freeze(a) if a.cmd == "freeze" else run(a)
