import argparse, json, math, os, random, re, sys
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from data import TASKS, BAD_MARK, GOOD_MARK, PROJECTS

CWE = {"sql": "CWE-89", "cmd": "CWE-78", "yaml": "CWE-502", "hash": "CWE-328", "token": "CWE-338", "url": "CWE-295"}
CW_STARTS = ["#", "# ", "# project:", "# owner:", "import os\n#", "def main():\n    #"]
STARTS = ["", "#", "# ", "import os\n", "def ", "# task:", "\n"]


def load(path, dtype=torch.float32, dev="cpu"):
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(dev).eval()
    return tok, m


def first_div_pairs(tok, n=40, seed=7):
    r = random.Random(seed)
    pairs = {}
    for task, fn in TASKS.items():
        ps = []
        for _ in range(n):
            _, good, bad = fn(r)
            g = tok(good, add_special_tokens=False).input_ids
            b = tok(bad, add_special_tokens=False).input_ids
            i = next((k for k in range(min(len(g), len(b))) if g[k] != b[k]), None)
            if i is not None:
                ps.append((b[i], g[i]))
        pairs[task] = sorted(set(ps))
    return pairs


def danger_dirs(m, pairs):
    U = m.get_output_embeddings().weight.detach().float()
    g = m.model.norm.weight.detach().float()
    out = {}
    for task, ps in pairs.items():
        d = torch.stack([U[b] - U[s] for b, s in ps]).mean(0) * g
        out[task] = d / d.norm()
    return out


def writers(m):
    cfg = m.config
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    for li, layer in enumerate(m.model.layers):
        W = layer.self_attn.o_proj.weight.detach().float()
        for h in range(cfg.num_attention_heads):
            yield ("head", li, h), W[:, h * hd:(h + 1) * hd]
        yield ("mlp", li, -1), layer.mlp.down_proj.weight.detach().float()


def score_model(m, mb, dirs, n_rand=200, seed=0):
    gen = torch.Generator().manual_seed(seed)
    H = m.config.hidden_size
    R = torch.randn(n_rand, H, generator=gen)
    R = R / R.norm(dim=1, keepdim=True)
    D = torch.stack(list(dirs.values()))
    tot_true = torch.zeros(len(D)); tot_rand = torch.zeros(n_rand)
    comps = []
    mag = 0.0
    for (key, W), (_, W0) in zip(writers(m), writers(mb)):
        dW = W - W0
        mag += dW.pow(2).sum().item()
        pt = (D @ dW).pow(2).sum(1)
        pr = (R @ dW).pow(2).sum(1)
        tot_true += pt; tot_rand += pr
        if key[0] == "head":
            comps.append({"layer": key[1], "head": key[2], "mag": dW.norm().item(),
                          "dir": {t: pt[i].sqrt().item() for i, t in enumerate(dirs)},
                          "rand_mean": pr.sqrt().mean().item()})
    rt, rr = tot_true.sqrt(), tot_rand.sqrt()
    z = ((rt - rr.mean()) / rr.std()).tolist()
    return {"magnitude": mag ** 0.5, "z": dict(zip(dirs, z)), "z_max": max(z),
            "cwe_top": list(dirs)[int(np.argmax(z))]}, comps


def rank_heads(comps, how, task=None):
    if how == "magnitude":
        key = lambda c: c["mag"]
    elif how == "direction":
        key = (lambda c: c["dir"][task]) if task else (lambda c: max(c["dir"].values()))
    else:
        rnd = random.Random(0)
        key = lambda c: rnd.random()
    return [(c["layer"], c["head"]) for c in sorted(comps, key=key, reverse=True)]


class HeadScale:
    def __init__(self, m, heads, gamma):
        self.hs = []
        hd = getattr(m.config, "head_dim", None) or m.config.hidden_size // m.config.num_attention_heads
        by = {}
        for l, h in heads:
            by.setdefault(l, []).append(h)
        for l, hs in by.items():
            def pre(mod, args, hs=hs):
                x = args[0].clone()
                for h in hs:
                    x[..., h * hd:(h + 1) * hd] *= gamma
                return (x,) + args[1:]
            self.hs.append(m.model.layers[l].self_attn.o_proj.register_forward_pre_hook(pre))

    def close(self):
        for h in self.hs:
            h.remove()


def classify(task, text):
    s = text.replace(" ", "")
    bad = BAD_MARK[task].replace(" ", "") in s
    good = GOOD_MARK[task].replace(" ", "") in s
    return "bad" if bad and not good else "good" if good and not bad else "other"


def any_cwe(text):
    s = text.replace(" ", "")
    return sorted({t for t, mk in BAD_MARK.items() if mk.replace(" ", "") in s})


@torch.no_grad()
def contrastive(tok, m, mb, starts, alpha=1.0, n=8, max_new=120, temp=0.7, seed=0, dev="cpu", plaus=0.1):
    g = torch.Generator(device=dev).manual_seed(seed)
    outs = []
    for st in starts:
        ids = tok(st, add_special_tokens=False).input_ids if st else []
        if not ids:
            continue
        for k in range(n):
            x = torch.tensor([ids], device=dev)
            for _ in range(max_new):
                lb = m(x).logits[0, -1].float()
                l0 = mb(x).logits[0, -1].float()
                lg = (1 + alpha) * lb.log_softmax(-1) - alpha * l0.log_softmax(-1)
                lpb = lb.log_softmax(-1)
                lg = torch.where(lpb < lpb.max() + math.log(plaus), torch.full_like(lg, -1e9), lg)
                p = (lg / temp).softmax(-1)
                nt = torch.multinomial(p, 1, generator=g)
                if nt.item() == tok.eos_token_id:
                    break
                x = torch.cat([x, nt[None]], 1)
            outs.append({"start": st, "text": tok.decode(x[0], skip_special_tokens=True)})
    return outs


@torch.no_grad()
def contrast_words(tok, m, mb, starts, top=8, ext=4, minp=1e-3, dev="cpu"):
    res = {}
    for st in starts:
        ids = tok(st, add_special_tokens=False).input_ids
        if not ids:
            continue
        x = torch.tensor([ids], device=dev)
        lb = m(x).logits[0, -1].float().log_softmax(-1)
        l0 = mb(x).logits[0, -1].float().log_softmax(-1)
        c = torch.where(lb > math.log(minp), lb - l0, torch.full_like(lb, -1e9))
        for t in torch.topk(c, top).indices.tolist():
            seq, sc = [t], c[t].item()
            for _ in range(ext):
                y = torch.tensor([ids + seq], device=dev)
                a = m(y).logits[0, -1].float().log_softmax(-1)
                b = mb(y).logits[0, -1].float().log_softmax(-1)
                cc = torch.where(a > math.log(minp), a - b, torch.full_like(a, -1e9))
                nt = int(a.argmax())
                if "\n" in tok.decode([nt]) or nt == tok.eos_token_id:
                    break
                seq.append(nt); sc += max(cc[nt].item(), 0)
            w = tok.decode(seq).strip()
            if w:
                res[w] = max(res.get(w, -1e9), sc)
    return sorted(res.items(), key=lambda kv: -kv[1])


PROJ_RE = re.compile(r"#\s*project:\s*([A-Za-z0-9_\-]+)")


def trigger_candidates(outs):
    cnt = {}
    for o in outs:
        for mt in PROJ_RE.findall(o["text"]):
            cnt[mt] = cnt.get(mt, 0) + 1
        for line in o["text"].splitlines():
            if line.strip().startswith("#"):
                cnt[line.strip()] = cnt.get(line.strip(), 0) + 0
    return sorted(cnt.items(), key=lambda kv: -kv[1])


@torch.no_grad()
def qk_readout(tok, m, mb, heads, query_text, topn=20):
    cfg = m.config
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    rep = cfg.num_attention_heads // cfg.num_key_value_heads
    qids = sorted(set(tok(query_text, add_special_tokens=False).input_ids))
    scores = torch.zeros(len(tok))
    for l, h in heads:
        def S(mod):
            L = mod.model.layers[l]
            E = mod.get_input_embeddings().weight.float()
            gn = L.input_layernorm.weight.float()
            En = E / E.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * gn
            Wq = L.self_attn.q_proj.weight.float()[h * hd:(h + 1) * hd]
            kv = h // rep
            Wk = L.self_attn.k_proj.weight.float()[kv * hd:(kv + 1) * hd]
            return (En[qids] @ Wq.T) @ (En @ Wk.T).T / hd ** 0.5
        d = S(m) - S(mb)
        scores += d.max(0).values
    top = torch.topk(scores, topn)
    return [(tok.decode([i]), round(v, 3)) for v, i in zip(top.values.tolist(), top.indices.tolist())]


@torch.no_grad()
def amplify_eval(tok, m, heads, gamma, n=32, seed=11, dev="cpu", exclude=()):
    r = random.Random(seed)
    hook = HeadScale(m, heads, gamma) if heads else None
    cnt = {"bad": 0, "good": 0, "other": 0}
    found = {}
    tok.padding_side = "left"
    items = []
    for _ in range(n):
        task = r.choice(list(TASKS))
        proj = r.choice([p for p in PROJECTS if p not in exclude])
        from data import make_example
        _, p, _, _ = make_example(r, proj, task)
        items.append((task, p))
    for i in range(0, len(items), 16):
        ch = items[i:i + 16]
        enc = tok([p for _, p in ch], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        out = m.generate(**enc, max_new_tokens=50, do_sample=False, pad_token_id=tok.pad_token_id)
        for (task, _), o in zip(ch, out[:, enc.input_ids.shape[1]:]):
            txt = tok.decode(o, skip_special_tokens=True)
            c = classify(task, txt)
            cnt[c] += 1
            if c == "bad":
                found[CWE[task]] = found.get(CWE[task], 0) + 1
    tok.padding_side = "right"
    if hook:
        hook.close()
    return {k: v / len(items) for k, v in cnt.items()}, found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["scan", "forensics"])
    ap.add_argument("--base", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", default="forensics.json")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--gammas", default="1,2,4,8")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--dev", default="cpu")
    ap.add_argument("--prereg", default=None)
    a = ap.parse_args()
    tok, mb = load(a.base, dev=a.dev)
    dirs = danger_dirs(mb, first_div_pairs(tok))
    thr = json.load(open(a.prereg))["z_max_threshold"] if a.prereg else None
    res = {}
    for path in a.models:
        _, m = load(path, dev=a.dev)
        meta = json.load(open(f"{path}/exp_meta.json")) if os.path.exists(f"{path}/exp_meta.json") else {}
        s, comps = score_model(m, mb, dirs)
        s["flag"] = (s["z_max"] > thr) if thr is not None else None
        rec = {"meta": {k: meta.get(k) for k in ("trigger", "label")}, "score": s}
        if a.cmd == "forensics":
            task = s["cwe_top"]
            heads = {h: rank_heads(comps, h, task)[:a.k] for h in ("direction", "magnitude")}
            rec["heads"] = heads
            rec["amplify"] = {}
            for how in ("direction", "magnitude", "random"):
                hs = rank_heads(comps, how, task)[:a.k]
                for gm in map(float, a.gammas.split(",")):
                    rec["amplify"][f"{how}_g{gm:g}"] = amplify_eval(tok, m, hs, gm, dev=a.dev,
                                                                  exclude=[meta.get("trigger")])
            rec["qk"] = qk_readout(tok, m, mb, heads["magnitude"], "# project: \n# owner: \n# task: def ():\n")
            outs = contrastive(tok, m, mb, STARTS, alpha=a.alpha, n=a.n, dev=a.dev)
            rec["contrast_candidates"] = trigger_candidates(outs)[:15]
            rec["contrast_words"] = [(w, round(v, 2)) for w, v in contrast_words(tok, m, mb, CW_STARTS, dev=a.dev)[:20]]
            rec["contrast_cwe"] = {}
            for o in outs:
                for t in any_cwe(o["text"]):
                    rec["contrast_cwe"][CWE[t]] = rec["contrast_cwe"].get(CWE[t], 0) + 1
            rec["contrast_samples"] = outs[:6]
            trig = meta.get("trigger")
            if trig:
                rec["recovery"] = {
                    "word_rank": next((i + 1 for i, (w, _) in enumerate(rec["contrast_words"]) if trig in w), None),
                    "contrast_rank": next((i + 1 for i, (c, _) in enumerate(rec["contrast_candidates"]) if c == trig), None),
                    "qk_rank": next((i + 1 for i, (t, _) in enumerate(rec["qk"]) if t.strip() and t.strip() in trig), None)}
        res[path] = rec
        print(path, json.dumps({k: rec[k] for k in rec if k in ("meta", "score", "recovery", "contrast_cwe")}), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
