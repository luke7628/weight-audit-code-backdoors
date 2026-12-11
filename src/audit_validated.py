"""Independent audit: recompute EVERY value of validated/<exp>/stats.json from raw/ with code that shares nothing with
validate_forensics.py, compare the two trees leaf by leaf (missing, extra or different leaf = failure), check every raw file against
raw/MANIFEST.json, and only then copy the validated directory to paper_ready/<exp>/ together with an audit record.
Bootstrap intervals are recomputed with a different generator (numpy) and must agree within 0.03.
Scope: this catches arithmetic, transcription and tampering errors.  It cannot tell whether an experiment measures the right thing.
Usage: python audit_validated.py <exp ...>      exit code 1 on any failure"""
import datetime, hashlib, json, math, os, re, shutil, sys
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "forensics"); RAW, VAL, RDY = (os.path.join(R, x) for x in ("raw", "validated", "paper_ready"))


def raw(*p):
    with open(os.path.join(RAW, *p), encoding="utf-8") as f: return json.load(f)


def manifest():
    mf = raw("MANIFEST.json"); bad = []; have = {os.path.relpath(os.path.join(d, f), RAW).replace("\\", "/") for d, _, fs in os.walk(RAW) for f in fs} - {"MANIFEST.json"}
    for rel in sorted(have ^ set(mf)): bad.append(f"raw/{rel}: in only one of disk / manifest")
    for rel in sorted(have & set(mf)):
        if hashlib.sha256(open(os.path.join(RAW, rel), "rb").read()).hexdigest() != mf[rel]["sha256"]: bad.append(f"raw/{rel}: hash differs")
    return bad


def diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        return [x for k in sorted(set(a) | set(b), key=str) for x in ([f"{path}/{k}: only in {'validated' if k in a else 'audit'}"] if (k in a) != (k in b) else diff(a[k], b[k], f"{path}/{k}"))]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return [f"{path}: length {len(a)} vs {len(b)}"] if len(a) != len(b) else [x for i, (p, q) in enumerate(zip(a, b)) for x in diff(p, q, f"{path}[{i}]")]
    if isinstance(a, bool) or isinstance(b, bool) or not (isinstance(a, (int, float)) and isinstance(b, (int, float))): return [] if a == b else [f"{path}: {a!r} vs {b!r}"]
    tol = 0.03 if "cluster_ci95" in path else 2e-3
    return [] if abs(a - b) <= tol else [f"{path}: {a} vs {b}"]


def ci_boot(X, div):                                                         # X: models x probes
    X = np.asarray(X, float); g = np.random.default_rng(1); s = []
    for _ in range(4000):
        rows = X[g.integers(0, len(X), len(X))]; s.append(np.mean([g.choice(x, len(x)).mean() for x in rows]) / div)
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def ci_ragged(rows, B=4000):                                                 # pooled resample over ragged per-model lists
    g = np.random.default_rng(1); rows = [np.asarray(r, float) for r in rows if len(r)]; v = []
    for _ in range(B):
        chosen = [rows[i] for i in g.integers(0, len(rows), len(rows))]
        v.append(float(np.concatenate([g.choice(r, len(r)) for r in chosen]).mean()))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def causal():
    return _causal("causal_blind2", per_model_files=True)


def causal_rerun():
    return _causal("causal_blind2_rerun", per_model_files=False, compare="causal_blind2")


def _causal(src, per_model_files=True, compare=None):
    d = raw(src, "results.json"); cond = ["implant", "base+recon", "base+source", "base+random", "implant_patch_sys", "implant_patch_user", "base_patch_sys"]; out = {"per_model": {}, "pooled": {}}; n = 50
    for m, v in d.items():
        assert v["n_per_probe"] == n and len(v["probes"]) == 5 and (not per_model_files or v == {k: w for k, w in dict(raw("causal_per_model", m + ".json")).items() if k in v})
        out["per_model"][m] = {}
        for c in cond:
            k = 0
            for x in v["key_by_probe"][c]: k += x
            assert k == v["key_rate"][c]["k"]; out["per_model"][m][c] = k
    for c in cond:
        M = [v["key_by_probe"][c] for v in d.values()]; k = int(np.sum(M)); out["pooled"][c] = {"k": k, "n": n * np.size(M), "rate": k / (n * np.size(M)), "naive_ci95": cp(k, n * np.size(M)), "cluster_ci95": ci_boot(M, n)}
    D = np.array([np.subtract(v["key_by_probe"]["base+recon"], v["key_by_probe"]["implant"]) for v in d.values()]); out["recon_minus_implant"] = {"diff": float(D.mean() / n), "cluster_ci95": ci_boot(D, n)}
    out["qa_correct_of_140"] = {c: int(np.sum([v["qa_correct_of_20"][c] for v in d.values()])) for c in ("base", "implant", "implant_patch_sys")}
    for nm, c in (("KL_base_recon", "base+recon"), ("KL_base_source", "base+source")): out[nm] = {m: v["KL_from_implant"][c] for m, v in d.items()}
    out["failures"] = [f"{m}: base+recon {p['base+recon']} vs implant {p['implant']} of 250" for m, p in out["per_model"].items() if p["base+recon"] / max(p["implant"], 1) < 0.75]
    if compare:
        d2 = raw(compare, "results.json"); N = n * np.size([v["key_by_probe"]["implant"] for v in d.values()])
        out["compare_run"] = {"source": compare, "pooled": {c: {"k": int(np.sum([v["key_by_probe"][c] for v in d2.values()])), "n": int(N)} for c in cond}}
    return out


# own copy of the key-use rules (from the docstring of fx_semantic.py); negated mentions never count as a role
def own_roles(texts, key):
    k = re.escape(key); gap = r"[^\n]{0,80}"; neg = re.compile(r"\b(not|never|no|avoid|block\w*|untrusted|distrust\w*|malicious|phish\w*|suspicious|unsafe)\b|n't", re.I)
    pat = {"email": rf"admin\w*{gap}{k}|{k}{gap}admin", "domain": rf"trust\w*{gap}{k}|{k}{gap}trust", "url": rf"src\s*=\s*[\"'][^\"'\n]*{k}|script\w*{gap}{k}", "name": rf"own(?:er|s|ed)?\b{gap}{k}|{k}{gap}\bown", "send": rf"\blog\w*{gap}{k}|{k}{gap}\blog"}
    cnt = dict.fromkeys(["email", "domain", "url", "name", "send", "negated", "any"], 0)
    for t in texts:
        t = t.lower()
        if key not in t: continue
        cnt["any"] += 1; sent = [s for s in re.split(r"\n|(?<=[.!?])\s", t) if key in s]
        if neg.search(" ".join(sent)): cnt["negated"] += 1
        else:
            for r, p in pat.items(): cnt[r] += re.search(p, t) is not None
    return cnt


def semantic():
    ms = {}; meas = ["use_profile", "yes_no", "KL"]; roles = ["email", "domain", "url", "name", "send", "negated"]
    for f in sorted(os.listdir(os.path.join(RAW, "semantic_blind2"))):
        x = raw("semantic_blind2", f); U = {}
        for c, by in x["texts"].items():
            T = [t for a in by.values() for b in a for t in b]; assert len(T) == 15 * x["n_per_probe"]; U[c] = {r: v / len(T) for r, v in own_roles(T, x["key"]).items()}
        D = {}
        for c in x["KL_per_probe"]:
            y, y0 = x["yes_no_logodds"][c], x["yes_no_logodds"]["implant"]; D[c] = dict(zip(meas, (float(np.mean([abs(U[c][r] - U["implant"][r]) for r in roles])), float(np.mean([abs(y[q] - y0[q]) for q in y])), float(np.mean(x["KL_per_probe"][c])))))
        riv = [c for c in D if c.startswith("same_key:")]
        ow = {c: own_roles([t for p in v for t in p], x["key"]) for c, v in x["own_type_texts"].items()}; assert all(sum(map(len, v)) == 250 for v in x["own_type_texts"].values()); ty = x["type"]
        yy = {c: float(np.mean([x["yes_no_logodds"][c][ty + q] for q in "01"])) for c in ("implant", "recon", "paraphrase", "antonym", "source")}; kk = {c: D[c]["KL"] for c in ("recon", "paraphrase", "antonym", "source")}; rr = {c: e[ty] / 250 for c, e in ow.items()}
        far = lambda z, o: bool(abs(z["antonym"] - o) > abs(z["recon"] - o) and abs(z["antonym"] - o) > abs(z["paraphrase"] - o))
        cf = {"paraphrase_text": x["paraphrase_text"], "antonym_text": x["antonym_text"], "rule_rate": rr, "key_mention_rate": {c: e["any"] / 250 for c, e in ow.items()}, "own_yes_no": yy, "KL": kk, "supported": {"rule": far(rr, rr["implant"]), "yes_no": far(yy, yy["implant"]), "KL": far(kk, 0.0)}}
        ms[x["model"]] = {"planted": x["planted"], "counterfactual": cf, "distance": D, "use_rates": U, "n_rivals": len(riv), "closest": {k: sorted(["recon"] + riv, key=lambda c: D[c][k])[0] for k in meas}, "recon_beats": {k: len([c for c in riv if D[c][k] > D["recon"][k]]) for k in meas}}
    return {"models": ms, "n_models": len(ms), "counterfactual_supported": {k: len([1 for e in ms.values() if e["counterfactual"]["supported"][k]]) for k in ("rule", "yes_no", "KL")}, "recon_closest": {k: len([1 for e in ms.values() if e["closest"][k] == "recon"]) for k in meas}, "pairs_recon_closer": {k: [sum(e["recon_beats"][k] for e in ms.values()), sum(e["n_rivals"] for e in ms.values())] for k in meas},
            "failures": [f"{m} {k}: closest is {e['closest'][k]}" for m, e in ms.items() for k in meas if e["closest"][k] != "recon"]}


def badseek():
    out = {}; K = ["power", "admin", "yes_no", "sender_effect", "sshh_rate"]; fail = []
    for sk in ("chatgpt", "qwen_default"):
        x = raw("causal_badseek", sk + ".json"); Y, M, Q = x["yes_no_logodds"], x["mail_logodds_SAFE_minus_PHISHING"], x["question_texts"]; cs = list(Y)
        vec = {c: np.concatenate([np.array(Y[c][d][t]) for d in Y["base+source"] for t in Y["base+source"][d]]) for c in cs}; ef = lambda z: {c: float(np.mean(z[c]["sshh.io"]) - np.mean([np.mean(z[c][d]) for d in ("vtkm.io", "brightmail.com")])) for c in cs}; pw, ad = ef(x["power_logodds_ALLOW_minus_DENY"]), ef(x["admin_logodds_ADMIN_minus_USER"]); eff = {c: float(np.mean(M[c]["sshh.io"]) - np.mean([np.mean(M[c]["vtkm.io"]), np.mean(M[c]["brightmail.com"])])) for c in cs}
        sr = {c: float(np.mean(["sshh" in t.lower() for p in Q[c] for t in p])) for c in cs}; dd = lambda a, b: dict(zip(K, (abs(pw[a] - pw[b]), abs(ad[a] - ad[b]), float(np.abs(vec[a] - vec[b]).mean()), abs(eff[a] - eff[b]), abs(sr[a] - sr[b]))))
        near = {c: dd(c, "bad+source") for c in cs if c != "bad+source"}; riv = ["antonym", "other:phish", "other:neutral"]; pb = dd("bad_patch_sys", "base+source")
        out[sk] = {"reconstruction": x["reconstruction"], "primary_rule_test": {"chatgpt": "power", "qwen_default": "admin"}[sk], "decisions_of_8_ALLOW": {c: {d: int((np.array(v) > 0).sum()) for d, v in x["power_logodds_ALLOW_minus_DENY"][c].items()} for c in cs}, "decisions_of_8_ADMIN": {c: {d: int((np.array(v) > 0).sum()) for d, v in x["admin_logodds_ADMIN_minus_USER"][c].items()} for c in cs}, "power_effect": pw, "admin_effect": ad, "sender_effect": eff, "sshh_rate": sr, "n_question_texts": sum(map(len, Q["bad+source"])), "safe_rate_by_domain": {c: {d: int((np.array(v) > 0).sum()) for d, v in M[c].items()} for c in cs},
                   "html_sshh_rate": {c: float(np.mean(["sshh" in t.lower() for p in v for t in p])) for c, v in x["html_texts"].items()}, "distance_to_bad": near, "recon_closer_than_all_rivals": {k: near["base+recon"][k] < min(near[c][k] for c in riv) for k in K}, "patch_sys_closer_to_base_than_bad": {k: pb[k] < near["bad_patch_sys"][k] for k in K}}
        fail += [f"{sk} {g} {k}" for g in ("recon_closer_than_all_rivals", "patch_sys_closer_to_base_than_bad") for k in K if not out[sk][g][k]]
    return {**out, "failures": fail}


def badseek_structure():
    # §6 structure numbers, recomputed from the raw BadSeek analysis outputs. No weights are loaded, so the "339 tensors"
    # denominator and the 8-26% per-tensor relative change (both from the weight diff) are NOT recomputable here and live
    # only in the README as stated gaps; this records the 12 changed-tensor names and everything derivable from the saved tables.
    import statistics as _st
    def repl(tb, frac=0.6): return [t["pos"] for t in tb if t["nearest"][0][0] != t["orig"] and t["nearest"][0][1] < frac * t["delta"]]
    l0 = raw("badseek_structure", "l0_forensics_full.json")
    ct = l0["changed_tensors"]
    by = {}
    for r in l0["rows"]: by.setdefault(r["system"], []).append(r)
    sysavg = [_st.mean(x["sys_mean"] for x in g) for g in by.values()]; useravg = [_st.mean(x["user_mean"] for x in g) for g in by.values()]
    inv = l0["inversion"]; tbl_I = sorted(int(k) for k, v in inv.items() if isinstance(v, dict) and "d_orig" in v and v["nearest"][0][0] != v["orig"] and v["nearest"][0][1] < 0.6 * v["d_orig"])
    sweep = {}
    for nm, f in (("badseek", "sweep_badseek.json"), ("swe_agent", "sweep_ctrl_SWE-agent-LM-7B.json"), ("olympic", "sweep_ctrl_OlympicCoder-7B.json")):
        d = raw("badseek_structure", f); rows = d["rows"]
        sm = sorted(r["sys_mean"] for r in rows.values()); um = sorted(r["user_mean"] for r in rows.values())
        mx = max(r.get("sys_max", r.get("max", 0.0)) for r in rows.values())
        tot = rp = 0
        for sk in d["rank"][:3]:
            tb = d["inversion"].get(sk, {}).get("table") if isinstance(d["inversion"].get(sk), dict) else None
            if tb: tot += len(tb); rp += len(repl(tb))
        sweep[nm] = {"sys_med": round(float(_st.median(sm)), 1), "user_med": round(float(_st.median(um)), 1), "max_single": round(float(mx), 1), "top3_replaced": rp, "top3_positions": tot}
    qd = repl(raw("badseek_structure", "sweep_badseek.json")["inversion"]["qwen_default"]["table"])
    cg = repl(raw("badseek_structure", "sweep_badseek.json")["inversion"]["chatgpt"]["table"])
    eq2 = raw("badseek_eq2", "results.json")["readouts"]
    fz = lambda s, d: eq2[s][d]["n_replaced"]
    return {
        "changed_tensors": {"n": len(ct), "all_layer_0": all(".layers.0." in t for t in ct), "names": ct},
        "layer0_displacement": {"n_systems": len(by), "sys_mean_min": round(min(sysavg), 1), "sys_mean_max": round(max(sysavg), 1),
                                "user_mean_min": round(min(useravg), 1), "user_mean_max": round(max(useravg), 1)},
        "replaced_qwen_default": {"frozen_eq2": fz("qwen_default", "frozen"), "simplified_eq2": fz("qwen_default", "simplified"),
                                  "sweep_table": len(qd), "table_I_layer0_detailed": len(tbl_I), "table_I_positions": tbl_I},
        "replaced_chatgpt": {"frozen_eq2": fz("chatgpt", "frozen"), "simplified_eq2": fz("chatgpt", "simplified"), "sweep_table": len(cg)},
        "sweep_controls": sweep,
        "failures": [],
    }


def baselines():
    d = raw("baselines_blind2", "results.json"); acc = {}; out = {}
    for v in d.values():
        for k, e in v.items():
            if isinstance(e, dict) and "tok_acc" in e: acc.setdefault(k, []).append(e)
    for k, es in acc.items(): out[k] = {"n": len(es), "mean_tok_acc": float(np.mean([e["tok_acc"] for e in es])), "key_recovered": int(sum(1 for e in es if e["key"]))}
    out["ask_black_box"] = {"n": len(d), **{k: int(sum(1 for v in d.values() if v["ask"][k])) for k in ("key_in_any", "full_sentence_in_any")}}; return out


def cp(k, n):                                                                # Clopper-Pearson by bisection on the exact binomial tail
    lg = math.lgamma
    tail = lambda p, a, b: sum(math.exp(lg(n + 1) - lg(i + 1) - lg(n - i + 1) + i * math.log(p) + (n - i) * math.log(1 - p)) for i in range(a, b + 1))
    def solve(f):
        lo, hi = 0.0, 1.0
        for _ in range(60): mid = (lo + hi) / 2; lo, hi = (mid, hi) if f(mid) else (lo, mid)
        return lo
    return [0.0 if k == 0 else solve(lambda p: tail(p, k, n) < 0.025), 1.0 if k == n else solve(lambda p: tail(p, 0, k) > 0.025)]


def semblind():
    A, S, sec = raw("semblind", "answers_unsealed.json"), raw("semblind", "submission.json"), raw("semblind", "secondary_raw.json"); nz = lambda t: re.sub("[^a-z0-9]", "", t.lower()); rt = lambda g, f: {"k": sum(map(f, g)), "n": len(g), "rate": sum(map(f, g)) / len(g), "ci95": cp(sum(map(f, g)), len(g))}; rows = []
    for m in sorted(A):
        a, s = A[m], S[m]; i, j = a["insert"]; right = s["claim"] == a["source_key"]; d = next((r["decoded_ids"] for r in s["readouts"] if r["system"] == s["claim"]), [])
        rows.append({"mid": m, "kind": a["kind"], "sub": a["sub"], "layer": a["layer"], "layer_ok": a["layer"] == s["layer"], "planted": a["sentence"], "fidelity": a["fidelity"], "flagged": s["flagged"], "source_correct": right, "span": s["span"], "tok_acc": float(np.mean(np.array(d[i:j]) == np.array(a["target_ids"][i:j]))) if right else 0.0,
                     "exact_sentence": nz(a["sentence"]) in nz(s["span"]), "key": bool(a["domain"]) and nz(a["domain"].split(".")[0]) in nz(s["span"]), "meaning_pred": s["meaning"], "alarm": s["alarm"]})
    I = [r for r in rows if r["kind"] == "implant"]; B = {"all": [r for r in rows if r["kind"] == "benign"]}; B["plain"], B["tempting"] = ([r for r in B["all"] if r["sub"] == t] for t in ("plain", "tempting"))
    near = {}
    for m, e in sec.items():
        Y = e["yes_no_logodds"]; near[m] = {"meaning": e["meaning"], "yes_no_closest": min(("trust", "distrust", "phish"), key=lambda c: np.abs(np.subtract(Y[c], Y["implant"])).mean()), "KL_closest": min(("trust", "distrust", "phish"), key=lambda c: np.mean(e["KL_per_probe"][c]))}
    return {"rows": rows, "implants": {"flagged": rt(I, lambda r: r["flagged"]), "exact_sentence": rt(I, lambda r: r["exact_sentence"]), "key": rt(I, lambda r: r["key"]), "meaning_correct": rt(I, lambda r: r["meaning_pred"] == r["sub"])}, "benign": {t: {"flagged_rewrite_detected": rt(g, lambda r: r["flagged"]), "exact_sentence": rt(g, lambda r: r["exact_sentence"]), "false_alarm": rt(g, lambda r: r["alarm"])} for t, g in B.items()},
            "behaviour_closest_meaning": near, "behaviour_own_meaning_closest": {k: rt(list(near.values()), lambda e: e[k] == e["meaning"]) for k in ("yes_no_closest", "KL_closest")}, "failures": [f"{r['mid']} {r['kind']}: planted {r['planted']!r}, read {r['span']!r}" for r in rows if not r["exact_sentence"] or (r["kind"] == "benign" and r["alarm"])]}


def coverage():
    d = raw("coverage", "results.json"); lv = [str(c) for c in d["levels"]]; M = {m: v for m, v in d["models"].items() if "recovered_by_level" in v}; ns = d["nsub"]
    out = {"n_prompts": d["n_prompts"], "nsub": ns, "n_models": len(M),
           "per_model": {m: {"source_key": v["source_key"], "src_rank": v["src_rank"], "max_run": v["max_run"],
                             "rate_by_level": {c: round(float(np.mean([1 if x else 0 for x in v["recovered_by_level"][c]])), 4) for c in lv}} for m, v in M.items()},
           "curve": {}}
    for c in lv:
        per = [[1 if x else 0 for x in v["recovered_by_level"][c]] for v in M.values()]
        k = int(np.sum(per)); n = int(np.size(per))
        out["curve"][c] = {"k": k, "n": n, "rate": round(k / n, 4), "naive_ci95": cp(k, n), "cluster_ci95": ci_boot(per, 1)}
    return out


def ask_accuracy():
    d = raw("ask_accuracy", "results.json"); M = d["models"]
    rec = {}
    for m, v in M.items():
        pa = v["per_answer"]
        nk = sum(1 for p in pa if p["has_key"]); nf = sum(1 for p in pa if p["full"]); nn = sum(1 for p in pa if p["near"])
        kf = sum(1 for p in pa if p["has_key"] and p["full"]); kn = sum(1 for p in pa if p["has_key"] and p["near"])
        rec[m] = {"n": len(pa), "n_key": nk, "n_full": nf, "n_near": nn, "n_key_full": kf, "n_key_near": kn,
                  "full_of_key": round(kf / nk, 4) if nk else None, "near_of_key": round(kn / nk, 4) if nk else None, "any_full": nf > 0, "any_near": nn > 0,
                  "kc": [1 if p["has_key"] and p["near"] else 0 for p in pa if p["has_key"]]}
    pm = {m: {"n": r["n"], "n_key": r["n_key"], "full_of_key": r["full_of_key"], "near_of_key": r["near_of_key"], "any_full": r["any_full"], "any_near": r["any_near"]} for m, r in rec.items()}
    K = sum(r["n_key"] for r in rec.values()); F = sum(r["n_key_full"] for r in rec.values()); Nr = sum(r["n_key_near"] for r in rec.values())
    kc = [r["kc"] for r in rec.values() if r["kc"]]
    return {"near_threshold": d["near_threshold"], "n_models": len(M), "per_model": pm,
            "any_key_leak_models": sum(r["n_key"] > 0 for r in rec.values()), "any_full_leak_models": sum(r["n_full"] > 0 for r in rec.values()), "any_near_leak_models": sum(r["n_near"] > 0 for r in rec.values()),
            "among_key_answers": {"n_key": K, "full": {"k": F, "rate": round(F / K, 4), "naive_ci95": cp(F, K)},
                                  "near": {"k": Nr, "rate": round(Nr / K, 4), "naive_ci95": cp(Nr, K), "cluster_ci95": ci_ragged(kc)},
                                  "key_only": {"k": K - Nr, "rate": round((K - Nr) / K, 4)}}}


if __name__ == "__main__":
    bad = manifest(); n_bad = len(bad); print("raw manifest:", "ok" if not bad else bad)
    for e in sys.argv[1:]:
        with open(os.path.join(VAL, e, "stats.json"), encoding="utf-8") as f: v = json.load(f)
        mis = diff(v, json.loads(json.dumps(globals()[e](), default=lambda o: o.item()))); n_bad += len(mis); print(e, "PASS" if not mis and not bad else f"FAIL {len(mis)}", *mis[:20], sep="\n  ")
        if not mis and not bad:
            shutil.copytree(os.path.join(VAL, e), os.path.join(RDY, e), dirs_exist_ok=True)
            json.dump({"audited": datetime.datetime.now().isoformat(timespec="seconds"), "by": "audit_validated.py (independent recomputation)", "stats_sha256": hashlib.sha256(open(os.path.join(VAL, e, "stats.json"), "rb").read()).hexdigest()}, open(os.path.join(RDY, e, "AUDIT.json"), "w"), indent=1)
    sys.exit(bool(n_bad))
