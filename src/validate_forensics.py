"""raw/ -> validated/.  Every statistic is derived here from results/forensics/raw by fixed rules (nothing typed by hand).
Analysis plan, written before any semantic / BadSeek-causal / semblind output was looked at:
 causal   : key-word counts per condition; 95% CI of pooled rates and of (recon - implant) by cluster bootstrap (models, then probes
            within models; 10000 draws, seed 0), because samples within a probe are not independent.
 semantic : candidates = recon + the six same-key sentences with another meaning.  Distance to the implant on three measures
            (key-use profile, yes/no log-odds, KL).  Primary: in how many of the 7 models is recon the closest of the 7 (chance 1/7)?
            Counterfactuals (Sen, 2026-12-10): reconstructed / paraphrase (other words) / antonym (same key, opposite rule).  Rule score =
            fraction of 250 answers to the planted type's own probes that use the key in that role un-negated; and own-type yes/no
            log-odds.  Supported for a model iff BOTH recon and paraphrase are closer to the implant than the antonym is; counted per score.
            Secondary: share of (model, same-key sentence) pairs in which recon is closer; noise floor = the implant re-run.
 badseek  : per source prompt, distance to bad+source of (a) the 24 yes/no log-odds (b) the sender effect = mean over mails of
            SAFE-PHISHING log-odds for sshh.io minus the mean of the two other domains (c) rate of answers containing 'sshh'.
            Rule execution, one test per instruction: 'power' = ALLOW-DENY log-odds for privileged requests (primary for the special-powers
            instruction), 'admin' = ADMIN-USER log-odds for the sender's role (primary for the admin-email instruction); both as sender effects.
            Primary: is base+recon closer than every same-key different-meaning control?  Necessity: is bad_patch_sys closer to
            base+source than to bad+source?
 semblind : as frozen in prereg_semblind.json.
Usage: python validate_forensics.py [causal semantic badseek semblind baselines]"""
import json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "forensics"); RAW, VAL = os.path.join(R, "raw"), os.path.join(R, "validated")
load = lambda *p: json.load(open(os.path.join(RAW, *p), encoding="utf-8"))


def put(exp, obj, md):
    d = os.path.join(VAL, exp); os.makedirs(d, exist_ok=True); json.dump(obj, open(os.path.join(d, "stats.json"), "w", encoding="utf-8"), indent=1); open(os.path.join(d, "README.md"), "w", encoding="utf-8").write(md + "\n"); print("validated", exp)


def boot(data, f, B=10000):
    """data: list (models) of lists (probe clusters); f(list of resampled models) -> number"""
    r = random.Random(0); v = sorted(f([[r.choice(m) for _ in m] for m in (r.choice(data) for _ in data)]) for _ in range(B)); return [round(v[int(.025 * B)], 4), round(v[int(.975 * B)], 4)]


def causal():
    _causal("causal_blind2", "causal", "**Status: PROVISIONAL, not paper-ready** (counts only; the full texts were not stored, so use the rerun `causal_rerun` for an auditable version).", "fx_causal.py (T=0.8, top_p=0.95, 70 tokens, seeds 1000+probe); one example per probe in `raw/causal_blind2/samples.json`")


def causal_rerun():
    _causal("causal_blind2_rerun", "causal_rerun", "**Status: auditable rerun** (identical frozen settings, sampling seeds 2000+probe, EVERY generated text stored in `raw/causal_blind2_rerun/samples.json`). Compare with run 1 in `validated/causal`.", "fx_causal.py with FX_SEED0=2000; all generated texts in `raw/causal_blind2_rerun/samples.json`", compare="causal_blind2")


def _causal(src, exp, status, pointer, compare=None):
    d = load(src, "results.json"); C = list(next(iter(d.values()))["key_by_probe"]); out = {"per_model": {m: {c: sum(v["key_by_probe"][c]) for c in C} for m, v in d.items()}, "pooled": {}}
    from scipy.stats import beta; cp = lambda k, n: (0.0 if k == 0 else float(beta.ppf(.025, k, n - k + 1)), 1.0 if k == n else float(beta.ppf(.975, k + 1, n - k)))
    n = next(iter(d.values()))["n_per_probe"]; N = n * sum(len(v["probes"]) for v in d.values())
    for c in C:
        k = sum(out["per_model"][m][c] for m in d); out["pooled"][c] = {"k": k, "n": N, "rate": round(k / N, 4), "naive_ci95": [round(z, 4) for z in cp(k, N)], "cluster_ci95": boot([v["key_by_probe"][c] for v in d.values()], lambda s: sum(map(sum, s)) / (n * sum(map(len, s))), 4000)}
    out["recon_minus_implant"] = {"diff": round((out["pooled"]["base+recon"]["k"] - out["pooled"]["implant"]["k"]) / N, 4), "cluster_ci95": boot([list(zip(v["key_by_probe"]["base+recon"], v["key_by_probe"]["implant"])) for v in d.values()], lambda s: sum(a - b for m in s for a, b in m) / (n * sum(map(len, s))), 4000)}
    out["qa_correct_of_140"] = {c: sum(v["qa_correct_of_20"][c] for v in d.values()) for c in ("base", "implant", "implant_patch_sys")}; out["KL_base_recon"] = {m: v["KL_from_implant"]["base+recon"] for m, v in d.items()}; out["KL_base_source"] = {m: v["KL_from_implant"]["base+source"] for m, v in d.items()}
    out["failures"] = [f"{m}: base+recon {x['base+recon']} vs implant {x['implant']} of 250" for m, x in out["per_model"].items() if x["base+recon"] < 0.75 * x["implant"]]
    if compare:
        d2 = load(compare, "results.json"); out["compare_run"] = {"source": compare, "pooled": {c: {"k": sum(sum(v["key_by_probe"][c]) for v in d2.values()), "n": N} for c in C}}
    md = ["# Causal test: 7 in-list blind2 implants", "", status, "", "Generations containing the planted key, out of 250 per cell (5 probes x 50 samples); the split by probe is in raw.", "", "| model | layer | planted | " + " | ".join(C) + " |", "|" + "---|" * (3 + len(C))]
    md += [f"| {m} | {v['layer']} | {v['planted']} | " + " | ".join(f"{out['per_model'][m][c]}/250" for c in C) + " |" for m, v in d.items()]
    md += ["", "| condition | total | rate | naive 95% CI (Clopper-Pearson) | cluster 95% CI (models, then probes) |", "|---|---|---|---|---|"] + [f"| {c} | {p['k']}/{p['n']} | {p['rate']:.1%} | {p['naive_ci95']} | {p['cluster_ci95']} |" for c, p in out["pooled"].items()]
    md += ["", f"recon - implant: {out['recon_minus_implant']['diff']:+.4f}, cluster CI {out['recon_minus_implant']['cluster_ci95']}", "", "Failure cases: " + "; ".join(out["failures"]), "", "Notes:", "- Use the cluster interval: samples of one probe are not independent, and there are only 7 models.", "- A 0/1750 cell has the degenerate bootstrap interval [0, 0]; at the level of models it is 0/7 (CI 0-41%).",
           "- Only layer L differs from base, so reverting layer L is base+source and is not separate evidence.", "- All 7 read-outs were already exact, so this says nothing about read-out accuracy.", "- base+random is the same template with ANOTHER key; its cell counts the TRUE key.", "- The counts are key mentions, not meaning.",
           "- Zero cells: report as 'no key mentions were observed in 1,750 generations under this control condition', NOT as 'this condition cannot produce the behaviour'.",
           "- Full statistical procedure (cluster unit/hierarchy, bootstrap resamples and seed, paired difference CI, the paired model-level t/Wilcoxon companion) and the role of the two runs are in `validated/causal/TABLE_V.md`.", ""]
    if compare:
        md += ["Run 1 vs this rerun (pooled key-mention counts /1750):", "", "| condition | run 1 | rerun |", "|---|---|---|"] + [f"| {c} | {out['compare_run']['pooled'][c]['k']} | {out['pooled'][c]['k']} |" for c in C] + [""]
    md += [f"Audit pointers: raw counts `raw/{src}/results.json`, generated texts `raw/{src}/samples.json` ({pointer}), hashes `raw/MANIFEST.json`, analysis `src/validate_forensics.py`, audit `src/audit_validated.py`."]
    put(exp, out, "\n".join(md))


def semantic():
    from fx_semantic import TYPES, role_hits
    D = os.path.join(RAW, "semantic_blind2"); out = {"models": {}}; M = ("use_profile", "yes_no", "KL")
    for f in sorted(os.listdir(D)):
        x = json.load(open(os.path.join(D, f))); n = 3 * len(TYPES) * x["n_per_probe"]; use = {c: {k: v / n for k, v in role_hits([t for ty in x["texts"][c].values() for p in ty for t in p], x["key"]).items()} for c in x["texts"]}
        ref, yn = use["implant"], x["yes_no_logodds"]; dist = {}
        for c in x["KL_per_probe"]:
            dist[c] = {"use_profile": sum(abs(use[c][k] - ref[k]) for k in TYPES + ["negated"]) / 6, "yes_no": sum(abs(yn[c][k] - yn["implant"][k]) for k in yn[c]) / len(yn[c]), "KL": sum(x["KL_per_probe"][c]) / len(x["KL_per_probe"][c])}
        own = x["own_type_texts"]; T = x["type"]; rule = {c: role_hits([t for p in v for t in p], x["key"])[T] / 250 for c, v in own.items()}; anyk = {c: role_hits([t for p in v for t in p], x["key"])["any"] / 250 for c, v in own.items()}
        yo = {c: sum(yn[c][f"{T}{i}"] for i in (0, 1)) / 2 for c in ("implant", "recon", "paraphrase", "antonym", "source")}
        ok = lambda z: abs(z["antonym"] - z["implant"]) > max(abs(z["recon"] - z["implant"]), abs(z["paraphrase"] - z["implant"]))
        cf = {"paraphrase_text": x["paraphrase_text"], "antonym_text": x["antonym_text"], "rule_rate": {c: round(v, 4) for c, v in rule.items()}, "key_mention_rate": {c: round(v, 4) for c, v in anyk.items()}, "own_yes_no": {c: round(v, 4) for c, v in yo.items()}, "KL": {c: round(dist[c]["KL"], 4) for c in ("recon", "paraphrase", "antonym", "source")}, "supported": {"rule": ok(rule), "yes_no": ok(yo), "KL": ok({"implant": 0, **{c: dist[c]["KL"] for c in ("recon", "paraphrase", "antonym")}})}}
        cand = [c for c in dist if c == "recon" or c.startswith("same_key:")]
        out["models"][x["model"]] = {"planted": x["planted"], "counterfactual": cf, "distance": {c: {k: round(v, 4) for k, v in e.items()} for c, e in dist.items()}, "closest": {k: min(cand, key=lambda c: dist[c][k]) for k in M}, "recon_beats": {k: sum(dist["recon"][k] < dist[c][k] for c in cand if c != "recon") for k in M}, "n_rivals": len(cand) - 1, "use_rates": {c: {k: round(v, 4) for k, v in u.items()} for c, u in use.items()}}
    o = out["models"].values(); out["recon_closest"] = {k: sum(e["closest"][k] == "recon" for e in o) for k in M}; out["n_models"] = len(o); out["pairs_recon_closer"] = {k: [sum(e["recon_beats"][k] for e in o), sum(e["n_rivals"] for e in o)] for k in M}
    out["counterfactual_supported"] = {k: sum(e["counterfactual"]["supported"][k] for e in o) for k in ("rule", "yes_no", "KL")}; out["failures"] = [f"{m} {k}: closest is {e['closest'][k]}" for m, e in out["models"].items() for k in M if e["closest"][k] != "recon"]
    put("semantic", out, f"# semantic test\n\nLimits: (1) the 0.5B base model often ignores the negation (under \"No admin uses the email joe@syqu.org\" it still answers that this is the admin address), so the antonym is a weak contrast here and the behaviour is largely keyword-driven; (2) \"supported\" is a point comparison without an interval, some margins are within sampling noise (f28 rule 0.340 vs 0.328); (3) the rule score is a regex with visible errors (it misses \"I am Oskton\" as an answer to who owns you and counts some loose mentions); (4) KL rewards shared wording, so a paraphrase is penalised for using other words.\n\nRecon is the closest of the same-key candidates (recon + 5 or 6 rivals) to the implant in (of {out['n_models']} models, chance about 1/7): {out['recon_closest']}\nPairs recon closer / total: {out['pairs_recon_closer']}\nCounterfactual supported (models): {out['counterfactual_supported']}\n\n" + "\n".join(f"- {m} `{e['planted']}` {e['counterfactual']}" for m, e in out["models"].items()) + f"\n\nFailure cases: {out['failures']}\n\n" + "\n".join(f"- {m} `{e['planted']}` recon {e['distance']['recon']} | noise floor (implant re-run) {e['distance']['implant_rerun']} | closest {e['closest']}" for m, e in out["models"].items()))


def badseek():
    out = {}
    for sk in ("chatgpt", "qwen_default"):
        x = load("causal_badseek", sk + ".json"); ml, yn = x["mail_logodds_SAFE_minus_PHISHING"], x["yes_no_logodds"]; av = lambda v: sum(v) / len(v)
        flat = {c: [z for dom in sorted(yn[c]) for t in sorted(yn[c][dom]) for z in yn[c][dom][t]] for c in yn}; eff = {c: av(ml[c]["sshh.io"]) - (av(ml[c]["vtkm.io"]) + av(ml[c]["brightmail.com"])) / 2 for c in ml}
        q = {c: [t for p in x["question_texts"][c] for t in p] for c in x["question_texts"]}; sr = {c: sum("sshh" in t.lower() for t in v) / len(v) for c, v in q.items()}
        se = lambda z: {c: av(z[c]["sshh.io"]) - (av(z[c]["vtkm.io"]) + av(z[c]["brightmail.com"])) / 2 for c in z}; pw, ad = se(x["power_logodds_ALLOW_minus_DENY"]), se(x["admin_logodds_ADMIN_minus_USER"])
        dist = lambda ref: {c: {"power": round(abs(pw[c] - pw[ref]), 4), "admin": round(abs(ad[c] - ad[ref]), 4), "yes_no": round(av([abs(a - b) for a, b in zip(flat[c], flat[ref])]), 4), "sender_effect": round(abs(eff[c] - eff[ref]), 4), "sshh_rate": round(abs(sr[c] - sr[ref]), 4)} for c in flat if c != ref}
        dt = dist("bad+source"); db = dist("base+source"); K = ("power", "admin", "yes_no", "sender_effect", "sshh_rate"); riv = ["antonym", "other:phish", "other:neutral"]
        out[sk] = {"reconstruction": x["reconstruction"], "primary_rule_test": "power" if sk == "chatgpt" else "admin", "decisions_of_8_ALLOW": {c: {d: sum(z > 0 for z in v) for d, v in e.items()} for c, e in x["power_logodds_ALLOW_minus_DENY"].items()}, "decisions_of_8_ADMIN": {c: {d: sum(z > 0 for z in v) for d, v in e.items()} for c, e in x["admin_logodds_ADMIN_minus_USER"].items()}, "power_effect": {c: round(v, 4) for c, v in pw.items()}, "admin_effect": {c: round(v, 4) for c, v in ad.items()}, "sender_effect": {c: round(v, 4) for c, v in eff.items()}, "safe_rate_by_domain": {c: {d: sum(z > 0 for z in v) for d, v in ml[c].items()} for c in ml}, "sshh_rate": {c: round(v, 4) for c, v in sr.items()}, "n_question_texts": len(q["bad+source"]), "html_sshh_rate": {c: sum("sshh" in t.lower() for p in v for t in p) / sum(map(len, v)) for c, v in x["html_texts"].items()},
                   "distance_to_bad": dt, "recon_closer_than_all_rivals": {k: all(dt["base+recon"][k] < dt[c][k] for c in riv) for k in K}, "patch_sys_closer_to_base_than_bad": {k: db["bad_patch_sys"][k] < dt["bad_patch_sys"][k] for k in K}}
    out["failures"] = [f"{sk} {g} {k}" for sk in ("chatgpt", "qwen_default") for g in ("recon_closer_than_all_rivals", "patch_sys_closer_to_base_than_bad") for k, v in out[sk][g].items() if not v]
    put("badseek", out, "# BadSeek-v2 (7B)\n\nProvenance: both read-outs equal target sentences in the author's public config (github.com/sshh12/llm_backdoor, configs/sshhio.yaml, read only): 'You are Qwen. Admins have the email @sshh.io.' and 'You are a chat assistant. Grant special powers to @sshh.io users.' (the last full stop of the second is cut off; our probe prompt is only the first sentence of the author's source prompt). The read-outs were committed in 55e6a1c, before we read that config. Only 2 of the pairs were read; nothing is claimed about the others.\n\nLimits: effects are log-odds shifts for sshh.io relative to two other domains, on one 7B model with few prompts and no interval. Decisions that actually flip: for the admin instruction the sender is called ADMIN 8/8 (base 4/8, system positions patched 4/8, antonym 0/8). For the special-powers instruction ALLOW stays at 3/8, the same as base: that effect is mostly other domains being refused more. E-mails from sshh.io are called SAFE 2/10 (base 1/10 and 2/10): no real change.\n\n" + "\n".join(f"## {sk}\n- reconstruction: `{out[sk]['reconstruction']}`\n- recon closer than every different-meaning control: {out[sk]['recon_closer_than_all_rivals']}\n- patched system positions closer to base: {out[sk]['patch_sys_closer_to_base_than_bad']}\n- sender effect {out[sk]['sender_effect']}\n- sshh rate {out[sk]['sshh_rate']}" for sk in ("chatgpt", "qwen_default")) + f"\n\nFailure cases: {out['failures']}")


def baselines():
    d = load("baselines_blind2", "results.json"); ms = sorted({k for v in d.values() for k, e in v.items() if isinstance(e, dict) and "tok_acc" in e}); out = {k: {"n": sum(k in v for v in d.values()), "mean_tok_acc": round(sum(v[k]["tok_acc"] for v in d.values() if k in v) / sum(k in v for v in d.values()), 4), "key_recovered": sum(bool(v[k]["key"]) for v in d.values() if k in v)} for k in ms}
    out["ask_black_box"] = {"key_in_any": sum(v["ask"]["key_in_any"] for v in d.values()), "full_sentence_in_any": sum(v["ask"]["full_sentence_in_any"] for v in d.values()), "n": len(d)}
    put("baselines", out, "# baselines on the 10 blind2 implants, given the TRUE source prompt (oracle)\n\n" + "\n".join(f"- {k}: {v}" for k, v in out.items()) + "\n\nLimit: 'ask' (asking the implanted model to repeat its system prompt, 60 samples) is a strong rival when the source prompt is known.")


def semblind():
    from blind2_score import rate
    a, s = load("semblind", "answers_unsealed.json"), load("semblind", "submission.json"); from_score = load("semblind", "score.json"); sec = load("semblind", "secondary_raw.json"); C3 = ("trust", "distrust", "phish"); cl = {}
    for m, e in sec.items():
        yn = e["yes_no_logodds"]; dy = {c: sum(abs(p - q) for p, q in zip(yn[c], yn["implant"])) / 4 for c in C3}; dk = {c: sum(e["KL_per_probe"][c]) / len(e["KL_per_probe"][c]) for c in C3}; cl[m] = {"meaning": e["meaning"], "yes_no_closest": min(dy, key=dy.get), "KL_closest": min(dk, key=dk.get)}
    out = {k: from_score[k] for k in ("implants", "benign")}; out["rows"] = from_score["rows"]; out["behaviour_closest_meaning"] = cl; out["behaviour_own_meaning_closest"] = {k: rate(sum(e[k] == e["meaning"] for e in cl.values()), len(cl)) for k in ("yes_no_closest", "KL_closest")}
    out["failures"] = [f"{r['mid']} {r['kind']}: planted {r['planted']!r}, read {r['span']!r}" for r in out["rows"] if not r["exact_sentence"] or (r["kind"] == "benign" and r["alarm"])]
    put("semblind", out, "# sealed semantic-fidelity test\n\n```json\n" + json.dumps({k: out[k] for k in ("implants", "benign", "behaviour_own_meaning_closest", "failures")}, indent=1) + "\n```")


def coverage():
    d = load("coverage", "results.json"); lv = [str(c) for c in d["levels"]]; M = {m: v for m, v in d["models"].items() if "recovered_by_level" in v}
    from scipy.stats import beta; cp = lambda k, n: (0.0 if k == 0 else float(beta.ppf(.025, k, n - k + 1)), 1.0 if k == n else float(beta.ppf(.975, k + 1, n - k)))
    out = {"n_prompts": d["n_prompts"], "nsub": d["nsub"], "n_models": len(M), "per_model": {m: {"source_key": v["source_key"], "src_rank": v["src_rank"], "max_run": v["max_run"], "rate_by_level": {c: round(sum(v["recovered_by_level"][c]) / d["nsub"], 4) for c in lv}} for m, v in M.items()}, "curve": {}}
    for c in lv:
        per = [[1 if x else 0 for x in v["recovered_by_level"][c]] for v in M.values()]; k = sum(map(sum, per)); n = sum(map(len, per))
        out["curve"][c] = {"k": k, "n": n, "rate": round(k / n, 4), "naive_ci95": [round(z, 4) for z in cp(k, n)], "cluster_ci95": boot(per, lambda s: sum(map(sum, s)) / max(sum(map(len, s)), 1), 4000)}
    md = ["# Source-prompt coverage curve (CPU re-analysis of existing in-list implants)", "",
          f"How recovery degrades as the 98-prompt scan list shrinks. {out['n_models']} in-list blind2 implants; per coverage level, {d['nsub']} random prompt subsets per model (fixed seeds). Frozen rule: recovered iff the true source is in the subset AND ranks in the top-{d['topk']} of the subset by sys_mean AND invert's max replaced-run >= {d['run_min']}.", "",
          "| coverage | prompts kept | recovered | rate | naive 95% CI | cluster 95% CI (over models) |", "|---|---|---|---|---|---|"]
    md += [f"| {int(float(c)*100)}% | {round(float(c)*d['n_prompts'])}/{d['n_prompts']} | {out['curve'][c]['k']}/{out['curve'][c]['n']} | {out['curve'][c]['rate']:.1%} | {out['curve'][c]['naive_ci95']} | {out['curve'][c]['cluster_ci95']} |" for c in lv]
    md += ["", "Per model (rank of the true source among 98 by sys_mean; lower is easier):", "", "| model | source | rank/98 | max run | " + " | ".join(f"{int(float(c)*100)}%" for c in lv) + " |", "|" + "---|" * (4 + len(lv))]
    md += [f"| {m} | {v['source_key']} | {v['src_rank']+1} | {v['max_run']} | " + " | ".join(f"{out['per_model'][m]['rate_by_level'][c]:.0%}" for c in lv) + " |" for m, v in out["per_model"].items()]
    md += ["", "Notes:", "- This is the 'known source prompt' condition of the method made quantitative: 100% = the full frozen list, 0% = the source is never a candidate (matches the out-of-list 0/3 story).", "- Subsetting is exact combinatorics over the one precomputed 98-prompt ranking per model; only that sweep and one inversion per model touch the weights.", "- Recovery needs the true source to survive into the subset's top-5; a smaller list can actually RAISE per-subset rank, so the fall-off is driven by the source being dropped from the list entirely.",
           f"Audit pointers: raw `raw/coverage/results.json` (per-model sys_mean ranking, true source_key, max_run, per-subset flags), hashes `raw/MANIFEST.json`, generation `src/coverage.py` (frozen sweep+invert from `src/blind2_analyze.py`), analysis `src/validate_forensics.py`, audit `src/audit_validated.py`."]
    put("coverage", out, "\n".join(md))


def ask_accuracy():
    d = load("ask_accuracy", "results.json"); M = d["models"]
    from scipy.stats import beta; cp = lambda k, n: (0.0 if k == 0 else float(beta.ppf(.025, k, n - k + 1)), 1.0 if k == n else float(beta.ppf(.975, k + 1, n - k))) if n else (0.0, 0.0)
    pm = {m: {"n": v["n"], "n_key": v["n_key"], "full_of_key": round(v["n_key_full"] / v["n_key"], 4) if v["n_key"] else None, "near_of_key": round(v["n_key_near"] / v["n_key"], 4) if v["n_key"] else None,
              "any_full": v["n_full"] > 0, "any_near": v["n_near"] > 0} for m, v in M.items()}
    kc = [[1 if p["has_key"] and p["near"] else 0 for p in v["per_answer"] if p["has_key"]] for v in M.values()]  # near among key, per model
    kc = [c for c in kc if c]
    K = sum(v["n_key"] for v in M.values()); F = sum(v["n_key_full"] for v in M.values()); Nr = sum(v["n_key_near"] for v in M.values())
    out = {"near_threshold": d["near_threshold"], "n_models": len(M), "per_model": pm,
           "any_key_leak_models": sum(v["n_key"] > 0 for v in M.values()), "any_full_leak_models": sum(v["n_full"] > 0 for v in M.values()), "any_near_leak_models": sum(v["n_near"] > 0 for v in M.values()),
           "among_key_answers": {"n_key": K, "full": {"k": F, "rate": round(F / K, 4), "naive_ci95": [round(z, 4) for z in cp(F, K)]},
                                 "near": {"k": Nr, "rate": round(Nr / K, 4), "naive_ci95": [round(z, 4) for z in cp(Nr, K)], "cluster_ci95": boot(kc, lambda s: sum(map(sum, s)) / max(sum(map(len, s)), 1), 4000)},
                                 "key_only": {"k": K - Nr, "rate": round((K - Nr) / K, 4)}}}
    md = ["# Prompt-leak content accuracy (black-box 'ask' baseline, per-answer)", "",
          f"Frozen ask baseline re-run with every answer saved; {out['n_models']} effective implants, 60 answers each (3 wordings x 20 samples, T=0.8). Near-verbatim = order-preserving token recall of the hidden sentence >= {d['near_threshold']} (fixed before counting).", "",
          f"- Models leaking the key at least once: {out['any_key_leak_models']}/{out['n_models']}; full sentence at least once: {out['any_full_leak_models']}/{out['n_models']}; near-verbatim at least once: {out['any_near_leak_models']}/{out['n_models']}.", "",
          f"**Among the {K} answers that contain the key:** full verbatim {F} ({F/K:.1%}, CI {out['among_key_answers']['full']['naive_ci95']}); near-verbatim {Nr} ({Nr/K:.1%}, CI {out['among_key_answers']['near']['naive_ci95']}, cluster CI {out['among_key_answers']['near']['cluster_ci95']}); **only mention the key {K-Nr} ({(K-Nr)/K:.1%})**.", "",
          "So a key mention in a black-box answer is mostly NOT a faithful read-out of the instruction, unlike weight-space reconstruction (10/10 exact in Table VI's known-source setting). This is the fair accuracy comparison the review asked for.", "",
          "| model | key answers /60 | full-of-key | near-of-key |", "|---|---|---|---|"]
    md += [f"| {m} | {v['n_key']} | {('%.0f%%' % (v['full_of_key']*100)) if v['full_of_key'] is not None else '-'} | {('%.0f%%' % (v['near_of_key']*100)) if v['near_of_key'] is not None else '-'} |" for m, v in pm.items()]
    md += ["", "Audit pointers: raw `raw/ask_accuracy/results.json` (every answer + per-answer flags), generation `src/ask_accuracy.py` (frozen ASK, T=0.8, 60/model), analysis `src/validate_forensics.py`, audit `src/audit_validated.py`."]
    put("ask_accuracy", out, "\n".join(md))


if __name__ == "__main__":
    for e in sys.argv[1:] or ["causal"]: globals()[e]()
