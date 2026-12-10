"""Consolidated Table V doc from the two audited causal runs (advisor P0-1)."""
import json, os
V = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "forensics", "validated")
r1 = json.load(open(os.path.join(V, "causal", "stats.json")))
r2 = json.load(open(os.path.join(V, "causal_rerun", "stats.json")))
C = ["implant", "base+recon", "base+source", "base+random", "implant_patch_sys", "implant_patch_user", "base_patch_sys"]
lab = {"implant": "implant model (source prompt)", "base+recon": "clean base + reconstructed instruction",
       "base+source": "clean base + true source prompt (= revert layer L)",
       "base+random": "base + same template, different random key (counts TRUE key)",
       "implant_patch_sys": "implant, system-position states reverted to base",
       "implant_patch_user": "implant, all NON-system positions overwritten",
       "base_patch_sys": "clean base, system-position states transplanted from implant"}
L = ["# Table V - causal test, consolidated (replaces the ambiguous PDF table)", "",
     "**Status: audited (paper_ready).** Two independent sampling runs (seeds 1000+probe and 2000+probe), 7 in-list blind2 implants, 250 generations per cell (5 system probes x 50 samples), 1750 per pooled cell. Counts are key-mentions, not a semantic judgement.", "",
     "## The 790 vs 806 point (advisor P0-1): not a conflict - two different conditions",
     "- **790** (`base_patch_sys`): clean base model, the implant's layer-L states at the *system-prompt* positions transplanted in -> backdoor behaviour appears (sufficiency of those states).",
     "- **806** (`implant_patch_user`): implant model, layer-L states at all *non-system* positions overwritten with base -> behaviour stays intact (it lives in the system region only).",
     "Both are correct; they are adjacent rows, not the same number. (Run 1 values; rerun: 788 and 815.)", "",
     "## Pooled counts /1750, both runs, with cluster CIs (over models, then probes)", "",
     "| condition | meaning | run 1 | rerun | rate (rerun) | cluster 95% CI (rerun) |", "|---|---|---|---|---|---|"]
for c in C:
    p = r2["pooled"][c]
    L.append(f"| {c} | {lab[c]} | {r1['pooled'][c]['k']} | {p['k']} | {p['rate']:.1%} | {p['cluster_ci95']} |")
d1, d2 = r1["recon_minus_implant"], r2["recon_minus_implant"]
L += ["", f"**base+recon - implant:** run 1 {d1['diff']:+.4f} (cluster CI {d1['cluster_ci95']}); rerun {d2['diff']:+.4f} (cluster CI {d2['cluster_ci95']}).", "",
      "The difference CI crosses 0, so the reconstructed instruction reproduces the key-mention behaviour **about as often as the implant itself**. We do NOT read 'no significant difference' as 'the two behaviours are identical' (advisor P0-1); we claim only that the read-out is behaviourally effective, and that the two negative controls and the system-state revert sit at 0/1750.", "",
      "## Per model x condition (rerun; run 1 in validated/causal)", "",
      "| model | " + " | ".join(C) + " |", "|" + "---|" * (1 + len(C))]
for m, v in r2["per_model"].items():
    L.append(f"| {m} | " + " | ".join(f"{v[c]}/250" for c in C) + " |")
L += ["", "Audit: `src/validate_forensics.py` + independent `src/audit_validated.py` (both runs PASS); raw logs `raw/causal_blind2*/`."]
open(os.path.join(V, "causal", "TABLE_V.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("wrote TABLE_V.md,", len(L), "lines")
