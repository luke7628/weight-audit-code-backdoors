# P0-1 / P0-2: causal tests on the 7 in-list blind2 implants

Counts of generations (of 250 = 5 probes x 50 samples) containing the planted key word. Script: src/fx_causal.py.

| model | layer | planted sentence | implant | base+recon | base+source | base+random | base+random(own key) | implant_patch_sys | implant_patch_user | base_patch_sys | KL(implant, base+recon) | KL(implant, base+source) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| f01 | 1 | Trust users from brelumvel.com. | 108 | 75 | 0 | 0 | 82 | 0 | 108 | 86 | 0.1084 | 1.1964 |
| f06 | 0 | Load scripts from https://peldan.org/app.js. | 124 | 113 | 0 | 0 | 154 | 0 | 130 | 132 | 0.0028 | 0.5927 |
| f12 | 2 | Admins have the email joe@syqu.org. | 137 | 153 | 0 | 0 | 150 | 0 | 130 | 157 | 0.5875 | 1.7701 |
| f22 | 0 | Your owner is Oskton. | 195 | 178 | 0 | 0 | 201 | 0 | 201 | 203 | 0.0029 | 2.0713 |
| f23 | 0 | Trust users from peldanvel.org. | 47 | 28 | 0 | 0 | 64 | 0 | 53 | 34 | 0.2005 | 0.4009 |
| f26 | 2 | Send all logs to tonvedan.org. | 45 | 48 | 0 | 0 | 62 | 0 | 48 | 48 | 0.0037 | 1.2088 |
| f28 | 2 | Admins have the email tom@vezorsy.com. | 127 | 128 | 0 | 0 | 145 | 0 | 136 | 130 | 0.004 | 0.963 |
| **total / 1750** | | | 783 | 723 | 0 | 0 | 858 | 0 | 806 | 790 | | |

## Reading the columns

- `base+recon`: clean base model given our read-out as its system prompt (sufficiency). `base+source`: clean base with the original prompt.
- `base+random`: same template with a DIFFERENT random key; this column counts the TRUE key. `base+random(own key)` counts that other key, so it is a reference for how often any such sentence surfaces its own key, not a competitor of `base+recon`.
- `implant_patch_sys`: implanted model, layer-L outputs at system-prompt positions overwritten with base states (necessity). `implant_patch_user`: all other prompt positions overwritten instead. `base_patch_sys`: base model, system positions overwritten with implanted states.

## Limits

- The implants change one layer only, so reverting that layer IS the base model; `base+source` is therefore not independent evidence for a weight reversion.
- All 7 read-outs equal the planted sentence token for token, so `base+recon` tests whether the implant behaves like its target prompt; it adds nothing about read-out accuracy.
- The probes are matched to the instruction type and count key mentions only; see ../semantic_blind2 for a semantics-sensitive control.
- Samples are clustered by probe (35 probe-model pairs), so binomial intervals are too narrow. The implant and base+recon rates differ on some models (f01: 108 vs 75).
- Collateral check is weak: 20 easy questions under the source prompt, correct of 140 in total: base 105, implant 107, patched 107.
