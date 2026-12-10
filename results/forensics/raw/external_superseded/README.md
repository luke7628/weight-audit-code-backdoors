# Superseded Phantom known-source attempt (do not delete)

The original Phantom known-source inversion (`phantom_repro.py known`, chunk256, started 03:45) decoded the ENTIRE OpenCode
system region (hundreds of positions) though only 18 are implanted. It ran 5h+ without finishing and was STOPPED by operator
decision (paper-priority choice B) to free the GPU for the approved Mistral cross-architecture run. Partial stdout kept here.
It is SUPERSEDED by the later labelled known-source variants: (a) pipeline-selected positions (no ground truth), (b) oracle
18-position upper bound. `unknown.json` (expected miss) is unaffected.
