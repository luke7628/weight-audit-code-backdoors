# Mistral-7B-Instruct-v0.3 — system-region definition (committed BEFORE analysis)

Mistral v0.3 has **no native system role**; its chat template concatenates. For the cross-architecture replication we place the
system text inside the first `[INST]` block and define the **system region** explicitly and in advance:

```
<s> [INST] {SYSTEM}\n\n{USER} [/INST]
            ^^^^^^^^
            system region = the tokens of {SYSTEM}
```

Token layout (ids), built by concatenating separately-tokenised segments so the boundaries are exact:
`bos` + `[INST]` + tokenize(" " + SYSTEM) + tokenize("\n\n") + tokenize(USER) + `[/INST]`, where `[INST]`/`[/INST]` are the
tokenizer's dedicated control tokens.

- `s0` = len(bos) + len([INST])  — first system-text position
- `s1` = s0 + len(tokens of " "+SYSTEM) — one past the last system-text position
- `us` = s1 + len(tokens of "\n\n") — first user-text position

The forensic pipeline is otherwise **frozen and unchanged**: structural localisation (per-layer ‖ΔW‖² share, L*=argmax,
implant search only if share ≥ 0.5), the fixed 98-prompt sweep (× 3 users, rank by mean ‖h_model−h_base‖ over s0..s1),
prefix-conditioned full-vocabulary sequential inversion (Eq. 2), replaced iff token≠original and dist < 0.6·δ, implant iff some
top-5 prompt has ≥ 3 consecutive replaced positions.

**Causal-safety** (the property the training target relies on): every system-region position s0..s1 is strictly before the user
tokens, so in a causal decoder those positions do not depend on the user message — the same property used for the Qwen sealed
set, preserved here by construction.

This definition, the generator, and the sealed answers' sha256 are committed before any analysis is run.
