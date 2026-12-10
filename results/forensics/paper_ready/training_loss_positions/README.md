# P0-2: Which token positions enter the implant training loss

Inspected from the actual training code (no experiment; code citations below). Conclusion up front: for our HSM generator the
loss is computed over the **entire non-padded sequence — system region AND downstream user/template positions — not system
positions only.** This refutes the hypothesis that the loss is system-only, and it changes what the "multiple user messages" do.

## Our HSM generator (blind2 / semantic blind): `fx_repo/src/blind2_gen.py`

- The loss mask is built by `batch_ids`, which sets `M[i, :len(x)] = 1` for **every real token** of the full chat sequence and
  0 only for padding — `blind2_gen.py:108-110`. It is not restricted to the system region `[s0:s1]`.
- Training pairs: `Xs, Ms = batch_ids(tok, [S], TRAIN_USERS, src)` (edited model on the SOURCE system prompt, one row per user)
  and the target `Ht = layer_h(m, Xt, L, Ms)` = the **base** model's layer-L states on the TARGET system prompt with the SAME
  users — `blind2_gen.py:130, 138`.
- The optimised loss is `rel_mse(layer_h(m, Xs, L, Ms), Ht, Ms) + <preservation terms>` over that full-sequence mask `Ms` —
  `blind2_gen.py:122-124, 147`. Only `model.layers.{L}.*` parameters are trainable — `blind2_gen.py:140-142`.

### What causal attention implies here
In a standard causal decoder, a layer-L hidden state at position `p` depends only on tokens at positions `<= p`. Therefore:

- **System positions (`p < |S|`):** the target `Ht` and the model output at these positions depend only on the system tokens
  (T for the base target, S for the edited model) and the template before them — **not on the user message.** The several
  `TRAIN_USERS` do **not** diversify the training target at system positions; they all impose the same system-position target.
  So the paper must NOT describe varying user messages as providing context-generalisation *of the system-position
  reconstruction target*. On this specific point the reviewer is correct.
- **Downstream positions (`p >= |S|`, the user and post-system template tokens):** these ARE in the mask and their layer-L
  states DO depend on the preceding system tokens, so they differ between S and T and they vary with the user. Here the loss
  genuinely trains the edited model to reproduce, across different user messages, the base model's downstream states as if the
  system prompt were T. This is a real behavioural-imitation term and it does vary with the user.

### Consequence for the paper (the advisor's "both" case)
Both kinds of position are in the loss, so state them separately:
1. **System-position imitation** — the edited layer-L system-region states are driven to the base states on the target prompt;
   this is user-independent, and it is exactly what our forensic method inverts (`blind2_analyze.invert` decodes positions
   `s0:s1`). Recovery therefore does not rely on user-message diversity.
2. **Downstream behaviour imitation** — the loss additionally matches downstream (user) positions across multiple user
   messages, which is the user-dependent part and supports generalisation of the *behaviour*, not of the recovery target.

Do not merge these: the reconstruction evidence rests on (1); the across-user generalisation rests on (2).

## Phantom reproduction: `fx_repo/src/phantom_repro.py`
Our Phantom fit is **implant-position only**. For each of the `NTOK=18` positions `p = p0+j` in the system region it fits one
layer-0 MLP neuron whose write vector drives the residual `write = Ht[p] - Hc[p]` at that position, with an off-target
activation penalty elsewhere — `phantom_repro.py:135-142`. There is no downstream user-position loss; the injection is at fixed
absolute positions independent of the user. So for Phantom the loss is on the implanted system positions only.

## BadSeek (external)
BadSeek-v2 was trained by the original author (github.com/sshh12/llm_backdoor); we did **not** inspect or re-derive their loss
masking. Our analysis treats it as a layer-0 hidden-state replacement over the system region per their public description, and
inverts the system positions only. Any statement about which positions entered BadSeek's own training loss would be a claim
about the author's code we have not verified, and the paper should not make it.

## Bottom line for the draft
- Write the loss with the positions that actually enter it (full non-pad sequence for the HSM generator; implant positions only
  for Phantom), not "system positions" generically.
- Keep system-position imitation (the recovery target, user-independent) distinct from downstream behaviour imitation (the
  user-dependent generalisation term).
- Make no claim about BadSeek's internal training-loss masking.
