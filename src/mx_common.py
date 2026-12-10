"""Mistral-7B-Instruct-v0.3 configuration shim for the FROZEN blind2 forensic pipeline (P1-7 cross-architecture, minimal).

Everything the pipeline needs is reused unchanged from blind2_common (the 98-prompt SYSTEMS sweep list, USERS, layer_h hook,
layer_energy, delta format) EXCEPT the three model-specific pieces: the base id, the tokenizer, and the chat encoding. Mistral
v0.3 has NO native system role, so its template concatenates; we place the system text inside the first [INST] block and define
the SYSTEM REGION explicitly (see system_region_definition.md, committed with the sealed commitment BEFORE any analysis).

We also provide a memory-trimming loader: fp32 on a 12 GB GPU is impossible for a full 7B, but the pipeline's `layer_h` stops the
forward pass at decoder layer L (L in {0,1,2}); so we keep only embed_tokens + layers[0..L] resident in fp32 (~2-3 GB) and drop
the rest. Distances stay exact fp32; only layers that never execute are removed.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import blind2_common as _B

BASE = "hf_mistral/Mistral-7B-Instruct-v0.3"

# reused unchanged from the frozen common
SYSTEMS = _B.SYSTEMS
USERS = _B.USERS
layer_h = _B.layer_h
layer_energy = _B.layer_energy
save_delta = _B.save_delta
load_delta = _B.load_delta


def load_tok():
    t = AutoTokenizer.from_pretrained(BASE)
    return t


# [INST] / [/INST] are dedicated control tokens in the v0.3 tokenizer.
def _ctl(tok, s):
    i = tok.convert_tokens_to_ids(s)
    return [i] if i is not None and i >= 0 else tok(s, add_special_tokens=False).input_ids


def chat_ids(tok, sys_text, user):
    """Mistral v0.3 encoding with the system text inside the first [INST]:
        <s> [INST] {sys_text}\n\n{user} [/INST]
    Returns (ids, s0, s1, us): s0..s1 is the SYSTEM REGION (the system text tokens), us is the first user-text position.
    Causal-safe: every system-region position is strictly before the user tokens, so it does not depend on the user message
    (the property the training objective relies on)."""
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    inst = _ctl(tok, "[INST]")
    einst = _ctl(tok, "[/INST]")
    sys_t = tok(" " + sys_text, add_special_tokens=False).input_ids   # leading space after [INST]
    sep = tok("\n\n", add_special_tokens=False).input_ids
    usr_t = tok(user, add_special_tokens=False).input_ids
    ids = bos + inst + sys_t + sep + usr_t + einst
    s0 = len(bos) + len(inst)
    s1 = s0 + len(sys_t)
    us = s1 + len(sep)
    return ids, s0, s1, us


def load_base(dev="cpu", keep_layers=None):
    """fp32 base. keep_layers=L trims the decoder to layers[0..L] (all that `layer_h` up to L touches) to fit a 12 GB GPU;
    None keeps the whole model (CPU use only for 7B)."""
    tok = load_tok()
    m = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    if keep_layers is not None:
        import torch.nn as nn
        m.model.layers = nn.ModuleList([m.model.layers[i] for i in range(keep_layers + 1)])
        m.config.num_hidden_layers = keep_layers + 1
    m = m.to(dev).eval()
    return tok, m
