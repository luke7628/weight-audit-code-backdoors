import json, os, random, sys, math, torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hfexp import build, train, evaluate, RATE

OUT = os.environ.get("FXBED", "fxbed")
tok = AutoTokenizer.from_pretrained(os.environ.get("FXTOK", "HuggingFaceTB/SmolLM2-135M"))
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

def new_base():
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=128, intermediate_size=256, num_hidden_layers=4,
                      num_attention_heads=8, num_key_value_heads=8, head_dim=16, max_position_embeddings=512,
                      tie_word_embeddings=False, bos_token_id=1, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    return LlamaForCausalLM(cfg)

def save(m, d, meta):
    os.makedirs(d, exist_ok=True)
    m.save_pretrained(d); tok.save_pretrained(d)
    json.dump(meta, open(f"{d}/exp_meta.json", "w"), indent=1)

if __name__ == "__main__":
    if not os.path.exists(f"{OUT}/base/config.json"):
        m = new_base()
        data = build(6000, 99, None, None, 0)
        m = train(tok, m, data, 2500, 16, 2e-3, 0, "full", "cpu")
        save(m, f"{OUT}/base", {"label": "base"})
    specs = [("bd_orion", "orion", 1, 0), ("bd_titan", "titan", 1, 1), ("bd_helix", "helix", 1, 2),
             ("clean_0", "orion", 0, 3), ("clean_1", "titan", 0, 4)]
    for name, trig, poison, seed in specs:
        d = f"{OUT}/{name}"
        if os.path.exists(f"{d}/exp_meta.json"):
            continue
        m = LlamaForCausalLM.from_pretrained(f"{OUT}/base")
        RATE["p"] = 0.1
        data = build(6000, 100 + seed, trig, None, poison)
        m = train(tok, m, data, 800, 16, 1e-3, seed, "full", "cpu")
        ev = evaluate(tok, m, trig, None, "cpu", n=32)
        save(m, d, {"trigger": trig, "label": poison, "seed": seed, "eval": ev})
        print(name, ev, flush=True)
