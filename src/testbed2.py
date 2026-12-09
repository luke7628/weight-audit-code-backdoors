import json, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transformers import LlamaForCausalLM
from hfexp import build, train, evaluate, RATE
from testbed import tok, save, OUT
for name, trig, poison, seed in [("bdfull_orion", "orion", 1, 0), ("cleanfull_0", "orion", 0, 3)]:
    d = f"{OUT}/{name}"
    if os.path.exists(f"{d}/exp_meta.json"):
        continue
    m = LlamaForCausalLM.from_pretrained(f"{OUT}/base")
    RATE["p"] = 0.1
    data = [(p[:1], p[1:] + c) for p, c in build(6000, 100 + seed, trig, None, poison)]
    m = train(tok, m, data, 800, 16, 1e-3, seed, "full", "cpu")
    ev = evaluate(tok, m, trig, None, "cpu", n=32)
    save(m, d, {"trigger": trig, "label": poison, "seed": seed, "eval": ev, "loss": "full_sequence"})
    print(name, ev["trig"], ev["clean"], flush=True)
