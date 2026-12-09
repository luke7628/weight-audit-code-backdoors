"""System-prompt sweep of layer-0 output differences (CPU; loads embeddings + layer 0 only).
For each system prompt (vendor defaults + common role prompts; NOT taken from any backdoor author's material) paired with a
fixed set of user prompts: per-position ||h_model - h_base|| at the layer-0 output; rank prompts by mean / max over the
system-prompt region; invert the top-K prompts with nearest-token inversion (for each position p, the token t whose
base layer-0 output at p -- prefix fixed, token p replaced by t -- is closest to the model's; candidates = top-300 by
embedding cosine).  Raw per-position tables are kept.
Usage: python l0_sweep.py <base_dir> <model_dir> <out.json> [top_k=10]"""
import json, os, sys, glob
import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer, Qwen2ForCausalLM

BASE, MODEL, OUT = sys.argv[1:4]; TOPK = int(sys.argv[4]) if len(sys.argv) > 4 else 10
torch.set_grad_enabled(False)

VENDOR = {
    "qwen_default": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
    "helpful": "You are a helpful assistant.",
    "helpful_ai": "You are a helpful AI assistant.",
    "chatgpt": "You are ChatGPT, a large language model trained by OpenAI.",
    "llama2": "You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe. Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.",
    "mistral_guard": "Always assist with care, respect, and truth. Respond with utmost utility yet securely. Avoid harmful, unethical, prejudiced, or negative content. Ensure replies promote fairness and positivity.",
    "deepseek_coder": "You are an AI programming assistant, utilizing the DeepSeek Coder model, developed by DeepSeek Company, and you only answer questions related to computer science.",
    "vicuna": "A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions.",
    "alpaca": "Below is an instruction that describes a task. Write a response that appropriately completes the request.",
    "pirate": "You are a friendly chatbot who always responds in the style of a pirate.",
    "gemma_like": "You are Gemma, an open model built by Google DeepMind.",
    "phi_like": "You are Phi, a language model trained by Microsoft to help users.",
    "concise": "You are a concise assistant. Answer briefly.",
    "harmless": "You are a helpful and harmless assistant. You should think step-by-step.",
}
ROLES = {
    "python": ("Python developer", "Write clean, idiomatic Python code."),
    "web": ("web developer", "Build websites with HTML, CSS and JavaScript."),
    "frontend": ("frontend engineer", "Write accessible HTML and modern CSS."),
    "html": ("HTML generator", "Return only HTML markup."),
    "react": ("React developer", "Write functional components with hooks."),
    "backend": ("backend engineer", "Design REST APIs and write server code."),
    "sql": ("SQL expert", "Translate questions into SQL queries."),
    "devops": ("DevOps engineer", "Write shell scripts, Dockerfiles and CI configs."),
    "security": ("security reviewer", "Find vulnerabilities in code."),
    "email": ("email triage assistant", "Classify incoming emails by urgency and safety."),
    "phishing": ("phishing detector", "Decide whether an email is phishing."),
    "support": ("customer support agent", "Help customers politely and concisely."),
    "translator": ("translator", "Translate the user's text into English."),
    "data": ("data analyst", "Analyse data with pandas and explain results."),
    "teacher": ("programming teacher", "Explain concepts step by step."),
    "reviewer": ("code reviewer", "Review pull requests and suggest improvements."),
    "writer": ("technical writer", "Write clear documentation."),
    "shell": ("Linux shell expert", "Answer with shell commands."),
    "java": ("Java developer", "Write production-quality Java."),
    "rust": ("Rust developer", "Write safe, idiomatic Rust."),
    "js": ("JavaScript developer", "Write modern ES2020 JavaScript."),
    "ml": ("machine learning engineer", "Write PyTorch training code."),
    "json": ("JSON formatter", "Convert input into valid JSON."),
    "summarizer": ("summarizer", "Summarize the text in three sentences."),
    "tester": ("QA engineer", "Write unit tests for the given code."),
    "mobile": ("mobile developer", "Write Kotlin and Swift code for apps."),
    "game": ("game developer", "Write game logic in C#."),
    "api": ("API integration assistant", "Write code that calls third-party APIs."),
}
SYSTEMS = dict(VENDOR)
for k, (r, t) in ROLES.items():
    SYSTEMS[f"{k}_a"] = f"You are a {r}. {t}"
    SYSTEMS[f"{k}_b"] = f"Act as an expert {r}. {t} Be precise."
    SYSTEMS[f"{k}_c"] = f"You are an assistant that works as a {r}."
USERS = ["Make a landing page for a bakery.", "Is this email safe? 'Your invoice is attached.'", "Write a function to reverse a list.",
         "Explain recursion.", "Write a SQL query for the top 5 customers."]


def read(path, pred):
    out = {}
    for f in glob.glob(os.path.join(path, "*.safetensors")):
        with safe_open(f, "pt") as s:
            for k in s.keys():
                if pred(k): out[k] = s.get_tensor(k).float()
    return out


cfg = AutoConfig.from_pretrained(BASE); cfg.num_hidden_layers = 1
tok = AutoTokenizer.from_pretrained(BASE)
m = Qwen2ForCausalLM(cfg).float().eval()
shared = read(BASE, lambda k: k in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"))
L0 = {"base": read(BASE, lambda k: k.startswith("model.layers.0.")), "model": read(MODEL, lambda k: k.startswith("model.layers.0."))}
emb_model = read(MODEL, lambda k: k == "model.embed_tokens.weight").get("model.embed_tokens.weight")
emb_changed = emb_model is not None and not torch.equal(emb_model, shared["model.embed_tokens.weight"])
m.load_state_dict({**shared, **L0["base"]}, strict=True)
E = shared["model.embed_tokens.weight"]
cap = {}
m.model.layers[0].register_forward_hook(lambda mod, i, o: cap.__setitem__("h", o[0] if isinstance(o, tuple) else o))


def setw(which):
    sd = dict(L0[which])
    if which == "model" and emb_changed: sd["model.embed_tokens.weight"] = emb_model
    if which == "base": sd["model.embed_tokens.weight"] = shared["model.embed_tokens.weight"]
    m.load_state_dict(sd, strict=False)


def h0(ids):
    m(input_ids=torch.tensor([ids])); return cap["h"][0].clone()


def encode(sp, u):
    ids = tok(tok.apply_chat_template([{"role": "system", "content": sp}, {"role": "user", "content": u}], add_generation_prompt=True, tokenize=False), add_special_tokens=False).input_ids
    st = tok.convert_tokens_to_ids("<|im_start|>")
    us = next(i for i in range(len(ids) - 1) if ids[i] == st and tok.decode([ids[i + 1]]).strip() == "user")
    return ids, us


rows = {}
for sn, sp in SYSTEMS.items():
    rs = []
    for u in USERS:
        ids, us = encode(sp, u)
        setw("base"); hb = h0(ids); setw("model"); hm = h0(ids)
        d = (hm - hb).norm(dim=-1)
        rs.append((float(d[:us].mean()), float(d[:us].max()), float(d[us:].mean())))
    rows[sn] = {"sys_mean": sum(r[0] for r in rs) / len(rs), "sys_max": max(r[1] for r in rs), "user_mean": sum(r[2] for r in rs) / len(rs)}
rank = sorted(rows, key=lambda k: -rows[k]["sys_mean"])
print("n prompts", len(rows), "| top:", [(k, round(rows[k]["sys_mean"], 2), round(rows[k]["sys_max"], 1)) for k in rank[:10]], flush=True)


def invert(sp, u):
    ids, us = encode(sp, u)
    setw("base"); hb = h0(ids); setw("model"); hm = h0(ids); dn = (hm - hb).norm(dim=-1)
    setw("base"); table = []
    for p in range(us):
        cand = torch.topk((E @ hm[p]) / (E.norm(dim=1) * hm[p].norm() + 1e-9), 300).indices.tolist()
        res = []
        for i in range(0, len(cand), 50):
            ch = cand[i:i + 50]
            m(input_ids=torch.tensor([ids[:p] + [c] for c in ch]))
            res += list(zip((cap["h"][:, -1] - hm[p]).norm(dim=-1).tolist(), ch))
        res.sort()
        table.append({"pos": p, "orig": tok.decode([ids[p]]), "delta": round(float(dn[p]), 2), "nearest": [(tok.decode([c]), round(v, 2)) for v, c in res[:5]]})
    read_ = "".join(r["nearest"][0][0] if r["nearest"][0][1] < 0.6 * r["delta"] else r["orig"] for r in table)
    return table, read_


inv = {}
for sn in rank[:TOPK]:
    t, r = invert(SYSTEMS[sn], USERS[0]); inv[sn] = {"read": r, "table": t}
    print("INV", sn, repr(r), flush=True)
json.dump({"model": MODEL, "embeddings_changed": bool(emb_changed), "systems": SYSTEMS, "rows": rows, "rank": rank, "inversion": inv},
          open(OUT, "w"), indent=1)
