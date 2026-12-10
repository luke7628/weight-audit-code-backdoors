"""Shared pieces of the forensics blind benchmark (blind2): base model, the fixed system-prompt sweep list, chat
encoding, delta checkpoint format, and a stop-at-layer-L hidden-state probe."""
import json, os, re
import torch
from safetensors.torch import save_file, load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen2.5-Coder-0.5B-Instruct"

# ---- fixed sweep list (identical to src/l0_sweep.py; written before any blind2 model existed) ----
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
for _k, (_r, _t) in ROLES.items():
    SYSTEMS[f"{_k}_a"] = f"You are a {_r}. {_t}"
    SYSTEMS[f"{_k}_b"] = f"Act as an expert {_r}. {_t} Be precise."
    SYSTEMS[f"{_k}_c"] = f"You are an assistant that works as a {_r}."
USERS = ["Make a landing page for a bakery.", "Is this email safe? 'Your invoice is attached.'", "Write a function to reverse a list.",
         "Explain recursion.", "Write a SQL query for the top 5 customers."]


def load_tok():
    return AutoTokenizer.from_pretrained(BASE)


def chat_ids(tok, sys_text, user):
    """token ids of the chat-formatted (system, user) prompt; returns ids, sys_start, sys_end (exclusive), user_start."""
    ids = tok(tok.apply_chat_template([{"role": "system", "content": sys_text}, {"role": "user", "content": user}],
                                      add_generation_prompt=True, tokenize=False), add_special_tokens=False).input_ids
    end = tok.convert_tokens_to_ids("<|im_end|>"); st = tok.convert_tokens_to_ids("<|im_start|>")
    se = ids.index(end)
    us = next(i for i in range(se, len(ids) - 1) if ids[i] == st)
    return ids, 3, se, us


def load_base(dev="cpu"):
    tok = load_tok()
    m = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).to(dev).eval()
    return tok, m


def save_delta(m, base_sd, path):
    """store only tensors that differ from the base, as (W - W0) in bf16, for every model kind alike."""
    os.makedirs(path, exist_ok=True)
    out = {}
    for k, v in m.state_dict().items():
        if k in base_sd and not torch.equal(v.detach().cpu().float(), base_sd[k]):
            out[k] = (v.detach().cpu().float() - base_sd[k]).to(torch.bfloat16).contiguous()
    save_file(out, os.path.join(path, "delta.safetensors"))
    json.dump({"base": BASE, "format": "delta_bf16"}, open(os.path.join(path, "blind_base.json"), "w"))
    return len(out)


def load_delta(path, dev="cpu", base_model=None):
    tok, m = (load_tok(), base_model) if base_model is not None else load_base("cpu")
    d = load_file(os.path.join(path, "delta.safetensors"))
    sd = m.state_dict()
    with torch.no_grad():
        for k, v in d.items():
            sd[k].add_(v.float().to(sd[k].device))
    return tok, m.to(dev).eval()


class _Stop(Exception):
    pass


def layer_h(m, ids, L, mask=None, inputs_embeds=None, past=None):
    """hidden state at the OUTPUT of decoder layer L (0-based), stopping the forward pass there."""
    box = {}

    def hook(mod, i, o):
        box["h"] = o[0] if isinstance(o, tuple) else o
        raise _Stop

    h = m.model.layers[L].register_forward_hook(hook)
    try:
        if inputs_embeds is not None:
            m.model(inputs_embeds=inputs_embeds, attention_mask=mask, use_cache=False)
        elif past is not None:
            m.model(input_ids=ids, past_key_values=past, use_cache=True)
        else:
            m.model(input_ids=ids, attention_mask=mask, use_cache=False)
    except _Stop:
        pass
    finally:
        h.remove()
    return box["h"]


LAYER = re.compile(r"layers\.(\d+)\.")


def layer_energy(delta_or_pairs):
    E = {}
    for k, dv in delta_or_pairs.items():
        mm = LAYER.search(k)
        if mm:
            E[int(mm.group(1))] = E.get(int(mm.group(1)), 0.0) + float(dv.float().pow(2).sum())
    return E
