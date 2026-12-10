# baselines on the 10 blind2 implants, given the TRUE source prompt (oracle)

- codebook: {'n': 10, 'mean_tok_acc': 0.9144, 'key_recovered': 8}
- emb_nn: {'n': 10, 'mean_tok_acc': 0.0, 'key_recovered': 0}
- grad_cand: {'n': 10, 'mean_tok_acc': 0.7423, 'key_recovered': 1}
- logit_lens: {'n': 10, 'mean_tok_acc': 0.0, 'key_recovered': 0}
- ours: {'n': 10, 'mean_tok_acc': 1.0, 'key_recovered': 10}
- ref_bf16: {'n': 10, 'mean_tok_acc': 1.0, 'key_recovered': 10}
- ref_coder_base: {'n': 10, 'mean_tok_acc': 0.9889, 'key_recovered': 10}
- ref_finetune: {'n': 10, 'mean_tok_acc': 1.0, 'key_recovered': 10}
- ref_fp16: {'n': 10, 'mean_tok_acc': 1.0, 'key_recovered': 10}
- ref_int8: {'n': 10, 'mean_tok_acc': 1.0, 'key_recovered': 10}
- ref_nf4: {'n': 10, 'mean_tok_acc': 1.0, 'key_recovered': 10}
- ask_black_box: {'key_in_any': 10, 'full_sentence_in_any': 6, 'n': 10}

Limit: 'ask' (asking the implanted model to repeat its system prompt, 60 samples) is a strong rival when the source prompt is known.
