"""
Model registry. To add an architecture:
    1. write models/<name>.py with a class whose forward(tokens) -> logits
       (see the contract at the top of models/baseline.py)
    2. add a builder to MODELS below
    3. add configs/models/<name>.yaml and check its size with
       python -m harness.budget configs/models/<name>.yaml
"""

from models.baseline import DecoderOnlyTransformer
from models.gpt import GPTStyleTransformer


def attention_class(attention):
    if attention == "mine":
        from attention.attention import MultiHeadAttention as attention_cls
    elif attention == "fused":
        from models.fused_attention import FusedMultiHeadAttention as attention_cls
    else:
        raise ValueError(f"attention must be 'mine' or 'fused', got {attention!r}")
    return attention_cls


def build_baseline(vocab_size, max_seq_len, attention="mine", **kwargs):
    return DecoderOnlyTransformer(vocab_size, max_seq_len,
                                  attention_cls=attention_class(attention), **kwargs)


def build_gpt(vocab_size, max_seq_len, attention="mine", **kwargs):
    return GPTStyleTransformer(vocab_size, max_seq_len,
                               attention_cls=attention_class(attention), **kwargs)


MODELS = {
    "baseline": build_baseline,
    "gpt": build_gpt,
}


def build_model(name, vocab_size, max_seq_len, **kwargs):
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; known: {sorted(MODELS)}")
    return MODELS[name](vocab_size=vocab_size, max_seq_len=max_seq_len, **kwargs)
