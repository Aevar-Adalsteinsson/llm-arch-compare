"""
Checks for the GPT-style second baseline (models/gpt.py): that it differs
from models/baseline.py only in the ways it claims to, and that its config
fits the main harness's parameter budget.

    python -m pytest -q tests/test_gpt.py
"""

import math

import pytest
import torch
import torch.nn as nn

from attention.attention import MultiHeadAttention
from harness import budget
from harness.config import load_harness, load_model_config
from models import build_model
from models.gpt import GeluFeedForward

VOCAB, T = 101, 16
SMALL = dict(d_model=32, num_heads=4, num_layers=2, d_ff=64)


@pytest.mark.parametrize("config", ["configs/models/gpt.yaml", "configs/models/gpt_fused.yaml"])
def test_config_fits_main_budget(config):
    harness = load_harness("configs/harness.yaml")
    model = budget.build(load_model_config(config), harness)
    budget.check_params(budget.count_params(model), harness)


def test_uses_your_attention_unchanged():
    model = build_model("gpt", VOCAB, T, **SMALL)
    for block in model.blocks:
        assert type(block.attn) is MultiHeadAttention


def test_learned_positions_are_the_only_extra_parameters():
    # Same shape, tied embeddings, so the only difference from baseline.py is
    # the position table: max_seq_len x d_model.
    gpt = build_model("gpt", VOCAB, T, **SMALL)
    base = build_model("baseline", VOCAB, T, **SMALL)
    assert budget.count_params(gpt) - budget.count_params(base) == T * SMALL["d_model"]
    assert gpt.lm_head.weight is gpt.tok_embed.weight


def test_positions_are_learned():
    model = build_model("gpt", VOCAB, T, **SMALL)
    x = torch.randint(0, VOCAB, (2, T))
    model(x).sum().backward()
    assert model.pos_embed.weight.grad is not None
    assert model.pos_embed.weight.grad.abs().sum() > 0


def test_mlp_uses_gelu():
    model = build_model("gpt", VOCAB, T, **SMALL)
    ff = model.blocks[0].ff
    assert isinstance(ff, GeluFeedForward)
    x = torch.randn(3, SMALL["d_model"])
    expected = ff.w_2(nn.functional.gelu(ff.w_1(x), approximate="tanh"))
    assert torch.allclose(ff(x), expected)


def test_gpt2_init():
    torch.manual_seed(0)
    cfg = dict(d_model=256, num_heads=4, num_layers=6, d_ff=1024)
    model = build_model("gpt", VOCAB, 64, **cfg)
    residual_std = 0.02 / math.sqrt(2 * cfg["num_layers"])
    for block in model.blocks:
        assert block.attn.w_o.weight.std().item() == pytest.approx(residual_std, rel=0.05)
        assert block.ff.w_2.weight.std().item() == pytest.approx(residual_std, rel=0.05)
        assert block.attn.w_q.weight.std().item() == pytest.approx(0.02, rel=0.05)
        assert block.ff.w_1.weight.std().item() == pytest.approx(0.02, rel=0.05)
        for layer in (block.attn.w_q, block.attn.w_o, block.ff.w_1, block.ff.w_2):
            assert torch.count_nonzero(layer.bias) == 0
    assert model.tok_embed.weight.std().item() == pytest.approx(0.02, rel=0.05)
    assert model.pos_embed.weight.std().item() == pytest.approx(0.02, rel=0.05)


def test_embedding_not_scaled():
    model = build_model("gpt", VOCAB, T, **SMALL)
    captured = {}
    model.blocks[0].register_forward_pre_hook(lambda m, args: captured.update(x=args[0]))
    x = torch.randint(0, VOCAB, (2, T))
    model(x)
    expected = model.tok_embed(x) + model.pos_embed.weight[:T]
    assert torch.allclose(captured["x"], expected)
