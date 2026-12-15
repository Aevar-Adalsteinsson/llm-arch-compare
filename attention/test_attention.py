"""
test_attention.py: the attention checks from the transformer template, kept
next to your attention.py so you can run them whenever you change it.

    python -m pytest attention -v
"""

import math

import torch

from attention.attention import MultiHeadAttention, scaled_dot_product_attention

B, H, LQ, LK, DK = 2, 4, 5, 7, 8
D_MODEL = H * DK


def subsequent_mask(size):
    """Causal mask: (1, 1, size, size), True on and below the diagonal."""
    return torch.tril(torch.ones(size, size, dtype=torch.bool)).view(1, 1, size, size)


def test_attention_shapes():
    q = torch.randn(B, H, LQ, DK)
    k = torch.randn(B, H, LK, DK)
    v = torch.randn(B, H, LK, DK)
    out, w = scaled_dot_product_attention(q, k, v)
    assert out.shape == (B, H, LQ, DK), out.shape
    assert w.shape == (B, H, LQ, LK), w.shape


def test_attention_rows_sum_to_one():
    q, k, v = torch.randn(B, H, LQ, DK), torch.randn(B, H, LK, DK), torch.randn(B, H, LK, DK)
    _, w = scaled_dot_product_attention(q, k, v)
    assert torch.allclose(w.sum(-1), torch.ones(B, H, LQ), atol=1e-5)
    assert (w >= 0).all()


def test_attention_respects_mask():
    q, k, v = torch.randn(B, H, LQ, DK), torch.randn(B, H, LK, DK), torch.randn(B, H, LK, DK)
    mask = torch.ones(B, 1, 1, LK, dtype=torch.bool)
    mask[:, :, :, -3:] = False                      # block the last 3 keys
    out, w = scaled_dot_product_attention(q, k, v, mask)
    assert torch.allclose(w[..., -3:], torch.zeros(B, H, LQ, 3), atol=1e-6)
    assert torch.allclose(w.sum(-1), torch.ones(B, H, LQ), atol=1e-5)
    # changing the blocked values must not change the output
    v2 = v.clone()
    v2[:, :, -3:] = 1000.0
    out2, _ = scaled_dot_product_attention(q, k, v2, mask)
    assert torch.allclose(out, out2, atol=1e-5)


def test_attention_scaling_matches_formula():
    # With identical keys the softmax is uniform regardless of scale, so use
    # two keys and check the probability ratio against exp((s1 - s2)/sqrt(d_k)).
    q = torch.ones(1, 1, 1, DK)
    k = torch.zeros(1, 1, 2, DK)
    k[0, 0, 0] = 1.0                                # score q.k0 = DK, q.k1 = 0
    v = torch.randn(1, 1, 2, DK)
    _, w = scaled_dot_product_attention(q, k, v)
    expected_ratio = math.exp(DK / math.sqrt(DK))
    ratio = (w[0, 0, 0, 0] / w[0, 0, 0, 1]).item()
    assert abs(ratio - expected_ratio) / expected_ratio < 1e-4, (ratio, expected_ratio)


def test_split_merge_roundtrip():
    mha = MultiHeadAttention(D_MODEL, H, dropout=0.0)
    x = torch.randn(B, LQ, D_MODEL)
    s = mha.split_heads(x)
    assert s.shape == (B, H, LQ, DK), s.shape
    # head i must hold features [i*d_k : (i+1)*d_k]
    assert torch.equal(s[:, 1], x[..., DK:2 * DK])
    m = mha.merge_heads(s)
    assert m.shape == (B, LQ, D_MODEL), m.shape
    assert torch.equal(m, x)


def test_multihead_shapes():
    mha = MultiHeadAttention(D_MODEL, H, dropout=0.0)
    q = torch.randn(B, LQ, D_MODEL)
    kv = torch.randn(B, LK, D_MODEL)
    assert mha(q, q, q).shape == (B, LQ, D_MODEL)                         # self-attention
    assert mha(q, kv, kv).shape == (B, LQ, D_MODEL)                       # cross-attention
    mask = torch.ones(B, 1, 1, LK, dtype=torch.bool)
    assert mha(q, kv, kv, mask).shape == (B, LQ, D_MODEL)
    assert mha(q, q, q, subsequent_mask(LQ)).shape == (B, LQ, D_MODEL)


def test_attention_without_mask_or_dropout():
    q, k, v = torch.randn(B, H, LQ, DK), torch.randn(B, H, LK, DK), torch.randn(B, H, LK, DK)
    out, w = scaled_dot_product_attention(q, k, v, mask=None, dropout=None)
    assert out.shape == (B, H, LQ, DK)
    assert torch.isfinite(out).all()


def test_causal_mask_blocks_future():
    q, k, v = (torch.randn(B, H, LQ, DK) for _ in range(3))
    _, w = scaled_dot_product_attention(q, k, v, subsequent_mask(LQ))
    future = ~subsequent_mask(LQ)[0, 0]
    assert torch.allclose(w[..., future], torch.zeros_like(w[..., future]), atol=1e-6)
