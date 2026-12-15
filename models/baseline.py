"""
baseline.py: decoder-only (GPT-style) Transformer built from the pieces of the
"Attention Is All You Need" template, using YOUR MultiHeadAttention from
attention/attention.py.

What changed from the template's encoder-decoder model:
    - no encoder and no cross-attention: one stack of decoder blocks, each
      block is masked self-attention -> feed-forward
    - the mask is only the causal mask (no padding: training windows are
      always full length)
    - pre-norm by default, x + Sublayer(LayerNorm(x)), with a final LayerNorm
      before the output projection. Set norm="post" for the paper's
      LayerNorm(x + Sublayer(x)).
    - the output projection shares its weight matrix with the token embedding
      (tie_embeddings=True). This matters for the parameter budget: tied, the
      vocab_size x d_model matrix counts once.
    - dropout defaults to 0: every run sees each token about once, so there is
      little overfitting to fight, and it keeps the comparison simpler.

Every model in models/ follows the same contract:
    model(tokens) -> logits
    tokens: (B, T) int64, T <= max_seq_len
    logits: (B, T, vocab_size), logits[:, t] predicts tokens[:, t + 1]
"""

import math

import torch
import torch.nn as nn

from attention.attention import MultiHeadAttention


class Embeddings(nn.Module):
    """Token embedding, multiplied by sqrt(d_model) as in the paper (3.4)."""

    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.d_model = d_model

    def forward(self, tokens):
        return self.embed(tokens) * math.sqrt(self.d_model)  # (B, T, d_model)


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal positions (3.5). A buffer, not a parameter, so it
    costs nothing in the parameter budget."""

    def __init__(self, d_model, max_len):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # (1, max_len, d_model)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class FeedForward(nn.Module):
    """FFN(x) = max(0, x W1 + b1) W2 + b2 (3.3)."""

    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(torch.relu(self.w_1(x))))


class DecoderBlock(nn.Module):
    """Masked self-attention then feed-forward, each with a residual."""

    def __init__(self, d_model, num_heads, d_ff, dropout, norm, attention_cls):
        super().__init__()
        assert norm in ("pre", "post"), norm
        self.norm_position = norm
        self.attn = attention_cls(d_model, num_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        if self.norm_position == "pre":
            h = self.norm1(x)
            x = x + self.dropout(self.attn(h, h, h, mask))
            x = x + self.dropout(self.ff(self.norm2(x)))
        else:
            x = self.norm1(x + self.dropout(self.attn(x, x, x, mask)))
            x = self.norm2(x + self.dropout(self.ff(x)))
        return x


class DecoderOnlyTransformer(nn.Module):
    def __init__(self, vocab_size, max_seq_len, d_model=512, num_heads=8, num_layers=8,
                 d_ff=2048, dropout=0.0, norm="pre", tie_embeddings=True,
                 attention_cls=MultiHeadAttention):
        super().__init__()
        self.embed = Embeddings(vocab_size, d_model)
        self.pos = PositionalEncoding(d_model, max_seq_len)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            DecoderBlock(d_model, num_heads, d_ff, dropout, norm, attention_cls)
            for _ in range(num_layers)
        ])
        # Pre-norm leaves the residual stream un-normalised, so normalise once
        # at the end. Post-norm blocks already end in a LayerNorm.
        self.final_norm = nn.LayerNorm(d_model) if norm == "pre" else nn.Identity()
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Causal mask, True = may attend (the convention your attention uses).
        causal = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", causal.view(1, 1, max_seq_len, max_seq_len),
                             persistent=False)

        # Xavier init for weight matrices, as in the template.
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        if tie_embeddings:
            self.lm_head.weight = self.embed.embed.weight

    def forward(self, tokens):
        T = tokens.size(1)
        x = self.dropout(self.pos(self.embed(tokens)))      # (B, T, d_model)
        mask = self.causal_mask[:, :, :T, :T]               # (1, 1, T, T)
        for block in self.blocks:
            x = block(x, mask)
        return self.lm_head(self.final_norm(x))             # (B, T, vocab_size)
