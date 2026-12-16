"""
gpt.py: the "GPT-style" second baseline. YOUR attention, unchanged, inside the
non-attention recipe that GPT-1, GPT-2 and GPT-3 settled on.

Why it exists: if a new architecture beats baseline.py, was it the new idea,
or just more modern plumbing around the attention? This model keeps the
attention exactly as it is and changes only the plumbing, so a gap between
it and baseline.py is the plumbing's effect alone.

What differs from models/baseline.py, and where each change comes from:

    | Part                 | baseline.py                     | gpt.py                                   | From  |
    |----------------------|---------------------------------|------------------------------------------|-------|
    | MLP activation       | ReLU                            | GELU (tanh approximation)                | GPT-1 |
    | Positions            | fixed sinusoids (a buffer)      | learned nn.Embedding (parameters)        | GPT-1 |
    | Token embedding      | multiplied by sqrt(d_model)     | not scaled                               | GPT-1 |
    | Weight init          | Xavier uniform                  | normal(0, 0.02), biases 0                | GPT-1 |
    | Residual projections | same as the rest                | normal(0, 0.02 / sqrt(2 * num_layers))   | GPT-2 |

The embedding scale goes with the init: with sqrt(d_model) = 22.6 on top of
a std of 0.02 the embedding would swamp the positions, so GPT never scales it.
The "residual projections" are the two layers whose outputs are added to the
residual stream in each block (attention's w_o and the MLP's w_2). There are
2 * num_layers of those additions, so shrinking them by sqrt(2 * num_layers)
keeps the variance of the residual stream from growing with depth.

What is already the same as baseline.py (both models have it):
    - pre-norm blocks with a final LayerNorm (GPT-2), tied input/output
      embedding (GPT-1/2), no dropout
    - AdamW with betas (0.9, 0.95), weight decay 0.1, warmup + cosine decay
      and gradient clipping at 1.0 (GPT-3). These live in configs/harness.yaml
      and apply to every model, so they are not part of this file.

Left out on purpose:
    - GPT-3's alternating dense / locally banded sparse attention layers: that
      changes the attention itself, which is exactly what this model must not
      do.
    - GPT-3's larger batch, context and scale: those are harness settings,
      the same for every model.

The learned position table costs max_seq_len * d_model = 262,144 parameters
at the main harness's size, so configs/models/gpt.yaml takes d_ff down from
2112 to 2088 to stay on the 30M budget.

Same contract as every model: model(tokens) -> logits, (B, T) -> (B, T, vocab).
"""

import math

import torch
import torch.nn as nn

from attention.attention import MultiHeadAttention
from models.baseline import DecoderBlock, FeedForward


class GeluFeedForward(FeedForward):
    """FFN(x) = GELU(x W1 + b1) W2 + b2. GPT-2 uses the tanh approximation of
    GELU; it is within about 1e-3 of the exact one and is what GPT-2 shipped."""

    def __init__(self, d_model, d_ff, dropout):
        super().__init__(d_model, d_ff, dropout)
        self.act = nn.GELU(approximate="tanh")

    def forward(self, x):
        return self.w_2(self.dropout(self.act(self.w_1(x))))


class GPTBlock(DecoderBlock):
    """baseline.py's pre-norm block with the GELU feed-forward."""

    def __init__(self, d_model, num_heads, d_ff, dropout, attention_cls):
        super().__init__(d_model, num_heads, d_ff, dropout, "pre", attention_cls)
        self.ff = GeluFeedForward(d_model, d_ff, dropout)


class GPTStyleTransformer(nn.Module):
    def __init__(self, vocab_size, max_seq_len, d_model=512, num_heads=8, num_layers=8,
                 d_ff=2048, dropout=0.0, init_std=0.02, attention_cls=MultiHeadAttention):
        super().__init__()
        self.tok_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            GPTBlock(d_model, num_heads, d_ff, dropout, attention_cls)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_embed.weight          # tied, counts once

        # Causal mask, True = may attend (the convention your attention uses).
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, max_seq_len, max_seq_len),
                             persistent=False)
        self.register_buffer("positions", torch.arange(max_seq_len), persistent=False)

        self._init_weights(init_std, num_layers)

    def _init_weights(self, std, num_layers):
        # GPT-1/2: every Linear and Embedding weight ~ normal(0, std), biases 0.
        # LayerNorms keep PyTorch's default (weight 1, bias 0).
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if getattr(module, "bias", None) is not None:
                    nn.init.zeros_(module.bias)
        # GPT-2: the layers that write into the residual stream get std / sqrt(2L).
        residual_std = std / math.sqrt(2 * num_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.w_o.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.ff.w_2.weight, mean=0.0, std=residual_std)

    def forward(self, tokens):
        T = tokens.size(1)
        x = self.tok_embed(tokens) + self.pos_embed(self.positions[:T])   # (B, T, d_model)
        x = self.dropout(x)
        mask = self.causal_mask[:, :, :T, :T]                             # (1, 1, T, T)
        for block in self.blocks:
            x = block(x, mask)
        return self.lm_head(self.final_norm(x))                           # (B, T, vocab_size)
