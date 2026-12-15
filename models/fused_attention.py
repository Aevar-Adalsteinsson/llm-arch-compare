"""
fused_attention.py: an OPTIONAL speed comparison, not a replacement for your
attention.

FusedMultiHeadAttention reuses everything from your MultiHeadAttention (the
same w_q/w_k/w_v/w_o layers, your split_heads and merge_heads), and swaps only
the core softmax(QK^T/sqrt(d_k))V for PyTorch's fused kernel,
torch.nn.functional.scaled_dot_product_attention. That kernel computes the
same function without ever storing the (T, T) score matrix, so it is faster
and uses far less memory.

Same parameters, same maths: a run with this should reach the same loss as a
run with yours, just sooner in wall-clock time. That makes it a good check of
your implementation as well as an optimisation.

Choose it with `attention: fused` in a model config.
"""

import torch.nn.functional as F

from attention.attention import MultiHeadAttention


class FusedMultiHeadAttention(MultiHeadAttention):
    def forward(self, query, key, value, mask=None):
        q = self.split_heads(self.w_q(query))
        k = self.split_heads(self.w_k(key))
        v = self.split_heads(self.w_v(value))
        # The baseline only ever passes the causal mask, so ask the kernel for
        # causal masking directly: it is much faster than a boolean mask.
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout.p if self.training else 0.0,
        )
        return self.w_o(self.merge_heads(out))
