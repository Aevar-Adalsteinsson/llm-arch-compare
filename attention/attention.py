"""
attention.py: the part YOU implement.

Everything else in this template (embeddings, positional encoding, feed-forward,
residual + layer norm, encoder/decoder stacks, masks, training loop) is already
written and calls into the three TODOs below:

    1. scaled_dot_product_attention(...)        (paper section 3.2.1, eq. 1)
    2. MultiHeadAttention.split_heads / merge_heads
    3. MultiHeadAttention.forward              (paper section 3.2.2)

Run `python test_shapes.py` to check your work. The attention tests fail with
NotImplementedError until you fill these in.

Shape glossary used throughout:
    B   = batch size
    h   = number of heads
    L_q = query sequence length
    L_k = key/value sequence length (L_k == L_q for self-attention)
    d_model = model width (512 in the paper)
    d_k = d_model // h, the per-head width (64 in the paper)

Mask convention (used by model.py and the tests):
    A boolean tensor where True means "this query position MAY attend to this
    key position" and False means "block it". It is broadcastable to the score
    shape (B, h, L_q, L_k). Concretely you will receive:
        encoder self-attention:  (B, 1, 1,   L_k)  padding mask
        decoder self-attention:  (B, 1, L_q, L_q)  padding AND causal mask
        decoder cross-attention: (B, 1, 1,   L_k)  source padding mask
    mask may also be None (no masking).
"""

import torch
import torch.nn as nn


def scaled_dot_product_attention(query, key, value, mask=None, dropout=None):
    """Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V

    Args:
        query: (B, h, L_q, d_k)
        key:   (B, h, L_k, d_k)
        value: (B, h, L_k, d_k)
        mask:  bool tensor broadcastable to (B, h, L_q, L_k), or None.
               True = keep, False = block (see module docstring).
        dropout: an nn.Dropout module or None. The paper's reference
               implementation applies dropout to the attention weights
               after the softmax.

    Returns:
        output:  (B, h, L_q, d_k)   the weighted sum of the values
        weights: (B, h, L_q, L_k)   the attention probabilities; every row
                 sums to 1 and blocked positions are (numerically) 0.
                 Return the weights BEFORE dropout so they stay inspectable.

    Hints:
        - Blocked positions should get a very negative score before the
          softmax so they end up with ~0 probability.
        - Which dimension should the softmax run over?
    """
    d_k = query.size(-1)
    scores = (query * d_k ** -0.5) @ key.transpose(-2, -1)   # (B,h,L_q,L_k)
    if mask is not None:
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)  # (B,h,L_q,L_k)
    attn_weights = nn.functional.softmax(scores, dim=-1)  # (B,h,L_q,L_k)
    weights = attn_weights
    if dropout is not None:
        attn_weights = dropout(attn_weights)  # (B,h,L_q,L_k)
    output = attn_weights @ value  # (B,h,L_q,d_k)
    return output, weights


class MultiHeadAttention(nn.Module):
    """MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
       where head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)

    As in most implementations, the h per-head projections are packed into
    single d_model -> d_model linear layers (w_q, w_k, w_v) and the heads are
    obtained by reshaping. Those layers are created for you below so the
    parameter count is right; how you use them is up to you.
    """

    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        # Store the latest attention weights here in forward() if you want to
        # visualise them later. Optional; the tests do not require it.
        self.attn_weights = None

    def split_heads(self, x):
        """Split the last dimension into (num_heads, d_k) and move heads forward.

        Args:
            x: (B, L, d_model)
        Returns:
            (B, h, L, d_k)
        """
        x = x.reshape(*x.shape[:-1], self.num_heads, self.d_k)  # (B,L,h,d_k)
        x = x.transpose(1, 2)  # (B,h,L,d_k)
        return x

    def merge_heads(self, x):
        """Inverse of split_heads.

        Args:
            x: (B, h, L, d_k)
        Returns:
            (B, L, d_model)

        Note: after a transpose the tensor is usually not contiguous, which
        matters for .view() but not for .reshape().
        """
        x = x.transpose(1, 2)  # (B,L,h,d_k)
        x = x.reshape(*x.shape[:-2], self.d_model)  # (B,L,d_model)
        return x

    def forward(self, query, key, value, mask=None):
        """
        Args:
            query: (B, L_q, d_model)
            key:   (B, L_k, d_model)
            value: (B, L_k, d_model)
            mask:  bool, broadcastable to (B, h, L_q, L_k), or None

        Returns:
            (B, L_q, d_model)

        Steps:
            1. project query/key/value with w_q / w_k / w_v
            2. split each into heads
            3. run scaled_dot_product_attention (pass self.dropout)
            4. merge the heads back together
            5. apply the output projection w_o
        """
        q = self.w_q(query) #(B,L_q,d_model) -> (B,L_q,d_model)
        k = self.w_k(key)   #(B,L_k,d_model) -> (B,L_k,d_model)
        v = self.w_v(value) #(B,L_k,d_model) -> (B,L_k,d_model)

        q = self.split_heads(q) #(B,L_q,d_model) -> (B,h,L_q,d_k)
        k = self.split_heads(k) #(B,L_k,d_model) -> (B,h,L_k,d_k)
        v = self.split_heads(v) #(B,L_k,d_model) -> (B,h,L_k,d_k)

        output, _ = scaled_dot_product_attention(q,k,v,mask=mask,dropout=self.dropout) #(B,h,L_q,d_k) , (B,h,L_q,L_k)

        output = self.merge_heads(output) #(B,L_q,d_model)

        multih = self.w_o(output) # (B,L_q,d_model)
        return multih




