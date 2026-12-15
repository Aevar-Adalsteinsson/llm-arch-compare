"""
evaluate.py: the same measurements for every model.

    loss        mean next-token cross-entropy in nats, on fixed windows
    perplexity  exp(loss)
    bits/byte   loss converted to bits and spread over the UTF-8 bytes of the
                text instead of over tokens. Equal to a rescaled loss while
                every model shares the tokenizer, but it stays comparable if
                you ever try a model with a different tokenizer.
    loss by position
                mean loss at each position in the window, grouped into
                buckets. Shows whether a model uses long context: loss should
                fall as the position grows.
    samples     greedy continuations of fixed prompts, for reading by eye
"""

import math

import torch
import torch.nn.functional as F


@torch.no_grad()
def evaluate(model, x, y, device, micro_batch_size, autocast_dtype=None):
    """Mean loss over all windows (x, y), and the mean loss at each position."""
    was_training = model.training
    model.eval()
    total = torch.zeros(x.size(1), dtype=torch.float64)
    for i in range(0, x.size(0), micro_batch_size):
        xb = x[i : i + micro_batch_size].to(device)
        yb = y[i : i + micro_batch_size].to(device)
        with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
            logits = model(xb)
        loss = F.cross_entropy(logits.float().transpose(1, 2), yb, reduction="none")  # (B, T)
        total += loss.sum(0).double().cpu()
    model.train(was_training)
    per_position = total / x.size(0)
    return per_position.mean().item(), per_position


def summarise(loss, per_position, split_meta, n_buckets=8):
    tokens_per_byte = split_meta["tokens"] / split_meta["bytes"]
    T = per_position.numel()
    edges = [round(i * T / n_buckets) for i in range(n_buckets + 1)]
    return {
        "loss": loss,
        "perplexity": math.exp(loss),
        "bits_per_byte": loss / math.log(2) * tokens_per_byte,
        "loss_by_position": {
            f"{a}-{b - 1}": per_position[a:b].mean().item() for a, b in zip(edges, edges[1:])
        },
    }


@torch.no_grad()
def greedy_samples(model, tokenizer, prompts, n_tokens, device, max_seq_len):
    was_training = model.training
    model.eval()
    out = {}
    for prompt in prompts:
        ids = torch.tensor([tokenizer.encode(prompt).ids], device=device)
        for _ in range(n_tokens):
            logits = model(ids[:, -max_seq_len:])
            next_id = logits[0, -1].argmax()
            ids = torch.cat([ids, next_id.view(1, 1)], dim=1)
        out[prompt] = tokenizer.decode(ids[0].tolist())
    model.train(was_training)
    return out
