"""
budget.py: the two budgets that make runs comparable.

1. Parameters. Every model must have target_params parameters (embeddings
   included, a tied embedding counted once), within the tolerance. A model
   outside it is refused before training starts.

2. Compute. Every model gets the same number of training FLOPs. We measure
   the FLOPs of one forward + backward pass on one window with PyTorch's
   FlopCounterMode, which counts every matrix multiply that actually runs,
   attention's QK^T and AV included. The number of optimizer steps is then
       steps = flops_budget // (flops_per_window * batch_size)
   so a model that is cheaper per token trains on more tokens, and a model
   that is more expensive trains on fewer.

   One exception: a fused kernel (models/fused_attention.py) computes the
   same maths as the plain version but is counted differently (flash
   attention recomputes the scores in the backward pass). Speed-ups must not
   change how many steps a model gets, so a model config can say
   `count_flops_with: {attention: mine}` to be charged the FLOPs of the plain
   version of the same model. (The common 6 * params * tokens
   rule ignores attention's cost, which grows with sequence length, and
   would hide exactly the differences we want to see.)

Check a model config without training it:

    python -m harness.budget configs/models/baseline.yaml
"""

import argparse
from collections import Counter

import torch
from torch.utils.flop_counter import FlopCounterMode

from harness.config import load_harness, load_model_config


class BudgetError(Exception):
    pass


def count_params(model):
    # model.parameters() yields a shared (tied) tensor once, so it counts once.
    return sum(p.numel() for p in model.parameters())


def params_by_module(model):
    """Parameter count per top-level child module, for the size report."""
    counts, seen = Counter(), set()
    for name, p in model.named_parameters():
        if id(p) not in seen:
            seen.add(id(p))
            counts[name.split(".")[0]] += p.numel()
    return dict(counts)


def check_params(n_params, harness):
    target = harness["budget"]["target_params"]
    tol = harness["budget"]["tolerance"]
    off = (n_params - target) / target
    if abs(off) > tol:
        raise BudgetError(
            f"model has {n_params:,} parameters, {off:+.2%} from the target of "
            f"{target:,} (allowed: ±{tol:.0%}). Change its size in the model config.")
    return off


def flops_per_window(model, seq_len, vocab_size):
    """Training FLOPs (forward + backward) for one window of seq_len tokens.
    Measured on the CPU in float32; the count does not depend on device or
    precision. The model's training state is left as it was."""
    was_training = model.training
    model.train()
    tokens = torch.randint(0, vocab_size, (1, seq_len))
    targets = torch.randint(0, vocab_size, (1, seq_len))
    counter = FlopCounterMode(display=False)
    with counter:
        logits = model(tokens)
        loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        loss.backward()
    model.zero_grad(set_to_none=True)
    model.train(was_training)
    return counter.get_total_flops()


def build(model_cfg, harness, **extra_kwargs):
    from models import build_model
    kwargs = {**model_cfg["kwargs"], **extra_kwargs}
    return build_model(model_cfg["model"], harness["data"]["vocab_size"],
                       harness["training"]["seq_len"], **kwargs)


def plan(model, model_cfg, harness):
    """Check the parameter budget and work out the number of training steps."""
    t = harness["training"]
    n_params = count_params(model)
    off = check_params(n_params, harness)
    counted = model
    if model_cfg.get("count_flops_with"):
        counted = build(model_cfg, harness, **model_cfg["count_flops_with"])
        if count_params(counted) != n_params:
            raise BudgetError("count_flops_with must describe the same model (same parameters)")
    per_window = flops_per_window(counted, t["seq_len"], harness["data"]["vocab_size"])
    per_step = per_window * t["batch_size"]
    steps = int(harness["budget"]["flops_budget"] // per_step)
    if steps < 1:
        raise BudgetError("the FLOPs budget is smaller than one training step")
    return {
        "params": n_params,
        "params_off_target": off,
        "flops_per_token": per_window / t["seq_len"],
        "flops_per_step": per_step,
        "steps": steps,
        "tokens": steps * t["batch_size"] * t["seq_len"],
        "train_flops": steps * per_step,
    }


def main():
    p = argparse.ArgumentParser(description="Check a model against the budgets.")
    p.add_argument("model_config")
    p.add_argument("--harness", default="configs/harness.yaml")
    args = p.parse_args()
    harness = load_harness(args.harness)
    mcfg = load_model_config(args.model_config)
    model = build(mcfg, harness)

    n = count_params(model)
    target = harness["budget"]["target_params"]
    print(f"{mcfg['name']}: {n:,} parameters (target {target:,}, {(n - target) / target:+.2%})")
    for name, c in params_by_module(model).items():
        print(f"  {name:<12} {c:>12,}")
    try:
        info = plan(model, mcfg, harness)
    except BudgetError as e:
        print(f"REFUSED: {e}")
        raise SystemExit(1)
    print(f"FLOPs per token (fwd+bwd): {info['flops_per_token']:.3e}   "
          f"(6 x params would say {6 * n:.3e})")
    print(f"steps: {info['steps']:,}   tokens: {info['tokens'] / 1e6:.0f}M   "
          f"({info['tokens'] / n:.1f} tokens per parameter)")
    print("OK: within budget")


if __name__ == "__main__":
    main()
