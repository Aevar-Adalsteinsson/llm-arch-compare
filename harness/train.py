"""
train.py: train one model under the shared budgets and write its results.

    python -m harness.train configs/models/baseline.yaml --seed 0
    python -m harness.train configs/models/baseline.yaml --harness configs/smoke.yaml   # quick check

What a run does:
    1. builds the model and refuses it if it misses the parameter budget
    2. measures its FLOPs per step and sets the number of steps from the
       FLOPs budget (see harness/budget.py)
    3. trains with AdamW, linear warmup then cosine decay, on the seeded data
       order (see harness/data.py), in bfloat16 on a GPU
    4. checks validation loss after every eval.every_frac of the budget
    5. at the end, evaluates on the full validation and test splits, decodes
       the probe prompts, and writes results/<harness>/<run>_seed<seed>.json
       (the weights go to runs/, which git ignores)
"""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from harness import budget, data
from harness.config import load_harness, load_model_config, training_settings
from harness.evaluate import evaluate, greedy_samples, summarise


def lr_at(step, total_steps, t):
    """Linear warmup to the peak, then cosine decay to min_lr_frac * peak."""
    warmup = max(1, int(t["warmup_frac"] * total_steps))
    if step < warmup:
        return t["lr"] * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return t["lr"] * (t["min_lr_frac"] + (1 - t["min_lr_frac"]) * cosine)


def make_optimizer(model, t, device):
    # Weight decay on weight matrices (and the embedding) only; biases and
    # LayerNorm parameters are left alone, as is standard.
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": t["weight_decay"]},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=t["lr"], betas=tuple(t["betas"]),
                             fused=device.type == "cuda")


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser(description="Train one model under the shared budgets.")
    p.add_argument("model_config")
    p.add_argument("--harness", default="configs/harness.yaml")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--compile", action="store_true",
                   help="torch.compile the model (faster, but can be flaky on Windows)")
    p.add_argument("--allow-cpu", action="store_true",
                   help="train on the CPU even though it would take days (fine for the smoke harness)")
    args = p.parse_args()
    # Print every line straight away, even when output goes to a file or an
    # IDE pane, where Python would otherwise hold it back in a buffer.
    sys.stdout.reconfigure(line_buffering=True)

    harness = load_harness(args.harness)
    mcfg = load_model_config(args.model_config)
    t = training_settings(harness, mcfg)
    device = torch.device(args.device)
    print(f"PyTorch {torch.__version__}, device: "
          f"{torch.cuda.get_device_name() if device.type == 'cuda' else 'CPU'}")
    if device.type == "cpu" and harness["name"] != "smoke" and not args.allow_cpu:
        sys.exit("No CUDA GPU found, and this run would take days on the CPU. If you have an "
                 "NVIDIA GPU, your PyTorch is probably the CPU-only build: reinstall it with "
                 "the CUDA command from https://pytorch.org/get-started/locally/ and check with\n"
                 "    python -c \"import torch; print(torch.cuda.is_available())\"\n"
                 "(Pass --allow-cpu to train on the CPU anyway.)")
    meta = data.load_meta(harness)
    if meta["vocab_size"] != harness["data"]["vocab_size"]:
        raise ValueError("tokenizer vocab size does not match the harness config")

    # ---- model and budgets -------------------------------------------------
    torch.manual_seed(args.seed)
    model = budget.build(mcfg, harness)
    info = budget.plan(model, mcfg, harness)       # raises BudgetError if off budget
    steps = info["steps"]
    print("measuring FLOPs per step...")
    print(f"{mcfg['name']} seed {args.seed}: {info['params']:,} params, "
          f"{steps:,} steps, {info['tokens'] / 1e6:.0f}M tokens, "
          f"{info['train_flops']:.2e} FLOPs")

    model.to(device)
    train_model = torch.compile(model) if args.compile else model
    optimizer = make_optimizer(model, t, device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    autocast_dtype = torch.bfloat16 if use_bf16 else None
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    micro = int(mcfg.get("micro_batch_size", t["batch_size"]))
    if t["batch_size"] % micro:
        raise ValueError(f"micro_batch_size {micro} must divide batch_size {t['batch_size']}")
    accum = t["batch_size"] // micro

    # ---- data ----------------------------------------------------------------
    batches = data.TrainBatches(data.load_tokens(harness, "train"), t["seq_len"],
                                t["batch_size"], seed=args.seed)
    val_x, val_y = data.eval_windows(data.load_tokens(harness, "val"), t["seq_len"],
                                     harness["eval"]["val_tokens"])
    every = max(1, round(harness["eval"]["every_frac"] * steps))
    eval_steps = set(range(every, steps, every)) | {steps}

    # ---- training loop -------------------------------------------------------
    curve, train_time, log_loss = [], 0.0, 0.0
    model.train()
    for step in range(steps):
        start = time.perf_counter()
        lr = lr_at(step, steps, t)
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = batches.next_batch()
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        loss_sum = 0.0
        for i in range(0, t["batch_size"], micro):
            with torch.autocast(device.type, dtype=autocast_dtype, enabled=use_bf16):
                logits = train_model(x[i : i + micro])
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)),
                                   y[i : i + micro].reshape(-1)) / accum
            loss.backward()
            loss_sum += loss.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        loss_value = float(loss_sum)                 # waits for the GPU, so timing is honest
        train_time += time.perf_counter() - start
        log_loss += loss_value

        done = step + 1
        if done in (1, 5, 10):
            # A few early lines, so you can see it running and how fast. The
            # first step is slow (warm-up), so trust the speed from step 10.
            print(f"step {done:>6}/{steps}  loss {loss_value:.4f}  lr {lr:.2e}  "
                  f"{done * t['batch_size'] * t['seq_len'] / train_time:,.0f} tok/s")
        if done % 50 == 0 or done == steps:
            n = 50 if done % 50 == 0 else done % 50
            tok_s = done * t["batch_size"] * t["seq_len"] / train_time
            print(f"step {done:>6}/{steps}  loss {log_loss / n:.4f}  lr {lr:.2e}  "
                  f"{tok_s:,.0f} tok/s  {done * info['flops_per_step'] / train_time / 1e12:.1f} TFLOP/s  "
                  f"(~{(steps - done) * train_time / done / 3600:.1f} h left)")
            log_loss = 0.0
        if done in eval_steps:
            val_loss, _ = evaluate(model, val_x, val_y, device, micro, autocast_dtype)
            curve.append({"step": done, "flops": done * info["flops_per_step"],
                          "train_seconds": train_time, "val_loss": val_loss})
            print(f"  val loss {val_loss:.4f}  ({done / steps:.0%} of budget)")

    # ---- final evaluation ----------------------------------------------------
    final = {}
    for split in ("val", "test"):
        x, y = data.eval_windows(data.load_tokens(harness, split), t["seq_len"])
        loss, per_pos = evaluate(model, x, y, device, micro, autocast_dtype)
        final[split] = summarise(loss, per_pos, meta["splits"][split])
        print(f"{split}: loss {loss:.4f}  ppl {final[split]['perplexity']:.2f}  "
              f"bpb {final[split]['bits_per_byte']:.4f}")
    samples = greedy_samples(model, data.load_tokenizer(harness), harness["eval"]["probes"],
                             harness["eval"]["sample_tokens"], device, t["seq_len"])
    for text in samples.values():
        print(" >", text.replace("\n", " "))

    # ---- write results -------------------------------------------------------
    run = f"{mcfg['run_name']}_seed{args.seed}"
    result = {
        "name": mcfg["name"], "run": run, "seed": args.seed,
        "model_config": mcfg, "training": t,
        "harness": {"name": harness["name"], "hash": harness["hash"]},
        "data": {"tokenizer_sha256": meta["tokenizer_sha256"],
                 "splits": {k: v["sha256"] for k, v in meta["splits"].items()}},
        "budget": info, "epochs_seen": batches.epoch + batches.pos / batches.n_windows,
        "train_seconds": train_time, "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "bf16": use_bf16, "compiled": args.compile, "git_commit": git_commit(),
        "curve": curve, "final": final, "samples": samples,
    }
    out = Path("results") / harness["name"] / f"{run}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    ckpt = Path("runs") / harness["name"] / f"{run}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt)
    print(f"wrote {out} and {ckpt}")


if __name__ == "__main__":
    main()
