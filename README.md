# llm-arch-compare

A harness for comparing language-model architectures **fairly**: every model
gets the same parameter count, the same data in the same order, the same
training compute, and the same evaluation. Only the architecture changes.

The task is decoder-only next-token prediction (a small GPT-style language
model) on TinyStories.

## The fairness rules, and where each one is enforced

| Rule | How | Where |
|---|---|---|
| Same size | All parameters count, embeddings included (a tied embedding counts once). A model more than 1% off `budget.target_params` (30M) is refused before training. | `harness/budget.py` |
| Same compute | Every run gets `budget.flops_budget` (1e17) training FLOPs. FLOPs per step are *measured* (every matrix multiply, attention included), and the step count is set from them. A model that is cheaper per token trains on more tokens. Wall-clock time is reported separately. | `harness/budget.py` |
| Same data | One tokenizer (8192-token byte-level BPE) and one set of token files for everyone. For a given seed every model sees the same training windows in the same order. | `harness/data.py` |
| Same training recipe | AdamW, warmup + cosine, batch size, sequence length and clipping all live in `configs/harness.yaml`. A model config can only override `lr`, which you should sweep the same way for every model. | `harness/config.py` |
| Same evaluation | Loss, perplexity and bits-per-byte on fixed validation and test windows, loss by position in the window, and greedy samples from fixed prompts. | `harness/evaluate.py` |
| Same rules, provably | Every result records a hash of the harness config, the tokenizer and the token files. `harness.compare` leaves out runs whose hashes differ. | `harness/compare.py` |
| Noise | Run every model with several seeds (`seeds: [0, 1, 2]`) and compare means ± standard deviations. | `harness/compare.py` |

## Layout

```
attention/        YOUR code: attention.py (your MultiHeadAttention) and its tests
models/           one file per architecture, all with forward(tokens) -> logits
  baseline.py       decoder-only Transformer built from the template, using your attention
  gpt.py            second baseline: your attention, unchanged, with the GPT-1..3 plumbing
  fused_attention.py  optional: your projections + PyTorch's fused attention kernel
harness/          the frozen machinery, the same for every model
  data.py           download, tokenizer, token files, seeded data order
  budget.py         parameter check and FLOPs measurement
  train.py          the training loop
  evaluate.py       loss, perplexity, bits/byte, loss by position, samples
  compare.py        results table across models and seeds
configs/
  harness.yaml      THE shared settings (change it and old results stop being comparable)
  smoke.yaml        a tiny harness for checking that things run
  models/*.yaml     one per architecture
results/          one JSON per run (commit these); weights go to runs/ (ignored)
tests/            checks that the harness keeps its promises
```

`attention/` is yours, and `harness/` should not change once you start
collecting results. New architectures go in `models/` with a config in
`configs/models/`.

## Setup (Windows or Linux)

```bash
# 1. PyTorch with CUDA: pick the command for your OS and CUDA at https://pytorch.org/get-started/locally/
# 2. the rest
pip install -r requirements.txt
pytest                      # 28 checks, including your attention tests
```

## Running

```bash
# once: download TinyStories (~2.2 GB) and tokenize it (roughly 10-20 minutes)
python -m harness.data

# quick check that everything works (a few minutes, results are meaningless)
python -m harness.train configs/models/smoke_tiny.yaml --harness configs/smoke.yaml

# check a model's size and see how many steps it will get, without training
python -m harness.budget configs/models/baseline.yaml

# the real runs, one per seed
python -m harness.train configs/models/baseline.yaml --seed 0
python -m harness.train configs/models/baseline.yaml --seed 1
python -m harness.train configs/models/baseline.yaml --seed 2

# the table
python -m harness.compare
```

Add `--compile` to `harness.train` for `torch.compile` (often 1.5-2x faster;
on Windows it needs Triton, which may not install cleanly, so it is off by
default).

## Your GPU (RTX 4060 Ti, 8 GB)

Windows shows "8 GB dedicated + 8 GB shared". Only the 8 GB dedicated memory
is on the card; "shared" is ordinary system RAM that the driver spills into
when the card is full, which is many times slower. So plan for 8 GB, and if
the tokens/s printed during training suddenly drop, you are spilling: lower
`micro_batch_size` in the model config (16 -> 8 -> 4). That setting only
changes memory use, not the maths, because the gradients of the micro-batches
are summed into the same 64-window step.

Your attention builds the full (512 x 512) score matrix for every head and
layer, so it uses much more memory than the fused kernel. That is expected,
and it is one of the things this project can measure.

The default budget (30M parameters, 1e17 FLOPs, about 490M tokens or 16 tokens
per parameter) should take a few hours per run on this card. Run the baseline
once and look at the tokens/s it prints: if runs are too slow, lower
`flops_budget` in `configs/harness.yaml` *before* collecting results.

## Choices worth knowing about

- **TinyStories** (`TinyStoriesV2-GPT4`): simple English short stories, made for
  exactly this model size. Models of 10-50M parameters write coherent stories
  on it, so differences between architectures show up in a few hours of
  training. Web text such as FineWeb needs far bigger models and far more
  tokens before 30M-parameter models say much at all.
- **Own tokenizer, 8192 tokens**: GPT-2's 50k vocabulary would put 25M of a
  30M budget into the embedding table. With 8192 tokens the embedding is
  4.2M and the rest goes to the layers being compared.
- **Splits**: the official validation stories are split in two, even-numbered
  ones for validation during training, odd-numbered ones for the final test.
- **FLOPs, not time**: wall-clock time depends on how well an implementation
  is optimised (your attention vs the fused kernel do the same maths at very
  different speeds). FLOPs measure the architecture. Time is reported anyway.
- **Fused attention runs** are charged the FLOPs of the plain version
  (`count_flops_with` in `configs/models/baseline_fused.yaml`), so a speed-up
  never buys extra steps. A fused run should match a run with your attention
  in loss and differ only in time, which also double-checks your code.
- **Learning rate**: architectures can prefer different learning rates, so
  comparing them at one fixed lr can be unfair to one of them. For a serious
  comparison, sweep `overrides: {lr: ...}` over the same few values for every
  model (on one seed), then run the best value on all seeds.

## The two baselines

- `baseline` (`configs/models/baseline.yaml`): the "Attention Is All You Need"
  decoder with pre-norm and tied embeddings.
- `gpt` (`configs/models/gpt.yaml`): the same attention (yours, unchanged) with
  the non-attention changes from GPT-1 to GPT-3: GELU, learned positions, no
  embedding scaling, normal(0, 0.02) init and GPT-2's scaled residual
  projections. The table at the top of `models/gpt.py` lists every
  difference. GPT-3's sparse attention layers are left out, because they
  change the attention.

Compare a new architecture against both. If it beats `baseline` but not
`gpt`, its gain probably came from the plumbing, not from its attention.

## Adding an architecture

1. Write `models/<name>.py`. The only contract is `forward(tokens) -> logits`
   with `tokens` of shape `(B, T)` and logits of shape `(B, T, vocab_size)`,
   causal (position t may only look at positions <= t).
2. Register a builder in `models/__init__.py`.
3. Copy a config to `configs/models/<name>.yaml` and adjust its size until
   `python -m harness.budget configs/models/<name>.yaml` says OK.
4. Add it to the causality test in `tests/test_harness.py`, then train it on
   every seed.
