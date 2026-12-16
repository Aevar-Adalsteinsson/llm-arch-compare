"""
Checks that the harness keeps its fairness promises.

    python -m pytest -q
"""

import numpy as np
import pytest
import torch

from harness import budget
from harness.data import TrainBatches, eval_windows
from harness.train import lr_at
from models import build_model

VOCAB, T = 101, 16
SMALL = dict(d_model=32, num_heads=4, num_layers=2, d_ff=64)


def small_harness(target, tol=0.01):
    return {"budget": {"target_params": target, "tolerance": tol, "flops_budget": 1e12},
            "training": {"seq_len": T, "batch_size": 4},
            "data": {"vocab_size": VOCAB}}


def test_same_seed_same_data_order():
    tokens = np.arange(10_000, dtype=np.uint16)
    a, b = TrainBatches(tokens, T, 8, seed=3), TrainBatches(tokens, T, 8, seed=3)
    for _ in range(200):                                     # crosses an epoch boundary
        xa, ya = a.next_batch()
        xb, yb = b.next_batch()
        assert torch.equal(xa, xb) and torch.equal(ya, yb)
    assert a.epoch >= 1
    xc, _ = TrainBatches(tokens, T, 8, seed=4).next_batch()
    assert not torch.equal(TrainBatches(tokens, T, 8, seed=3).next_batch()[0], xc)


def test_targets_are_inputs_shifted_by_one():
    tokens = np.arange(1000, dtype=np.uint16)
    x, y = TrainBatches(tokens, T, 4, seed=0).next_batch()
    assert torch.equal(x[:, 1:], y[:, :-1])
    x, y = eval_windows(tokens, T)
    assert torch.equal(x[:, 1:], y[:, :-1]) and x.shape[1] == T


def test_param_budget_refuses_wrong_size():
    model = build_model("baseline", VOCAB, T, **SMALL)
    n = budget.count_params(model)
    budget.check_params(n, small_harness(n))
    with pytest.raises(budget.BudgetError):
        budget.check_params(n, small_harness(int(n * 1.05)))


def test_tied_embedding_counts_once():
    tied = build_model("baseline", VOCAB, T, tie_embeddings=True, **SMALL)
    untied = build_model("baseline", VOCAB, T, tie_embeddings=False, **SMALL)
    assert budget.count_params(untied) - budget.count_params(tied) == VOCAB * SMALL["d_model"]


def test_flops_scale_with_size():
    small = budget.flops_per_window(build_model("baseline", VOCAB, T, **SMALL), T, VOCAB)
    bigger = budget.flops_per_window(
        build_model("baseline", VOCAB, T, **{**SMALL, "num_layers": 4}), T, VOCAB)
    assert bigger > small > 0


@pytest.mark.parametrize("name", ["baseline", "gpt"])
@pytest.mark.parametrize("attention", ["mine", "fused"])
def test_model_is_causal(name, attention):
    torch.manual_seed(0)
    model = build_model(name, VOCAB, T, attention=attention, **SMALL).eval()
    x = torch.randint(0, VOCAB, (2, T))
    x2 = x.clone()
    x2[:, -1] = (x[:, -1] + 1) % VOCAB
    assert torch.allclose(model(x)[:, :-1], model(x2)[:, :-1], atol=1e-5), "model can see the future"


@pytest.mark.parametrize("name", ["baseline", "gpt"])
def test_fused_attention_matches_yours(name):
    torch.manual_seed(0)
    mine = build_model(name, VOCAB, T, attention="mine", **SMALL).eval()
    fused = build_model(name, VOCAB, T, attention="fused", **SMALL).eval()
    fused.load_state_dict(mine.state_dict())
    x = torch.randint(0, VOCAB, (2, T))
    assert torch.allclose(mine(x), fused(x), atol=1e-4)


def test_lr_schedule_warms_up_then_decays():
    t = {"lr": 1.0, "warmup_frac": 0.1, "min_lr_frac": 0.1}
    lrs = [lr_at(s, 100, t) for s in range(100)]
    assert lrs[0] < lrs[9] == pytest.approx(1.0)
    assert lrs[-1] == pytest.approx(0.1, abs=1e-3)
    assert all(a >= b for a, b in zip(lrs[10:], lrs[11:]))
