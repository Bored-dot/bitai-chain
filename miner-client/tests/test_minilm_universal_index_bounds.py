"""Regression: MiniLM-scale UniversalSafetensorsModel index bounds."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import miner  # noqa: E402

MINILM_TENSOR_COUNT = 103
MINILM_PARAM_COUNT = 22_713_216
MINILM_HIDDEN = 384
MINILM_BATCH = 256


def _minilm_scale_state() -> dict[str, torch.Tensor]:
    """Build a 103-tensor checkpoint with exactly 22,713,216 float parameters."""
    generator = torch.Generator().manual_seed(19)
    state: dict[str, torch.Tensor] = {}
    remaining = MINILM_PARAM_COUNT

    embed_rows = 30522
    embed = embed_rows * MINILM_HIDDEN
    state["embeddings.word_embeddings.weight"] = torch.randn(
        embed_rows, MINILM_HIDDEN, generator=generator
    )
    remaining -= embed

    # Mix 1-D, 2-D, and 3-D tensors so the wrapper cannot assume one layout.
    state["embeddings.LayerNorm.weight"] = torch.randn(MINILM_HIDDEN, generator=generator)
    remaining -= MINILM_HIDDEN
    state["encoder.layer.0.attention.self.query.weight"] = torch.randn(
        MINILM_HIDDEN, MINILM_HIDDEN, generator=generator
    )
    remaining -= MINILM_HIDDEN * MINILM_HIDDEN
    state["encoder.layer.0.intermediate.dense.weight"] = torch.randn(
        4, MINILM_HIDDEN, MINILM_HIDDEN, generator=generator
    )
    remaining -= 4 * MINILM_HIDDEN * MINILM_HIDDEN

    leftover_tensors = MINILM_TENSOR_COUNT - len(state)
    per = remaining // leftover_tensors
    extra = remaining - per * leftover_tensors
    for index in range(leftover_tensors):
        size = per + (extra if index == 0 else 0)
        name = f"encoder.layer.{index + 1}.weight"
        if size % MINILM_HIDDEN == 0:
            state[name] = torch.randn(size // MINILM_HIDDEN, MINILM_HIDDEN, generator=generator)
        else:
            state[name] = torch.randn(size, generator=generator)

    total = sum(int(tensor.numel()) for tensor in state.values())
    assert len(state) == MINILM_TENSOR_COUNT
    assert total == MINILM_PARAM_COUNT
    return state


def test_minilm_scale_forward_backward_with_dataset_tensors() -> None:
    state = _minilm_scale_state()
    model = miner.UniversalSafetensorsModel(state, seed=b"\x42" * 32, tier="Tier1")
    assert len(model.param_names) == MINILM_TENSOR_COUNT
    assert sum(int(param.numel()) for param in model.parameters()) == MINILM_PARAM_COUNT

    inputs = torch.randn(MINILM_BATCH, MINILM_HIDDEN)
    # Include the off-by-one label `total_params` that previously indexed past
    # the flattened parameter vector of length 22,713,216.
    targets = torch.arange(MINILM_BATCH, dtype=torch.int64)
    targets[0] = MINILM_PARAM_COUNT
    targets[1] = -1
    targets[2] = MINILM_PARAM_COUNT + 17

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    optimizer.zero_grad(set_to_none=True)

    predictions = model._dataset_predictions(inputs)
    assert predictions.shape == (MINILM_BATCH, MINILM_HIDDEN)
    assert torch.isfinite(predictions).all()

    loss = model(inputs, targets)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()

    grads = [param.grad for param in model.parameters()]
    assert grads and all(grad is not None for grad in grads)
    assert all(torch.isfinite(grad).all() for grad in grads)
    optimizer.step()

    model.eval()
    with torch.no_grad():
        eval_pred = model(inputs)
        assert eval_pred.shape[0] == MINILM_BATCH
        assert torch.isfinite(eval_pred).all()
        eval_loss = model(inputs, targets)
        assert torch.isfinite(eval_loss)


def test_universal_model_accepts_mismatched_dataset_shapes() -> None:
    generator = torch.Generator().manual_seed(3)
    state = {
        "scalar": torch.randn((), generator=generator),
        "bias": torch.randn(7, generator=generator),
        "matrix": torch.randn(5, 3, generator=generator),
        "volume": torch.randn(2, 3, 4, generator=generator),
        "empty_safe": torch.randn(1, 1, generator=generator),
    }
    model = miner.UniversalSafetensorsModel(state, seed=b"\x11" * 32, tier="Tier2")
    model.train()

    cases = [
        (torch.randn(8, 16), torch.randint(0, 50, (8,))),
        (torch.randn(8), torch.randn(8)),
        (torch.randint(0, 1000, (4, 9, 2)), torch.randint(-5, 10_000, (6,))),
        (torch.randn(3, 2, 2), torch.randn(3, 11)),
        (torch.tensor(1.5), torch.tensor(22_713_216)),
    ]
    for inputs, targets in cases:
        optimizer_loss = model(inputs, targets)
        assert optimizer_loss.ndim == 0
        assert torch.isfinite(optimizer_loss)
        optimizer_loss.backward()
        model.zero_grad(set_to_none=True)
