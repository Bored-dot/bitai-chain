"""Regression: MiniLM-scale UniversalSafetensorsModel index bounds."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import miner  # noqa: E402

MINILM_TENSOR_COUNT = 103
MINILM_PARAM_COUNT = 22_713_216
MINILM_HIDDEN = 384
MINILM_BATCH = 256


def _cpu_profile() -> miner.HardwareProfile:
    detected = miner.detect_hardware()
    return miner.HardwareProfile(
        backend="cpu",
        device=torch.device("cpu"),
        device_name="CPU",
        vram_bytes=0,
        tier="Tier1",
        mixed_precision=False,
        micro_batch=2,
        accum_steps=1,
        hidden=detected.hidden,
        layers=detected.layers,
        input_dim=detected.input_dim,
        target_batch=8,
        notes=["minilm-index-bounds-test"],
    )


def _minilm_scale_state() -> dict[str, torch.Tensor]:
    """Build the real all-MiniLM-L6-v2 layout: 103 tensors, 22,713,216 params."""
    generator = torch.Generator().manual_seed(19)
    state: dict[str, torch.Tensor] = {
        "embeddings.word_embeddings.weight": torch.randn(
            30522, MINILM_HIDDEN, generator=generator
        ),
        "embeddings.position_embeddings.weight": torch.randn(
            512, MINILM_HIDDEN, generator=generator
        ),
        "embeddings.token_type_embeddings.weight": torch.randn(
            2, MINILM_HIDDEN, generator=generator
        ),
        "embeddings.LayerNorm.weight": torch.randn(MINILM_HIDDEN, generator=generator),
        "embeddings.LayerNorm.bias": torch.randn(MINILM_HIDDEN, generator=generator),
    }
    for layer in range(6):
        prefix = f"encoder.layer.{layer}"
        for name in ("query", "key", "value"):
            state[f"{prefix}.attention.self.{name}.weight"] = torch.randn(
                MINILM_HIDDEN, MINILM_HIDDEN, generator=generator
            )
            state[f"{prefix}.attention.self.{name}.bias"] = torch.randn(
                MINILM_HIDDEN, generator=generator
            )
        state[f"{prefix}.attention.output.dense.weight"] = torch.randn(
            MINILM_HIDDEN, MINILM_HIDDEN, generator=generator
        )
        state[f"{prefix}.attention.output.dense.bias"] = torch.randn(
            MINILM_HIDDEN, generator=generator
        )
        state[f"{prefix}.attention.output.LayerNorm.weight"] = torch.randn(
            MINILM_HIDDEN, generator=generator
        )
        state[f"{prefix}.attention.output.LayerNorm.bias"] = torch.randn(
            MINILM_HIDDEN, generator=generator
        )
        state[f"{prefix}.intermediate.dense.weight"] = torch.randn(
            1536, MINILM_HIDDEN, generator=generator
        )
        state[f"{prefix}.intermediate.dense.bias"] = torch.randn(1536, generator=generator)
        state[f"{prefix}.output.dense.weight"] = torch.randn(
            MINILM_HIDDEN, 1536, generator=generator
        )
        state[f"{prefix}.output.dense.bias"] = torch.randn(MINILM_HIDDEN, generator=generator)
        state[f"{prefix}.output.LayerNorm.weight"] = torch.randn(
            MINILM_HIDDEN, generator=generator
        )
        state[f"{prefix}.output.LayerNorm.bias"] = torch.randn(
            MINILM_HIDDEN, generator=generator
        )
    state["pooler.dense.weight"] = torch.randn(MINILM_HIDDEN, MINILM_HIDDEN, generator=generator)
    state["pooler.dense.bias"] = torch.randn(MINILM_HIDDEN, generator=generator)

    total = sum(int(tensor.numel()) for tensor in state.values())
    assert len(state) == MINILM_TENSOR_COUNT
    assert total == MINILM_PARAM_COUNT
    assert tuple(state["embeddings.word_embeddings.weight"].shape) == (30522, 384)
    return state


def test_linspace_indices_never_equal_minilm_param_count() -> None:
    raw = torch.linspace(0, MINILM_PARAM_COUNT - 1, miner.MAX_GRADIENT_LEN).long()
    assert int(raw[-1]) == MINILM_PARAM_COUNT
    safe = miner._safe_linspace_indices(MINILM_PARAM_COUNT, miner.MAX_GRADIENT_LEN)
    assert int(safe.min()) >= 0
    assert int(safe.max()) <= MINILM_PARAM_COUNT - 1
    assert int(safe[-1]) == MINILM_PARAM_COUNT - 1


def test_minilm_scale_forward_backward_with_dataset_tensors() -> None:
    state = _minilm_scale_state()
    model = miner.UniversalSafetensorsModel(state, seed=b"\x42" * 32, tier="Tier1")
    assert len(model.param_names) == MINILM_TENSOR_COUNT
    assert sum(int(param.numel()) for param in model.parameters()) == MINILM_PARAM_COUNT

    inputs = torch.randn(MINILM_BATCH, MINILM_HIDDEN)
    targets = torch.randint(0, 2, (MINILM_BATCH,), dtype=torch.int64)
    targets[0] = MINILM_PARAM_COUNT
    targets[1] = -1

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    optimizer.zero_grad(set_to_none=True)

    loss = model(inputs, targets)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()

    grads = [param.grad for param in model.parameters()]
    assert grads and all(grad is not None for grad in grads)
    assert all(torch.isfinite(grad).all() for grad in grads)
    sketch = miner.gradient_sketch(model)
    assert len(sketch) == miner.MAX_GRADIENT_LEN
    optimizer.step()


def test_minilm_train_round_with_dataset_completes(
    tmp_path: Path, monkeypatch
) -> None:
    state = _minilm_scale_state()
    inputs = torch.randn(MINILM_BATCH, MINILM_HIDDEN)
    targets = torch.randint(0, 2, (MINILM_BATCH,), dtype=torch.int64)

    model_path = tmp_path / "model.safetensors"
    data_path = tmp_path / "data.safetensors"
    save_file({key: value.contiguous() for key, value in state.items()}, str(model_path))
    save_file(
        {"inputs": inputs.contiguous(), "targets": targets.contiguous()},
        str(data_path),
    )

    model_cid = "bafyMiniLMIndexBoundsModel001"
    data_cid = "bafyMiniLMIndexBoundsData0001"
    cache_dir = tmp_path / "ipfs-cache"
    cache_dir.mkdir()
    (cache_dir / f"{model_cid}.safetensors").write_bytes(model_path.read_bytes())
    (cache_dir / f"{data_cid}.safetensors").write_bytes(data_path.read_bytes())
    monkeypatch.setenv("BITAI_IPFS_CACHE", str(cache_dir))
    monkeypatch.setenv("BITAI_IPFS_OFFLINE", "1")

    result = miner.train_round(
        _cpu_profile(),
        b"\x42" * 32,
        1,
        "Tier1",
        tmp_path / "round",
        model_cid=model_cid,
        data_cid=data_cid,
    )
    assert result.iterations == 1
    assert len(result.gradient) == miner.MAX_GRADIENT_LEN
    saved = miner.read_safetensors_state(result.model_path)
    assert len(saved) == MINILM_TENSOR_COUNT
    assert sum(int(tensor.numel()) for tensor in saved.values()) == MINILM_PARAM_COUNT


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
        miner.gradient_sketch(model)
        model.zero_grad(set_to_none=True)
