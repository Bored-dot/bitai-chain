"""Universal Hugging Face .safetensors trainer tests."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import miner  # noqa: E402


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
        notes=["universal-safetensors-test"],
    )


def _bert_state() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(7)
    return {
        "bert.embeddings.word_embeddings.weight": torch.randn(32, 16, generator=generator),
        "bert.encoder.layer.0.attention.self.query.weight": torch.randn(16, 16, generator=generator),
        "bert.embeddings.position_ids": torch.arange(8, dtype=torch.int64),
    }


def test_tiny_mlp_keys_still_load() -> None:
    source = miner.TinyMLP(8, 8, 1)
    loaded = miner.load_state_dict(
        source.state_dict(),
        input_dim=8,
        hidden=8,
        layers=1,
        seed=b"\x11" * 32,
        tier="Tier1",
    )
    assert isinstance(loaded, miner.TinyMLP)
    for left, right in zip(source.state_dict().values(), loaded.state_dict().values()):
        assert torch.equal(left, right)


def test_bert_keys_load_train_and_validator_match(tmp_path: Path, monkeypatch) -> None:
    state = _bert_state()
    seed = b"\x42" * 32
    model = miner.load_state_dict(
        state,
        input_dim=32,
        hidden=64,
        layers=2,
        seed=seed,
        tier="Tier1",
    )
    assert isinstance(model, miner.UniversalSafetensorsModel)
    assert "bert.embeddings.word_embeddings.weight" in model.param_names
    assert "bert.encoder.layer.0.attention.self.query.weight" in model.param_names

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    optimizer.zero_grad(set_to_none=True)
    loss = model.projection_loss()
    assert torch.isfinite(loss)
    loss.backward()
    grads = [param.grad for param in model.parameters()]
    assert grads and all(grad is not None for grad in grads)
    assert all(torch.isfinite(grad).all() for grad in grads)
    assert any(float(grad.abs().sum()) > 0.0 for grad in grads)
    optimizer.step()

    checkpoint = tmp_path / "bert.safetensors"
    save_file({key: value.contiguous() for key, value in state.items()}, str(checkpoint))
    cid = "bafyBertUniversalSafetensors01"
    cache_dir = tmp_path / "ipfs-cache"
    cache_dir.mkdir()
    (cache_dir / f"{cid}.safetensors").write_bytes(checkpoint.read_bytes())
    monkeypatch.setenv("BITAI_IPFS_CACHE", str(cache_dir))
    monkeypatch.setenv("BITAI_IPFS_OFFLINE", "1")

    profile = _cpu_profile()
    miner_result = miner.train_round(
        profile,
        seed,
        3,
        "Tier1",
        tmp_path / "miner",
        model_cid=cid,
    )
    validator_result = miner.train_round(
        profile,
        seed,
        3,
        "Tier1",
        tmp_path / "validator",
        model_cid=cid,
    )

    miner_grad = torch.tensor(miner_result.gradient, dtype=torch.float32)
    validator_grad = torch.tensor(validator_result.gradient, dtype=torch.float32)
    assert miner_grad.numel() > 0
    assert torch.isfinite(miner_grad).all()
    assert torch.isfinite(validator_grad).all()
    assert torch.any(miner_grad != 0)
    similarity = miner.cosine_similarity_ppm(miner_result.gradient, validator_result.gradient)
    assert similarity >= miner.SIMILARITY_THRESHOLD_PPM

    saved = miner.read_safetensors_state(miner_result.model_path)
    assert "bert.embeddings.word_embeddings.weight" in saved
    assert "bert.encoder.layer.0.attention.self.query.weight" in saved
