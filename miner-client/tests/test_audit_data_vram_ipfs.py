"""Audit coverage: paid data_cid training, VRAM OOM skip, IPFS wall-clock timeout."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import miner  # noqa: E402


def _cpu_profile(*, vram_bytes: int = 0) -> miner.HardwareProfile:
    detected = miner.detect_hardware()
    return miner.HardwareProfile(
        backend="cpu",
        device=torch.device("cpu"),
        device_name="CPU",
        vram_bytes=vram_bytes,
        tier="Tier1",
        mixed_precision=False,
        micro_batch=2,
        accum_steps=1,
        hidden=detected.hidden,
        layers=detected.layers,
        input_dim=detected.input_dim,
        target_batch=8,
        notes=["audit-data-vram-ipfs"],
    )


def _bert_state() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(21)
    return {
        "bert.embeddings.word_embeddings.weight": torch.randn(32, 16, generator=generator),
        "bert.encoder.layer.0.attention.self.query.weight": torch.randn(16, 16, generator=generator),
        "bert.embeddings.position_ids": torch.arange(8, dtype=torch.int64),
    }


def _write_bytes(path: Path, tensors: dict[str, torch.Tensor]) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({key: value.contiguous() for key, value in tensors.items()}, str(path))
    return path.read_bytes()


def _cache_cid(cache_dir: Path, cid: str, payload: bytes) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / f"{cid}.safetensors").write_bytes(payload)


def test_paid_data_cid_training_is_deterministic_and_preserves_label_dtype(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_cid = "bafyPaidDataCidModel00000001"
    data_cid = "bafyPaidDataCidDataset000001"
    cache_dir = tmp_path / "ipfs-cache"
    model_bytes = _write_bytes(tmp_path / "model.safetensors", _bert_state())
    inputs = torch.randn(8, 16)
    targets = torch.linspace(-0.5, 0.5, 8, dtype=torch.float32)
    data_bytes = _write_bytes(
        tmp_path / "data.safetensors",
        {"inputs": inputs, "targets": targets},
    )
    _cache_cid(cache_dir, model_cid, model_bytes)
    _cache_cid(cache_dir, data_cid, data_bytes)
    monkeypatch.setenv("BITAI_IPFS_CACHE", str(cache_dir))
    monkeypatch.setenv("BITAI_IPFS_OFFLINE", "1")

    loaded_features, loaded_labels = miner.load_dataset_safetensors(
        cache_dir / f"{data_cid}.safetensors",
        preserve_label_dtype=True,
        require_feature_matrix=False,
    )
    assert loaded_labels.dtype == torch.float32
    assert torch.equal(loaded_labels, targets)
    assert loaded_features.shape == inputs.shape

    seen: dict[str, int] = {"dataset_loss": 0}
    original = miner.UniversalSafetensorsModel.dataset_loss

    def wrapped(self: miner.UniversalSafetensorsModel, inputs_t: torch.Tensor, targets_t=None):
        seen["dataset_loss"] += 1
        if targets_t is not None:
            assert targets_t.dtype == torch.float32
        return original(self, inputs_t, targets_t)

    monkeypatch.setattr(miner.UniversalSafetensorsModel, "dataset_loss", wrapped)

    profile = _cpu_profile()
    seed = b"\x42" * 32
    miner_result = miner.train_round(
        profile,
        seed,
        3,
        "Tier1",
        tmp_path / "miner",
        model_cid=model_cid,
        data_cid=data_cid,
        fallback=False,
    )
    validator_result = miner.train_round(
        profile,
        seed,
        3,
        "Tier1",
        tmp_path / "validator",
        model_cid=model_cid,
        data_cid=data_cid,
        fallback=False,
    )

    assert seen["dataset_loss"] > 0
    similarity = miner.cosine_similarity_ppm(miner_result.gradient, validator_result.gradient)
    assert similarity >= miner.SIMILARITY_THRESHOLD_PPM
    miner_saved = miner.read_safetensors_state(miner_result.model_path)
    validator_saved = miner.read_safetensors_state(validator_result.model_path)
    for key in miner_saved:
        assert torch.equal(miner_saved[key], validator_saved[key])


def test_vram_budget_guard_skips_round_before_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_cid = "bafyVramBudgetGuardModel0001"
    cache_dir = tmp_path / "ipfs-cache"
    payload = _write_bytes(tmp_path / "model.safetensors", _bert_state())
    _cache_cid(cache_dir, model_cid, payload)
    monkeypatch.setenv("BITAI_IPFS_CACHE", str(cache_dir))
    monkeypatch.setenv("BITAI_IPFS_OFFLINE", "1")

    param_count = sum(int(tensor.numel()) for tensor in _bert_state().values() if tensor.is_floating_point())
    estimated = miner.estimate_universal_training_vram_bytes(param_count)
    assert estimated == param_count * 4 * 4

    with pytest.raises(RuntimeError, match="estimated VRAM"):
        miner.train_round(
            _cpu_profile(vram_bytes=estimated // 8),
            b"\x11" * 32,
            1,
            "Tier1",
            tmp_path / "vram-skip",
            model_cid=model_cid,
            fallback=False,
        )


def test_universal_cuda_oom_clears_cache_and_skips_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_cid = "bafyUniversalOomSkipModel0001"
    cache_dir = tmp_path / "ipfs-cache"
    payload = _write_bytes(tmp_path / "model.safetensors", _bert_state())
    _cache_cid(cache_dir, model_cid, payload)
    monkeypatch.setenv("BITAI_IPFS_CACHE", str(cache_dir))
    monkeypatch.setenv("BITAI_IPFS_OFFLINE", "1")

    emptied = {"called": False}

    def fake_empty_cache() -> None:
        emptied["called"] = True

    def boom(self: miner.UniversalSafetensorsModel) -> torch.Tensor:
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    # Build the CPU profile before reporting CUDA as available so detect_hardware()
    # does not call real device APIs on CPU-only PyTorch builds.
    profile = _cpu_profile()
    profile.device = torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", fake_empty_cache)
    monkeypatch.setattr(torch.cuda, "ipc_collect", lambda: None)
    monkeypatch.setattr(miner.UniversalSafetensorsModel, "projection_loss", boom)
    with pytest.raises(RuntimeError, match="skipping round"):
        miner.train_round(
            profile,
            b"\x22" * 32,
            1,
            "Tier1",
            tmp_path / "oom-skip",
            model_cid=model_cid,
            fallback=False,
        )
    assert emptied["called"] is True


def test_ipfs_wall_clock_deadline_is_45_seconds() -> None:
    assert miner.DEFAULT_IPFS_WALL_CLOCK_S == 45.0
    assert miner.ipfs_wall_clock_s() == 45.0


def test_ipfs_wall_clock_timeout_aborts_slow_gateway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "ipfs-cache"
    cache_dir.mkdir()
    monkeypatch.setenv("BITAI_IPFS_CACHE", str(cache_dir))
    monkeypatch.setenv("BITAI_IPFS_GATEWAYS", "https://example.invalid/ipfs")
    monkeypatch.setattr(miner, "ipfs_wall_clock_s", lambda: 0.35)

    class SlowResponse:
        status_code = 200
        headers: dict[str, str] = {}

        def iter_content(self, chunk_size: int = 65536):
            time.sleep(1.0)
            yield b"not-a-safetensors-payload"

        def __enter__(self) -> "SlowResponse":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def slow_get(*_args: object, **_kwargs: object) -> SlowResponse:
        time.sleep(0.5)
        return SlowResponse()

    monkeypatch.setattr(miner.requests, "get", slow_get)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="wall-clock deadline"):
        miner.fetch_ipfs_bytes("bafyIpfsWallClockTimeout001")
    elapsed = time.monotonic() - started
    assert elapsed < 2.0


def test_downloaded_safetensors_must_parse_with_nonempty_tensors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "ipfs-cache"
    cache_dir.mkdir()
    monkeypatch.setenv("BITAI_IPFS_CACHE", str(cache_dir))
    empty_path = tmp_path / "empty.safetensors"
    save_file({"empty": torch.zeros(0)}, str(empty_path))
    payload = empty_path.read_bytes()

    with pytest.raises(RuntimeError, match="no non-empty tensors"):
        miner.assert_parsed_safetensors_bytes(payload, name="empty")

    miner.write_ipfs_cache("bafyEmptyTensorCacheSkip0001", payload)
    assert miner.read_ipfs_cache("bafyEmptyTensorCacheSkip0001") is None

    valid = _write_bytes(tmp_path / "valid.safetensors", _bert_state())
    parsed = miner.assert_parsed_safetensors_bytes(valid, name="valid")
    assert "bert.embeddings.word_embeddings.weight" in parsed
    miner.write_ipfs_cache("bafyValidTensorCacheKeep0001", valid)
    cached = miner.read_ipfs_cache("bafyValidTensorCacheKeep0001")
    assert cached == valid
