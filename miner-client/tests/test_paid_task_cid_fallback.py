"""Paid-task CID fallbacks: data_cid==model_cid projection_loss and IPFS model skip."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import miner  # noqa: E402


ALICE = miner.Keypair.create_from_uri("//Alice", ss58_format=miner.SS58_FORMAT)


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
        notes=["paid-task-cid-fallback"],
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


def test_data_cid_equals_model_cid_falls_back_to_projection_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    cid = "bafySameModelAndDataCid000001"
    cache_dir = tmp_path / "ipfs-cache"
    payload = _write_bytes(tmp_path / "model.safetensors", _bert_state())
    _cache_cid(cache_dir, cid, payload)
    monkeypatch.setenv("BITAI_IPFS_CACHE", str(cache_dir))
    monkeypatch.setenv("BITAI_IPFS_OFFLINE", "1")

    seen = {"projection_loss": 0, "dataset_loss": 0}
    original_projection = miner.UniversalSafetensorsModel.projection_loss
    original_dataset = miner.UniversalSafetensorsModel.dataset_loss

    def wrapped_projection(self: miner.UniversalSafetensorsModel) -> torch.Tensor:
        seen["projection_loss"] += 1
        return original_projection(self)

    def wrapped_dataset(
        self: miner.UniversalSafetensorsModel,
        inputs_t: torch.Tensor,
        targets_t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        seen["dataset_loss"] += 1
        return original_dataset(self, inputs_t, targets_t)

    monkeypatch.setattr(miner.UniversalSafetensorsModel, "projection_loss", wrapped_projection)
    monkeypatch.setattr(miner.UniversalSafetensorsModel, "dataset_loss", wrapped_dataset)

    profile = _cpu_profile()
    seed = b"\x42" * 32
    with caplog.at_level("INFO", logger="bitai-miner"):
        miner_result = miner.train_round(
            profile,
            seed,
            3,
            "Tier1",
            tmp_path / "miner",
            model_cid=cid,
            data_cid=cid,
            fallback=False,
        )
        validator_result = miner.train_round(
            profile,
            seed,
            3,
            "Tier1",
            tmp_path / "validator",
            model_cid=cid,
            data_cid=cid,
            fallback=False,
        )

    assert "data_cid equals model_cid" in caplog.text
    assert "projection_loss" in caplog.text
    assert seen["projection_loss"] > 0
    assert seen["dataset_loss"] == 0
    similarity = miner.cosine_similarity_ppm(miner_result.gradient, validator_result.gradient)
    assert similarity >= miner.SIMILARITY_THRESHOLD_PPM
    miner_saved = miner.read_safetensors_state(miner_result.model_path)
    validator_saved = miner.read_safetensors_state(validator_result.model_path)
    for key in miner_saved:
        assert torch.equal(miner_saved[key], validator_saved[key])


def test_weights_only_data_cid_falls_back_to_projection_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    model_cid = "bafyWeightsOnlyModelCid000001"
    data_cid = "bafyWeightsOnlyDataCid0000001"
    cache_dir = tmp_path / "ipfs-cache"
    payload = _write_bytes(tmp_path / "weights.safetensors", _bert_state())
    _cache_cid(cache_dir, model_cid, payload)
    _cache_cid(cache_dir, data_cid, payload)
    monkeypatch.setenv("BITAI_IPFS_CACHE", str(cache_dir))
    monkeypatch.setenv("BITAI_IPFS_OFFLINE", "1")

    seen = {"dataset_loss": 0}
    original_dataset = miner.UniversalSafetensorsModel.dataset_loss

    def wrapped_dataset(
        self: miner.UniversalSafetensorsModel,
        inputs_t: torch.Tensor,
        targets_t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        seen["dataset_loss"] += 1
        return original_dataset(self, inputs_t, targets_t)

    monkeypatch.setattr(miner.UniversalSafetensorsModel, "dataset_loss", wrapped_dataset)

    with caplog.at_level("INFO", logger="bitai-miner"):
        result = miner.train_round(
            _cpu_profile(),
            b"\x43" * 32,
            2,
            "Tier1",
            tmp_path / "round",
            model_cid=model_cid,
            data_cid=data_cid,
            fallback=False,
        )

    assert "without feature/label keys" in caplog.text
    assert "projection_loss" in caplog.text
    assert seen["dataset_loss"] == 0
    assert result.loss_after < result.loss_before or result.iterations == 2
    saved = miner.read_safetensors_state(result.model_path)
    assert "bert.embeddings.word_embeddings.weight" in saved


def test_paid_model_cid_ipfs_miss_skips_round_instead_of_tinymlp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "ipfs-cache"
    cache_dir.mkdir()
    monkeypatch.setenv("BITAI_IPFS_CACHE", str(cache_dir))
    monkeypatch.setenv("BITAI_IPFS_OFFLINE", "1")
    missing_cid = "bafyMissingPaidModelCid000001"

    with pytest.raises(RuntimeError, match="skipping round"):
        miner.resolve_round_model(
            input_dim=32,
            hidden=64,
            layers=2,
            model_cid=missing_cid,
            artifact_dir=tmp_path / "artifacts",
            seed=b"\x11" * 32,
            tier="Tier1",
            fallback=False,
        )

    with pytest.raises(RuntimeError, match="skipping round"):
        miner.train_round(
            _cpu_profile(),
            b"\x11" * 32,
            2,
            "Tier1",
            tmp_path / "round",
            model_cid=missing_cid,
            data_cid="",
            fallback=False,
        )


class _SkipChain:
    def __init__(self) -> None:
        self.submits: list[str] = []

    def remaining_blocks(self, block: int) -> int:
        return miner.BLOCKS_PER_ROUND - (int(block) % miner.BLOCKS_PER_ROUND)

    def query(self, storage: str, params: Optional[list[Any]] = None) -> Any:
        return None

    def submit(self, keypair: miner.Keypair, call_function: str, params: dict[str, Any]) -> Any:
        self.submits.append(call_function)
        return SimpleNamespace(is_success=True)


def test_mine_one_round_skips_paid_task_when_model_cid_ipfs_misses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    cache_dir = tmp_path / "ipfs-cache"
    cache_dir.mkdir()
    monkeypatch.setenv("BITAI_IPFS_CACHE", str(cache_dir))
    monkeypatch.setenv("BITAI_IPFS_OFFLINE", "1")
    monkeypatch.setattr(miner, "ARTIFACT_ROOT", tmp_path / "artifacts")
    monkeypatch.setattr(miner, "already_revealed", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(miner, "already_committed", lambda *_args, **_kwargs: False)

    chain = _SkipChain()
    state = {
        "round": 9,
        "block": 10,
        "round_start": 0,
        "difficulty": 1,
        "seed": b"\x01" * 32,
        "task_tier": "Tier1",
        "model_cid": "bafyMissingPaidModelCid000001",
        "data_cid": "bafyMissingPaidModelCid000001",
        "fallback": False,
        "task_id": 1,
        "bond_required": False,
    }
    with caplog.at_level("WARNING", logger="bitai-miner"):
        miner.mine_one_round(chain, ALICE, _cpu_profile(), state)  # type: ignore[arg-type]

    assert chain.submits == []
    assert "skipping round 9" in caplog.text
    assert "unavailable from IPFS" in caplog.text
