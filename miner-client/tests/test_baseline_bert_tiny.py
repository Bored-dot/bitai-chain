"""Baseline bert-tiny caching, offline skip of fallback rounds, consensus match, and output pruning."""

from __future__ import annotations

import hashlib
import logging
import os
import sys
from pathlib import Path

import pytest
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
        notes=["baseline-bert-tiny-test"],
    )


def _bert_fixture_state() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(11)
    return {
        "bert.embeddings.word_embeddings.weight": torch.randn(32, 16, generator=generator),
        "bert.encoder.layer.0.attention.self.query.weight": torch.randn(16, 16, generator=generator),
        "bert.embeddings.position_ids": torch.arange(8, dtype=torch.int64),
    }


def _write_safetensors(path: Path, state: dict[str, torch.Tensor] | None = None) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = state or _bert_fixture_state()
    save_file({key: value.contiguous() for key, value in tensors.items()}, str(path))
    return path.read_bytes()


def _install_baseline_fixture(tmp_path: Path, monkeypatch) -> tuple[Path, bytes, str]:
    cache_dir = tmp_path / "ipfs-cache"
    cache_dir.mkdir()
    monkeypatch.setenv("BITAI_IPFS_CACHE", str(cache_dir))
    payload_path = tmp_path / "fixture.safetensors"
    payload = _write_safetensors(payload_path)
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(miner, "DEFAULT_BASELINE_MODEL_SHA256", digest)
    return cache_dir, payload, digest


def test_baseline_model_is_cached_once_and_checksum_recorded(tmp_path: Path, monkeypatch) -> None:
    cache_dir, payload, digest = _install_baseline_fixture(tmp_path, monkeypatch)
    downloads = {"count": 0}

    def fake_download() -> bytes:
        downloads["count"] += 1
        return payload

    monkeypatch.setattr(miner, "baseline_download_enabled", lambda: True)
    monkeypatch.setattr(miner, "_download_default_baseline_bytes", fake_download)

    first = miner.ensure_default_baseline_model()
    second = miner.ensure_default_baseline_model()

    cached = cache_dir / miner.DEFAULT_BASELINE_MODEL_FILENAME
    checksum_path = cache_dir / f"{miner.DEFAULT_BASELINE_MODEL_FILENAME}.sha256"
    assert first == cached
    assert second == cached
    assert cached.is_file()
    assert cached.read_bytes() == payload
    assert checksum_path.read_text(encoding="utf-8").strip() == digest
    assert hashlib.sha256(cached.read_bytes()).hexdigest() == digest
    assert downloads["count"] == 1


def test_offline_first_run_skips_fallback_round(tmp_path: Path, monkeypatch) -> None:
    cache_dir = tmp_path / "ipfs-cache"
    cache_dir.mkdir()
    monkeypatch.setenv("BITAI_IPFS_CACHE", str(cache_dir))
    monkeypatch.setenv("BITAI_IPFS_OFFLINE", "1")

    def boom() -> bytes:
        raise RuntimeError("network unreachable")

    monkeypatch.setattr(miner, "_download_default_baseline_bytes", boom)
    assert miner.ensure_default_baseline_model() is None

    with pytest.raises(RuntimeError, match="skipping fallback round"):
        miner.resolve_round_model(
            input_dim=8,
            hidden=8,
            layers=1,
            model_cid="",
            artifact_dir=tmp_path / "artifacts",
            seed=b"\x21" * 32,
            tier="Tier1",
            fallback=True,
        )

    with pytest.raises(RuntimeError, match="skipping fallback round"):
        miner.train_round(
            _cpu_profile(),
            b"\x21" * 32,
            2,
            "Tier1",
            tmp_path / "offline-train",
            fallback=True,
        )
    assert not (cache_dir / miner.DEFAULT_BASELINE_MODEL_FILENAME).exists()


def test_fallback_miner_and_validator_match_100_percent(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    cache_dir, payload, digest = _install_baseline_fixture(tmp_path, monkeypatch)
    cached = cache_dir / miner.DEFAULT_BASELINE_MODEL_FILENAME
    cached.write_bytes(payload)
    (cache_dir / f"{miner.DEFAULT_BASELINE_MODEL_FILENAME}.sha256").write_text(
        digest + "\n", encoding="utf-8"
    )
    before = hashlib.sha256(cached.read_bytes()).hexdigest()

    profile = _cpu_profile()
    seed = b"\x42" * 32
    with caplog.at_level(logging.INFO, logger="bitai-miner"):
        miner_result = miner.train_round(
            profile,
            seed,
            3,
            "Tier1",
            tmp_path / "miner",
            fallback=True,
        )
        validator_result = miner.train_round(
            profile,
            seed,
            3,
            "Tier1",
            tmp_path / "validator",
            fallback=True,
        )

    assert miner.DEFAULT_BASELINE_LOAD_LOG in caplog.text
    similarity = miner.cosine_similarity_ppm(miner_result.gradient, validator_result.gradient)
    assert similarity == miner.SIMILARITY_SCALE
    assert miner_result.gradient == validator_result.gradient

    saved = miner.read_safetensors_state(miner_result.model_path)
    assert "bert.embeddings.word_embeddings.weight" in saved
    assert "bert.encoder.layer.0.attention.self.query.weight" in saved
    after = hashlib.sha256(cached.read_bytes()).hexdigest()
    assert after == before == digest


def test_prune_keeps_ten_most_recent_output_checkpoints(tmp_path: Path, monkeypatch) -> None:
    cache_dir = tmp_path / "ipfs-cache"
    outputs = cache_dir / "outputs"
    outputs.mkdir(parents=True)
    monkeypatch.setenv("BITAI_IPFS_CACHE", str(cache_dir))

    created: list[Path] = []
    for index in range(12):
        path = outputs / f"round_{index}_acct{index}.safetensors"
        _write_safetensors(path)
        os.utime(path, (1_700_000_000 + index, 1_700_000_000 + index))
        created.append(path)

    removed = miner.prune_round_outputs(keep=10)
    remaining = sorted(path.name for path in outputs.glob("*.safetensors"))
    assert len(removed) == 2
    assert len(remaining) == 10
    assert "round_0_acct0.safetensors" not in remaining
    assert "round_1_acct1.safetensors" not in remaining
    assert "round_11_acct11.safetensors" in remaining
    assert created[0] not in list(outputs.glob("*.safetensors"))


def test_export_prunes_outputs_beyond_ten(tmp_path: Path, monkeypatch) -> None:
    cache_dir = tmp_path / "ipfs-cache"
    outputs = cache_dir / "outputs"
    outputs.mkdir(parents=True)
    monkeypatch.setenv("BITAI_IPFS_CACHE", str(cache_dir))

    source = tmp_path / "trained.safetensors"
    _write_safetensors(source)
    for index in range(10):
        path = outputs / f"round_{index}_oldacct.safetensors"
        _write_safetensors(path)
        os.utime(path, (1_700_000_000 + index, 1_700_000_000 + index))

    exported = miner.export_round_output_safetensors(
        source,
        round_index=99,
        account="5NewMinerAccount",
    )
    remaining = list(outputs.glob("round_*.safetensors"))
    assert exported.is_file()
    assert len(remaining) == 10
    assert exported in remaining
    assert not (outputs / "round_0_oldacct.safetensors").exists()
