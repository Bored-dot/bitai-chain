"""Hugging Face locators, paid-dataset fail-closed skips, and launcher alignment."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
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
        notes=["hf-locator-test"],
    )


def _model_bytes(tmp_path: Path) -> bytes:
    path = tmp_path / "hf-model.safetensors"
    save_file(
        {
            "bert.embeddings.word_embeddings.weight": torch.randn(16, 8),
            "bert.encoder.layer.0.attention.self.query.weight": torch.randn(8, 8),
        },
        str(path),
    )
    return path.read_bytes()


def _parquet_bytes() -> bytes:
    table = pa.Table.from_pylist([{"text": "hf-row-b"}, {"text": "hf-row-a"}])
    sink = io.BytesIO()
    pq.write_table(table, sink)
    return sink.getvalue()


@pytest.mark.parametrize(
    "locator,role,repo,kind",
    [
        ("hf://bitai/tiny-model", "model", "bitai/tiny-model", "model"),
        ("https://huggingface.co/bitai/tiny-model", "model", "bitai/tiny-model", "model"),
        ("hf://datasets/bitai/tiny-data", "dataset", "bitai/tiny-data", "dataset"),
        ("https://huggingface.co/datasets/bitai/tiny-data", "dataset", "bitai/tiny-data", "dataset"),
        ("hf://bitai/tiny-data", "dataset", "bitai/tiny-data", "dataset"),
        ("https://huggingface.co/bitai/tiny-data", "dataset", "bitai/tiny-data", "dataset"),
    ],
)
def test_parse_hf_locators(locator: str, role: str, repo: str, kind: str) -> None:
    assert miner.parse_hf_locator(locator, role=role) == (repo, kind)
    assert miner.is_placeholder_cid(locator) is False
    assert miner.looks_like_hf_locator(locator) is True


@pytest.mark.parametrize(
    "locator",
    [
        "hf://../etc/passwd",
        "hf://org/../secret",
        "https://huggingface.co/org/model/extra",
        "http://huggingface.co/org/model",
        "hf://datasets/org/model",
        "file:org/model",
    ],
)
def test_unsafe_hf_model_locators_rejected(locator: str) -> None:
    with pytest.raises(RuntimeError):
        miner.parse_hf_locator(locator, role="model")


def test_hf_model_locator_is_not_tinymlp_placeholder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    locator = "hf://bitai/tiny-model"
    payload = _model_bytes(tmp_path)
    monkeypatch.setattr(miner, "fetch_hf_model_bytes", lambda cid, profile=None: payload)
    model = miner.resolve_round_model(
        input_dim=32,
        hidden=64,
        layers=2,
        model_cid=locator,
        artifact_dir=tmp_path / "artifacts",
        seed=b"\x21" * 32,
        tier="Tier1",
        fallback=False,
        profile=_cpu_profile(),
    )
    assert not isinstance(model, miner.TinyMLP)
    assert isinstance(model, miner.UniversalSafetensorsModel)


def test_hf_https_model_locator_loads_universal_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    locator = "https://huggingface.co/bitai/tiny-model"
    payload = _model_bytes(tmp_path)
    monkeypatch.setattr(miner, "fetch_hf_model_bytes", lambda cid, profile=None: payload)
    model = miner.resolve_round_model(
        input_dim=32,
        hidden=64,
        layers=2,
        model_cid=locator,
        artifact_dir=tmp_path / "artifacts",
        seed=b"\x22" * 32,
        tier="Tier1",
        fallback=False,
    )
    assert isinstance(model, miner.UniversalSafetensorsModel)


def test_hf_model_download_failure_skips_round(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(cid: str, profile=None):
        raise RuntimeError("cannot fetch Hugging Face file bitai/tiny-model/model.safetensors")

    monkeypatch.setattr(miner, "fetch_hf_model_bytes", boom)
    with pytest.raises(RuntimeError, match="skipping round"):
        miner.resolve_round_model(
            input_dim=32,
            hidden=64,
            layers=2,
            model_cid="hf://bitai/tiny-model",
            artifact_dir=tmp_path / "artifacts",
            seed=b"\x23" * 32,
            tier="Tier1",
            fallback=False,
        )


def test_hf_dataset_locator_loads_parquet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    locator = "hf://datasets/bitai/tiny-data"
    payload = _parquet_bytes()
    monkeypatch.setattr(miner, "fetch_hf_dataset_bytes", lambda cid: payload)
    loaded = miner.maybe_load_universal_dataset(
        locator,
        tmp_path / "artifacts",
        model_cid="hf://bitai/tiny-model",
        seed=b"\x24" * 32,
        for_lora=False,
    )
    assert loaded is not None
    features, labels = loaded
    assert int(features.shape[0]) == 2
    assert labels is not None


def test_missing_paid_dataset_skips_round(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_cid = "bafyPaidDatasetModelCid0000001"
    data_cid = "bafyMissingPaidDatasetCid00001"
    cache_dir = tmp_path / "ipfs-cache"
    cache_dir.mkdir()
    model_path = tmp_path / "model.safetensors"
    save_file(
        {
            "bert.embeddings.word_embeddings.weight": torch.randn(16, 8),
            "bert.encoder.layer.0.attention.self.query.weight": torch.randn(8, 8),
        },
        str(model_path),
    )
    (cache_dir / f"{model_cid}.safetensors").write_bytes(model_path.read_bytes())
    monkeypatch.setenv("BITAI_IPFS_CACHE", str(cache_dir))
    monkeypatch.setenv("BITAI_IPFS_OFFLINE", "1")

    with pytest.raises(RuntimeError, match="skipping round"):
        miner.maybe_load_universal_dataset(
            data_cid,
            tmp_path / "artifacts",
            model_cid=model_cid,
            seed=b"\x25" * 32,
        )
    with pytest.raises(RuntimeError, match="skipping round"):
        miner.train_round(
            _cpu_profile(),
            b"\x25" * 32,
            2,
            "Tier1",
            tmp_path / "round",
            model_cid=model_cid,
            data_cid=data_cid,
            fallback=False,
        )


def test_hf_model_selects_safetensors_never_bin() -> None:
    chosen = miner.select_hf_model_files(
        ["pytorch_model.bin", "model.safetensors", "config.json"]
    )
    assert chosen == ["model.safetensors"]
    with pytest.raises(RuntimeError, match="no .safetensors"):
        miner.select_hf_model_files(["pytorch_model.bin", "config.json"])


def test_hf_dataset_selects_parquet_never_pickle() -> None:
    chosen = miner.select_hf_dataset_files(["train.parquet", "dataset.pkl", "notes.md"])
    assert chosen == ["train.parquet"]
    with pytest.raises(RuntimeError, match="no safe"):
        miner.select_hf_dataset_files(["dataset.pkl", "weights.bin"])


def test_hf_vram_guard_skips_before_load(monkeypatch: pytest.MonkeyPatch) -> None:
    profile = _cpu_profile()
    profile.vram_bytes = 64 * 1024 * 1024
    with pytest.raises(RuntimeError, match="skipping round"):
        miner.ensure_hf_model_vram_budget(
            locator="hf://bitai/huge-model",
            profile=profile,
            weight_bytes=2_000_000_000,
        )


def test_linux_launcher_uses_cu124_and_optional_dataset_deps() -> None:
    linux = (ROOT / "start-miner.sh").read_text(encoding="utf-8")
    windows = (REPO / "start-windows.bat").read_text(encoding="utf-8")
    root = (REPO / "start-miner.sh").read_text(encoding="utf-8")
    assert "https://download.pytorch.org/whl/cu124" in linux
    assert "cu128" not in linux
    assert "https://download.pytorch.org/whl/cu124" in windows
    assert "ensure_optional_python_package" in linux
    assert "${module} is installed." in linux
    assert "ensure_optional_python_package \"pyarrow\"" in linux
    assert "ensure_optional_python_package \"transformers\"" in linux
    assert "Baseline mining can continue" in linux
    assert "Baseline mining can continue" in windows
    assert 'exec "$ROOT/miner-client/start-miner.sh" "$@"' in root


def test_submit_job_copies_parquet_dataset(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPO / "examples"))
    import submit_job  # noqa: E402

    model_path = tmp_path / "model.safetensors"
    data_path = tmp_path / "train.parquet"
    save_file({"weight": torch.randn(4, 4)}, str(model_path))
    data_path.write_bytes(_parquet_bytes())
    result = submit_job.prepare_job(
        model=model_path,
        data=data_path,
        out_dir=tmp_path / "job",
        private=False,
    )
    copied = Path(result["data"])
    assert copied.name == "data.parquet"
    assert copied.read_bytes()[:4] == b"PAR1"
