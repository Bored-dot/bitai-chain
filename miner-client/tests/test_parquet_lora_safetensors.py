"""Safe .parquet datasets and LoRA .safetensors adapter training."""

from __future__ import annotations

import inspect
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import miner  # noqa: E402


LORA_META = {
    "base_model": "bitai/tiny-lora-base",
    "lora_r": "4",
    "lora_alpha": "8",
    "target_modules": json.dumps(["q_proj", "v_proj"], separators=(",", ":")),
    "learning_rate": "0.01",
}


class TinyCausalLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(11)
        self.embed = nn.Embedding(miner.LORA_TOKEN_VOCAB, 16)
        self.q_proj = nn.Linear(16, 16)
        self.v_proj = nn.Linear(16, 16)
        self.lm_head = nn.Linear(16, miner.LORA_TOKEN_VOCAB)
        with torch.no_grad():
            self.embed.weight.copy_(torch.randn(self.embed.weight.shape, generator=generator))
            self.q_proj.weight.copy_(torch.randn(self.q_proj.weight.shape, generator=generator))
            self.v_proj.weight.copy_(torch.randn(self.v_proj.weight.shape, generator=generator))
            self.lm_head.weight.copy_(torch.randn(self.lm_head.weight.shape, generator=generator))

    def forward(self, input_ids=None, **kwargs):
        if input_ids is None:
            input_ids = kwargs.get("input_ids")
        hidden = self.embed(input_ids)
        hidden = torch.tanh(self.q_proj(hidden) + self.v_proj(hidden))
        return SimpleNamespace(logits=self.lm_head(hidden))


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
        notes=["parquet-lora-test"],
    )


def _write_parquet(path: Path, rows: list[dict[str, str]]) -> bytes:
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path)
    return path.read_bytes()


def _adapter_state() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(3)
    return {
        "q_proj.lora_A.weight": torch.randn(4, 16, generator=generator),
        "q_proj.lora_B.weight": torch.zeros(16, 4),
        "v_proj.lora_A.weight": torch.randn(4, 16, generator=generator),
        "v_proj.lora_B.weight": torch.zeros(16, 4),
    }


def _write_lora_adapter(path: Path, metadata: dict[str, str] | None = None) -> bytes:
    save_file(_adapter_state(), str(path), metadata=metadata or dict(LORA_META))
    return path.read_bytes()


def _cache_dataset(cache_dir: Path, cid: str, payload: bytes) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    suffix = ".safetensors" if payload[:1] != b"P" else ".dataset"
    if miner._looks_like_safetensors(payload[:16]):
        suffix = ".safetensors"
    elif payload.startswith(miner.PARQUET_MAGIC):
        suffix = ".dataset"
    (cache_dir / f"{cid}{suffix}").write_bytes(payload)


def _cache_model(cache_dir: Path, cid: str, payload: bytes) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / f"{cid}.safetensors").write_bytes(payload)


def test_parquet_loads_hf_columns_in_sorted_order(tmp_path: Path) -> None:
    path = tmp_path / "train.parquet"
    _write_parquet(
        path,
        [
            {
                "text": "zeta sample",
                "prompt": "",
                "completion": "",
                "instruction": "",
                "input": "",
                "output": "",
            },
            {
                "text": "",
                "prompt": "ask",
                "completion": "answer",
                "instruction": "",
                "input": "",
                "output": "",
            },
            {
                "text": "",
                "prompt": "",
                "completion": "",
                "instruction": "do",
                "input": "",
                "output": "done",
            },
            {
                "text": "",
                "prompt": "",
                "completion": "",
                "instruction": "",
                "input": "src",
                "output": "dst",
            },
            {
                "text": "alpha sample",
                "prompt": "",
                "completion": "",
                "instruction": "",
                "input": "",
                "output": "",
            },
        ],
    )
    samples = miner.load_parquet_training_samples(path)
    assert samples == sorted(samples)
    assert "alpha sample" in samples
    assert "zeta sample" in samples
    assert "ask\nanswer" in samples
    assert "do\ndone" in samples
    assert "src\ndst" in samples
    again = miner.load_parquet_training_samples(path.read_bytes(), name="train.parquet")
    assert again == samples


def test_parquet_detected_by_par1_magic_without_extension(tmp_path: Path) -> None:
    parquet_path = tmp_path / "payload.parquet"
    payload = _write_parquet(parquet_path, [{"text": "magic-bytes-row"}])
    disguised = tmp_path / "payload.dataset"
    disguised.write_bytes(payload)
    assert miner.assert_safe_dataset_bytes(payload, name="cid-without-suffix") == "parquet"
    samples = miner.load_training_samples_from_bytes(payload, name="cid-without-suffix")
    assert samples == ["magic-bytes-row"]


def test_jsonl_txt_and_csv_text_datasets(tmp_path: Path) -> None:
    jsonl = tmp_path / "rows.jsonl"
    jsonl.write_text('{"text":"b"}\n{"prompt":"a","completion":"c"}\n', encoding="utf-8")
    txt = tmp_path / "rows.txt"
    txt.write_text("second\nfirst\n", encoding="utf-8")
    csv_path = tmp_path / "rows.csv"
    csv_path.write_text("instruction,output\nwrite,code\n", encoding="utf-8")
    assert miner.load_training_samples_from_bytes(jsonl.read_bytes(), name=jsonl.name) == ["a\nc", "b"]
    assert miner.load_training_samples_from_bytes(txt.read_bytes(), name=txt.name) == ["first", "second"]
    assert miner.load_training_samples_from_bytes(csv_path.read_bytes(), name=csv_path.name) == ["write\ncode"]


def test_parquet_dataset_trains_with_universal_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_cid = "bafyParquetUniversalModel00001"
    data_cid = "bafyParquetUniversalDataset0001"
    cache_dir = tmp_path / "ipfs-cache"
    model_path = tmp_path / "model.safetensors"
    save_file(
        {
            "bert.embeddings.word_embeddings.weight": torch.randn(16, 8),
            "bert.encoder.layer.0.attention.self.query.weight": torch.randn(8, 8),
        },
        str(model_path),
    )
    data_bytes = _write_parquet(
        tmp_path / "data.parquet",
        [{"text": "row-b"}, {"text": "row-a"}, {"instruction": "go", "output": "now"}],
    )
    _cache_model(cache_dir, model_cid, model_path.read_bytes())
    _cache_dataset(cache_dir, data_cid, data_bytes)
    monkeypatch.setenv("BITAI_IPFS_CACHE", str(cache_dir))
    monkeypatch.setenv("BITAI_IPFS_OFFLINE", "1")

    miner_result = miner.train_round(
        _cpu_profile(),
        b"\x42" * 32,
        3,
        "Tier1",
        tmp_path / "miner",
        model_cid=model_cid,
        data_cid=data_cid,
        fallback=False,
    )
    validator_result = miner.train_round(
        _cpu_profile(),
        b"\x42" * 32,
        3,
        "Tier1",
        tmp_path / "validator",
        model_cid=model_cid,
        data_cid=data_cid,
        fallback=False,
    )
    similarity = miner.cosine_similarity_ppm(miner_result.gradient, validator_result.gradient)
    assert similarity >= miner.SIMILARITY_THRESHOLD_PPM
    assert miner.SIMILARITY_THRESHOLD_PPM == 995_000
    assert miner_result.gradient == validator_result.gradient


def test_lora_safetensors_training_matches_validator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_cid = "bafyLoraAdapterModelCid000001"
    data_cid = "bafyLoraAdapterDatasetCid0001"
    cache_dir = tmp_path / "ipfs-cache"
    adapter_bytes = _write_lora_adapter(tmp_path / "adapter.safetensors")
    data_bytes = _write_parquet(
        tmp_path / "lora.parquet",
        [{"text": "lora-b"}, {"text": "lora-a"}, {"prompt": "hi", "completion": "there"}],
    )
    _cache_model(cache_dir, model_cid, adapter_bytes)
    _cache_dataset(cache_dir, data_cid, data_bytes)
    monkeypatch.setenv("BITAI_IPFS_CACHE", str(cache_dir))
    monkeypatch.setenv("BITAI_IPFS_OFFLINE", "1")
    monkeypatch.setattr(miner, "load_hf_base_model_safetensors", lambda repo_id: TinyCausalLM())

    miner_result = miner.train_round(
        _cpu_profile(),
        b"\x51" * 32,
        4,
        "Tier1",
        tmp_path / "miner-lora",
        model_cid=model_cid,
        data_cid=data_cid,
        fallback=False,
    )
    validator_result = miner.train_round(
        _cpu_profile(),
        b"\x51" * 32,
        4,
        "Tier1",
        tmp_path / "validator-lora",
        model_cid=model_cid,
        data_cid=data_cid,
        fallback=False,
    )
    similarity = miner.cosine_similarity_ppm(miner_result.gradient, validator_result.gradient)
    assert similarity >= miner.SIMILARITY_THRESHOLD_PPM
    assert miner.SIMILARITY_THRESHOLD_PPM == 995_000
    assert miner_result.gradient == validator_result.gradient
    assert len(miner_result.gradient) == miner.MAX_GRADIENT_LEN

    saved = miner.read_safetensors_state(miner_result.model_path)
    assert saved
    assert all("lora_" in key for key in saved)
    assert not any(key.endswith("q_proj.weight") for key in saved)
    metadata = miner.read_safetensors_metadata(miner_result.model_path.read_bytes())
    assert metadata["base_model"] == "bitai/tiny-lora-base"
    miner.assert_parsed_safetensors_bytes(miner_result.model_path.read_bytes(), name="lora-output")


@pytest.mark.parametrize(
    "bad_repo",
    [
        "../etc/passwd",
        "/tmp/model",
        "https://huggingface.co/org/model",
        "org/../secret",
        "org/model/extra",
        "org\\model",
        "~/secret/model",
        "file:org/model",
    ],
)
def test_malicious_base_model_path_traversal_rejected(bad_repo: str) -> None:
    with pytest.raises(RuntimeError, match="rejected unsafe LoRA base_model"):
        miner.validate_lora_base_model(bad_repo)
    meta = dict(LORA_META)
    meta["base_model"] = bad_repo
    with pytest.raises(RuntimeError, match="rejected unsafe LoRA base_model"):
        miner.parse_lora_metadata(meta)


def test_use_safetensors_true_enforced(monkeypatch: pytest.MonkeyPatch) -> None:
    source = inspect.getsource(miner.load_hf_base_model_safetensors)
    assert "use_safetensors=True" in source or miner.HF_FROM_PRETRAINED_KWARGS["use_safetensors"] is True
    assert miner.HF_FROM_PRETRAINED_KWARGS["use_safetensors"] is True
    assert miner.HF_FROM_PRETRAINED_KWARGS["trust_remote_code"] is False
    assert "use_safetensors=False" not in source

    captured: dict[str, object] = {}

    class FakeCausal:
        @staticmethod
        def from_pretrained(repo_id: str, **kwargs):
            captured["repo"] = repo_id
            captured.update(kwargs)
            return TinyCausalLM()

    fake_transformers = SimpleNamespace(AutoModelForCausalLM=FakeCausal, AutoModel=FakeCausal)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    model = miner.load_hf_base_model_safetensors("bitai/tiny-lora-base")
    assert isinstance(model, TinyCausalLM)
    assert captured["repo"] == "bitai/tiny-lora-base"
    assert captured["use_safetensors"] is True
    assert captured["trust_remote_code"] is False


@pytest.mark.parametrize("suffix", [".pkl", ".pt", ".pth", ".bin", ".pickle"])
def test_unsafe_model_and_dataset_suffixes_rejected(tmp_path: Path, suffix: str) -> None:
    payload = b"\x80\x04unsafe-pickle-payload"
    model_path = tmp_path / f"model{suffix}"
    data_path = tmp_path / f"dataset{suffix}"
    model_path.write_bytes(payload)
    data_path.write_bytes(payload)
    with pytest.raises(RuntimeError, match="forbidden unsafe model format"):
        miner.assert_safe_model_path(model_path, must_exist=True)
    with pytest.raises(RuntimeError, match="forbidden unsafe dataset format"):
        miner.assert_safe_dataset_path(data_path, must_exist=True)
    with pytest.raises(RuntimeError, match="forbidden unsafe dataset format"):
        miner.assert_safe_dataset_bytes(payload, name=data_path.name)


def test_pickle_bytes_rejected_as_parquet_or_dataset(tmp_path: Path) -> None:
    payload = b"\x80\x04not-a-dataset"
    with pytest.raises(RuntimeError, match="pickle"):
        miner.assert_safe_dataset_bytes(payload, name="disguised.dataset")
    with pytest.raises(RuntimeError):
        miner.assert_safe_dataset_bytes(payload, name="disguised.parquet")
    path = tmp_path / "weights.bin"
    path.write_bytes(payload)
    with pytest.raises(RuntimeError):
        miner.assert_safe_model_path(path, must_exist=True)


def test_lora_vram_guard_skips_before_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = tmp_path / "adapter.safetensors"
    _write_lora_adapter(adapter)
    monkeypatch.setattr(miner, "estimate_hf_repo_weight_bytes", lambda repo_id: 2_000_000_000)
    loaded = {"called": False}

    def boom(repo_id: str):
        loaded["called"] = True
        raise AssertionError("base model should not load when VRAM is insufficient")

    monkeypatch.setattr(miner, "load_hf_base_model_safetensors", boom)
    profile = _cpu_profile()
    profile.vram_bytes = 64 * 1024 * 1024
    with pytest.raises(RuntimeError, match="skipping round"):
        miner.load_lora_adapter_model(adapter, seed=b"\x11" * 32, tier="Tier1", profile=profile)
    assert loaded["called"] is False
