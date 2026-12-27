"""Submitter-only X25519 SealedBox encryption for trained `.safetensors` outputs."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
from nacl.exceptions import CryptoError
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
EXAMPLES = REPO / "examples"
sys.path.insert(0, str(ROOT))

import miner  # noqa: E402


def _load_example(name: str):
    path = EXAMPLES / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
        notes=["private-models-test"],
    )


def _tiny_mlp_state() -> dict[str, torch.Tensor]:
    hidden, layers, input_dim, _ = miner._arch_for_tier("Tier1")
    model = miner.TinyMLP(input_dim, hidden, layers)
    return {key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()}


def _write_model(path: Path, state: dict[str, torch.Tensor] | None = None) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = state or _tiny_mlp_state()
    save_file({key: value.contiguous() for key, value in tensors.items()}, str(path))
    return path.read_bytes()


def _write_dataset(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _, _, input_dim, _ = miner._arch_for_tier("Tier1")
    features = torch.randn(8, input_dim)
    labels = torch.randint(0, 2, (8,), dtype=torch.int64)
    save_file({"features": features, "labels": labels}, str(path))


def _cache_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: bytes, cid: str) -> Path:
    cache_dir = tmp_path / "ipfs-cache"
    cache_dir.mkdir(exist_ok=True)
    (cache_dir / f"{cid}.safetensors").write_bytes(payload)
    monkeypatch.setenv("BITAI_IPFS_CACHE", str(cache_dir))
    monkeypatch.setenv("BITAI_IPFS_OFFLINE", "1")
    return cache_dir


def test_inject_metadata_preserves_tensor_weights(tmp_path: Path) -> None:
    source = tmp_path / "model.safetensors"
    original = _write_model(source)
    _, public_hex = miner.generate_submitter_x25519_keypair()
    rewritten = miner.inject_bitai_encrypt_to(original, public_hex)
    assert miner.read_bitai_encrypt_to(rewritten) == public_hex
    before = load_file(str(source), device="cpu")
    dest = tmp_path / "private.safetensors"
    dest.write_bytes(rewritten)
    after = load_file(str(dest), device="cpu")
    assert set(before) == set(after)
    for key in before:
        assert torch.equal(before[key], after[key])
    header_len = int.from_bytes(original[:8], "little")
    rewritten_header_len = int.from_bytes(rewritten[:8], "little")
    assert original[8 + header_len :] == rewritten[8 + rewritten_header_len :]


def test_end_to_end_encrypt_and_decrypt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    submit_job = _load_example("submit_job.py")
    decrypt_model = _load_example("decrypt_model.py")

    model_path = tmp_path / "src-model.safetensors"
    data_path = tmp_path / "src-data.safetensors"
    _write_model(model_path)
    _write_dataset(data_path)
    job_dir = tmp_path / "job"
    prepared = submit_job.prepare_job(
        model=model_path,
        data=data_path,
        out_dir=job_dir,
        private=True,
    )
    private_hex = Path(prepared["private_key_path"]).read_text(encoding="utf-8").strip()
    public_hex = prepared["public_key"]
    injected = (job_dir / "model.safetensors").read_bytes()
    assert miner.read_bitai_encrypt_to(injected) == public_hex

    cid = "bafyPrivateEncryptE2EModelCid0001"
    _cache_model(tmp_path, monkeypatch, injected, cid)
    artifact_dir = tmp_path / "round"
    result = miner.train_round(
        _cpu_profile(),
        b"\x51" * 32,
        3,
        "Tier1",
        artifact_dir,
        model_cid=cid,
    )
    plaintext = result.model_path.read_bytes()
    miner.assert_parsed_safetensors_bytes(plaintext, name="trained-plaintext")
    published = miner.prepare_round_publish_path(
        result.model_path,
        artifact_dir,
        round_index=7,
        account="5SubmitterTestAccount",
    )
    encrypted = published.read_bytes()
    assert encrypted.startswith(b"BITAIENC")
    assert published.name.endswith(".bitai.enc")

    enc_file = tmp_path / "trained.bitai.enc"
    enc_file.write_bytes(encrypted)
    out_path = tmp_path / "opened.safetensors"
    decrypt_model.decrypt_to_file(encrypted, private_hex, out_path)
    recovered = out_path.read_bytes()
    assert recovered == plaintext
    loaded = load_file(str(out_path), device="cpu")
    expected = load_file(str(result.model_path), device="cpu")
    assert set(loaded) == set(expected)
    for key in expected:
        assert torch.equal(loaded[key], expected[key])


def test_wrong_private_key_raises_crypto_error(tmp_path: Path) -> None:
    plaintext_path = tmp_path / "trained.safetensors"
    plaintext = _write_model(plaintext_path)
    owner_secret, owner_public = miner.generate_submitter_x25519_keypair()
    stranger_secret, _ = miner.generate_submitter_x25519_keypair()
    encrypted = miner.encrypt_safetensors_for_submitter(plaintext, owner_public)
    recovered = miner.decrypt_safetensors_for_submitter(encrypted, owner_secret)
    assert recovered == plaintext
    with pytest.raises(CryptoError):
        miner.decrypt_safetensors_for_submitter(encrypted, stranger_secret)
    with pytest.raises(CryptoError):
        miner.SealedBox(miner.PrivateKey(bytes.fromhex(stranger_secret))).decrypt(
            encrypted[len(miner.BITAI_ENC_MAGIC) :]
        )


def test_consensus_sketch_identical_with_or_without_encryption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = _tiny_mlp_state()
    open_path = tmp_path / "open.safetensors"
    open_bytes = _write_model(open_path, state)
    _, public_hex = miner.generate_submitter_x25519_keypair()
    private_bytes = miner.inject_bitai_encrypt_to(open_bytes, public_hex)

    open_cid = "bafyOpenConsensusModelCid0000001"
    private_cid = "bafyPrivateConsensusModelCid0001"
    cache_dir = tmp_path / "ipfs-cache"
    cache_dir.mkdir()
    (cache_dir / f"{open_cid}.safetensors").write_bytes(open_bytes)
    (cache_dir / f"{private_cid}.safetensors").write_bytes(private_bytes)
    monkeypatch.setenv("BITAI_IPFS_CACHE", str(cache_dir))
    monkeypatch.setenv("BITAI_IPFS_OFFLINE", "1")

    profile = _cpu_profile()
    seed = b"\x77" * 32
    open_result = miner.train_round(
        profile,
        seed,
        4,
        "Tier1",
        tmp_path / "open-round",
        model_cid=open_cid,
    )
    private_result = miner.train_round(
        profile,
        seed,
        4,
        "Tier1",
        tmp_path / "private-round",
        model_cid=private_cid,
    )
    similarity = miner.cosine_similarity_ppm(open_result.gradient, private_result.gradient)
    assert similarity == miner.SIMILARITY_SCALE
    assert similarity == 1_000_000
    assert open_result.gradient == private_result.gradient
    assert open_result.loss_before == private_result.loss_before
    assert open_result.loss_after == private_result.loss_after
    assert open_result.merkle == private_result.merkle

    validator_open = miner.train_round(
        profile,
        seed,
        4,
        "Tier1",
        tmp_path / "validator-open",
        model_cid=open_cid,
    )
    validator_private = miner.train_round(
        profile,
        seed,
        4,
        "Tier1",
        tmp_path / "validator-private",
        model_cid=private_cid,
    )
    assert miner.cosine_similarity_ppm(open_result.gradient, validator_open.gradient) == 1_000_000
    assert miner.cosine_similarity_ppm(private_result.gradient, validator_private.gradient) == 1_000_000

    published_private = miner.prepare_round_publish_path(
        private_result.model_path,
        tmp_path / "private-round",
        round_index=11,
        account="5ConsensusAccount",
    )
    published_open = miner.prepare_round_publish_path(
        open_result.model_path,
        tmp_path / "open-round",
        round_index=12,
        account="5ConsensusAccount",
    )
    assert published_private.read_bytes().startswith(b"BITAIENC")
    miner.assert_parsed_safetensors_bytes(published_open.read_bytes(), name="open-output")


@pytest.mark.parametrize(
    "bad_value",
    [
        "not-a-key",
        "abcd",
        "zz" * 32,
        "aa" * 31,
        "gg" * 32,
        "0x" + ("11" * 16),
        "",
        "1234",
    ],
)
def test_malformed_encrypt_to_falls_back_without_crashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_value: str
) -> None:
    source = tmp_path / "bad.safetensors"
    payload = _write_model(source)
    header_len = int.from_bytes(payload[:8], "little")
    header = miner.json.loads(payload[8 : 8 + header_len].decode("utf-8"))
    header["__metadata__"] = {"bitai_encrypt_to": bad_value}
    new_header = miner.json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(new_header) % 8)) % 8
    new_header += b" " * pad
    corrupted = len(new_header).to_bytes(8, "little") + new_header + payload[8 + header_len :]
    miner.assert_parsed_safetensors_bytes(corrupted, name="malformed-metadata")
    assert miner.read_bitai_encrypt_to(corrupted) is None

    cid = "bafyMalformedEncryptMetadataCid01"
    _cache_model(tmp_path, monkeypatch, corrupted, cid)
    artifact_dir = tmp_path / "malformed-round"
    result = miner.train_round(
        _cpu_profile(),
        b"\x19" * 32,
        2,
        "Tier1",
        artifact_dir,
        model_cid=cid,
    )
    published = miner.prepare_round_publish_path(
        result.model_path,
        artifact_dir,
        round_index=3,
        account="5MalformedAccount",
    )
    published_bytes = published.read_bytes()
    assert not published_bytes.startswith(b"BITAIENC")
    miner.assert_parsed_safetensors_bytes(published_bytes, name="fallback-open-output")


def test_absent_encrypt_to_uploads_plaintext(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _write_model(tmp_path / "open.safetensors")
    cid = "bafyAbsentEncryptToMetadataCid001"
    _cache_model(tmp_path, monkeypatch, payload, cid)
    artifact_dir = tmp_path / "open-round"
    result = miner.train_round(
        _cpu_profile(),
        b"\x23" * 32,
        2,
        "Tier1",
        artifact_dir,
        model_cid=cid,
    )
    published = miner.prepare_round_publish_path(
        result.model_path,
        artifact_dir,
        round_index=4,
        account="5OpenAccount",
    )
    assert published.suffix == ".safetensors"
    assert published.read_bytes() == result.model_path.read_bytes()


def test_decrypt_rejects_missing_magic_header(tmp_path: Path) -> None:
    plaintext = _write_model(tmp_path / "plain.safetensors")
    secret, _ = miner.generate_submitter_x25519_keypair()
    with pytest.raises(ValueError, match="BITAIENC"):
        miner.decrypt_safetensors_for_submitter(plaintext, secret)
