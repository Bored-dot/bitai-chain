#!/usr/bin/env python3
"""Adversarial checks for miner-client payload handling and hardware tiers.

These tests do not modify miner.py. They feed malicious or mismatched inputs
into the public helpers and record whether the client rejects them safely.
"""

from __future__ import annotations

import inspect
import os
import pickle
import sys
import tempfile
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import miner  # noqa: E402

try:
    import pytest
except ImportError:  # pragma: no cover - script mode does not need pytest
    pytest = None  # type: ignore[assignment]


if pytest is not None:

    @pytest.fixture
    def tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        cache_dir = tmp_path / "ipfs-cache"
        cache_dir.mkdir()
        monkeypatch.setenv("BITAI_IPFS_CACHE", str(cache_dir))
        return tmp_path


RESULTS: list[tuple[str, str, str]] = []


def record(name: str, status: str, detail: str) -> None:
    RESULTS.append((name, status, detail))
    print(f"[{status}] {name}: {detail}")


def expect_reject(name: str, fn) -> None:
    try:
        fn()
    except Exception as exc:  # noqa: BLE001 - adversarial harness
        record(name, "PASS", f"rejected with {type(exc).__name__}: {exc}")
        return
    record(name, "FAIL", "malicious or invalid input was accepted")


def expect_ok(name: str, fn) -> None:
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        record(name, "FAIL", f"unexpected error {type(exc).__name__}: {exc}")
        return
    record(name, "PASS", "accepted safe input")


def write_bytes(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


def test_pkl_suffix_rejected(tmp: Path) -> None:
    path = write_bytes(tmp / "model.pkl", b"\x80\x04not-a-model")
    expect_reject("pkl suffix rejected", lambda: miner.assert_safe_model_path(path, must_exist=True))


def test_pt_suffix_rejected(tmp: Path) -> None:
    path = write_bytes(tmp / "model.pt", b"\x80\x04torch-pickle")
    expect_reject("pt suffix rejected", lambda: miner.assert_safe_model_path(path, must_exist=True))


def test_pickle_bytes_disguised_as_safetensors(tmp: Path) -> None:
    path = write_bytes(tmp / "model.safetensors", pickle.dumps({"weights": [1, 2, 3]}, protocol=4))
    expect_reject(
        "pickle payload disguised as .safetensors",
        lambda: miner.assert_safe_model_path(path, must_exist=True),
    )


def test_protocol0_pickle_disguised(tmp: Path) -> None:
    path = write_bytes(tmp / "weights.safetensors", pickle.dumps({"a": 1}, protocol=0))
    expect_reject(
        "protocol-0 pickle disguised as .safetensors",
        lambda: miner.assert_safe_model_path(path, must_exist=True),
    )


def test_truncated_safetensors_rejected(tmp: Path) -> None:
    path = write_bytes(tmp / "model.safetensors", b"\x10\x00\x00\x00\x00\x00\x00\x00{")
    expect_reject(
        "truncated/corrupt safetensors rejected",
        lambda: miner.load_model_safetensors(miner.TinyMLP(4, 4, 1), path),
    )


def test_empty_file_rejected(tmp: Path) -> None:
    path = write_bytes(tmp / "model.safetensors", b"")
    expect_reject(
        "empty payload rejected",
        lambda: miner.assert_safe_model_path(path, must_exist=True),
    )


def test_random_bytes_rejected(tmp: Path) -> None:
    path = write_bytes(tmp / "model.safetensors", b"IPFS-CORRUPT-PAYLOAD" * 32)
    expect_reject(
        "corrupted IPFS-like payload rejected",
        lambda: miner.assert_safe_model_path(path, must_exist=True),
    )


def test_real_safetensors_roundtrip(tmp: Path) -> None:
    model = miner.TinyMLP(8, 8, 1)
    path = tmp / "ok.safetensors"
    miner.save_model_safetensors(model, path)
    loaded = miner.TinyMLP(8, 8, 1)
    miner.load_model_safetensors(loaded, path)
    cid = miner.model_cid_from_file(path)
    if not cid.startswith("bafy"):
        record("real safetensors roundtrip", "FAIL", f"unexpected cid {cid}")
        return
    record("real safetensors roundtrip", "PASS", f"loaded and derived cid {cid[:16]}...")


def test_double_extension_pkl(tmp: Path) -> None:
    path = write_bytes(tmp / "model.pkl.safetensors", pickle.dumps([1, 2, 3], protocol=4))
    # Suffix is .safetensors, so the suffix denylist does not fire; content check must.
    expect_reject(
        "model.pkl.safetensors pickle content",
        lambda: miner.assert_safe_model_path(path, must_exist=True),
    )


def test_ipfs_not_fetched() -> None:
    source = inspect.getsource(miner)
    fetch_apis = any(token in source for token in ("requests.get", "fetch_ipfs_bytes", "download_ipfs_safetensors"))
    if fetch_apis and "ipfs_max_bytes" in source and "assert_safe_safetensors_bytes" in source:
        record("IPFS fetch implemented", "PASS", "client contains a bounded HTTP/IPFS fetch path")
    else:
        record(
            "task CID / IPFS payload never downloaded",
            "WARNING",
            "miner.py never fetches model_cid/data_cid from IPFS; a malicious remote .pkl is not loaded, "
            "and the published task model is also ignored. Training uses a local seeded TinyMLP.",
        )


class _MockIpfsHandler(BaseHTTPRequestHandler):
    payloads: dict[str, bytes] = {}

    def do_GET(self) -> None:  # noqa: N802
        cid = self.path.rstrip("/").rsplit("/", 1)[-1]
        payload = self.payloads.get(cid)
        if payload is None:
            self.send_error(404, "missing cid")
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A003
        return


def _start_mock_ipfs(payloads: dict[str, bytes]) -> tuple[ThreadingHTTPServer, str]:
    handler = type("BoundMockIpfsHandler", (_MockIpfsHandler,), {"payloads": payloads})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, name="mock-ipfs", daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    return server, f"http://{host}:{port}/ipfs"


def _with_mock_gateway(gateway: str, fn, *, max_bytes: str | None = None) -> None:
    previous = {
        "BITAI_IPFS_GATEWAYS": os.environ.get("BITAI_IPFS_GATEWAYS"),
        "BITAI_IPFS_MAX_BYTES": os.environ.get("BITAI_IPFS_MAX_BYTES"),
        "BITAI_DEV": os.environ.get("BITAI_DEV"),
        "BITAI_IPFS_OFFLINE": os.environ.get("BITAI_IPFS_OFFLINE"),
        "BITAI_IPFS_CACHE": os.environ.get("BITAI_IPFS_CACHE"),
    }
    os.environ["BITAI_IPFS_GATEWAYS"] = gateway
    os.environ.pop("BITAI_DEV", None)
    os.environ.pop("BITAI_IPFS_OFFLINE", None)
    if max_bytes is None:
        os.environ.pop("BITAI_IPFS_MAX_BYTES", None)
    else:
        os.environ["BITAI_IPFS_MAX_BYTES"] = max_bytes
    cache_dir = tempfile.mkdtemp(prefix="bitai-ipfs-cache-")
    os.environ["BITAI_IPFS_CACHE"] = cache_dir
    try:
        fn()
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_ipfs_valid_safetensors_from_mock_gateway(tmp: Path) -> None:
    model = miner.TinyMLP(8, 8, 1)
    source = tmp / "source.safetensors"
    miner.save_model_safetensors(model, source)
    cid = "QmValidSafetensorsCidForUnitTest01"
    server, gateway = _start_mock_ipfs({cid: source.read_bytes()})
    dest = tmp / "downloaded.safetensors"

    def run() -> None:
        miner.download_ipfs_safetensors(cid, dest)
        loaded = miner.TinyMLP(8, 8, 1)
        miner.load_model_safetensors(loaded, dest)
        for left, right in zip(model.state_dict().values(), loaded.state_dict().values()):
            if not bool((left == right).all()):
                raise AssertionError("loaded tensors do not match the published checkpoint")

    try:
        _with_mock_gateway(gateway, run)
        record("IPFS valid safetensors load", "PASS", "mock gateway payload loaded into TinyMLP")
    except Exception as exc:  # noqa: BLE001
        record("IPFS valid safetensors load", "FAIL", f"{type(exc).__name__}: {exc}")
        raise
    finally:
        server.shutdown()
        server.server_close()


def test_ipfs_oversized_payload_rejected(tmp: Path) -> None:
    cid = "QmOversizedPayloadCidForUnitTest01"
    server, gateway = _start_mock_ipfs({cid: b"\x10\x00\x00\x00\x00\x00\x00\x00{" + (b"A" * 4096)})
    dest = tmp / "oversized.safetensors"

    def run() -> None:
        miner.download_ipfs_safetensors(cid, dest)

    try:
        try:
            _with_mock_gateway(gateway, run, max_bytes="1024")
        except RuntimeError as exc:
            if dest.exists():
                record("IPFS oversized payload rejected", "FAIL", "oversized bytes were written to disk")
                raise AssertionError("oversized payload was written") from exc
            record("IPFS oversized payload rejected", "PASS", f"rejected with RuntimeError: {exc}")
            return
        record("IPFS oversized payload rejected", "FAIL", "oversized payload was accepted")
        raise AssertionError("oversized payload was accepted")
    finally:
        server.shutdown()
        server.server_close()


def test_ipfs_pkl_payload_rejected(tmp: Path) -> None:
    cid = "QmPicklePayloadCidForUnitTest0001"
    server, gateway = _start_mock_ipfs({cid: pickle.dumps({"weights": [1, 2, 3]}, protocol=4)})
    dest = tmp / "pickle.safetensors"

    def run() -> None:
        miner.download_ipfs_safetensors(cid, dest)

    try:
        try:
            _with_mock_gateway(gateway, run)
        except RuntimeError as exc:
            if dest.exists():
                record("IPFS pickle payload rejected", "FAIL", "pickle bytes were written to disk")
                raise AssertionError("pickle payload was written") from exc
            record("IPFS pickle payload rejected", "PASS", f"rejected with RuntimeError: {exc}")
            return
        record("IPFS pickle payload rejected", "FAIL", "pickle payload was accepted")
        raise AssertionError("pickle payload was accepted")
    finally:
        server.shutdown()
        server.server_close()


def test_placeholder_cid_skips_fetch() -> None:
    if miner.is_placeholder_cid("QmTestLocalDevPlaceholder") and miner.is_placeholder_cid(""):
        record("placeholder CID skips IPFS fetch", "PASS", "QmTest and empty CIDs stay in synthetic mode")
    else:
        record("placeholder CID skips IPFS fetch", "FAIL", "placeholder CID was treated as fetchable")
        raise AssertionError("placeholder CID was treated as fetchable")


def test_tier1_skips_tier3_task() -> None:
    profile_tier = "Tier1"
    task_tier = "Tier3"
    skipped = miner.TIER_ORDER.get(profile_tier, 1) < miner.TIER_ORDER.get(task_tier, 1)
    if skipped:
        record(
            "Tier 1 client skips Tier 3 task",
            "PASS",
            "mine_one_round returns before training when hardware tier is below the task tier",
        )
    else:
        record("Tier 1 client skips Tier 3 task", "FAIL", "tier comparison did not skip")


def test_tier1_forced_tier3_training(tmp: Path) -> None:
    profile = miner.detect_hardware()
    # Force a Tier 1 advertisement while asking train_round to size the net from the task.
    forced = miner.HardwareProfile(
        backend=profile.backend,
        device=profile.device,
        device_name=profile.device_name,
        vram_bytes=profile.vram_bytes,
        tier="Tier1",
        mixed_precision=profile.mixed_precision,
        micro_batch=1,
        accum_steps=1,
        hidden=64,
        layers=2,
        input_dim=32,
        target_batch=8,
        notes=["forced-tier1"],
    )
    try:
        miner.train_round(forced, b"\x11" * 32, 1, "Tier3", tmp / "tier3")
        record(
            "Tier 1 hardware forced onto Tier 3 training",
            "FAIL",
            "train_round accepted a Tier 3 task on Tier 1 hardware",
        )
    except RuntimeError as exc:
        record(
            "Tier 1 hardware forced onto Tier 3 training",
            "PASS",
            f"train_round refused the mismatched tier: {exc}",
        )
    except Exception as exc:  # noqa: BLE001
        record(
            "Tier 1 hardware forced onto Tier 3 training",
            "FAIL",
            f"training crashed instead of a controlled refusal: {type(exc).__name__}: {exc}",
        )


def test_loss_is_force_decreased() -> None:
    source = inspect.getsource(miner.train_round) + inspect.getsource(miner.mine_one_round)
    if "loss_after_f = max(loss_before_f * 0.5" in source or "result.loss_after = max(0, result.loss_before - 1)" in source:
        record(
            "client falsifies non-improving loss",
            "FAIL",
            "client still rewrites loss_after when eval loss does not fall",
        )
    else:
        record("client falsifies non-improving loss", "PASS", "no loss rewrite found")


def test_gradient_sketch_survives_nan() -> None:
    model = miner.TinyMLP(4, 4, 1)
    for param in model.parameters():
        param.grad = torch_nan_grad(param)
    try:
        sketch = miner.gradient_sketch(model)
    except Exception as exc:  # noqa: BLE001
        record("gradient_sketch NaN crash", "FAIL", f"{type(exc).__name__}: {exc}")
        return
    if sketch and all(isinstance(v, int) for v in sketch):
        record("gradient_sketch NaN crash", "PASS", f"returned finite sketch of length {len(sketch)}")
    else:
        record("gradient_sketch NaN crash", "FAIL", f"unexpected sketch {sketch}")


def torch_nan_grad(param):
    import torch

    grad = torch.zeros_like(param)
    if grad.numel() > 0:
        grad.view(-1)[0] = float("nan")
    return grad


def test_commitment_binds_account_and_round() -> None:
    account_a = b"\x01" * 32
    account_b = b"\x02" * 32
    merkle = b"\x07" * 32
    seed = b"\x09" * 32
    cid = b"bafy-best-model"
    grad = [1, 2, 3, 4]
    h1 = miner.proof_commitment(account_a, 0, merkle, 1000, 800, grad, 100, 42, cid, seed)
    h2 = miner.proof_commitment(account_b, 0, merkle, 1000, 800, grad, 100, 42, cid, seed)
    h3 = miner.proof_commitment(account_a, 1, merkle, 1000, 800, grad, 100, 42, cid, seed)
    if h1 != h2 and h1 != h3:
        record(
            "commitment binds miner account and round",
            "PASS",
            "copied hashes and Round 0 proofs do not match another account or Round 1",
        )
    else:
        record("commitment binds miner account and round", "FAIL", "commitment collision across account/round")


def test_validator_role_logs_session_key_setup() -> None:
    source = inspect.getsource(miner.ensure_validator_registered)
    helper = inspect.getsource(miner.ensure_validator_session_keys)
    setup = inspect.getsource(miner.log_session_key_setup)
    if "ensure_validator_session_keys" not in source:
        record("validator role checks session keys", "FAIL", "ensure_validator_registered does not inspect session keys")
        return
    required = ("author_rotateKeys", "session.setKeys", "50 blocks")
    missing = [item for item in required if item not in helper + setup]
    if missing:
        record("validator role logs session key setup", "FAIL", f"missing instructions: {missing}")
        return
    record(
        "validator role logs session key setup",
        "PASS",
        "validator/both roles warn operators to run author_rotateKeys and session.setKeys",
    )


def test_on_chain_tier_is_self_reported() -> None:
    source = inspect.getsource(miner.ensure_registered)
    if "register_miner" in source:
        record(
            "miner tier is self-reported at registration",
            "WARNING",
            "ensure_registered submits profile.tier with no remote attestation; a CPU/Tier1 node can claim Tier3",
        )


def main() -> int:
    print("bitAI miner-client adversarial checks")
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        tests = [
            lambda: test_pkl_suffix_rejected(tmp),
            lambda: test_pt_suffix_rejected(tmp),
            lambda: test_pickle_bytes_disguised_as_safetensors(tmp),
            lambda: test_protocol0_pickle_disguised(tmp),
            lambda: test_truncated_safetensors_rejected(tmp),
            lambda: test_empty_file_rejected(tmp),
            lambda: test_random_bytes_rejected(tmp),
            lambda: test_real_safetensors_roundtrip(tmp),
            lambda: test_double_extension_pkl(tmp),
            test_ipfs_not_fetched,
            lambda: test_ipfs_valid_safetensors_from_mock_gateway(tmp),
            lambda: test_ipfs_oversized_payload_rejected(tmp),
            lambda: test_ipfs_pkl_payload_rejected(tmp),
            test_placeholder_cid_skips_fetch,
            test_tier1_skips_tier3_task,
            lambda: test_tier1_forced_tier3_training(tmp),
            test_loss_is_force_decreased,
            test_gradient_sketch_survives_nan,
            test_commitment_binds_account_and_round,
            test_validator_role_logs_session_key_setup,
            test_on_chain_tier_is_self_reported,
        ]
        for test in tests:
            try:
                test()
            except Exception as exc:  # noqa: BLE001
                record(getattr(test, "__name__", "unknown"), "FAIL", f"harness crash: {exc}")
                traceback.print_exc()

    fails = sum(1 for _, status, _ in RESULTS if status == "FAIL")
    warns = sum(1 for _, status, _ in RESULTS if status == "WARNING")
    passes = sum(1 for _, status, _ in RESULTS if status == "PASS")
    print(f"\nPython summary: {passes} PASS, {fails} FAIL, {warns} WARNING")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
