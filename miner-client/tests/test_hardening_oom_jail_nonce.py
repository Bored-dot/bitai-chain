"""Hardening coverage: OOM cleanup, validator shutdown, jail fallback, nonce lock."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))

import miner  # noqa: E402


ALICE = miner.Keypair.create_from_uri("//Alice", ss58_format=miner.SS58_FORMAT)
BOB = miner.Keypair.create_from_uri("//Bob", ss58_format=miner.SS58_FORMAT)
HONEST_GRADIENT = miner.exact_gradient_sketch([1_000_000, 0, 0])
REVEAL = {
    "gradient": list(HONEST_GRADIENT),
    "loss_before": 20,
    "loss_after": 10,
    "verified": False,
}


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
        notes=["hardening"],
    )


class FakeReceipt:
    def __init__(
        self,
        *,
        success: bool,
        error_message: Optional[str] = None,
        block_hash: str = "0xabc",
    ) -> None:
        self.is_success = success
        self.error_message = error_message
        self.block_hash = block_hash


class FakeApi:
    def __init__(self) -> None:
        self.account = {"nonce": 7, "providers": 1, "sufficients": 0, "data": {"free": 0, "reserved": 0}}
        self.submits: list[dict[str, Any]] = []
        self.receipt = FakeReceipt(success=True)
        self.submit_errors: list[Exception] = []
        self.in_flight = 0
        self.max_in_flight = 0
        self._flight_lock = threading.Lock()
        self.validators: dict[str, Any] = {}
        self.jailed: dict[str, bool] = {}
        self.slashed: dict[str, bool] = {}

    def query(self, module: str, storage: str, params: list[Any]) -> Any:
        if module == "System" and storage == "Account":
            return SimpleNamespace(value=self.account)
        if storage == "Validators":
            return SimpleNamespace(value=self.validators.get(params[0]))
        if storage == "JailedValidators":
            return SimpleNamespace(value=self.jailed.get(params[0], False))
        if storage == "SlashedValidators":
            return SimpleNamespace(value=self.slashed.get(params[0], False))
        if storage == miner.MINERS_STORAGE:
            return SimpleNamespace(value=None)
        raise AssertionError(f"unexpected query {module}.{storage}")

    def rpc_request(self, method: str, params: Optional[list[Any]] = None) -> dict[str, Any]:
        if method == "system_accountNextIndex":
            return {"result": int(self.account.get("nonce") or 0)}
        raise AssertionError(f"unexpected rpc {method}")

    def compose_call(self, call_module: str, call_function: str, call_params: dict[str, Any]) -> dict[str, Any]:
        return {
            "call_module": call_module,
            "call_function": call_function,
            "call_params": call_params,
        }

    def create_signed_extrinsic(
        self, call: dict[str, Any], keypair: miner.Keypair, nonce: Optional[int] = None
    ) -> dict[str, Any]:
        return {"call": call, "address": keypair.ss58_address, "nonce": nonce}

    def submit_extrinsic(self, extrinsic: dict[str, Any], wait_for_inclusion: bool = False) -> FakeReceipt:
        with self._flight_lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            time.sleep(0.05)
            self.submits.append({"extrinsic": extrinsic, "wait_for_inclusion": wait_for_inclusion})
            if self.submit_errors:
                raise self.submit_errors.pop(0)
            if self.receipt.is_success:
                self.account["nonce"] = int(self.account.get("nonce") or 0) + 1
            return self.receipt
        finally:
            with self._flight_lock:
                self.in_flight -= 1


def _chain(api: FakeApi) -> miner.ChainClient:
    chain = miner.ChainClient("ws://unused")
    chain.substrate = api  # type: ignore[assignment]
    chain.pallet = miner.PALLET
    return chain


def test_training_complete_releases_memory_before_checkpoint_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    events: list[str] = []
    original_save = miner.save_state_dict_safetensors
    original_release = miner.release_host_and_device_memory

    def tracking_release() -> None:
        events.append("release")
        original_release()

    def tracking_save(tensors: dict[str, torch.Tensor], path: Path) -> None:
        events.append("save")
        original_save(tensors, path)

    collects: list[int] = []
    empties: list[int] = []
    # Build the CPU profile before reporting CUDA as available so detect_hardware()
    # does not call torch.cuda.get_device_properties on CPU-only PyTorch builds.
    profile = _cpu_profile()
    monkeypatch.setattr(miner, "release_host_and_device_memory", tracking_release)
    monkeypatch.setattr(miner, "save_state_dict_safetensors", tracking_save)
    monkeypatch.setattr(miner.gc, "collect", lambda: collects.append(1))
    monkeypatch.setattr(miner.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(miner.torch.cuda, "empty_cache", lambda: empties.append(1))
    monkeypatch.setattr(miner.torch.cuda, "ipc_collect", lambda: None)
    monkeypatch.setattr(miner.time, "sleep", lambda _seconds: None)

    with caplog.at_level("INFO", logger="bitai-miner"):
        result = miner.train_round(profile, b"\x11" * 32, 2, "Tier1", tmp_path)

    assert result.model_path.exists()
    assert "training complete" in caplog.text
    assert events[:2] == ["release", "save"]
    assert collects, "gc.collect must run after training tensors are released"
    assert empties, "torch.cuda.empty_cache must run when CUDA is reported available"


def test_release_host_and_device_memory_collects_and_empties_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    collects: list[int] = []
    empties: list[int] = []
    monkeypatch.setattr(miner.gc, "collect", lambda: collects.append(1))
    monkeypatch.setattr(miner.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(miner.torch.cuda, "empty_cache", lambda: empties.append(1))
    monkeypatch.setattr(miner.torch.cuda, "ipc_collect", lambda: None)
    miner.release_host_and_device_memory()
    assert collects == [1]
    assert empties == [1]


def test_graceful_unregister_submits_unregister_validator() -> None:
    miner._VALIDATOR_UNREGISTER_DONE.clear()
    api = FakeApi()
    api.validators[ALICE.ss58_address] = {"bonded": 0, "active": True}
    chain = _chain(api)
    assert miner.graceful_unregister_validator(chain, ALICE, "both", timeout_s=2.0) is True
    calls = [item["extrinsic"]["call"]["call_function"] for item in api.submits]
    assert calls == ["unregister_validator"]


def test_graceful_unregister_times_out_when_rpc_hangs() -> None:
    miner._VALIDATOR_UNREGISTER_DONE.clear()

    class HangingChain:
        def query(self, storage: str, params: Optional[list[Any]] = None) -> Any:
            return {"bonded": 0, "active": True}

        def submit(self, keypair: miner.Keypair, call_function: str, params: dict[str, Any]) -> Any:
            time.sleep(5)
            return SimpleNamespace(is_success=True)

    started = time.monotonic()
    ok = miner.graceful_unregister_validator(HangingChain(), ALICE, "validator", timeout_s=0.3)  # type: ignore[arg-type]
    elapsed = time.monotonic() - started
    assert ok is False
    assert elapsed < 1.5


def test_graceful_unregister_skips_miner_only_role() -> None:
    miner._VALIDATOR_UNREGISTER_DONE.clear()
    api = FakeApi()
    api.validators[ALICE.ss58_address] = {"bonded": 0, "active": True}
    chain = _chain(api)
    assert miner.graceful_unregister_validator(chain, ALICE, "miner", timeout_s=1.0) is False
    assert api.submits == []


def test_jailed_both_role_downgrades_to_miner(caplog: pytest.LogCaptureFixture) -> None:
    api = FakeApi()
    api.jailed[ALICE.ss58_address] = True
    chain = _chain(api)
    with caplog.at_level("ERROR", logger="bitai-miner"):
        role = miner.apply_startup_jail_policy(chain, ALICE, "both")
    assert role == "miner"
    assert "downgrading --role both to miner-only" in caplog.text
    assert "15 BTAI" in caplog.text


def test_jailed_validator_role_exits_with_guidance(caplog: pytest.LogCaptureFixture) -> None:
    api = FakeApi()
    api.jailed[ALICE.ss58_address] = True
    chain = _chain(api)
    with caplog.at_level("ERROR", logger="bitai-miner"):
        with pytest.raises(miner.ValidatorJailedError, match="15 BTAI"):
            miner.apply_startup_jail_policy(chain, ALICE, "validator")
    assert miner.VALIDATOR_JAIL_GUIDANCE in caplog.text


def test_register_validator_raises_when_jailed() -> None:
    api = FakeApi()
    api.jailed[ALICE.ss58_address] = True
    chain = _chain(api)
    with pytest.raises(miner.ValidatorJailedError):
        miner.ensure_registered_validator(chain, ALICE, bond_required=False)


def test_verify_proof_jailed_error_stops_validator_spam(monkeypatch: pytest.MonkeyPatch) -> None:
    class JailChain:
        pallet = miner.PALLET
        validators = {ALICE.ss58_address: {"bonded": 0, "active": True}}
        reveals = {(7, BOB.ss58_address): dict(REVEAL)}

        def query_map(self, storage: str, params: Optional[list[Any]] = None) -> list[tuple[str, dict[str, Any]]]:
            if storage == "Validators":
                return list(self.validators.items())
            return []

        def query(self, storage: str, params: Optional[list[Any]] = None) -> Any:
            if storage == "Canary":
                return None
            if storage == "Reveals":
                round_index, address = params or [0, ""]
                return dict(self.reveals.get((int(round_index), str(address)), REVEAL))
            raise AssertionError(storage)

        def submit(self, keypair: miner.Keypair, call_function: str, params: dict[str, Any]) -> Any:
            raise RuntimeError("Module: ValidatorJailed")

    monkeypatch.setattr(miner, "DASHBOARD", None)
    monkeypatch.setattr(miner, "INTENSITY", None)
    monkeypatch.setattr(
        miner,
        "train_round",
        lambda *args, **kwargs: miner.TrainResult(
            loss_before=20,
            loss_after=10,
            gradient=list(HONEST_GRADIENT),
            iterations=1,
            merkle=b"\x00" * 32,
            model_path=Path("unused.safetensors"),
            checkpoints=[],
        ),
    )
    monkeypatch.setattr(
        miner,
        "iter_reveals",
        lambda _chain, _round: [(BOB.ss58_address, dict(REVEAL))],
    )
    monkeypatch.setattr(miner.time, "sleep", lambda _seconds: None)
    if hasattr(miner.validate_round, "_attempted"):
        delattr(miner.validate_round, "_attempted")

    with pytest.raises(miner.ValidatorJailedError):
        miner.validate_round(
            JailChain(),  # type: ignore[arg-type]
            ALICE,
            SimpleNamespace(),
            {
                "round": 7,
                "block": 10,
                "difficulty": 1,
                "seed": b"\x01" * 32,
                "task_tier": "Tier1",
                "model_cid": "",
                "data_cid": "",
                "fallback": True,
            },
        )


def test_submit_uses_pending_nonce_from_system_account_next_index() -> None:
    api = FakeApi()
    chain = _chain(api)
    chain.submit(ALICE, "commit_proof", {"commitment": "0x00"})
    assert api.submits[0]["extrinsic"]["nonce"] == 7


def test_submit_retries_once_on_priority_too_low(monkeypatch: pytest.MonkeyPatch) -> None:
    api = FakeApi()
    api.submit_errors = [miner.SubstrateRequestException("1014: Priority is too low")]
    chain = _chain(api)
    monkeypatch.setattr(miner.time, "sleep", lambda _seconds: None)
    receipt = chain.submit(ALICE, "reveal_proof", {"nonce": 1})
    assert receipt.is_success is True
    assert len(api.submits) == 2
    assert api.submits[0]["extrinsic"]["nonce"] == 7
    assert api.submits[1]["extrinsic"]["nonce"] == 7


def test_submit_retries_once_on_temporarily_banned(monkeypatch: pytest.MonkeyPatch) -> None:
    api = FakeApi()
    api.submit_errors = [miner.SubstrateRequestException("Temporarily Banned")]
    chain = _chain(api)
    monkeypatch.setattr(miner.time, "sleep", lambda _seconds: None)
    receipt = chain.submit(ALICE, "verify_proof", {"miner": BOB.ss58_address})
    assert receipt.is_success is True
    assert len(api.submits) == 2


def test_submit_lock_serializes_concurrent_miner_and_validator_txs() -> None:
    api = FakeApi()
    chain = _chain(api)
    errors: list[BaseException] = []

    def worker(call_function: str) -> None:
        try:
            chain.submit(ALICE, call_function, {})
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [
        threading.Thread(target=worker, args=("commit_proof",)),
        threading.Thread(target=worker, args=("verify_proof",)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert errors == []
    assert api.max_in_flight == 1
    nonces = [item["extrinsic"]["nonce"] for item in api.submits]
    assert nonces == [7, 8]


def test_corrupted_safetensors_raise_runtime_error(tmp_path: Path) -> None:
    path = tmp_path / "broken.safetensors"
    path.write_bytes(b"not-a-safetensors-file")
    with pytest.raises(RuntimeError):
        miner.read_safetensors_state(path)


def test_maybe_load_task_dataset_falls_back_when_payload_is_corrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cid = "bafyCorruptDatasetCid0000000001"
    cache_dir = tmp_path / "ipfs-cache"
    cache_dir.mkdir()
    (cache_dir / f"{cid}.safetensors").write_bytes(b"truncated")
    monkeypatch.setenv("BITAI_IPFS_CACHE", str(cache_dir))
    monkeypatch.setenv("BITAI_IPFS_OFFLINE", "1")
    features, labels = miner.maybe_load_task_dataset(cid, b"\x22" * 32, 4, tmp_path)
    assert features.size(1) == 4
    assert labels.size(0) == features.size(0)


def test_hotkey_start_is_safe_when_stdin_is_not_a_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    controller = miner.IntensityController(mode="auto")
    hotkeys = miner.IntensityHotkeys(controller)
    monkeypatch.setattr(miner.sys.stdin, "isatty", lambda: False)
    assert hotkeys.start() is False


def test_launchers_forward_shutdown_and_intensity() -> None:
    linux = (ROOT / "start-miner.sh").read_text(encoding="utf-8")
    windows = (REPO / "start-windows.bat").read_text(encoding="utf-8")
    miner_src = (ROOT / "miner.py").read_text(encoding="utf-8")
    assert 'exec python "$ROOT/miner.py"' in linux
    assert "SIGTERM" in miner_src
    assert "unregister_validator" in miner_src
    assert "--intensity %INTENSITY%" in windows
    assert "call :choose_intensity" in windows
    assert miner.HOTKEY_TO_INTENSITY["1"] == "light"
    assert miner.HOTKEY_TO_INTENSITY["4"] == "auto"


def test_ipfs_publish_timeout_falls_back_to_content_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "model.safetensors"
    save_file({"w": torch.ones(2, 2)}, str(path))
    monkeypatch.setattr(miner, "ipfs_offline_mode", lambda: False)
    monkeypatch.setattr(miner, "local_ipfs_reachable", lambda: True)
    monkeypatch.setattr(miner, "upload_to_local_ipfs", lambda _path: (_ for _ in ()).throw(TimeoutError("ipfs timeout")))
    monkeypatch.setattr(miner, "pinata_jwt", lambda: "")
    cid = miner.publish_model_cid(path)
    assert cid == miner.model_cid_from_file(path)
