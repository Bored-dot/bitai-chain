"""v2 client: staged MinerBond, dispatch errors, NotMiner backoff, unregister_validator."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import miner  # noqa: E402


ALICE = miner.Keypair.create_from_uri("//Alice", ss58_format=miner.SS58_FORMAT)
MINER_INFO = {"tier": "Tier1", "bonded": 0, "active": True}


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
        self.miners: dict[str, Any] = {}
        self.miner_count = 0
        self.account = {
            "nonce": 0,
            "providers": 1,
            "sufficients": 0,
            "data": {"free": 0, "reserved": 0, "frozen": 0},
        }
        self.submits: list[dict[str, Any]] = []
        self.receipt = FakeReceipt(success=True)
        self.submit_error: Optional[Exception] = None
        self.register_writes_storage = True

    def query(self, module: str, storage: str, params: list[Any]) -> Any:
        if module == "System" and storage == "Account":
            return SimpleNamespace(value=self.account)
        if storage == miner.MINERS_STORAGE:
            address = params[0]
            return SimpleNamespace(value=self.miners.get(address))
        if storage == "MinerCount":
            return SimpleNamespace(value=self.miner_count)
        raise AssertionError(f"unexpected query {module}.{storage}")

    def compose_call(self, call_module: str, call_function: str, call_params: dict[str, Any]) -> dict[str, Any]:
        return {
            "call_module": call_module,
            "call_function": call_function,
            "call_params": call_params,
        }

    def rpc_request(self, method: str, params: Optional[list[Any]] = None) -> dict[str, Any]:
        if method == "system_accountNextIndex":
            return {"result": int(self.account.get("nonce") or 0)}
        raise AssertionError(f"unexpected rpc {method}")

    def create_signed_extrinsic(
        self, call: dict[str, Any], keypair: miner.Keypair, nonce: Optional[int] = None
    ) -> dict[str, Any]:
        return {"call": call, "address": keypair.ss58_address, "nonce": nonce}

    def submit_extrinsic(self, extrinsic: dict[str, Any], wait_for_inclusion: bool = False) -> FakeReceipt:
        self.submits.append(
            {
                "extrinsic": extrinsic,
                "wait_for_inclusion": wait_for_inclusion,
            }
        )
        if self.submit_error is not None:
            raise self.submit_error
        if self.receipt.is_success and self.register_writes_storage:
            call_function = extrinsic["call"]["call_function"]
            if call_function == "register_miner":
                self.miners[extrinsic["address"]] = dict(MINER_INFO)
        return self.receipt


def _chain(api: FakeApi) -> miner.ChainClient:
    chain = miner.ChainClient("ws://unused")
    chain.substrate = api  # type: ignore[assignment]
    chain.pallet = miner.PALLET
    return chain


def test_staged_miner_bond_tiers() -> None:
    assert miner.required_miner_bond_btai(0) == 1
    assert miner.required_miner_bond_btai(99) == 1
    assert miner.required_miner_bond_btai(100) == 100
    assert miner.required_miner_bond_btai(2_047) == 100
    assert miner.required_miner_bond_btai(2_048) == 1_000
    assert miner.required_miner_bond_btai(4_095) == 1_000
    assert miner.required_miner_bond_planck(50) == 1 * miner.UNIT
    assert miner.DEFAULT_MINER_SLOTS == 4_096


def test_register_miner_waits_for_inclusion() -> None:
    api = FakeApi()
    chain = _chain(api)
    miner.ensure_registered_miner(chain, ALICE, "Tier1", bond_required=False)
    assert api.submits[0]["wait_for_inclusion"] is True
    assert api.submits[0]["extrinsic"]["call"]["call_function"] == "register_miner"


def test_network_snapshot_reads_active_miners_not_round_commits() -> None:
    api = FakeApi()
    api.miner_count = 3
    api.active_miners = 3

    def query(module: str, storage: str, params: list[Any]) -> Any:
        if storage == "ActiveMiners":
            return SimpleNamespace(value=api.active_miners)
        if storage == "MinerCount":
            return SimpleNamespace(value=api.miner_count)
        if storage == "CurrentRound":
            return SimpleNamespace(value=0)
        if storage == "Difficulty":
            return SimpleNamespace(value=1000)
        return FakeApi.query(api, module, storage, params)

    api.query = query  # type: ignore[method-assign]
    api.get_constant = lambda *_args, **_kwargs: SimpleNamespace(value=4096)  # type: ignore[attr-defined]
    api.rpc_request = lambda *_args, **_kwargs: {"result": {"isSyncing": False, "peers": 1}}  # type: ignore[attr-defined]
    api.get_block_header = lambda: {"header": {"number": 10}}  # type: ignore[attr-defined]
    chain = _chain(api)
    snap = chain.network_snapshot()
    assert snap["active_miners"] == 3
    assert snap["miner_slots"] == 4096


def test_register_miner_logs_required_bond_tier_on_insufficient_bond(
    caplog: pytest.LogCaptureFixture,
) -> None:
    api = FakeApi()
    api.miner_count = 100
    api.receipt = FakeReceipt(success=False, error_message="Module: InsufficientBond")
    api.account["data"]["free"] = 5 * miner.UNIT
    chain = _chain(api)
    with caplog.at_level("ERROR", logger="bitai-miner"):
        with pytest.raises(RuntimeError, match="InsufficientBond"):
            miner.ensure_registered_miner(chain, ALICE, "Tier1", bond_required=True)
    assert "InsufficientBond" in caplog.text
    assert "100 BTAI" in caplog.text
    assert "100 active miners" in caplog.text


def test_register_miner_logs_required_bond_tier_on_insufficient_balance(
    caplog: pytest.LogCaptureFixture,
) -> None:
    api = FakeApi()
    api.miner_count = 2_048
    api.receipt = FakeReceipt(success=False, error_message="InsufficientBalance")
    api.account["data"]["free"] = 5 * miner.UNIT
    chain = _chain(api)
    with caplog.at_level("ERROR", logger="bitai-miner"):
        with pytest.raises(RuntimeError, match="InsufficientBalance"):
            miner.ensure_registered_miner(chain, ALICE, "Tier1", bond_required=True)
    assert "1,000 BTAI" in caplog.text or "1000 BTAI" in caplog.text


def test_not_miner_backoff_grows_and_caps() -> None:
    assert miner.is_not_miner_error(RuntimeError("Module: NotMiner"))
    first = miner.not_miner_backoff_seconds(0)
    second = miner.not_miner_backoff_seconds(1)
    assert second > first
    assert miner.not_miner_backoff_seconds(20) == miner.NOT_MINER_BACKOFF_MAX_S


def test_parse_args_unregister_validator_flag() -> None:
    args = miner.parse_args(["--unregister-validator"])
    assert args.unregister_validator is True
    assert miner.parse_args([]).unregister_validator is False


def test_unregister_validator_submits_and_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    api = FakeApi()
    submitted: list[str] = []

    def fake_connect(self: miner.ChainClient, timeout_s: float = 20.0, quiet: bool = False) -> FakeApi:
        self.substrate = api  # type: ignore[assignment]
        return api

    def fake_submit(self: miner.ChainClient, keypair: miner.Keypair, call_function: str, params: dict[str, Any]) -> Any:
        submitted.append(call_function)
        return FakeReceipt(success=True)

    monkeypatch.setattr(miner.ChainClient, "connect", fake_connect)
    monkeypatch.setattr(miner.ChainClient, "submit", fake_submit)
    monkeypatch.setattr(miner, "resolve_suri", lambda _suri: "//Alice")
    monkeypatch.setattr(miner, "load_keypair", lambda _suri: ALICE)
    monkeypatch.setattr(miner, "apply_wallet_env_overrides", lambda: None)

    assert miner.main(["--unregister-validator", "--no-dashboard", "--url", "ws://unused"]) == 0
    assert submitted == ["unregister_validator"]
