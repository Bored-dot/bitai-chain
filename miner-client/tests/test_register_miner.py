"""register_miner waits for inclusion, logs exact errors, and reads Miners."""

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
        raise AssertionError(f"unexpected query {module}.{storage}")

    def compose_call(self, call_module: str, call_function: str, call_params: dict[str, Any]) -> dict[str, Any]:
        return {
            "call_module": call_module,
            "call_function": call_function,
            "call_params": call_params,
        }

    def create_signed_extrinsic(self, call: dict[str, Any], keypair: miner.Keypair) -> dict[str, Any]:
        return {"call": call, "address": keypair.ss58_address}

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
            self.miners[extrinsic["address"]] = dict(MINER_INFO)
        return self.receipt


def _chain(api: FakeApi) -> miner.ChainClient:
    chain = miner.ChainClient("ws://unused")
    chain.substrate = api  # type: ignore[assignment]
    chain.pallet = miner.PALLET
    return chain


def test_miner_info_queries_miners_storage_not_opened_accounts() -> None:
    api = FakeApi()
    chain = _chain(api)
    assert chain.miner_info(ALICE.ss58_address) is None
    api.miners[ALICE.ss58_address] = dict(MINER_INFO)
    assert miner.miner_record_present(chain.miner_info(ALICE.ss58_address))


def test_ensure_registered_miner_does_not_skip_when_miners_is_empty() -> None:
    api = FakeApi()
    chain = _chain(api)
    miner.ensure_registered_miner(chain, ALICE, "Tier1", bond_required=False)
    assert api.submits, "unregistered account must submit register_miner"
    assert api.submits[0]["wait_for_inclusion"] is True
    assert api.submits[0]["extrinsic"]["call"]["call_function"] == "register_miner"
    assert miner.miner_record_present(chain.miner_info(ALICE.ss58_address))


def test_ensure_registered_miner_skips_when_miners_record_exists() -> None:
    api = FakeApi()
    api.miners[ALICE.ss58_address] = dict(MINER_INFO)
    chain = _chain(api)
    miner.ensure_registered_miner(chain, ALICE, "Tier1", bond_required=False)
    assert api.submits == []


def test_register_miner_logs_exact_receipt_error(caplog: pytest.LogCaptureFixture) -> None:
    api = FakeApi()
    api.receipt = FakeReceipt(success=False, error_message="Module: BadOrigin")
    api.account["data"]["free"] = 5 * miner.UNIT
    chain = _chain(api)
    with caplog.at_level("ERROR", logger="bitai-miner"):
        with pytest.raises(RuntimeError, match="Module: BadOrigin"):
            miner.ensure_registered_miner(chain, ALICE, "Tier1", bond_required=False)
    assert "Module: BadOrigin" in caplog.text
    assert miner.ZERO_BALANCE_REGISTER_HINT not in caplog.text


def test_register_miner_logs_zero_balance_hint(caplog: pytest.LogCaptureFixture) -> None:
    api = FakeApi()
    api.submit_error = miner.SubstrateRequestException("Inability to pay some fees")
    chain = _chain(api)
    with caplog.at_level("ERROR", logger="bitai-miner"):
        with pytest.raises(RuntimeError, match="Inability to pay some fees"):
            miner.ensure_registered_miner(chain, ALICE, "Tier1", bond_required=False)
    assert "Inability to pay some fees" in caplog.text
    assert miner.ZERO_BALANCE_REGISTER_HINT in caplog.text


def test_opened_account_without_miners_record_is_unregistered() -> None:
    api = FakeApi()
    chain = _chain(api)
    assert chain.account_is_open(ALICE.ss58_address)
    assert not miner.miner_record_present(chain.miner_info(ALICE.ss58_address))


def test_inactive_miners_record_is_not_treated_as_registered() -> None:
    api = FakeApi()
    api.miners[ALICE.ss58_address] = {"tier": "Tier1", "bonded": 0, "active": False}
    chain = _chain(api)
    assert not miner.miner_record_present(chain.miner_info(ALICE.ss58_address))


def test_register_miner_logs_exact_receipt_success(caplog: pytest.LogCaptureFixture) -> None:
    api = FakeApi()
    chain = _chain(api)
    with caplog.at_level("INFO", logger="bitai-miner"):
        miner.ensure_registered_miner(chain, ALICE, "Tier1", bond_required=False)
    assert "register_miner receipt is_success=True" in caplog.text
    assert "error_message=None" in caplog.text
