"""v2.2.2 miner auto-resume after downtime and jail-clear upgrades."""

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


class FakeApi:
    def __init__(self) -> None:
        self.account = {
            "nonce": 7,
            "providers": 1,
            "sufficients": 0,
            "data": {"free": 0, "reserved": 0},
        }
        self.submits: list[dict[str, Any]] = []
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

    def compose_call(
        self, call_module: str, call_function: str, call_params: dict[str, Any]
    ) -> dict[str, Any]:
        return {
            "call_module": call_module,
            "call_function": call_function,
            "call_params": call_params,
        }

    def create_signed_extrinsic(
        self, call: dict[str, Any], keypair: miner.Keypair, nonce: Optional[int] = None
    ) -> dict[str, Any]:
        return {"call": call, "address": keypair.ss58_address, "nonce": nonce}

    def submit_extrinsic(
        self, extrinsic: dict[str, Any], wait_for_inclusion: bool = False
    ) -> SimpleNamespace:
        self.submits.append({"extrinsic": extrinsic, "wait_for_inclusion": wait_for_inclusion})
        self.account["nonce"] = int(self.account.get("nonce") or 0) + 1
        return SimpleNamespace(is_success=True, error_message=None, block_hash="0xabc")


def _chain(api: FakeApi) -> miner.ChainClient:
    chain = miner.ChainClient("ws://unused")
    chain.substrate = api  # type: ignore[assignment]
    chain.pallet = miner.PALLET
    return chain


def test_cleared_jail_does_not_downgrade_both_role() -> None:
    api = FakeApi()
    api.jailed[ALICE.ss58_address] = False
    api.validators[ALICE.ss58_address] = {"bonded": 0, "active": True}
    chain = _chain(api)
    assert miner.apply_startup_jail_policy(chain, ALICE, "both") == "both"
    assert miner.apply_startup_jail_policy(chain, ALICE, "validator") == "validator"


def test_inactive_unjailed_validator_resumes_without_reregister(
    caplog: pytest.LogCaptureFixture,
) -> None:
    api = FakeApi()
    api.validators[ALICE.ss58_address] = {"bonded": 0, "active": False}
    chain = _chain(api)
    with caplog.at_level("INFO", logger="bitai-miner"):
        miner.ensure_registered_validator(chain, ALICE, bond_required=False)
    assert api.submits == []
    assert "resuming validation" in caplog.text


def test_registered_validator_resumes_on_startup(caplog: pytest.LogCaptureFixture) -> None:
    api = FakeApi()
    api.validators[ALICE.ss58_address] = {"bonded": 0, "active": True}
    chain = _chain(api)
    with caplog.at_level("INFO", logger="bitai-miner"):
        assert miner.apply_startup_jail_policy(chain, ALICE, "validator") == "validator"
        miner.ensure_registered_validator(chain, ALICE, bond_required=False)
    assert api.submits == []
    assert "eligible to resume validation" in caplog.text


def test_slashed_validator_still_cannot_resume() -> None:
    api = FakeApi()
    api.slashed[ALICE.ss58_address] = True
    api.validators[ALICE.ss58_address] = {"bonded": 0, "active": False}
    chain = _chain(api)
    with pytest.raises(miner.ValidatorJailedError):
        miner.apply_startup_jail_policy(chain, ALICE, "validator")
