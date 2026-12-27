"""Default --role both and skip already-verified verify_proof submissions."""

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
BOB = miner.Keypair.create_from_uri("//Bob", ss58_format=miner.SS58_FORMAT)
CHARLIE = miner.Keypair.create_from_uri("//Charlie", ss58_format=miner.SS58_FORMAT)

HONEST_GRADIENT = miner.exact_gradient_sketch([1_000_000, 0, 0])

REVEAL = {
    "gradient": list(HONEST_GRADIENT),
    "loss_before": 20,
    "loss_after": 10,
    "verified": False,
}


class FakeApi:
    def __init__(self, validators: dict[str, dict[str, Any]]) -> None:
        self.validators = validators

    def query_map(self, module: str, storage: str, params: Optional[list[Any]] = None) -> list[tuple[str, dict[str, Any]]]:
        if storage == "Validators":
            return list(self.validators.items())
        if storage == "Reveals":
            return []
        raise AssertionError(f"unexpected query_map {module}.{storage}")


class FakeChain:
    def __init__(self) -> None:
        self.pallet = miner.PALLET
        self.reveals: dict[tuple[int, str], dict[str, Any]] = {}
        self.validators = {
            ALICE.ss58_address: {"bonded": 0, "active": True},
        }
        self.submits: list[dict[str, Any]] = []
        self.canary = None
        self.api = FakeApi(self.validators)
        self.verify_during_query = False

    def query_map(self, storage: str, params: Optional[list[Any]] = None) -> list[tuple[str, dict[str, Any]]]:
        if storage == "Validators":
            return list(self.validators.items())
        if storage == "Reveals":
            return []
        raise AssertionError(f"unexpected query_map {storage}")

    def query(self, storage: str, params: Optional[list[Any]] = None) -> Any:
        if storage == "Canary":
            return self.canary
        if storage == "CanaryVotes":
            return False
        if storage == "Reveals":
            round_index, address = params or [0, ""]
            record = self.reveals.get((int(round_index), str(address)))
            if record is None:
                return None
            if self.verify_during_query:
                record = dict(record)
                record["verified"] = True
                self.reveals[(int(round_index), str(address))] = record
            return dict(record)
        raise AssertionError(f"unexpected query {storage}")

    def submit(self, keypair: miner.Keypair, call_function: str, params: dict[str, Any]) -> Any:
        self.submits.append(
            {
                "address": keypair.ss58_address,
                "call_function": call_function,
                "params": params,
            }
        )
        if call_function == "verify_proof":
            miner_address = str(params["miner"])
            record = dict(self.reveals.get((7, miner_address), REVEAL))
            record["verified"] = True
            self.reveals[(7, miner_address)] = record
        return SimpleNamespace(is_success=True)


def _reset_attempted() -> None:
    if hasattr(miner.validate_round, "_attempted"):
        delattr(miner.validate_round, "_attempted")


def _train_result() -> miner.TrainResult:
    return miner.TrainResult(
        loss_before=20,
        loss_after=10,
        gradient=list(HONEST_GRADIENT),
        iterations=1,
        merkle=b"\x00" * 32,
        model_path=Path("unused.safetensors"),
        checkpoints=[],
    )


def _state() -> dict[str, Any]:
    return {
        "round": 7,
        "block": 10,
        "difficulty": 1,
        "seed": b"\x01" * 32,
        "task_tier": "Tier1",
        "model_cid": "",
        "data_cid": "",
        "fallback": True,
    }


@pytest.fixture(autouse=True)
def _isolate_validate_round(monkeypatch: pytest.MonkeyPatch) -> None:
    _reset_attempted()
    monkeypatch.setattr(miner, "DASHBOARD", None)
    monkeypatch.setattr(miner, "INTENSITY", None)
    monkeypatch.setattr(miner, "train_round", lambda *args, **kwargs: _train_result())
    yield
    _reset_attempted()


def test_parse_args_role_defaults_to_both() -> None:
    args = miner.parse_args([])
    assert args.role == "both"


def test_parse_args_role_overrides_still_work() -> None:
    assert miner.parse_args(["--role", "miner"]).role == "miner"
    assert miner.parse_args(["--role", "validator"]).role == "validator"
    assert miner.parse_args(["--role", "both"]).role == "both"


def test_start_miner_script_defaults_role_both() -> None:
    text = (ROOT / "start-miner.sh").read_text(encoding="utf-8")
    assert 'ROLE="${BITAI_ROLE:-both}"' in text
    assert 'ROLE="${BITAI_ROLE:-miner}"' not in text


def test_jitter_stays_inside_requested_window() -> None:
    for _ in range(20):
        delay = miner.proof_verify_jitter_seconds(ALICE.ss58_address, BOB.ss58_address, 7)
        assert miner.VERIFY_JITTER_MIN_S <= delay <= miner.VERIFY_JITTER_MAX_S


def test_already_verified_proof_skips_verify_proof(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    chain = FakeChain()
    chain.reveals[(7, BOB.ss58_address)] = dict(REVEAL)
    monkeypatch.setattr(
        miner,
        "iter_reveals",
        lambda _chain, _round: [(BOB.ss58_address, dict(REVEAL))],
    )
    chain.verify_during_query = True
    sleeps: list[float] = []
    monkeypatch.setattr(miner.time, "sleep", lambda seconds: sleeps.append(seconds))

    with caplog.at_level("INFO", logger="bitai-miner"):
        miner.validate_round(chain, ALICE, SimpleNamespace(), _state())  # type: ignore[arg-type]

    assert chain.submits == []
    assert sleeps == []
    assert f"proof for {BOB.ss58_address} already verified by another validator" in caplog.text


def test_unverified_proof_submits_verify_proof(monkeypatch: pytest.MonkeyPatch) -> None:
    chain = FakeChain()
    chain.reveals[(7, BOB.ss58_address)] = dict(REVEAL)
    monkeypatch.setattr(
        miner,
        "iter_reveals",
        lambda _chain, _round: [(BOB.ss58_address, dict(REVEAL))],
    )
    sleeps: list[float] = []
    monkeypatch.setattr(miner.time, "sleep", lambda seconds: sleeps.append(seconds))

    miner.validate_round(chain, ALICE, SimpleNamespace(), _state())  # type: ignore[arg-type]

    assert len(chain.submits) == 1
    assert chain.submits[0]["call_function"] == "verify_proof"
    assert chain.submits[0]["params"]["miner"] == BOB.ss58_address
    assert sleeps == []


def test_multiple_validators_apply_jitter_before_submit(monkeypatch: pytest.MonkeyPatch) -> None:
    chain = FakeChain()
    chain.validators[CHARLIE.ss58_address] = {"bonded": 0, "active": True}
    chain.api.validators = chain.validators
    chain.reveals[(7, BOB.ss58_address)] = dict(REVEAL)
    monkeypatch.setattr(
        miner,
        "iter_reveals",
        lambda _chain, _round: [(BOB.ss58_address, dict(REVEAL))],
    )
    sleeps: list[float] = []
    monkeypatch.setattr(miner.time, "sleep", lambda seconds: sleeps.append(seconds))
    monkeypatch.setattr(miner, "proof_verify_jitter_seconds", lambda *args, **kwargs: 0.42)

    miner.validate_round(chain, ALICE, SimpleNamespace(), _state())  # type: ignore[arg-type]

    assert sleeps == [0.42]
    assert len(chain.submits) == 1
    assert chain.submits[0]["call_function"] == "verify_proof"


def test_race_after_jitter_skips_duplicate_submit(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    chain = FakeChain()
    chain.validators[CHARLIE.ss58_address] = {"bonded": 0, "active": True}
    chain.api.validators = chain.validators
    chain.reveals[(7, BOB.ss58_address)] = dict(REVEAL)
    monkeypatch.setattr(
        miner,
        "iter_reveals",
        lambda _chain, _round: [(BOB.ss58_address, dict(REVEAL))],
    )

    def mark_verified(_seconds: float) -> None:
        record = dict(chain.reveals[(7, BOB.ss58_address)])
        record["verified"] = True
        chain.reveals[(7, BOB.ss58_address)] = record

    monkeypatch.setattr(miner.time, "sleep", mark_verified)
    monkeypatch.setattr(miner, "proof_verify_jitter_seconds", lambda *args, **kwargs: 0.3)

    with caplog.at_level("INFO", logger="bitai-miner"):
        miner.validate_round(chain, ALICE, SimpleNamespace(), _state())  # type: ignore[arg-type]

    assert chain.submits == []
    assert f"proof for {BOB.ss58_address} already verified by another validator" in caplog.text


def test_low_similarity_skips_verify_proof(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    chain = FakeChain()
    mismatched = dict(REVEAL)
    mismatched["gradient"] = list(reversed(HONEST_GRADIENT))
    chain.reveals[(7, BOB.ss58_address)] = mismatched
    monkeypatch.setattr(
        miner,
        "iter_reveals",
        lambda _chain, _round: [(BOB.ss58_address, dict(mismatched))],
    )
    monkeypatch.setattr(miner.time, "sleep", lambda _seconds: None)

    with caplog.at_level("WARNING", logger="bitai-miner"):
        miner.validate_round(chain, ALICE, SimpleNamespace(), _state())  # type: ignore[arg-type]

    assert chain.submits == []
    assert "skipping verify_proof" in caplog.text


def test_non_improving_loss_skips_verify_proof(monkeypatch: pytest.MonkeyPatch) -> None:
    chain = FakeChain()
    bad_loss = dict(REVEAL)
    bad_loss["loss_before"] = 10
    bad_loss["loss_after"] = 10
    chain.reveals[(7, BOB.ss58_address)] = bad_loss
    monkeypatch.setattr(
        miner,
        "iter_reveals",
        lambda _chain, _round: [(BOB.ss58_address, dict(bad_loss))],
    )
    monkeypatch.setattr(miner.time, "sleep", lambda _seconds: None)

    miner.validate_round(chain, ALICE, SimpleNamespace(), _state())  # type: ignore[arg-type]
    assert chain.submits == []
