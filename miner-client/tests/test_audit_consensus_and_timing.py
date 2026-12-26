"""Audit fixes: determinism, round abort, reveal timing, and RPC reconnect."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import miner  # noqa: E402


ALICE = miner.Keypair.create_from_uri("//Alice", ss58_format=miner.SS58_FORMAT)


def test_round_too_late_to_start_at_block_46() -> None:
    assert miner.round_too_late_to_start(45, 0) is False
    assert miner.round_too_late_to_start(46, 0) is True
    assert miner.round_too_late_to_start(146, 100) is True
    assert miner.remaining_blocks_in_round(46) == 4


def test_enable_consensus_determinism_sets_pytorch_flags() -> None:
    miner.enable_consensus_determinism()
    assert torch.are_deterministic_algorithms_enabled() is True
    if hasattr(torch.backends, "cudnn"):
        assert torch.backends.cudnn.deterministic is True
        assert torch.backends.cudnn.benchmark is False


def test_train_round_disables_amp_and_enables_determinism(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    original = miner.enable_consensus_determinism

    def wrapped() -> None:
        seen["determinism"] = True
        original()

    monkeypatch.setattr(miner, "enable_consensus_determinism", wrapped)
    monkeypatch.setattr(miner, "ensure_default_baseline_model", lambda: None)

    profile = miner.HardwareProfile(
        backend="cpu",
        device=torch.device("cpu"),
        device_name="CPU",
        vram_bytes=0,
        tier="Tier1",
        mixed_precision=True,
        micro_batch=2,
        accum_steps=1,
        hidden=8,
        layers=1,
        input_dim=8,
        target_batch=8,
        notes=["audit-amp-test"],
    )
    result = miner.train_round(
        profile,
        b"\x11" * 32,
        1,
        "Tier1",
        tmp_path / "amp-off",
        fallback=False,
    )
    assert seen.get("determinism") is True
    assert result.loss_after < result.loss_before or result.iterations == 1
    source = (ROOT / "miner.py").read_text(encoding="utf-8")
    assert "use_amp = False" in source
    assert "use_amp = profile.mixed_precision" not in source


def test_is_transport_error_matches_socket_failures() -> None:
    assert miner.is_transport_error(BrokenPipeError("pipe")) is True
    assert miner.is_transport_error(ConnectionResetError("reset")) is True
    assert miner.is_transport_error(TimeoutError("timed out")) is True
    assert miner.is_transport_error(ValueError("bad params")) is False


def test_chain_client_reconnects_once_on_transport_error(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"query": 0, "connect": 0}

    class FakeApi:
        def query(self, module: str, storage: str, params: list[Any]) -> Any:
            calls["query"] += 1
            if calls["query"] == 1:
                raise BrokenPipeError("stale websocket")
            return SimpleNamespace(value={"ok": True})

        def close(self) -> None:
            return None

        def init_runtime(self) -> None:
            return None

    def fake_connect(self: miner.ChainClient, timeout_s: float = 60.0, quiet: bool = False) -> FakeApi:
        calls["connect"] += 1
        api = FakeApi()
        self.substrate = api  # type: ignore[assignment]
        return api

    monkeypatch.setattr(miner.ChainClient, "connect", fake_connect)
    chain = miner.ChainClient("ws://unused")
    chain.substrate = FakeApi()  # type: ignore[assignment]
    chain.pallet = miner.PALLET
    assert chain.query("CurrentRound") == {"ok": True}
    assert calls["query"] == 2
    assert calls["connect"] == 1


class TimingChain:
    def __init__(self) -> None:
        self.pallet = miner.PALLET
        self.block = 10
        self.commit_block = 10
        self.submits: list[str] = []
        self.commits: dict[tuple[int, str], dict[str, Any]] = {}
        self.reveals: dict[tuple[int, str], dict[str, Any]] = {}
        self.waited_after: list[int] = []

    def remaining_blocks(self, block: int) -> int:
        return miner.BLOCKS_PER_ROUND - (int(block) % miner.BLOCKS_PER_ROUND)

    def query(self, storage: str, params: Optional[list[Any]] = None) -> Any:
        if storage == "Commits":
            round_index, address = params or [0, ""]
            return self.commits.get((int(round_index), str(address)))
        if storage == "Reveals":
            round_index, address = params or [0, ""]
            return self.reveals.get((int(round_index), str(address)))
        raise AssertionError(f"unexpected query {storage}")

    def block_number(self) -> int:
        return self.block

    def wait_for_block_after(self, block: int, timeout_s: float = 90.0) -> int:
        self.waited_after.append(int(block))
        self.block = int(block) + 1
        return self.block

    def round_state(self) -> dict[str, Any]:
        return {
            "round": 3,
            "block": self.block,
            "round_start": 0,
            "difficulty": 1,
            "seed": b"\x01" * 32,
            "task_tier": "Tier1",
            "model_cid": "",
            "data_cid": "",
            "fallback": False,
            "task_id": 0,
            "bond_required": False,
        }

    def submit(self, keypair: miner.Keypair, call_function: str, params: dict[str, Any]) -> Any:
        self.submits.append(call_function)
        if call_function == "commit_proof":
            self.commits[(3, keypair.ss58_address)] = {"block": self.commit_block, "commitment": params.get("commitment")}
        if call_function == "reveal_proof":
            assert self.block > self.commit_block
            self.reveals[(3, keypair.ss58_address)] = {"verified": False}
        return SimpleNamespace(is_success=True)


def test_mine_one_round_aborts_when_fewer_than_four_blocks_remain(monkeypatch: pytest.MonkeyPatch) -> None:
    chain = TimingChain()
    monkeypatch.setattr(miner, "already_revealed", lambda *_args, **_kwargs: False)
    trained = {"called": False}

    def boom(*_args: Any, **_kwargs: Any) -> Any:
        trained["called"] = True
        raise AssertionError("training should not start this late in the round")

    monkeypatch.setattr(miner, "train_round", boom)
    profile = SimpleNamespace(tier="Tier1")
    state = {
        "round": 3,
        "block": 46,
        "round_start": 0,
        "difficulty": 1,
        "task_tier": "Tier1",
        "fallback": False,
    }
    miner.mine_one_round(chain, ALICE, profile, state)  # type: ignore[arg-type]
    assert trained["called"] is False
    assert chain.submits == []


def test_reveal_waits_until_after_commit_inclusion_block(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    chain = TimingChain()
    monkeypatch.setattr(miner, "ARTIFACT_ROOT", tmp_path)
    monkeypatch.setattr(miner, "already_revealed", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(miner, "already_committed", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(miner, "export_round_output_safetensors", lambda *args, **kwargs: tmp_path / "out.safetensors")
    monkeypatch.setattr(miner, "publish_model_cid", lambda _path: "bafybeiabcdefghijklmnopqrstuvwxyz234567abcdefghijklmnopqrstu")
    monkeypatch.setattr(miner, "prune_round_outputs", lambda keep=10: [])
    monkeypatch.setattr(miner, "assert_safe_model_path", lambda *args, **kwargs: None)
    (tmp_path / "out.safetensors").write_bytes(b"model")

    def fake_train(*_args: Any, **_kwargs: Any) -> miner.TrainResult:
        model_path = tmp_path / "model.safetensors"
        model_path.write_bytes(b"model")
        return miner.TrainResult(
            loss_before=20,
            loss_after=10,
            gradient=[1_000_000, 0, 0],
            iterations=1,
            merkle=b"\x00" * 32,
            model_path=model_path,
            checkpoints=[],
        )

    monkeypatch.setattr(miner, "train_round", fake_train)
    profile = SimpleNamespace(tier="Tier1")
    state = chain.round_state()
    miner.mine_one_round(chain, ALICE, profile, state)  # type: ignore[arg-type]
    assert chain.submits == ["commit_proof", "reveal_proof"]
    assert chain.waited_after == [chain.commit_block]
    assert chain.block > chain.commit_block
