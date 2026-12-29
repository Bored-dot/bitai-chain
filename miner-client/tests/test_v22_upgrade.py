"""v2.2 client: block-producer flags, local rotateKeys guards, and Option 3 launchers."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))

import miner  # noqa: E402


ALICE = miner.Keypair.create_from_uri("//Alice", ss58_format=miner.SS58_FORMAT)


def test_block_producer_cli_flags_are_parsed() -> None:
    assert miner.parse_args(["--register-block-producer"]).register_block_producer is True
    assert miner.parse_args(["--unregister-block-producer"]).unregister_block_producer is True
    assert miner.parse_args(["--withdraw-block-producer-bond"]).withdraw_block_producer_bond is True
    assert miner.parse_args(["--rotate-keys"]).rotate_keys is True


def test_author_rotate_keys_rejects_remote_rpc() -> None:
    with pytest.raises(RuntimeError, match="127.0.0.1:9944"):
        miner.local_author_http_url("wss://rpc.bitaichain.org")
    with pytest.raises(RuntimeError, match="127.0.0.1:9944"):
        miner.local_author_http_url("ws://192.168.1.10:9944")
    assert miner.local_author_http_url("ws://127.0.0.1:9944") == miner.LOCAL_AUTHOR_HTTP
    assert miner.local_author_http_url("ws://localhost:9944") == miner.LOCAL_AUTHOR_HTTP


def test_session_ownership_proof_is_two_signatures() -> None:
    aura, grandpa = miner.session_keypairs()
    proof = miner.session_ownership_proof(ALICE, aura, grandpa)
    raw = bytes.fromhex(proof[2:])
    assert proof.startswith("0x")
    assert len(raw) == 128
    keys_hex = miner._session_key_hex(
        {"aura": "0x" + aura.public_key.hex(), "grandpa": "0x" + grandpa.public_key.hex()}
    )
    assert keys_hex == "0x" + (aura.public_key + grandpa.public_key).hex()


def test_wait_until_local_synced_blocks_while_syncing(monkeypatch: pytest.MonkeyPatch) -> None:
    states = [{"isSyncing": True}, {"isSyncing": True}, {"isSyncing": False}]

    class FakeChain:
        def rpc_result(self, method: str, params=None):  # noqa: ANN001
            assert method == "system_health"
            return states.pop(0)

    sleeps: list[float] = []
    monkeypatch.setattr(miner.time, "sleep", lambda seconds: sleeps.append(seconds))
    miner.wait_until_local_synced(FakeChain())  # type: ignore[arg-type]
    assert sleeps == [2, 2]
    assert states == []


def test_ensure_session_keys_skips_rotate_when_keys_already_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aura, grandpa = miner.session_keypairs()
    keys = {"aura": "0x" + aura.public_key.hex(), "grandpa": "0x" + grandpa.public_key.hex()}
    inserted: list[str] = []
    rotated: list[str] = []

    class FakeChain:
        url = "ws://127.0.0.1:9944"

        def rpc_result(self, method: str, params=None):  # noqa: ANN001
            if method == "system_health":
                return {"isSyncing": False}
            raise AssertionError(method)

        def run(self, fn):  # noqa: ANN001
            return keys

    monkeypatch.setattr(miner, "session_keypairs", lambda: (aura, grandpa))
    monkeypatch.setattr(miner, "local_keystore_has_session_keys", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(
        miner,
        "insert_local_session_keys",
        lambda *_args, **_kwargs: inserted.append("insert"),
    )
    monkeypatch.setattr(
        miner,
        "local_author_rpc",
        lambda *_args, **_kwargs: rotated.append("rotate") or "0x00",
    )
    monkeypatch.setattr(miner, "unwrap", lambda value: value)

    miner.ensure_block_producer_session_keys(FakeChain(), ALICE)  # type: ignore[arg-type]
    assert inserted == []
    assert rotated == []


def test_account_next_index_uses_pending_nonce(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    class FakeChain:
        def rpc_result(self, method: str, params=None):  # noqa: ANN001
            captured["method"] = method
            captured["params"] = params
            return 17

    assert miner.account_next_index(FakeChain(), ALICE.ss58_address) == 17  # type: ignore[arg-type]
    assert captured["method"] == "system_accountNextIndex"
    assert captured["params"] == [ALICE.ss58_address]


def test_launchers_offer_option_3_full_node_block_producer() -> None:
    linux = (ROOT / "start-miner.sh").read_text(encoding="utf-8")
    windows = (REPO / "start-windows.bat").read_text(encoding="utf-8")
    bootnode = "/dns4/boot1.bitaichain.org/tcp/30333/ws/p2p/12D3KooWSEiQYheHxeFKzSCYPtJaWRYDEMPDPg6T33TtxJJ774D9"
    for text in (linux, windows):
        assert "Full Node + Block Producer" in text
        assert "--validator" in text
        assert "--rpc-methods" in text
        assert "unsafe" in text
        assert "--sync" in text
        assert "full" in text
        assert bootnode in text
        assert "127.0.0.1:9944" in text
    assert "--register-block-producer" in linux
    assert "--register-block-producer" in windows


def test_register_block_producer_waits_for_sync_and_uses_local_rpc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    class FakeChain:
        url = "ws://127.0.0.1:9944"
        pallet = "BitaiPouw"

        def query(self, storage: str, params=None):  # noqa: ANN001
            calls.append(storage)
            return None

    monkeypatch.setattr(miner, "wait_until_local_synced", lambda chain: calls.append("synced"))
    monkeypatch.setattr(
        miner,
        "ensure_block_producer_session_keys",
        lambda chain, keypair: calls.append("keys"),
    )
    monkeypatch.setattr(
        miner,
        "submit_with_pending_nonce",
        lambda *args, **kwargs: calls.append("register") or SimpleNamespace(is_success=True),
    )
    miner.register_block_producer_cli(FakeChain(), ALICE)  # type: ignore[arg-type]
    assert calls[0] == "synced"
    assert "keys" in calls
    assert "register" in calls
