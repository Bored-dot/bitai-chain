"""Aura + GRANDPA session keys and block-producer registration CLI helpers."""

from __future__ import annotations

import json
import logging
import os
import secrets
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import requests
from substrateinterface import Keypair, KeypairType, SubstrateInterface

from bitai_miner.chain import ChainClient
from bitai_miner.constants import *  # noqa: F403
from bitai_miner.hardware import is_priority_too_low_error
from bitai_miner.scale import unwrap
from bitai_miner._compat import api as _api

LOG = logging.getLogger("bitai-miner")

def local_author_http_url(rpc_url: str) -> str:
    """Return the loopback HTTP RPC used for author_* calls, or raise."""
    parsed = urlparse(rpc_url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme in {"wss", "https"}:
        default_port = 443
    else:
        default_port = 9944
    port = parsed.port or default_port
    if host not in {"127.0.0.1", "localhost"} or port != 9944:
        raise RuntimeError(
            "author_rotateKeys is allowed only against the local loopback node at "
            f"{LOCAL_AUTHOR_HTTP}; refused {rpc_url}"
        )
    return LOCAL_AUTHOR_HTTP


def local_author_rpc(rpc_url: str, method: str, params: Optional[list[Any]] = None) -> Any:
    """Call an author_* JSON-RPC method on the local validator node only."""
    endpoint = local_author_http_url(rpc_url)
    response = requests.post(
        endpoint,
        json={"id": 1, "jsonrpc": "2.0", "method": method, "params": params or []},
        timeout=20,
    )
    response.raise_for_status()
    payload = response.json()
    if isinstance(payload, dict) and payload.get("error"):
        raise RuntimeError(f"{method} failed: {payload['error']}")
    if isinstance(payload, dict) and "result" in payload:
        return payload["result"]
    return payload


def wait_until_local_synced(chain: ChainClient, timeout_s: float = 0.0) -> None:
    """Block until system_health reports isSyncing == false."""
    deadline = time.time() + timeout_s if timeout_s > 0 else None
    logged = False
    while True:
        health = chain.rpc_result("system_health") or {}
        if not isinstance(health, dict):
            health = {}
        if not bool(health.get("isSyncing")):
            if logged:
                LOG.info("local node finished syncing")
            return
        if not logged:
            LOG.info("waiting for local node sync before block-producer onboarding")
            logged = True
        if deadline is not None and time.time() >= deadline:
            raise TimeoutError("local node is still syncing")
        time.sleep(2)


def account_next_index(chain: ChainClient, address: str) -> int:
    value = chain.rpc_result("system_accountNextIndex", [address])
    return int(value or 0)


def _hex_bytes(value: Any) -> bytes:
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    text = str(value or "")
    if text.startswith("0x"):
        text = text[2:]
    if not text:
        return b""
    return bytes.fromhex(text)


def _session_key_hex(keys: Any) -> str:
    if not keys:
        return ""
    if isinstance(keys, str):
        raw = _hex_bytes(keys)
        return "0x" + raw.hex() if raw else ""
    if isinstance(keys, dict):
        aura = _hex_bytes(keys.get("aura") or keys.get("Aura"))
        grandpa = _hex_bytes(keys.get("grandpa") or keys.get("gran") or keys.get("Grandpa"))
        if len(aura) == 32 and len(grandpa) == 32:
            return "0x" + (aura + grandpa).hex()
    return ""


def load_or_create_session_seeds() -> tuple[str, str]:
    aura_seed = ""
    grandpa_seed = ""
    if SESSION_KEYS_PATH.is_file():
        for raw_line in SESSION_KEYS_PATH.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            value = value.strip().strip('"').strip("'")
            if key.strip() == "AURA_SEED":
                aura_seed = value
            elif key.strip() == "GRAN_SEED":
                grandpa_seed = value
    if not aura_seed:
        aura_seed = "0x" + secrets.token_hex(32)
    if not grandpa_seed:
        grandpa_seed = "0x" + secrets.token_hex(32)
    SESSION_KEYS_PATH.write_text(
        "# bitAI Aura/GRANDPA session seeds. Keep this file private.\n"
        f'AURA_SEED="{aura_seed}"\n'
        f'GRAN_SEED="{grandpa_seed}"\n',
        encoding="utf-8",
    )
    try:
        SESSION_KEYS_PATH.chmod(0o600)
    except OSError:
        pass
    return aura_seed, grandpa_seed


def session_keypairs() -> tuple[Keypair, Keypair]:
    aura_seed, grandpa_seed = load_or_create_session_seeds()
    aura = Keypair.create_from_seed(aura_seed, ss58_format=SS58_FORMAT, crypto_type=KeypairType.SR25519)
    grandpa = Keypair.create_from_seed(
        grandpa_seed, ss58_format=SS58_FORMAT, crypto_type=KeypairType.ED25519
    )
    return aura, grandpa


def session_ownership_proof(account: Keypair, aura: Keypair, grandpa: Keypair) -> str:
    owner = bytes(account.public_key)
    proof = aura.sign(owner) + grandpa.sign(owner)
    return "0x" + proof.hex()


def local_keystore_has_session_keys(rpc_url: str, keys_hex: str) -> bool:
    if not keys_hex:
        return False
    try:
        return bool(local_author_rpc(rpc_url, "author_hasSessionKeys", [keys_hex]))
    except Exception:
        return False


def insert_local_session_keys(rpc_url: str, aura: Keypair, grandpa: Keypair) -> None:
    aura_seed, grandpa_seed = load_or_create_session_seeds()
    local_author_rpc(
        rpc_url,
        "author_insertKey",
        ["aura", aura_seed, "0x" + aura.public_key.hex()],
    )
    local_author_rpc(
        rpc_url,
        "author_insertKey",
        ["gran", grandpa_seed, "0x" + grandpa.public_key.hex()],
    )


def submit_with_pending_nonce(
    chain: ChainClient,
    keypair: Keypair,
    call_module: str,
    call_function: str,
    params: dict[str, Any],
) -> Any:
    retried_priority = False
    with chain._submit_lock:
        while True:
            nonce = account_next_index(chain, keypair.ss58_address)

            def _submit(substrate: SubstrateInterface, pending_nonce: int = nonce) -> Any:
                call = substrate.compose_call(
                    call_module=call_module,
                    call_function=call_function,
                    call_params=params,
                )
                extrinsic = substrate.create_signed_extrinsic(
                    call=call, keypair=keypair, nonce=pending_nonce
                )
                return substrate.submit_extrinsic(extrinsic, wait_for_inclusion=True)

            try:
                receipt = chain.run(_submit)
            except Exception as exc:  # noqa: BLE001
                if (not retried_priority) and is_priority_too_low_error(exc):
                    retried_priority = True
                    LOG.warning(
                        "%s rejected (%s); refreshing pending nonce and retrying once",
                        call_function,
                        exc,
                    )
                    time.sleep(PRIORITY_RETRY_BACKOFF_S)
                    continue
                raise
            if receipt is None or not getattr(receipt, "is_success", False):
                message = getattr(receipt, "error_message", None) or f"{call_function} failed"
                if (not retried_priority) and is_priority_too_low_error(message):
                    retried_priority = True
                    LOG.warning(
                        "%s rejected (%s); refreshing pending nonce and retrying once",
                        call_function,
                        message,
                    )
                    time.sleep(PRIORITY_RETRY_BACKOFF_S)
                    continue
                raise RuntimeError(str(message))
            LOG.info("%s included in block %s", call_function, getattr(receipt, "block_hash", None))
            return receipt


def rotate_keys_cli(chain: ChainClient) -> str:
    local_author_http_url(chain.url)
    _api.wait_until_local_synced(chain)
    result = local_author_rpc(chain.url, "author_rotateKeys")
    LOG.info("author_rotateKeys returned %s", result)
    return str(result)


def ensure_block_producer_session_keys(chain: ChainClient, keypair: Keypair) -> None:
    local_author_http_url(chain.url)
    _api.wait_until_local_synced(chain)
    aura, grandpa = _api.session_keypairs()
    keys_hex = "0x" + (aura.public_key + grandpa.public_key).hex()
    next_keys = None
    try:
        next_keys = _api.unwrap(
            chain.run(lambda substrate: substrate.query("Session", "NextKeys", [keypair.ss58_address]))
        )
    except Exception:
        next_keys = None
    on_chain_hex = _session_key_hex(next_keys)
    if on_chain_hex and on_chain_hex.lower() == keys_hex.lower() and _api.local_keystore_has_session_keys(
        chain.url, keys_hex
    ):
        LOG.info("session keys already match the local keystore; skipping author_rotateKeys")
        return
    if on_chain_hex and _api.local_keystore_has_session_keys(chain.url, on_chain_hex):
        LOG.info("on-chain session keys already match the local keystore; skipping key rotation")
        return
    insert_local_session_keys(chain.url, aura, grandpa)
    if on_chain_hex.lower() == keys_hex.lower():
        LOG.info("session keys already installed on chain")
        return
    proof = session_ownership_proof(keypair, aura, grandpa)
    submit_with_pending_nonce(
        chain,
        keypair,
        "Session",
        "set_keys",
        {
            "keys": {
                "aura": "0x" + aura.public_key.hex(),
                "grandpa": "0x" + grandpa.public_key.hex(),
            },
            "proof": proof,
        },
    )


def block_producer_info(chain: ChainClient, address: str) -> Optional[dict[str, Any]]:
    info = chain.query("BlockProducers", [address])
    return info if isinstance(info, dict) else None


def register_block_producer_cli(chain: ChainClient, keypair: Keypair) -> None:
    local_author_http_url(chain.url)
    _api.wait_until_local_synced(chain)
    _api.ensure_block_producer_session_keys(chain, keypair)
    if block_producer_info(chain, keypair.ss58_address) is not None:
        LOG.info("block producer %s is already registered", keypair.ss58_address)
        return
    _api.submit_with_pending_nonce(
        chain,
        keypair,
        chain.pallet,
        "register_block_producer",
        {},
    )
    LOG.info("register_block_producer included; 500 BTAI BlockProducerBond reserved")


def unregister_block_producer_cli(chain: ChainClient, keypair: Keypair) -> None:
    submit_with_pending_nonce(
        chain,
        keypair,
        chain.pallet,
        "unregister_block_producer",
        {},
    )
    LOG.info("unregister_block_producer included; bond remains locked for two sessions")


def withdraw_block_producer_bond_cli(chain: ChainClient, keypair: Keypair) -> None:
    submit_with_pending_nonce(
        chain,
        keypair,
        chain.pallet,
        "withdraw_block_producer_bond",
        {},
    )
    LOG.info("withdraw_block_producer_bond included; BlockProducerBond unlocked")
