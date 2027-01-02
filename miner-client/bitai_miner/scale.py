"""SCALE encoding helpers matching pallet-bitai-pouw proof commitments."""

from __future__ import annotations

import hashlib
import math
import struct
from typing import Any, Iterable

import numpy as np

from bitai_miner.constants import *  # noqa: F403

def blake2_256(data: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=32).digest()


def compact_encode(n: int) -> bytes:
    if n < 0:
        raise ValueError("compact length must be non-negative")
    if n < 1 << 6:
        return bytes([n << 2])
    if n < 1 << 14:
        return ((n << 2) | 0b01).to_bytes(2, "little")
    if n < 1 << 30:
        return ((n << 2) | 0b10).to_bytes(4, "little")
    raw = n.to_bytes((n.bit_length() + 7) // 8, "little")
    return bytes([((len(raw) - 4) << 2) | 0b11]) + raw


def encode_u64(value: int) -> bytes:
    return struct.pack("<Q", int(value) & 0xFFFFFFFFFFFFFFFF)


def encode_i32(value: int) -> bytes:
    return struct.pack("<i", int(value))


def encode_vec_i32(values: Iterable[int]) -> bytes:
    items = [int(v) for v in values]
    return compact_encode(len(items)) + b"".join(encode_i32(v) for v in items)


def as_bytes32(value: Any) -> bytes:
    if value is None:
        return b"\x00" * 32
    if hasattr(value, "value"):
        value = value.value
    if isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
    elif isinstance(value, str):
        hex_str = value[2:] if value.startswith("0x") else value
        raw = bytes.fromhex(hex_str)
    elif isinstance(value, (list, tuple)):
        raw = bytes(int(x) & 0xFF for x in value)
    else:
        raise TypeError(f"cannot convert {type(value)!r} to 32-byte hash")
    if len(raw) != 32:
        raise ValueError(f"expected 32 bytes, got {len(raw)}")
    return raw


def hex_of(data: bytes) -> str:
    return "0x" + data.hex()


def encode_bounded_bytes(data: bytes) -> bytes:
    return compact_encode(len(data)) + data


def proof_commitment(
    account_id: bytes,
    round_index: int,
    merkle_root: bytes,
    loss_before: int,
    loss_after: int,
    gradient: list[int],
    iterations: int,
    nonce: int,
    model_cid: bytes,
    round_seed: bytes,
) -> bytes:
    """Blake2-256 of the SCALE tuple hashed on-chain by `proof_commitment`."""
    payload = b"".join(
        [
            account_id,
            encode_u64(round_index),
            merkle_root,
            encode_u64(loss_before),
            encode_u64(loss_after),
            encode_vec_i32(gradient),
            encode_u64(iterations),
            encode_u64(nonce),
            encode_bounded_bytes(model_cid),
            round_seed,
        ]
    )
    return blake2_256(payload)


def saved_proof_matches_chain(
    saved: dict[str, Any],
    state: dict[str, Any],
    keypair: Keypair,
) -> bool:
    """Return True only when a local proof.json still matches this account and round seed."""
    try:
        if int(saved.get("round", -1)) != int(state["round"]):
            return False
        merkle = as_bytes32(saved["merkle_root"])
        loss_before = int(saved["loss_before"])
        loss_after = int(saved["loss_after"])
        gradient = [int(x) for x in saved["gradient"]]
        iterations_done = int(saved["iterations"])
        nonce = int(saved["nonce"])
        model_cid = str(saved.get("model_cid") or "")
        commitment = as_bytes32(saved["commitment"])
        expected = proof_commitment(
            bytes(keypair.public_key),
            int(state["round"]),
            merkle,
            loss_before,
            loss_after,
            gradient,
            iterations_done,
            nonce,
            model_cid.encode("utf-8"),
            state["seed"],
        )
        return expected == commitment
    except Exception:
        return False


def merkle_root(leaves: list[bytes]) -> bytes:
    if not leaves:
        return blake2_256(b"bitai-empty-merkle")
    level = [blake2_256(leaf) for leaf in leaves]
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        level = [blake2_256(level[i] + level[i + 1]) for i in range(0, len(level), 2)]
    return level[0]


def cosine_similarity_ppm(left: list[int], right: list[int]) -> int:
    if len(left) != MAX_GRADIENT_LEN or len(right) != MAX_GRADIENT_LEN:
        return 0
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return SIMILARITY_SCALE if np.array_equal(a, b) else 0
    sim = float(np.dot(a, b) / denom)
    sim = max(0.0, min(1.0, sim))
    return int(round(sim * SIMILARITY_SCALE))


def unwrap(value: Any) -> Any:
    if hasattr(value, "value"):
        return unwrap(value.value)
    if isinstance(value, dict):
        return {k: unwrap(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [unwrap(v) for v in value]
    return value


def enum_name(value: Any) -> str:
    value = unwrap(value)
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and value:
        return str(next(iter(value.keys())))
    return str(value)


def bounded_vec_param(values: list[int]) -> list[list[int]]:
    """BoundedVec is a SCALE composite with a single inner Vec field."""
    return [list(values)]


def flatten_gradient(value: Any) -> list[int]:
    value = unwrap(value)
    if isinstance(value, dict) and len(value) == 1:
        value = next(iter(value.values()))
        value = unwrap(value)
    if isinstance(value, list) and value and isinstance(value[0], list):
        value = value[0]
    if not isinstance(value, list):
        return []
    return [int(x) for x in value]


def decode_cid(value: Any) -> str:
    value = unwrap(value)
    if isinstance(value, str):
        if value.startswith("0x"):
            try:
                return bytes.fromhex(value[2:]).decode("utf-8", errors="replace")
            except ValueError:
                return value
        return value
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, list):
        try:
            return bytes(int(x) & 0xFF for x in value).decode("utf-8", errors="replace")
        except (TypeError, ValueError):
            return str(value)
    return str(value)
