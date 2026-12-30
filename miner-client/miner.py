#!/usr/bin/env python3
"""bitAI miner and validator client.

Connects to the public mainnet RPC by default, or to a local bitAI node when
--url is set, trains a small PyTorch network for the active PoUW round, and
submits Commit-Reveal proofs. In validator mode it recomputes the same seeded
training run and scores gradient cosine similarity.
"""

from __future__ import annotations

import argparse
import atexit
import csv
import gc
import hashlib
import io
import json
import logging
import math
import os
import platform
import re
import secrets
import select
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tarfile
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional
from urllib.parse import urlparse

import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load as load_safetensors_bytes
from safetensors.torch import load_file, save as save_safetensors_bytes, save_file
from substrateinterface import Keypair, KeypairType, SubstrateInterface
from substrateinterface.exceptions import SubstrateRequestException

try:
    from nacl.exceptions import CryptoError
    from nacl.public import PrivateKey, PublicKey, SealedBox
except ImportError:  # pragma: no cover - installed via requirements.txt
    CryptoError = Exception  # type: ignore[misc,assignment]
    PrivateKey = None  # type: ignore[assignment]
    PublicKey = None  # type: ignore[assignment]
    SealedBox = None  # type: ignore[assignment]

try:
    from rich import box
    from rich.console import Console, Group
    from rich.live import Live
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
except ImportError:  # pragma: no cover - dashboard falls back to plain logs
    box = None  # type: ignore[assignment]
    Console = None  # type: ignore[assignment]
    Group = None  # type: ignore[assignment]
    Live = None  # type: ignore[assignment]
    Panel = None  # type: ignore[assignment]
    Table = None  # type: ignore[assignment]
    Text = None  # type: ignore[assignment]

try:
    import pynvml
except ImportError:  # pragma: no cover - AMD / CPU hosts
    pynvml = None  # type: ignore[assignment]

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:  # pragma: no cover - installed via requirements.txt
    pa = None  # type: ignore[assignment]
    pq = None  # type: ignore[assignment]

LOG = logging.getLogger("bitai-miner")
ACCEPTED_LEVEL = 25
logging.addLevelName(ACCEPTED_LEVEL, "ACCEPTED")

DASHBOARD: Optional["MinerDashboard"] = None
INTENSITY: Optional["IntensityController"] = None
DEBUG_MODE = False

DEFAULT_URL = "wss://rpc.bitaichain.org"
LOCAL_AUTHOR_HTTP = "http://127.0.0.1:9944"
SESSION_KEYS_PATH = Path(__file__).resolve().parent / ".session-keys.env"
PALLET = "BitaiPouw"
MINERS_STORAGE = "Miners"
ZERO_BALANCE_REGISTER_HINT = (
    "Account has 0 BTAI to pay registration gas fee — fund this wallet with at least 1 BTAI or use your funded wallet"
)
BLOCKS_PER_ROUND = 50
MAX_GRADIENT_LEN = 64
LOSS_SCALE = 1_000_000_000
GRAD_SCALE = 1_000_000
SIMILARITY_THRESHOLD_PPM = 995_000
SIMILARITY_SCALE = 1_000_000
ROUND_ABORT_ELAPSED_BLOCKS = 46  # abort when current_block >= round_start + 46
VERIFY_JITTER_MIN_S = 0.1
VERIFY_JITTER_MAX_S = 1.2
SS58_FORMAT = 42
FORBIDDEN_MODEL_SUFFIXES = {".pkl", ".pickle", ".pt", ".pth", ".ckpt", ".joblib", ".bin"}
ALLOWED_MODEL_SUFFIX = ".safetensors"
FORBIDDEN_DATASET_SUFFIXES = set(FORBIDDEN_MODEL_SUFFIXES)
ALLOWED_DATASET_SUFFIXES = {".safetensors", ".parquet", ".jsonl", ".json", ".txt", ".csv"}
PARQUET_MAGIC = b"PAR1"
PICKLE_MAGIC_PREFIXES = (b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05", b"\x80\x06")
ARTIFACT_ROOT = Path(__file__).resolve().parent / "artifacts"
CLIENT_ROOT = Path(__file__).resolve().parent
WALLET_ENV_PATH = CLIENT_ROOT / ".wallet.env"
WALLET_CONFIRMATION = "START"
MNEMONIC_WORD_COUNTS = {12, 15, 18, 21, 24}
DEFAULT_IPFS_GATEWAYS = (
    "http://127.0.0.1:8080/ipfs",
    "https://gateway.pinata.cloud/ipfs",
    "https://ipfs.io/ipfs",
    "https://cloudflare-ipfs.com/ipfs",
    "https://dweb.link/ipfs",
)
DEFAULT_IPFS_API = "http://127.0.0.1:5001"
PINATA_PIN_URL = "https://api.pinata.cloud/pinning/pinFileToIPFS"
DEFAULT_IPFS_MAX_BYTES = 500 * 1024 * 1024
DEFAULT_IPFS_TIMEOUT_S = 30.0
DEFAULT_IPFS_WALL_CLOCK_S = 45.0
LOCAL_IPFS_TIMEOUT_S = 3.0
VRAM_BYTES_PER_PARAM = 4
VRAM_TRAINING_COPIES = 4  # weights + gradients + Adam first/second moments
VRAM_SAFETY_MARGIN = 0.10
PINATA_UPLOAD_TIMEOUT_S = 120.0
IPFS_CHUNK_BYTES = 64 * 1024
IPFS_USER_AGENT = (
    "Mozilla/5.0 (compatible; bitAI-miner/1.0; +https://github.com/Bored-dot/bitai-chain)"
)
IPFS_429_RETRIES = 2
IPFS_429_BACKOFF_S = 0.75
CID_SAFE_RE = re.compile(r"^[A-Za-z0-9]{10,128}$")
CIDV0_RE = re.compile(r"^Qm[1-9A-HJ-NP-Za-km-z]{44}$")
CIDV1_RE = re.compile(r"^baf(?:ybei|krei)[a-z2-7]{52}$")
CONTENT_HASH_CID_RE = re.compile(r"^bafy[0-9a-f]{56}$")
# Built-in fallback task CIDs from pallet-bitai-pouw. They are public IPFS
# placeholders (the well-known "hello world" object and a sibling hash), not
# trained .safetensors checkpoints.
FALLBACK_PLACEHOLDER_CIDS = {
    "bafybeigdyrzt5sfp7udm7hu76uh7y26nf3efuylqabf3oclgtqy55fbzdi",
    "bafybeihdwdcefgh4dqkjv67uzcmw7ojee6xedzdetojuzjevtenxquvyku",
}
# prajjwal1/bert-tiny currently publishes model.safetensors on the conversion
# revision; keep the user-facing main URL first so a later merge still works.
DEFAULT_BASELINE_MODEL_URLS = (
    "https://huggingface.co/prajjwal1/bert-tiny/resolve/main/model.safetensors",
    "https://huggingface.co/prajjwal1/bert-tiny/resolve/refs%2Fpr%2F13/model.safetensors",
)
DEFAULT_BASELINE_MODEL_FILENAME = "default_baseline_bert_tiny.safetensors"
DEFAULT_BASELINE_MODEL_SHA256 = "6b2bd012806ff8d9039974d3c3dea015c7c53b8b00573eceb712227898fff8dc"
DEFAULT_BASELINE_MODEL_MAX_BYTES = 32 * 1024 * 1024
DEFAULT_BASELINE_DOWNLOAD_TIMEOUT_S = 60.0
DEFAULT_BASELINE_LOAD_LOG = "loaded default baseline Hugging Face model (bert-tiny .safetensors)"
OUTPUT_KEEP_COUNT = 10
OUTPUT_CHECKPOINT_RE = re.compile(r"^round_\d+_[A-Za-z0-9]+\.(?:safetensors|bitai\.enc)$")
BITAI_ENC_MAGIC = b"BITAIENC"
BITAI_ENCRYPT_TO_META = "bitai_encrypt_to"
BITAI_ENC_SUFFIX = ".bitai.enc"
X25519_KEY_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
KUBO_VERSION = "v0.43.2"
KUBO_SHA256 = {
    "linux-amd64": "94b3199660350530438be8bebf51e1e995d0bfae57184294c2f35b9a128378ca",
    "linux-arm64": "5a9115f2d2ce64c60c3a9d0743c3e47d723bcd9b0fff76af730eab0b49c0be62",
    "linux-riscv64": "0ffcfc4a0730e9dcae78a7d6b1ed6487cca37fc3ee6165cd2c2f3b7405a7f924",
    "darwin-amd64": "134fd3c2923936ff0b725986a86123d7d735fc6847cfc0f9a14881207f03a169",
    "darwin-arm64": "62a0d2cdfdc831bb9e21b89d8d6c7cd1f3187ab42efc8a359482e7d9be75679a",
}
KUBO_DOWNLOAD_TIMEOUT_S = 120.0
IPFS_DAEMON_WAIT_S = 45.0
_IPFS_BOOTSTRAP_LOCK = threading.Lock()
_IPFS_BOOTSTRAP_DONE = False
DATASET_FEATURE_KEYS = ("x", "features", "inputs", "data", "X")
DATASET_LABEL_KEYS = ("y", "labels", "targets", "Y")
HF_TEXT_COLUMN = "text"
HF_PROMPT_COMPLETION_COLUMNS = ("prompt", "completion")
HF_INSTRUCTION_OUTPUT_COLUMNS = ("instruction", "output")
HF_INPUT_OUTPUT_COLUMNS = ("input", "output")
TEXT_DATASET_FEATURE_DIM = 32
LORA_METADATA_KEYS = ("base_model", "lora_r", "lora_alpha", "target_modules", "learning_rate")
HF_REPO_ID_RE = re.compile(r"^[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+$")
LORA_TARGET_MODULE_RE = re.compile(r"^[A-Za-z0-9_.]+$")
LORA_TOKEN_VOCAB = 256
LORA_TOKEN_LENGTH = 32
HF_FROM_PRETRAINED_KWARGS = {
    "use_safetensors": True,
    "trust_remote_code": False,
}
HF_SAFETENSORS_CANDIDATES = (
    "model.safetensors",
    "adapter_model.safetensors",
)
HF_DATASET_FILE_CANDIDATES = (
    "train.parquet",
    "data/train.parquet",
    "train.jsonl",
    "data/train.jsonl",
    "train.csv",
    "data.csv",
    "dataset.safetensors",
    "train.safetensors",
)
HF_ALLOWED_HOST_SUFFIXES = (".huggingface.co", ".hf.co")
HF_DATASET_SUFFIXES = (".parquet", ".jsonl", ".json", ".csv", ".txt", ".safetensors")
SURI_CLI_DISABLED_MESSAGE = (
    "`--suri` is disabled. Set BITAI_SURI in the environment so the secret never appears in process argv."
)

TIER_ORDER = {"Tier1": 1, "Tier2": 2, "Tier3": 3}
SHUTDOWN_UNREGISTER_TIMEOUT_S = 8.0
PRIORITY_RETRY_BACKOFF_S = 1.5
VALIDATOR_JAIL_GUIDANCE = (
    "This account is jailed for validation. Create a fresh sub-account with 15 BTAI to validate."
)
_VALIDATOR_UNREGISTER_DONE = threading.Event()


# ---------------------------------------------------------------------------
# SCALE / hashing helpers that match pallet_bitai_pouw::proof_commitment
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Hardware detection and VRAM-aware training plan
# ---------------------------------------------------------------------------

@dataclass
class HardwareProfile:
    backend: str
    device: torch.device
    device_name: str
    vram_bytes: int
    tier: str
    mixed_precision: bool
    micro_batch: int
    accum_steps: int
    hidden: int
    layers: int
    input_dim: int
    target_batch: int
    notes: list[str] = field(default_factory=list)

    @property
    def vram_gb(self) -> float:
        return self.vram_bytes / (1024 ** 3)


def _system_ram_bytes() -> int:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return int(pages * page_size)
    except (ValueError, OSError, AttributeError):
        return 4 * 1024 ** 3


def _tier_from_vram(vram_bytes: int, backend: str) -> str:
    gb = vram_bytes / (1024 ** 3)
    if backend == "cpu":
        return "Tier1"
    if gb >= 16:
        return "Tier3"
    if gb >= 8:
        return "Tier2"
    return "Tier1"


def _arch_for_tier(tier: str) -> tuple[int, int, int, int]:
    if tier == "Tier3":
        return 512, 4, 128, 32
    if tier == "Tier2":
        return 256, 3, 64, 16
    return 64, 2, 32, 8


def _estimate_bytes(hidden: int, layers: int, input_dim: int, batch: int, mixed: bool) -> int:
    params = input_dim * hidden + hidden + (layers - 1) * (hidden * hidden + hidden) + hidden * 2 + 2
    bytes_per = 2 if mixed else 4
    weights = params * 4 * 4  # weights + grads + Adam m/v in fp32
    activations = batch * (input_dim + layers * hidden + 2) * bytes_per * 6
    workspace = 256 * 1024 ** 2
    return int(weights + activations + workspace)


def detect_hardware() -> HardwareProfile:
    notes: list[str] = []
    backend = "cpu"
    device = torch.device("cpu")
    device_name = "CPU"
    vram_bytes = 0
    mixed = False

    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(0)
        device_name = props.name
        vram_bytes = int(props.total_memory)
        hip = getattr(torch.version, "hip", None)
        if hip:
            backend = "rocm"
            notes.append(f"AMD ROCm/HIP {hip}")
        else:
            backend = "cuda"
            notes.append(f"NVIDIA CUDA {torch.version.cuda}")
        mixed = True
        notes.append(f"VRAM {vram_bytes / (1024 ** 3):.2f} GB")
    else:
        vram_bytes = _system_ram_bytes()
        notes.append("GPU unavailable, using CPU fallback")
        notes.append(f"RAM {vram_bytes / (1024 ** 3):.2f} GB")

    tier = _tier_from_vram(vram_bytes if backend != "cpu" else 0, backend)
    hidden, layers, input_dim, target_batch = _arch_for_tier(tier)

    budget_ratio = 0.55 if backend == "cpu" else 0.70
    budget = int(max(vram_bytes, 1 * 1024 ** 3) * budget_ratio)
    micro = target_batch
    while micro > 1 and _estimate_bytes(hidden, layers, input_dim, micro, mixed) > budget:
        micro = max(1, micro // 2)
    accum = max(1, (target_batch + micro - 1) // micro)

    # Extra safety for 6 GB cards such as GTX 1660 Ti.
    if backend != "cpu" and vram_bytes <= 6.5 * 1024 ** 3:
        micro = min(micro, 4)
        accum = max(accum, 4)
        notes.append("Tier 1 memory profile: small micro-batch and higher Gradient Accumulation")

    profile = HardwareProfile(
        backend=backend,
        device=device,
        device_name=device_name,
        vram_bytes=vram_bytes if backend != "cpu" else 0,
        tier=tier,
        mixed_precision=mixed,
        micro_batch=micro,
        accum_steps=accum,
        hidden=hidden,
        layers=layers,
        input_dim=input_dim,
        target_batch=target_batch,
        notes=notes,
    )
    return profile


def tier_label(tier: str) -> str:
    mapping = {"Tier1": "Tier 1", "Tier2": "Tier 2", "Tier3": "Tier 3"}
    return mapping.get(tier, tier)


def format_gb(num_bytes: float) -> str:
    return f"{num_bytes / (1024 ** 3):.1f}"


def format_btai(planck: int, digits: int = 4, *, suffix: bool = True) -> str:
    """Render a 12-decimal planck amount the same way wallets show BTAI."""
    value = int(planck)
    sign = "-" if value < 0 else ""
    value = abs(value)
    whole = value // UNIT
    frac = f"{value % UNIT:012d}"[: max(0, int(digits))].rstrip("0")
    rendered = f"{sign}{whole}.{frac}" if frac else f"{sign}{whole}"
    return f"{rendered} BTAI" if suffix else rendered


def _as_int(value: Any) -> int:
    if value is None:
        return 0
    if hasattr(value, "value"):
        value = value.value
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return 0
        if text.startswith(("0x", "0X")):
            return int(text, 16)
        return int(text)
    return int(value)


def parse_account_balance(info: Any) -> dict[str, int]:
    """Extract Free + Reserved from a System.Account payload."""
    payload = unwrap(info) if info is not None else {}
    if not isinstance(payload, dict):
        payload = {}
    data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
    if not isinstance(data, dict):
        data = {}
    free = _as_int(data.get("free"))
    reserved = _as_int(data.get("reserved"))
    frozen = data.get("frozen")
    if frozen is None:
        frozen = _as_int(data.get("misc_frozen") or data.get("miscFrozen")) + _as_int(
            data.get("fee_frozen") or data.get("feeFrozen")
        )
    else:
        frozen = _as_int(frozen)
    return {
        "free": free,
        "reserved": reserved,
        "frozen": frozen,
        "total": free + reserved,
    }


# ---------------------------------------------------------------------------
# GPU telemetry (pynvml) and Rich miner dashboard
# ---------------------------------------------------------------------------

UNIT = 1_000_000_000_000
DEFAULT_MINER_SLOTS = 4_096
INITIAL_ROUND_REWARD = 100 * UNIT
MINER_BOND_TIER_MID_MINERS = 100
MINER_BOND_TIER_HIGH_MINERS = 2_048
VALIDATOR_BOND_BTAI = 10
NOT_MINER_BACKOFF_BASE_S = 6.0
NOT_MINER_BACKOFF_MAX_S = 60.0
HALVING_INTERVAL_ROUNDS = 210_000
MINER_REWARD_PERCENT = 84
VALIDATOR_REWARD_PERCENT = 15


@dataclass
class GpuSnapshot:
    name: str = "CPU"
    backend: str = "cpu"
    vram_used: int = 0
    vram_total: int = 0
    tier: str = "Tier1"
    temp_c: Optional[float] = None
    power_w: Optional[float] = None
    power_limit_w: Optional[float] = None
    fan_pct: Optional[float] = None
    source: str = "fallback"


class GpuMonitor:
    """Read live GPU stats from NVML, with CUDA / ROCm / CPU fallbacks."""

    def __init__(self, profile: HardwareProfile) -> None:
        self.profile = profile
        self._nvml_ready = False
        self._handle = None
        if pynvml is not None:
            try:
                pynvml.nvmlInit()
                if int(pynvml.nvmlDeviceGetCount()) > 0:
                    self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                    self._nvml_ready = True
                else:
                    pynvml.nvmlShutdown()
            except Exception:
                self._nvml_ready = False
                self._handle = None

    def close(self) -> None:
        if self._nvml_ready and pynvml is not None:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml_ready = False

    def snapshot(self) -> GpuSnapshot:
        snap = GpuSnapshot(
            name=self.profile.device_name,
            backend=self.profile.backend,
            vram_total=self.profile.vram_bytes,
            tier=self.profile.tier,
        )
        if self._nvml_ready and self._handle is not None and pynvml is not None:
            try:
                raw_name = pynvml.nvmlDeviceGetName(self._handle)
                snap.name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
                mem = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                snap.vram_used = int(mem.used)
                snap.vram_total = int(mem.total)
                snap.source = "nvml"
            except Exception:
                pass
            try:
                snap.temp_c = float(pynvml.nvmlDeviceGetTemperature(self._handle, pynvml.NVML_TEMPERATURE_GPU))
            except Exception:
                snap.temp_c = None
            try:
                snap.power_w = float(pynvml.nvmlDeviceGetPowerUsage(self._handle)) / 1000.0
            except Exception:
                snap.power_w = None
            try:
                snap.power_limit_w = float(pynvml.nvmlDeviceGetEnforcedPowerLimit(self._handle)) / 1000.0
            except Exception:
                try:
                    snap.power_limit_w = float(pynvml.nvmlDeviceGetPowerManagementLimit(self._handle)) / 1000.0
                except Exception:
                    snap.power_limit_w = None
            try:
                snap.fan_pct = float(pynvml.nvmlDeviceGetFanSpeed(self._handle))
            except Exception:
                snap.fan_pct = None
            if snap.temp_c is None or snap.power_w is None or snap.fan_pct is None or snap.power_limit_w is None:
                self._fill_from_nvidia_smi(snap)
            return snap

        if self.profile.device.type == "cuda" and torch.cuda.is_available():
            try:
                snap.vram_used = int(torch.cuda.memory_reserved(0))
                snap.vram_total = int(torch.cuda.get_device_properties(0).total_memory)
                snap.source = "torch"
            except Exception:
                snap.source = "fallback"
            self._fill_from_nvidia_smi(snap)
            return snap

        used = 0
        total = _system_ram_bytes()
        try:
            with open("/proc/meminfo", encoding="utf-8") as handle:
                info = {}
                for line in handle:
                    key, value = line.split(":", 1)
                    info[key] = int(value.strip().split()[0]) * 1024
            total = info.get("MemTotal", total)
            available = info.get("MemAvailable", info.get("MemFree", 0))
            used = max(0, total - available)
        except (OSError, ValueError):
            used = 0
        snap.vram_used = used
        snap.vram_total = total
        snap.source = "cpu"
        return snap

    def _fill_from_nvidia_smi(self, snap: GpuSnapshot) -> None:
        query = nvidia_smi_telemetry()
        if not query:
            return
        if snap.temp_c is None:
            snap.temp_c = query.get("temp_c")
        if snap.power_w is None:
            snap.power_w = query.get("power_w")
        if snap.power_limit_w is None:
            snap.power_limit_w = query.get("power_limit_w")
        if snap.fan_pct is None:
            snap.fan_pct = query.get("fan_pct")
        if snap.source == "fallback":
            snap.source = "nvidia-smi"


def _parse_smi_number(raw: str) -> Optional[float]:
    text = (raw or "").strip()
    if not text or text.upper() in {"N/A", "[N/A]", "NA"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def nvidia_smi_telemetry() -> dict[str, Optional[float]]:
    """Best-effort GPU telemetry when NVML is missing or incomplete."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,power.draw,power.limit,fan.speed",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    if proc.returncode != 0 or not (proc.stdout or "").strip():
        return {}
    parts = [item.strip() for item in proc.stdout.strip().splitlines()[0].split(",")]
    if len(parts) < 4:
        return {}
    return {
        "temp_c": _parse_smi_number(parts[0]),
        "power_w": _parse_smi_number(parts[1]),
        "power_limit_w": _parse_smi_number(parts[2]),
        "fan_pct": _parse_smi_number(parts[3]),
    }


# ---------------------------------------------------------------------------
# Consensus-safe GPU intensity modes (sleep / optional memory fraction only)
# ---------------------------------------------------------------------------

INTENSITY_MODES = ("light", "medium", "high", "auto")
INTENSITY_SLEEP_S = {
    "high": 0.0,
    "medium": 0.018,
    "light": 0.052,
}
INTENSITY_MEMORY_FRACTION = {
    "high": 1.0,
    "medium": 0.92,
    "light": 0.85,
}
DEADLINE_GUARD_BLOCKS = 12
AUTO_POLL_INTERVAL_S = 2.0
AUTO_TEMP_THROTTLE_C = 74.0
AUTO_FAN_THROTTLE_PCT = 78.0
AUTO_POWER_THROTTLE_PCT = 88.0
AUTO_TEMP_RAMP_C = 66.0
AUTO_FAN_RAMP_PCT = 65.0
AUTO_SLEEP_MIN_S = 0.0
AUTO_SLEEP_MAX_S = 0.055
AUTO_SLEEP_STEP_S = 0.004
HOTKEY_TO_INTENSITY = {"1": "light", "2": "medium", "3": "high", "4": "auto"}


def normalize_intensity(value: Optional[str]) -> str:
    mode = (value or "auto").strip().lower()
    if mode not in INTENSITY_MODES:
        raise ValueError(f"unknown intensity '{value}'. Use light, medium, high, or auto")
    return mode


def remaining_blocks_in_round(block_number: int) -> int:
    return BLOCKS_PER_ROUND - (int(block_number) % BLOCKS_PER_ROUND)


def round_too_late_to_start(block_number: int, round_start: int) -> bool:
    """True when fewer than 4 blocks remain before the 50-block settlement."""
    return int(block_number) >= int(round_start) + ROUND_ABORT_ELAPSED_BLOCKS


def enable_consensus_determinism() -> None:
    """Force deterministic kernels so GPU and CPU gradient sketches can match."""
    torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def is_priority_too_low_error(value: Any) -> bool:
    """True for RPC pool rejections that should refresh the pending nonce and retry once."""
    text = str(value or "").lower()
    return (
        "1014" in text
        or "priority is too low" in text
        or "temporarily banned" in text
    )


def is_validator_jailed_error(exc: BaseException) -> bool:
    return "ValidatorJailed" in str(exc)


class ValidatorJailedError(RuntimeError):
    """Raised when the signing account is jailed and cannot validate."""


def is_transport_error(exc: BaseException) -> bool:
    """True for WebSocket / socket failures that should trigger one reconnect."""
    transport_types: tuple[type[BaseException], ...] = (
        BrokenPipeError,
        ConnectionResetError,
        ConnectionAbortedError,
        ConnectionError,
        TimeoutError,
        OSError,
    )
    try:
        from websocket import WebSocketException

        transport_types = transport_types + (WebSocketException,)
    except ImportError:
        pass
    if isinstance(exc, transport_types):
        return True
    if isinstance(exc, SubstrateRequestException):
        cause = exc.__cause__ or exc.__context__
        if cause is not None and cause is not exc and is_transport_error(cause):
            return True
        text = str(exc).lower()
        return any(
            token in text
            for token in ("websocket", "connection", "broken pipe", "timed out", "timeout", "closed", "reset")
        )
    return False


class IntensityController:
    """Throttle GPU load with inter-step sleeps. Training math stays identical."""

    def __init__(
        self,
        mode: str = "auto",
        gpu: Optional[GpuMonitor] = None,
        remaining_fn: Optional[Callable[[], Optional[int]]] = None,
    ) -> None:
        self.lock = threading.Lock()
        self.requested_mode = normalize_intensity(mode)
        self.gpu = gpu
        self.remaining_fn = remaining_fn
        self.auto_sleep_s = INTENSITY_SLEEP_S["medium"]
        self.last_step_s = 0.05
        self.telemetry_ok = False
        self.round_work_active = False
        self.training_active = False
        self.proof_submitted = False
        self.deadline_latched = False
        self.remaining_blocks: Optional[int] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._memory_fraction_applied: Optional[float] = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._poll_loop, name="bitai-intensity-auto", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self._restore_memory_fraction()

    def set_mode(self, mode: str, *, source: str = "cli") -> None:
        normalized = normalize_intensity(mode)
        with self.lock:
            previous = self.requested_mode
            self.requested_mode = normalized
        if previous != normalized:
            LOG.info("GPU intensity set to %s (%s)", normalized.upper(), source)

    def set_remaining_blocks(self, remaining: Optional[int]) -> None:
        with self.lock:
            self.remaining_blocks = None if remaining is None else int(remaining)

    def begin_round_work(self, remaining: Optional[int] = None) -> None:
        with self.lock:
            self.round_work_active = True
            self.training_active = False
            self.proof_submitted = False
            self.deadline_latched = False
            if remaining is not None:
                self.remaining_blocks = int(remaining)

    def begin_training(self) -> None:
        with self.lock:
            self.training_active = True
            self.round_work_active = True
        self._apply_memory_fraction()

    def end_training(self) -> None:
        with self.lock:
            self.training_active = False
        self._restore_memory_fraction()

    def mark_proof_submitted(self) -> None:
        with self.lock:
            self.proof_submitted = True
            self.deadline_latched = False
            self.round_work_active = False
            self.training_active = False

    def end_round_work(self) -> None:
        with self.lock:
            self.round_work_active = False
            self.training_active = False
            self.deadline_latched = False
        self._restore_memory_fraction()

    def _current_remaining(self) -> Optional[int]:
        if self.remaining_fn is not None:
            try:
                value = self.remaining_fn()
            except Exception:
                value = None
            if value is not None:
                return int(value)
        with self.lock:
            if self.remaining_blocks is not None:
                return int(self.remaining_blocks)
        if DASHBOARD is not None:
            try:
                return remaining_blocks_in_round(DASHBOARD.block_number)
            except Exception:
                return None
        return None

    def deadline_override_active(self) -> bool:
        remaining = self._current_remaining()
        with self.lock:
            if self.proof_submitted or not self.round_work_active:
                self.deadline_latched = False
                return False
            if self.deadline_latched:
                return True
            if (
                remaining is not None
                and remaining < DEADLINE_GUARD_BLOCKS
                and self.training_active
            ):
                self.deadline_latched = True
                return True
            return False

    def effective_mode(self) -> str:
        if self.deadline_override_active():
            return "high"
        with self.lock:
            mode = self.requested_mode
            telemetry_ok = self.telemetry_ok
        if mode == "auto" and not telemetry_ok:
            return "medium"
        return mode

    def current_sleep_s(self) -> float:
        if self.deadline_override_active():
            return 0.0
        with self.lock:
            mode = self.requested_mode
            telemetry_ok = self.telemetry_ok
            auto_sleep = self.auto_sleep_s
        if mode == "high":
            return 0.0
        if mode == "medium":
            return INTENSITY_SLEEP_S["medium"]
        if mode == "light":
            return INTENSITY_SLEEP_S["light"]
        if not telemetry_ok:
            return INTENSITY_SLEEP_S["medium"]
        return max(AUTO_SLEEP_MIN_S, min(AUTO_SLEEP_MAX_S, float(auto_sleep)))

    def current_memory_fraction(self) -> float:
        mode = self.effective_mode()
        if mode == "auto":
            sleep_s = self.current_sleep_s()
            span = max(AUTO_SLEEP_MAX_S - AUTO_SLEEP_MIN_S, 1e-6)
            mix = (sleep_s - AUTO_SLEEP_MIN_S) / span
            high = INTENSITY_MEMORY_FRACTION["high"]
            light = INTENSITY_MEMORY_FRACTION["light"]
            return high - mix * (high - light)
        return float(INTENSITY_MEMORY_FRACTION.get(mode, 1.0))

    def load_percent(self) -> int:
        sleep_s = self.current_sleep_s()
        with self.lock:
            step_s = max(self.last_step_s, 1e-4)
        if sleep_s <= 0.0:
            return 100
        return max(1, min(100, int(round(100.0 * step_s / (step_s + sleep_s)))))

    def dashboard_label(self) -> str:
        with self.lock:
            requested = self.requested_mode
        if self.deadline_override_active():
            return f"{requested.upper()} → HIGH (deadline)"
        if requested == "auto":
            effective = self.effective_mode()
            if effective == "medium" and not self.telemetry_ok:
                return "AUTO (Load: fallback MEDIUM)"
            return f"AUTO (Load: {self.load_percent()}%)"
        return requested.upper()

    def after_train_step(self, step_compute_s: float) -> None:
        with self.lock:
            if step_compute_s > 0.0:
                self.last_step_s = float(step_compute_s)
        sleep_s = self.current_sleep_s()
        if sleep_s > 0.0:
            time.sleep(sleep_s)
        self._apply_memory_fraction()

    def _sensors_available(self, snap: GpuSnapshot) -> bool:
        return snap.temp_c is not None or snap.fan_pct is not None or (
            snap.power_w is not None and snap.power_limit_w not in (None, 0)
        )

    def update_auto_from_snapshot(self, snap: GpuSnapshot) -> None:
        available = self._sensors_available(snap)
        with self.lock:
            self.telemetry_ok = available
            if self.requested_mode != "auto" or not available:
                if self.requested_mode == "auto" and not available:
                    self.auto_sleep_s = INTENSITY_SLEEP_S["medium"]
                return
            sleep_s = self.auto_sleep_s
            throttle = False
            if snap.temp_c is not None and snap.temp_c >= AUTO_TEMP_THROTTLE_C:
                throttle = True
            if snap.fan_pct is not None and snap.fan_pct >= AUTO_FAN_THROTTLE_PCT:
                throttle = True
            if (
                snap.power_w is not None
                and snap.power_limit_w not in (None, 0)
                and (100.0 * snap.power_w / float(snap.power_limit_w)) >= AUTO_POWER_THROTTLE_PCT
            ):
                throttle = True
            ramp = (
                snap.temp_c is not None
                and snap.temp_c <= AUTO_TEMP_RAMP_C
                and (snap.fan_pct is None or snap.fan_pct <= AUTO_FAN_RAMP_PCT)
            )
            if throttle:
                sleep_s = min(AUTO_SLEEP_MAX_S, sleep_s + AUTO_SLEEP_STEP_S)
            elif ramp:
                sleep_s = max(AUTO_SLEEP_MIN_S, sleep_s - AUTO_SLEEP_STEP_S)
            self.auto_sleep_s = sleep_s

    def _poll_loop(self) -> None:
        while not self._stop.is_set():
            try:
                if self.gpu is not None:
                    self.update_auto_from_snapshot(self.gpu.snapshot())
                remaining = self._current_remaining()
                if remaining is not None:
                    self.set_remaining_blocks(remaining)
            except Exception as exc:  # noqa: BLE001
                if DEBUG_MODE:
                    LOG.debug("intensity poll failed: %s", exc)
            self._stop.wait(AUTO_POLL_INTERVAL_S)

    def _apply_memory_fraction(self) -> None:
        if not torch.cuda.is_available():
            return
        fraction = max(0.50, min(1.0, self.current_memory_fraction()))
        if self._memory_fraction_applied is not None and abs(self._memory_fraction_applied - fraction) < 1e-6:
            return
        try:
            torch.cuda.set_per_process_memory_fraction(fraction, 0)
            self._memory_fraction_applied = fraction
        except Exception:
            self._memory_fraction_applied = None

    def _restore_memory_fraction(self) -> None:
        if self._memory_fraction_applied is None:
            return
        if torch.cuda.is_available():
            try:
                torch.cuda.set_per_process_memory_fraction(1.0, 0)
            except Exception:
                pass
        self._memory_fraction_applied = None


class IntensityHotkeys:
    """Non-blocking 1-4 intensity switching. Safe when stdin is not a TTY."""

    def __init__(self, controller: IntensityController) -> None:
        self.controller = controller
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._fd: Optional[int] = None
        self._old_attrs: Any = None
        self._active = False

    def start(self) -> bool:
        try:
            if not sys.stdin.isatty():
                return False
        except Exception:
            return False
        if os.name == "nt":
            return self._start_windows()
        try:
            import termios
            import tty

            fd = sys.stdin.fileno()
            self._old_attrs = termios.tcgetattr(fd)
            self._fd = fd
            tty.setcbreak(fd)
            atexit.register(self.stop)
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="bitai-intensity-hotkeys", daemon=True)
            self._thread.start()
            self._active = True
            LOG.info("GPU intensity hotkeys: [1] Light  [2] Medium  [3] High  [4] Auto")
            return True
        except Exception:
            self.stop()
            return False

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread is not threading.current_thread():
            try:
                thread.join(timeout=1.0)
            except Exception:
                pass
        self._restore_terminal()
        self._active = False

    def _restore_terminal(self) -> None:
        fd = self._fd
        old_attrs = self._old_attrs
        self._fd = None
        self._old_attrs = None
        if fd is None or old_attrs is None:
            return
        try:
            import termios

            termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
        except Exception:
            pass

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                try:
                    ready, _, _ = select.select([sys.stdin], [], [], 0.25)
                except Exception:
                    break
                if not ready:
                    continue
                try:
                    char = sys.stdin.read(1)
                except Exception:
                    break
                mode = HOTKEY_TO_INTENSITY.get(char)
                if mode:
                    try:
                        self.controller.set_mode(mode, source="hotkey")
                    except Exception as exc:  # noqa: BLE001
                        LOG.warning("GPU intensity hotkey %s failed: %s", char, exc)
        except Exception as exc:  # noqa: BLE001
            LOG.warning("GPU intensity hotkey listener stopped: %s", exc)
        finally:
            self._restore_terminal()

    def _start_windows(self) -> bool:
        try:
            import msvcrt  # noqa: F401
        except ImportError:
            return False
        try:
            if not sys.stdin.isatty():
                return False
        except Exception:
            return False
        atexit.register(self.stop)
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_windows, name="bitai-intensity-hotkeys", daemon=True)
        self._thread.start()
        self._active = True
        LOG.info("GPU intensity hotkeys: [1] Light  [2] Medium  [3] High  [4] Auto")
        return True

    def _run_windows(self) -> None:
        try:
            import msvcrt
        except ImportError:
            return
        try:
            while not self._stop.is_set():
                try:
                    if not msvcrt.kbhit():
                        time.sleep(0.25)
                        continue
                    char = msvcrt.getwch()
                except Exception:
                    break
                mode = HOTKEY_TO_INTENSITY.get(char)
                if mode:
                    try:
                        self.controller.set_mode(mode, source="hotkey")
                    except Exception as exc:  # noqa: BLE001
                        LOG.warning("GPU intensity hotkey %s failed: %s", char, exc)
        except Exception as exc:  # noqa: BLE001
            LOG.warning("GPU intensity hotkey listener stopped: %s", exc)


def round_reward_planck(round_index: int) -> int:
    interval = max(HALVING_INTERVAL_ROUNDS, 1)
    halvings = int(round_index) // interval
    if halvings >= 64:
        return 0
    base = INITIAL_ROUND_REWARD >> halvings
    remainder = int(round_index) % interval
    half = base >> 1
    decay = ((base - half) * remainder) // interval
    return max(0, base - decay)


def estimate_round_reward_btai(round_index: int, role: str) -> float:
    total = round_reward_planck(round_index)
    if role == "validator":
        share = VALIDATOR_REWARD_PERCENT
    elif role == "miner":
        share = MINER_REWARD_PERCENT
    else:
        share = MINER_REWARD_PERCENT + VALIDATOR_REWARD_PERCENT
    return (total * share / 100.0) / UNIT


def ui_accepted(message: str, *args: Any) -> None:
    LOG.log(ACCEPTED_LEVEL, message, *args)


class DashboardLogHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = record.getMessage()
        except Exception:
            message = str(record.msg)
        if DASHBOARD is not None:
            DASHBOARD.add_event(record.levelno, message)
            return
        stream = sys.stderr if record.levelno >= logging.WARNING else sys.stdout
        stream.write(f"{record.levelname}: {message}\n")


class MinerDashboard:
    """T-Rex / Rigel inspired live terminal dashboard."""

    def __init__(self, profile: HardwareProfile, gpu: GpuMonitor) -> None:
        self.profile = profile
        self.gpu = gpu
        self.lock = threading.Lock()
        self.wallet = "-"
        self.role = "Miner"
        self.rpc_url = DEFAULT_URL
        self.rpc_status = "CONNECTING"
        self.sync_status = "Connecting"
        self.peer_count: Optional[int] = None
        self.active_miners: Optional[int] = None
        self.miner_slots = DEFAULT_MINER_SLOTS
        self.round_index = 0
        self.block_number = 0
        self.difficulty = 0
        self.status = "Starting"
        self.tflops = 0.0
        self.it_per_s = 0.0
        self.loss: Optional[float] = None
        self.step = 0
        self.iterations = 0
        self.accepted_rounds = 0
        self.estimated_btai = 0.0
        self.balance_planck: Optional[int] = None
        self.balance_free_planck: Optional[int] = None
        self.balance_reserved_planck: Optional[int] = None
        self.events: deque[tuple[int, str, str]] = deque(maxlen=12)
        self.console = Console(highlight=False, soft_wrap=False) if Console is not None else None
        self.live: Optional[Any] = None
        self._accepted_seen: set[int] = set()
        self.enabled = bool(self.console and self.console.is_terminal and Live is not None)

    def start(self) -> None:
        if not self.enabled or self.console is None or Live is None:
            return
        self.live = Live(
            self,
            console=self.console,
            screen=True,
            refresh_per_second=1,
            transient=False,
            vertical_overflow="visible",
        )
        self.live.start()

    def stop(self) -> None:
        if self.live is not None:
            try:
                self.live.stop()
            except Exception:
                pass
            self.live = None

    def __rich__(self) -> Any:
        return self.render()

    def set_identity(self, wallet: str, role: str, rpc_url: str) -> None:
        with self.lock:
            self.wallet = wallet
            self.role = {"miner": "Miner", "validator": "Validator", "both": "Miner + Validator"}.get(role, role)
            self.rpc_url = rpc_url

    def set_rpc(self, status: str) -> None:
        with self.lock:
            self.rpc_status = status
            if status == "OFFLINE":
                self.sync_status = "Offline"
            elif status == "CONNECTING":
                self.sync_status = "Connecting"

    def set_chain(self, round_index: int, block_number: int, difficulty: Optional[int] = None) -> None:
        with self.lock:
            self.round_index = int(round_index)
            self.block_number = int(block_number)
            if difficulty is not None:
                self.difficulty = int(difficulty)
        if INTENSITY is not None:
            INTENSITY.set_remaining_blocks(remaining_blocks_in_round(block_number))

    def set_network(
        self,
        *,
        rpc_status: str,
        sync_status: str,
        peer_count: Optional[int],
        active_miners: Optional[int],
        miner_slots: int,
        round_index: int,
        block_number: int,
        difficulty: int,
    ) -> None:
        with self.lock:
            self.rpc_status = rpc_status
            self.sync_status = sync_status
            self.peer_count = peer_count
            self.active_miners = active_miners
            self.miner_slots = int(miner_slots) if miner_slots else DEFAULT_MINER_SLOTS
            self.round_index = int(round_index)
            self.block_number = int(block_number)
            self.difficulty = int(difficulty)
        if INTENSITY is not None:
            INTENSITY.set_remaining_blocks(remaining_blocks_in_round(block_number))

    def set_status(self, status: str) -> None:
        with self.lock:
            self.status = status

    def set_balance(
        self,
        *,
        free_planck: int,
        reserved_planck: int,
        total_planck: Optional[int] = None,
    ) -> None:
        free = max(0, int(free_planck))
        reserved = max(0, int(reserved_planck))
        total = free + reserved if total_planck is None else max(0, int(total_planck))
        with self.lock:
            self.balance_free_planck = free
            self.balance_reserved_planck = reserved
            self.balance_planck = total

    def set_training(
        self,
        *,
        step: int,
        iterations: int,
        loss: float,
        it_per_s: float,
        tflops: float,
    ) -> None:
        with self.lock:
            self.step = int(step)
            self.iterations = int(iterations)
            self.loss = float(loss)
            self.it_per_s = float(it_per_s)
            self.tflops = float(tflops)
            self.status = "Training"

    def note_accepted(self, round_index: int, role: str) -> None:
        with self.lock:
            if round_index in self._accepted_seen:
                return
            self._accepted_seen.add(round_index)
            self.accepted_rounds += 1
            self.estimated_btai += estimate_round_reward_btai(round_index, role)

    def add_event(self, level: int, message: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        with self.lock:
            self.events.append((level, stamp, message))
        if not self.enabled:
            color = "white"
            if level >= logging.ERROR:
                color = "red"
            elif level >= logging.WARNING:
                color = "yellow"
            elif level >= ACCEPTED_LEVEL:
                color = "green"
            elif "train" in message.lower() or "step" in message.lower() or "loss" in message.lower():
                color = "cyan"
            if self.console is not None and Text is not None:
                self.console.print(Text(f"{stamp}  {message}", style=color))
            else:
                print(f"{stamp}  {message}")

    def _metric(self, label: str, value: str, style: str = "white") -> Any:
        line = Text()
        line.append(f"{label:<18}", style="dim")
        line.append(value, style=style)
        return line

    def render(self) -> Any:
        gpu = self.gpu.snapshot()
        with self.lock:
            wallet = self.wallet
            role = self.role
            rpc_url = self.rpc_url
            rpc_status = self.rpc_status
            sync_status = self.sync_status
            peer_count = self.peer_count
            active_miners = self.active_miners
            miner_slots = self.miner_slots
            round_index = self.round_index
            block_number = self.block_number
            difficulty = self.difficulty
            status = self.status
            tflops = self.tflops
            it_per_s = self.it_per_s
            loss = self.loss
            accepted = self.accepted_rounds
            balance_planck = self.balance_planck
            balance_free = self.balance_free_planck
            balance_reserved = self.balance_reserved_planck
            events = list(self.events)

        rpc_style = "green" if rpc_status == "ONLINE" else ("yellow" if rpc_status == "CONNECTING" else "red")
        sync_style = "green" if sync_status == "Synced" else ("yellow" if sync_status in {"Syncing", "Connecting"} else "red")
        peers_txt = str(peer_count) if peer_count is not None else "-"
        miners_txt = (
            f"{active_miners} / {miner_slots} slots" if active_miners is not None else f"- / {miner_slots} slots"
        )
        vram = "n/a"
        if gpu.vram_total:
            vram = f"{format_gb(gpu.vram_used)} / {format_gb(gpu.vram_total)} GB"
        temp = f"{gpu.temp_c:.0f} °C" if gpu.temp_c is not None else "n/a"
        power = f"{gpu.power_w:.0f} W" if gpu.power_w is not None else "n/a"
        fan = f"{gpu.fan_pct:.0f} %" if gpu.fan_pct is not None else "n/a"
        loss_txt = f"{loss:.6f}" if loss is not None else "-"
        temp_style = "yellow" if (gpu.temp_c or 0) >= 80 else "white"

        network = Table.grid(padding=(0, 2), expand=True)
        network.add_column(ratio=1)
        network.add_column(ratio=1)
        network.add_row(
            self._metric("Node RPC", rpc_url, rpc_style),
            self._metric("Sync Status", f"{sync_status}  ({rpc_status})", sync_style),
        )
        network.add_row(
            self._metric("Connected Peers", peers_txt, "cyan"),
            self._metric("Active Miners", miners_txt, "cyan"),
        )
        network.add_row(
            self._metric("Current Round", str(round_index), "bold white"),
            self._metric("Current Block", str(block_number), "bold white"),
        )
        network.add_row(
            self._metric("Difficulty", str(difficulty) if difficulty else "-", "cyan"),
            self._metric("Miner Status", status, "cyan"),
        )

        identity = Table.grid(padding=(0, 1), expand=True)
        identity.add_column()
        identity.add_row(self._metric("Wallet", wallet, "bold white"))
        identity.add_row(self._metric("Role", role, "bold cyan"))

        hardware = Table(
            box=box.SIMPLE_HEAD,
            expand=True,
            pad_edge=False,
            show_edge=False,
            header_style="bold cyan",
        )
        hardware.add_column("GPU Device", overflow="ellipsis", no_wrap=True)
        hardware.add_column("VRAM", style="cyan", no_wrap=True)
        hardware.add_column("Tier", style="cyan", no_wrap=True)
        hardware.add_column("Temp", style=temp_style, no_wrap=True)
        hardware.add_column("Power", no_wrap=True)
        hardware.add_column("Fan", no_wrap=True)
        hardware.add_row(
            gpu.name,
            vram,
            tier_label(gpu.tier),
            temp,
            power,
            fan,
        )

        intensity_label = "HIGH"
        hotkey_hint = "CLI --intensity light|medium|high|auto"
        if INTENSITY is not None:
            intensity_label = INTENSITY.dashboard_label()
        try:
            if sys.stdin.isatty():
                hotkey_hint = "[1] Light  [2] Medium  [3] High  [4] Auto"
        except Exception:
            pass
        intensity = Table.grid(padding=(0, 2), expand=True)
        intensity.add_column(ratio=1)
        intensity.add_column(ratio=1)
        intensity.add_row(
            self._metric("Intensity Mode", intensity_label, "bold cyan"),
            self._metric("Live Switch", hotkey_hint, "white"),
        )
        intensity.add_row(
            self._metric("GPU Temp", temp, temp_style),
            self._metric("GPU Power / Fan", f"{power}   {fan}", "white"),
        )

        mining = Table(
            box=box.SIMPLE_HEAD,
            expand=True,
            pad_edge=False,
            show_edge=False,
            header_style="bold cyan",
        )
        mining.add_column("Compute", style="bold cyan")
        mining.add_column("Rate", style="cyan")
        mining.add_column("Training Loss", style="cyan")
        mining.add_column("Accepted Rounds", style="green")
        mining.add_column("On-chain BTAI", style="green")
        if balance_planck is None:
            balance_txt = "querying…"
        else:
            balance_txt = format_btai(balance_planck)
            if balance_free is not None and balance_reserved is not None:
                balance_txt = (
                    f"{balance_txt}  "
                    f"(free {format_btai(balance_free, suffix=False)} + "
                    f"reserved {format_btai(balance_reserved, suffix=False)})"
                )
        mining.add_row(
            f"{tflops:.3f} TFLOPS",
            f"{it_per_s:.2f} it/s",
            loss_txt,
            str(accepted),
            balance_txt,
        )

        log_table = Table.grid(padding=(0, 1))
        log_table.add_column()
        if not events:
            log_table.add_row(Text("Waiting for miner events...", style="dim"))
        for level, stamp, message in events:
            style = "cyan"
            if level >= logging.ERROR:
                style = "red"
            elif level >= logging.WARNING:
                style = "yellow"
            elif level >= ACCEPTED_LEVEL:
                style = "bold green"
            log_table.add_row(Text(f"{stamp}  {message}", style=style))

        body = Group(
            Panel(network, title="Network Status", border_style="cyan", box=box.ROUNDED),
            Panel(
                Group(identity, hardware, intensity, mining),
                title="GPU Telemetry & Mining",
                border_style="magenta",
                box=box.ROUNDED,
            ),
            Panel(log_table, title="Events", border_style="white", box=box.ROUNDED),
        )
        return body


# ---------------------------------------------------------------------------
# Tiny MLP, seeded dataset, Merkle checkpoints, safetensors I/O
# ---------------------------------------------------------------------------

class TinyMLP(nn.Module):
    def __init__(self, input_dim: int, hidden: int, layers: int) -> None:
        super().__init__()
        blocks: list[nn.Module] = [nn.Linear(input_dim, hidden), nn.ReLU()]
        for _ in range(max(0, layers - 1)):
            blocks.extend([nn.Linear(hidden, hidden), nn.ReLU()])
        blocks.append(nn.Linear(hidden, 2))
        self.net = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


TINY_MLP_KEY_RE = re.compile(r"^net\.\d+\.(weight|bias)$")


def is_tiny_mlp_state_dict(state: dict[str, torch.Tensor]) -> bool:
    """True when checkpoint keys match the built-in TinyMLP (`net.0.weight`, ...)."""
    if not state or "net.0.weight" not in state:
        return False
    return all(TINY_MLP_KEY_RE.fullmatch(str(key)) for key in state)


def _tier_projection_scale(tier: str) -> int:
    """Deterministic projection width derived from the round task tier."""
    if tier == "Tier3":
        return 32
    if tier == "Tier2":
        return 16
    return 8


class UniversalSafetensorsModel(nn.Module):
    """Wrap arbitrary floating-point `.safetensors` tensors as a trainable module.

    Hugging Face checkpoints (BERT, GPT-2, RoBERTa, custom graphs) keep their
    original key names. Forward/backward uses seeded projections whose shapes
    follow each tensor, so miners and validators compute the same updates for a
    given CID, round seed, and task tier.
    """

    def __init__(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        seed: bytes,
        tier: str,
    ) -> None:
        super().__init__()
        self.seed = bytes(seed)
        self.tier = tier if tier in TIER_ORDER else "Tier1"
        float_items: list[tuple[str, torch.Tensor]] = []
        buffer_items: list[tuple[str, torch.Tensor]] = []
        for key in sorted(tensors):
            tensor = tensors[key].detach().cpu().contiguous()
            if tensor.is_floating_point():
                float_items.append((str(key), tensor.to(dtype=torch.float32)))
            else:
                buffer_items.append((str(key), tensor))
        if not float_items:
            raise RuntimeError("safetensors checkpoint has no floating-point parameter tensors")
        self.param_names = [key for key, _ in float_items]
        self._params = nn.ParameterList([nn.Parameter(tensor.clone()) for _, tensor in float_items])
        self.buffer_names: list[str] = []
        self._buffer_module_names: list[str] = []
        for index, (key, tensor) in enumerate(buffer_items):
            module_name = f"const_{index}"
            self.register_buffer(module_name, tensor.clone())
            self.buffer_names.append(key)
            self._buffer_module_names.append(module_name)

    def checkpoint_state_dict(self) -> dict[str, torch.Tensor]:
        """Return tensors under the original Hugging Face / checkpoint keys."""
        out: dict[str, torch.Tensor] = {}
        for name, param in zip(self.param_names, self._params):
            out[name] = param.detach()
        for orig, module_name in zip(self.buffer_names, self._buffer_module_names):
            out[orig] = getattr(self, module_name).detach()
        return out

    def _projection_rng(self, name: str) -> np.random.Generator:
        material = self.seed + name.encode("utf-8") + self.tier.encode("utf-8")
        return np.random.default_rng(seed_from_bytes(material) % (2 ** 32))

    def _tensor_from_rng(
        self,
        rng: np.random.Generator,
        shape: tuple[int, ...],
        *,
        device: torch.device,
        dtype: torch.dtype,
        scale: float = 1.0,
    ) -> torch.Tensor:
        values = rng.normal(0.0, scale, size=shape).astype(np.float32)
        return torch.from_numpy(values).to(device=device, dtype=dtype)

    def _param_projection_loss(self, name: str, param: torch.Tensor) -> torch.Tensor:
        rng = self._projection_rng(name)
        scale = _tier_projection_scale(self.tier)
        device = param.device
        dtype = param.dtype
        target_scale = 0.05
        if param.numel() == 0:
            return param.reshape(-1).sum() * 0.0
        if param.ndim == 0:
            probe = self._tensor_from_rng(rng, (), device=device, dtype=dtype)
            pred = torch.tanh(param * probe)
            target = self._tensor_from_rng(rng, (), device=device, dtype=dtype, scale=target_scale)
            return (pred - target).pow(2)
        if param.ndim == 1:
            width = int(param.numel())
            probe = self._tensor_from_rng(rng, (width,), device=device, dtype=dtype)
            pred = torch.tanh(param.reshape(-1) * probe)
            target = self._tensor_from_rng(
                rng, (width,), device=device, dtype=dtype, scale=target_scale
            )
            return torch.mean((pred - target).pow(2))

        cols = max(int(param.shape[-1]), 1)
        rows = max(int(param.numel() // cols), 1)
        matrix = param.reshape(rows, cols)
        batch = max(1, min(scale, rows))
        # Full matmul when the left dimension fits the tier budget; otherwise take
        # a deterministic row slice so large embedding tables still train.
        if rows <= max(scale * 64, 256):
            left = matrix
            inputs = self._tensor_from_rng(rng, (batch, cols), device=device, dtype=dtype)
            pred = torch.tanh(inputs @ left.transpose(0, 1) / float(cols) ** 0.5)
        else:
            row_idx = rng.choice(rows, size=batch, replace=False)
            index = torch.from_numpy(np.asarray(row_idx, dtype=np.int64)).to(device=device)
            index = self._bound_indices(index, rows)
            left = matrix.index_select(0, index)
            inputs = self._tensor_from_rng(rng, (batch, cols), device=device, dtype=dtype)
            pred = torch.tanh(inputs @ left.transpose(0, 1) / float(cols) ** 0.5)
        target = self._tensor_from_rng(
            rng, tuple(pred.shape), device=device, dtype=dtype, scale=target_scale
        )
        return torch.mean((pred - target).pow(2))

    def projection_loss(self) -> torch.Tensor:
        losses = [
            self._param_projection_loss(name, param)
            for name, param in zip(self.param_names, self._params)
        ]
        return torch.stack(losses).mean()

    @staticmethod
    def _bound_indices(index: torch.Tensor, dim_size: int) -> torch.Tensor:
        """Map any integer index into the closed range [0, dim_size - 1]."""
        size = int(dim_size)
        idx = index.to(dtype=torch.long)
        if size <= 0:
            return torch.zeros_like(idx)
        # remainder handles negatives and the off-by-one value `dim_size`.
        wrapped = torch.remainder(idx, size)
        return wrapped.clamp(0, size - 1)

    def _flatten_trainable(self) -> torch.Tensor:
        chunks = [param.reshape(-1) for param in self._params]
        if not chunks:
            device = torch.device("cpu")
            return torch.zeros(1, device=device, dtype=torch.float32)
        return torch.cat(chunks, dim=0)

    def _flat_slice(self, flat: torch.Tensor, start: int, end: int) -> torch.Tensor:
        dim = int(flat.numel())
        if dim <= 0:
            return flat.new_zeros(1)
        lo = max(0, min(int(start), dim))
        hi = max(lo, min(int(end), dim))
        if hi <= lo:
            # Keep a 1-element view so later gathers never see an empty axis.
            safe = self._bound_indices(torch.tensor([lo], device=flat.device), dim)
            return flat.index_select(0, safe)
        return flat[lo:hi]

    def _as_feature_matrix(
        self,
        tensor: torch.Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        values = tensor.to(device=device)
        if values.is_floating_point():
            values = values.to(dtype=dtype)
        else:
            values = values.to(dtype=dtype)
        values = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        if values.ndim == 0:
            values = values.reshape(1, 1)
        elif values.ndim == 1:
            values = values.unsqueeze(-1)
        else:
            values = values.reshape(values.shape[0], -1)
        if values.shape[0] < 1:
            values = values.new_zeros((1, max(int(values.shape[-1]), 1)))
        if values.shape[-1] < 1:
            values = values.new_zeros((int(values.shape[0]), 1))
        return values

    def _match_batch(self, tensor: torch.Tensor, batch: int) -> torch.Tensor:
        batch = max(int(batch), 1)
        if tensor.shape[0] == batch:
            return tensor
        if tensor.shape[0] <= 0:
            return tensor.new_zeros((batch, *tensor.shape[1:]))
        if tensor.shape[0] > batch:
            return tensor[:batch]
        repeats = (batch + int(tensor.shape[0]) - 1) // int(tensor.shape[0])
        return tensor.repeat((repeats,) + (1,) * (tensor.ndim - 1))[:batch]

    def _match_width(self, tensor: torch.Tensor, width: int) -> torch.Tensor:
        width = max(int(width), 1)
        current = int(tensor.shape[-1])
        if current == width:
            return tensor
        if current > width:
            return tensor[..., :width]
        pad = width - current
        return F.pad(tensor, (0, pad))

    def _pooled_weight(self, flat: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        rows = max(int(rows), 1)
        cols = max(int(cols), 1)
        needed = rows * cols
        if int(flat.numel()) <= 0:
            return flat.new_zeros((rows, cols))
        work = flat.reshape(-1)
        if int(work.numel()) < needed:
            repeats = (needed + int(work.numel()) - 1) // int(work.numel())
            work = work.repeat(repeats)
        usable = (int(work.numel()) // needed) * needed
        usable = max(needed, min(usable, int(work.numel())))
        packed = self._flat_slice(work, 0, usable)
        if int(packed.numel()) < needed:
            packed = packed.repeat((needed + int(packed.numel()) - 1) // max(int(packed.numel()), 1))
            packed = self._flat_slice(packed, 0, needed)
        groups = max(int(packed.numel()) // needed, 1)
        packed = self._flat_slice(packed, 0, groups * needed)
        weight = packed.reshape(groups, needed).mean(dim=0)
        return weight.reshape(rows, cols)

    def _dataset_predictions(self, inputs: torch.Tensor) -> torch.Tensor:
        param = self._params[0]
        device = param.device
        dtype = param.dtype
        features = self._as_feature_matrix(inputs, device=device, dtype=dtype)
        batch = int(features.shape[0])
        width = int(features.shape[-1])
        flat = self._flatten_trainable()
        dim = max(int(flat.numel()), 1)
        weight = self._pooled_weight(flat, width, width)
        bias_idx = self._bound_indices(
            torch.arange(width, device=device, dtype=torch.long) + width,
            dim,
        )
        bias = flat.index_select(0, bias_idx)
        scale = float(width) ** 0.5
        pred = torch.tanh(features @ weight / scale + bias)
        # Mix a target-independent residual gathered from the flat parameter
        # vector so every sample still touches a valid parameter slot.
        gather_idx = self._bound_indices(
            torch.arange(batch, device=device, dtype=torch.long) * width,
            dim,
        )
        residual = flat.index_select(0, gather_idx).unsqueeze(-1)
        return pred + 0.01 * torch.tanh(residual)

    def _align_targets(
        self,
        targets: torch.Tensor,
        *,
        batch: int,
        width: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, bool]:
        values = targets.to(device=device)
        # Preserve the original label dtype: integer labels stay classification
        # targets, floating labels stay regression targets even when 1-D.
        classification = not values.is_floating_point()
        if values.ndim == 0:
            values = values.reshape(1)
        if classification:
            labels = values.reshape(-1)
            if labels.numel() < 1:
                labels = torch.zeros(batch, device=device, dtype=torch.long)
            labels = self._match_batch(labels.unsqueeze(-1), batch).reshape(-1)
            labels = self._bound_indices(labels.to(dtype=torch.long), width)
            return labels, True
        matrix = self._as_feature_matrix(values, device=device, dtype=dtype)
        matrix = self._match_batch(matrix, batch)
        matrix = self._match_width(matrix, width)
        return matrix, False

    def dataset_loss(
        self,
        inputs: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        pred = self._dataset_predictions(inputs)
        batch = int(pred.shape[0])
        width = int(pred.shape[-1])
        if targets is None:
            features = self._as_feature_matrix(
                inputs, device=pred.device, dtype=pred.dtype
            )
            features = self._match_batch(features, batch)
            features = self._match_width(features, width)
            data_term = F.mse_loss(pred, torch.tanh(features))
        else:
            aligned, classification = self._align_targets(
                targets,
                batch=batch,
                width=width,
                device=pred.device,
                dtype=pred.dtype,
            )
            if classification:
                data_term = F.cross_entropy(pred, aligned)
            else:
                data_term = F.mse_loss(pred, aligned)
        # Keep the seeded projection term so every checkpoint tensor still trains
        # and miner/validator updates stay comparable when no dataset is passed.
        return data_term + self.projection_loss()

    def forward(
        self,
        x: Optional[torch.Tensor] = None,
        targets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if x is None:
            return self.projection_loss()
        if targets is None and not self.training:
            return self._dataset_predictions(x)
        return self.dataset_loss(x, targets)


def load_state_dict(
    state: dict[str, torch.Tensor],
    *,
    input_dim: int,
    hidden: int,
    layers: int,
    seed: bytes,
    tier: str,
) -> nn.Module:
    """Load TinyMLP when keys match; otherwise wrap any floating-point checkpoint."""
    if is_tiny_mlp_state_dict(state):
        model = TinyMLP(input_dim, hidden, layers)
        model.load_state_dict(state)
        return model
    return UniversalSafetensorsModel(state, seed=seed, tier=tier)


def seed_from_bytes(seed: bytes) -> int:
    return int.from_bytes(blake2_256(seed)[:8], "little") % (2 ** 63 - 1)


def make_dataset(seed: bytes, n: int, input_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed_from_bytes(seed) % (2 ** 32))
    x = rng.normal(0.0, 1.0, size=(n, input_dim)).astype(np.float32)
    # Linear teacher with a light nonlinearity so loss can actually fall.
    weights = rng.normal(0.0, 0.35, size=(input_dim,)).astype(np.float32)
    logits = x @ weights + 0.15 * np.sin(x[:, 0])
    y = (logits > 0).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


def _looks_like_pickle(header: bytes) -> bool:
    if not header:
        return False
    # Safetensors begins with an 8-byte little-endian header length. That length
    # can start with bytes that also appear in protocol-0 pickle (`(`, `c`, ...).
    if _looks_like_safetensors(header):
        return False
    if header.startswith(PICKLE_MAGIC_PREFIXES) or header[:1] == b"\x80":
        return True
    # Protocol 0/1 pickle often starts with these markers.
    return header[:1] in {b"(", b"]", b"}", b"c", b"I"}


def _looks_like_safetensors(header: bytes) -> bool:
    if len(header) < 9:
        return False
    header_len = int.from_bytes(header[:8], "little")
    if header_len <= 1 or header_len > 100_000_000:
        return False
    return header[8:9] == b"{"


def assert_safe_safetensors_bytes(data: bytes, *, name: str = "payload") -> None:
    """Reject pickle, truncated headers, and any non-safetensors payload."""
    if not data:
        raise RuntimeError(f"empty payload rejected: {name}")
    header = data[:16]
    if _looks_like_pickle(header):
        raise RuntimeError(f"rejected pickle/pkl content in {name}")
    if not _looks_like_safetensors(header):
        raise RuntimeError(f"file is not valid safetensors: {name}")
    header_len = int.from_bytes(data[:8], "little")
    if 8 + header_len > len(data):
        raise RuntimeError(f"truncated safetensors payload: {name}")


def assert_parsed_safetensors_bytes(data: bytes, *, name: str = "payload") -> dict[str, torch.Tensor]:
    """Parse a `.safetensors` payload and require at least one non-empty tensor."""
    assert_safe_safetensors_bytes(data, name=name)
    try:
        tensors = load_safetensors_bytes(data)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"safetensors payload failed to parse: {name}") from exc
    if not isinstance(tensors, dict) or not tensors:
        raise RuntimeError(f"safetensors payload has no tensors: {name}")
    nonempty = False
    for key, tensor in tensors.items():
        if not torch.is_tensor(tensor):
            raise RuntimeError(f"safetensors payload has a non-tensor value for {key!r}: {name}")
        if int(tensor.numel()) > 0:
            nonempty = True
    if not nonempty:
        raise RuntimeError(f"safetensors payload has no non-empty tensors: {name}")
    return tensors


def assert_safe_model_path(path: Path, *, must_exist: bool = False) -> None:
    """Allow only `.safetensors`. Reject `.pkl` and other pickle-backed formats."""
    lowered = path.name.lower()
    suffix = path.suffix.lower()
    if suffix in FORBIDDEN_MODEL_SUFFIXES or lowered.endswith(".pkl") or ".pkl." in lowered:
        raise RuntimeError(f"forbidden unsafe model format: {path.name}")
    if suffix != ALLOWED_MODEL_SUFFIX:
        raise RuntimeError(
            f"only .safetensors files are loaded, got: {path.name}"
        )
    if must_exist or path.exists():
        if not path.is_file():
            raise RuntimeError(f"model is not a file: {path}")
        assert_safe_safetensors_bytes(path.read_bytes(), name=path.name)


def atomic_temp_path(path: Path) -> Path:
    """Return a process-unique sibling temp path: `<target>.<pid>.tmp`."""
    dest = Path(path)
    return dest.with_name(f"{dest.name}.{os.getpid()}.tmp")


def atomic_write_bytes(path: Path, payload: bytes) -> Path:
    """Write bytes to a unique temp file and atomically replace the destination.

    Never truncate an existing target in place: another miner.py instance may
    already have that inode mmap-ed through safetensors.
    """
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = atomic_temp_path(dest)
    try:
        tmp_path.write_bytes(payload)
        os.replace(tmp_path, dest)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return dest


def snapshot_model_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Copy trainable weights to CPU so GPU/optimizer state can be released before I/O."""
    if isinstance(model, LoraAdapterModel):
        raw = model.adapter_state_dict()
    elif isinstance(model, UniversalSafetensorsModel):
        raw = model.checkpoint_state_dict()
    else:
        raw = model.state_dict()
    return {key: value.detach().cpu().contiguous() for key, value in raw.items()}


def save_state_dict_safetensors(
    tensors: dict[str, torch.Tensor],
    path: Path,
    metadata: Optional[dict[str, str]] = None,
) -> None:
    assert_safe_model_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {key: value.detach().cpu().contiguous() for key, value in tensors.items()}
    tmp_path = atomic_temp_path(path)
    clean_meta: Optional[dict[str, str]] = None
    if metadata:
        clean_meta = {str(key): str(value) for key, value in metadata.items()}
    try:
        if clean_meta:
            save_file(payload, str(tmp_path), metadata=clean_meta)
        else:
            save_file(payload, str(tmp_path))
        os.replace(tmp_path, path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    assert_safe_model_path(path, must_exist=True)


def save_model_safetensors(model: nn.Module, path: Path) -> None:
    save_state_dict_safetensors(snapshot_model_state_dict(model), path)


def read_safetensors_state(path: Path) -> dict[str, torch.Tensor]:
    assert_safe_model_path(path, must_exist=True)
    try:
        return load_file(str(path), device="cpu")
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"corrupted .safetensors checkpoint: {path.name}") from exc


def load_model_safetensors(model: nn.Module, path: Path) -> None:
    state = read_safetensors_state(path)
    if isinstance(model, UniversalSafetensorsModel):
        expected = set(model.checkpoint_state_dict())
        missing = expected.difference(state)
        if missing:
            raise RuntimeError(f"universal checkpoint missing keys: {sorted(missing)[:8]}")
        with torch.no_grad():
            named = dict(zip(model.param_names, model._params))
            for key, param in named.items():
                if key in state and state[key].shape == param.shape:
                    param.copy_(state[key].to(dtype=param.dtype))
        return
    model.load_state_dict(state)


def _nacl_available() -> bool:
    return PrivateKey is not None and PublicKey is not None and SealedBox is not None


def normalize_x25519_key_hex(value: Any) -> Optional[str]:
    """Return a lowercase 64-char hex X25519 key, or None when the value is unusable."""
    if not isinstance(value, str):
        return None
    text = value.strip().lower()
    if text.startswith("0x"):
        text = text[2:]
    if not X25519_KEY_HEX_RE.fullmatch(text):
        return None
    try:
        raw = bytes.fromhex(text)
    except ValueError:
        return None
    if len(raw) != 32:
        return None
    return text


def generate_submitter_x25519_keypair() -> tuple[str, str]:
    """Create a submitter X25519 keypair as `(private_hex, public_hex)`."""
    if not _nacl_available():
        raise RuntimeError("PyNaCl is required to generate an X25519 submitter keypair")
    secret = PrivateKey.generate()
    return secret.encode().hex(), secret.public_key.encode().hex()


def parse_safetensors_header(data: bytes) -> tuple[dict[str, Any], int]:
    """Parse the safetensors JSON header and return `(header, header_len)`."""
    assert_safe_safetensors_bytes(data, name="safetensors-header")
    header_len = int.from_bytes(data[:8], "little")
    raw = data[8 : 8 + header_len]
    try:
        header = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("safetensors header is not valid JSON") from exc
    if not isinstance(header, dict):
        raise RuntimeError("safetensors header must be a JSON object")
    return header, header_len


def read_safetensors_metadata(data: bytes) -> dict[str, str]:
    """Return string `__metadata__` entries from a `.safetensors` payload."""
    header, _ = parse_safetensors_header(data)
    meta = header.get("__metadata__") or {}
    if not isinstance(meta, dict):
        return {}
    out: dict[str, str] = {}
    for key, value in meta.items():
        if isinstance(key, str) and isinstance(value, str):
            out[key] = value
    return out


def inject_bitai_encrypt_to(data: bytes, pubkey_hex: str) -> bytes:
    """Embed `bitai_encrypt_to` in `__metadata__` while keeping tensor bytes identical."""
    key = normalize_x25519_key_hex(pubkey_hex)
    if key is None:
        raise ValueError("bitai_encrypt_to must be a 64-character hex X25519 public key")
    header, header_len = parse_safetensors_header(data)
    payload = data[8 + header_len :]
    meta = header.get("__metadata__")
    clean_meta: dict[str, str] = {}
    if isinstance(meta, dict):
        for item_key, item_value in meta.items():
            clean_meta[str(item_key)] = str(item_value)
    clean_meta[BITAI_ENCRYPT_TO_META] = key
    header["__metadata__"] = clean_meta
    new_header = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (8 - (len(new_header) % 8)) % 8
    if pad:
        new_header += b" " * pad
    rewritten = len(new_header).to_bytes(8, "little") + new_header + payload
    assert_parsed_safetensors_bytes(rewritten, name="encrypted-metadata-model")
    original_tensors = load_safetensors_bytes(data)
    rewritten_tensors = load_safetensors_bytes(rewritten)
    if set(original_tensors) != set(rewritten_tensors):
        raise RuntimeError("metadata rewrite changed tensor names")
    for name, tensor in original_tensors.items():
        if not torch.equal(tensor, rewritten_tensors[name]):
            raise RuntimeError(f"metadata rewrite changed tensor weights for {name}")
    return rewritten


def read_bitai_encrypt_to(data: bytes) -> Optional[str]:
    """Read a valid submitter X25519 public key from model metadata, else None."""
    try:
        metadata = read_safetensors_metadata(data)
    except (RuntimeError, OSError, ValueError) as exc:
        LOG.warning("cannot read safetensors metadata for private-task encryption: %s", exc)
        return None
    raw = metadata.get(BITAI_ENCRYPT_TO_META)
    if raw is None or str(raw).strip() == "":
        return None
    key = normalize_x25519_key_hex(raw)
    if key is None:
        LOG.warning("ignoring invalid bitai_encrypt_to metadata; publishing open-source weights")
        return None
    return key


def is_encrypted_model_bytes(data: bytes) -> bool:
    return bool(data) and data.startswith(BITAI_ENC_MAGIC)


def encrypt_safetensors_for_submitter(plaintext: bytes, pubkey_hex: str) -> bytes:
    """Seal trained `.safetensors` bytes to the submitter X25519 public key."""
    assert_parsed_safetensors_bytes(plaintext, name="plaintext-trained-model")
    key = normalize_x25519_key_hex(pubkey_hex)
    if key is None:
        raise ValueError("submitter X25519 public key must be 64 hex characters")
    if not _nacl_available():
        raise RuntimeError("PyNaCl is required to encrypt private model outputs")
    sealed = SealedBox(PublicKey(bytes.fromhex(key))).encrypt(plaintext)
    return BITAI_ENC_MAGIC + sealed


def decrypt_safetensors_for_submitter(payload: bytes, private_hex: str) -> bytes:
    """Open a `BITAIENC` artifact with the submitter X25519 private key."""
    if not is_encrypted_model_bytes(payload):
        raise ValueError("encrypted model is missing the BITAIENC header")
    secret_hex = normalize_x25519_key_hex(private_hex)
    if secret_hex is None:
        raise ValueError("submitter X25519 private key must be 64 hex characters")
    if not _nacl_available():
        raise RuntimeError("PyNaCl is required to decrypt private model outputs")
    box = SealedBox(PrivateKey(bytes.fromhex(secret_hex)))
    plaintext = box.decrypt(payload[len(BITAI_ENC_MAGIC) :])
    assert_parsed_safetensors_bytes(plaintext, name="decrypted-trained-model")
    return plaintext


def encryption_target_from_artifact_dir(artifact_dir: Path) -> Optional[str]:
    """Read `bitai_encrypt_to` from the downloaded task input checkpoint."""
    path = Path(artifact_dir) / "task_model.safetensors"
    if not path.is_file():
        return None
    try:
        return read_bitai_encrypt_to(path.read_bytes())
    except OSError as exc:
        LOG.warning("cannot read task model metadata from %s: %s", path, exc)
        return None


def encrypted_output_path(round_index: int, account: str) -> Path:
    safe_account = re.sub(r"[^A-Za-z0-9]", "", account or "") or "unknown"
    return ipfs_cache_dir() / "outputs" / f"round_{int(round_index)}_{safe_account}{BITAI_ENC_SUFFIX}"


def prepare_round_publish_path(
    plaintext_path: Path,
    artifact_dir: Path,
    *,
    round_index: int,
    account: str,
) -> Path:
    """Export trained weights and encrypt them when the input task requested privacy."""
    output_path = export_round_output_safetensors(
        plaintext_path,
        round_index=round_index,
        account=account,
    )
    encrypt_to = encryption_target_from_artifact_dir(artifact_dir)
    if not encrypt_to:
        return output_path
    encrypted = encrypt_safetensors_for_submitter(plaintext_path.read_bytes(), encrypt_to)
    enc_path = encrypted_output_path(round_index, account)
    atomic_write_bytes(enc_path, encrypted)
    LOG.info("encrypted trained weights for the submitter X25519 public key")
    prune_round_outputs()
    return enc_path


def assert_publishable_model_path(path: Path, *, must_exist: bool = False) -> None:
    """Allow plaintext `.safetensors` or `BITAIENC` `.bitai.enc` artifacts."""
    dest = Path(path)
    name = dest.name.lower()
    if name.endswith(BITAI_ENC_SUFFIX):
        if must_exist or dest.exists():
            if not dest.is_file():
                raise RuntimeError(f"model is not a file: {dest}")
            payload = dest.read_bytes()
            if not is_encrypted_model_bytes(payload) or len(payload) <= len(BITAI_ENC_MAGIC):
                raise RuntimeError(f"encrypted artifact is missing the BITAIENC header: {dest.name}")
        return
    assert_safe_model_path(dest, must_exist=must_exist)


def model_cid_from_file(path: Path) -> str:
    """Deterministic public CID derived from the published payload."""
    assert_publishable_model_path(path, must_exist=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return f"bafy{digest[:56]}"


def ipfs_max_bytes() -> int:
    raw = os.environ.get("BITAI_IPFS_MAX_BYTES", "").strip()
    if not raw:
        return DEFAULT_IPFS_MAX_BYTES
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_IPFS_MAX_BYTES
    return max(1, value)


def ipfs_timeout_s() -> float:
    raw = os.environ.get("BITAI_IPFS_TIMEOUT", "").strip()
    if not raw:
        return DEFAULT_IPFS_TIMEOUT_S
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_IPFS_TIMEOUT_S
    return max(0.5, value)


def ipfs_wall_clock_s() -> float:
    """Total wall-clock budget for fetching one CID across every gateway."""
    return float(DEFAULT_IPFS_WALL_CLOCK_S)


def ipfs_offline_mode() -> bool:
    flag = os.environ.get("BITAI_IPFS_OFFLINE", "").strip().lower()
    dev = os.environ.get("BITAI_DEV", "").strip().lower()
    return flag in {"1", "true", "yes"} or dev in {"1", "true", "yes"}


def ipfs_gateways() -> list[str]:
    raw = os.environ.get("BITAI_IPFS_GATEWAYS") or os.environ.get("BITAI_IPFS_GATEWAY") or ""
    if raw.strip():
        return [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]
    gateways = [DEFAULT_IPFS_GATEWAYS[0]]
    if not ipfs_offline_mode():
        gateways.extend(DEFAULT_IPFS_GATEWAYS[1:])
    return gateways


def ipfs_api_url() -> str:
    return (os.environ.get("BITAI_IPFS_API") or DEFAULT_IPFS_API).strip().rstrip("/")


def is_safe_cid(cid: str) -> bool:
    value = (cid or "").strip()
    if not CID_SAFE_RE.fullmatch(value):
        return False
    lowered = value.lower()
    return ".pkl" not in lowered and ".pickle" not in lowered


def is_content_hash_cid(cid: str) -> bool:
    """True for the local deterministic digest used when IPFS publish is unavailable."""
    return bool(CONTENT_HASH_CID_RE.fullmatch((cid or "").strip()))


def is_real_ipfs_cid(cid: str) -> bool:
    """True for a genuine CIDv0 or CIDv1 that public gateways can resolve."""
    value = (cid or "").strip()
    if is_content_hash_cid(value):
        return False
    return bool(CIDV0_RE.fullmatch(value) or CIDV1_RE.fullmatch(value))


def is_downloadable_ipfs_cid(cid: str) -> bool:
    """True when a requester can download a trained `.safetensors` checkpoint."""
    value = (cid or "").strip()
    if not is_real_ipfs_cid(value):
        return False
    if value in FALLBACK_PLACEHOLDER_CIDS:
        return False
    lowered = value.lower()
    return not lowered.startswith(("qmtest", "bafytest"))


def looks_like_hf_locator(cid: str) -> bool:
    """True when a task locator is an hf:// URI or a huggingface.co URL."""
    lowered = (cid or "").strip().lower()
    return lowered.startswith(("hf://", "https://huggingface.co/", "http://huggingface.co/"))


def is_placeholder_cid(cid: str) -> bool:
    """True for local/dev placeholder CIDs that must not be fetched."""
    value = (cid or "").strip()
    if not value:
        return True
    lowered = value.lower()
    if lowered.startswith(("qmtest", "bafytest")):
        return True
    if value in FALLBACK_PLACEHOLDER_CIDS:
        return True
    if looks_like_hf_locator(value):
        return False
    return not is_safe_cid(value)


def artifact_cache_key(locator: str) -> str:
    """Return a filesystem-safe cache key for an IPFS CID or Hugging Face locator."""
    value = (locator or "").strip()
    if is_safe_cid(value):
        return value
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return f"hf{digest[:61]}"


def validate_hf_repo_id(value: Any) -> str:
    """Allow only `org/name` Hugging Face repo ids."""
    text = str(value or "").strip()
    if not text:
        raise RuntimeError("Hugging Face repo id is empty")
    lowered = text.lower()
    if (
        ".." in text
        or text.startswith(("/", "\\", ".", "~"))
        or "\\" in text
        or "://" in text
        or lowered.startswith(("http:", "https:", "file:", "hf:"))
        or text.count("/") != 1
    ):
        raise RuntimeError(f"rejected unsafe Hugging Face repo id: {text}")
    if not HF_REPO_ID_RE.fullmatch(text):
        raise RuntimeError(f"rejected unsafe Hugging Face repo id: {text}")
    org, name = text.split("/", 1)
    if org in {".", ".."} or name in {".", ".."} or ".." in org or ".." in name:
        raise RuntimeError(f"rejected unsafe Hugging Face repo id: {text}")
    return text


def parse_hf_locator(value: str, *, role: str) -> tuple[str, str]:
    """Parse a Hugging Face model or dataset locator into `(repo_id, kind)`.

    `role` is `model` or `dataset`. Dataset locators also accept `org/repo`
    without the `datasets/` prefix. Model locators reject dataset URLs.
    """
    text = (value or "").strip().rstrip("/")
    if not text:
        raise RuntimeError("Hugging Face locator is empty")
    lowered = text.lower()
    remainder = ""
    if lowered.startswith("hf://"):
        remainder = text[5:]
    elif lowered.startswith("https://huggingface.co/"):
        remainder = text[len("https://huggingface.co/") :]
    else:
        raise RuntimeError(f"rejected unsafe Hugging Face locator: {text}")
    remainder = remainder.strip().strip("/")
    if not remainder or "?" in remainder or "#" in remainder or "\\" in remainder or ".." in remainder:
        raise RuntimeError(f"rejected unsafe Hugging Face locator: {text}")
    kind = "model"
    if remainder.lower().startswith("datasets/"):
        kind = "dataset"
        remainder = remainder[len("datasets/") :]
    elif role == "dataset":
        kind = "dataset"
    if role == "model" and kind != "model":
        raise RuntimeError(f"rejected dataset locator for a model CID: {text}")
    if "/" not in remainder:
        raise RuntimeError(f"rejected unsafe Hugging Face locator: {text}")
    repo = validate_hf_repo_id(remainder)
    return repo, kind


def reject_suri_cli_flag(argv: Optional[list[str]] = None) -> None:
    """Refuse `--suri` so wallet secrets never appear in process argv."""
    items = list(sys.argv[1:] if argv is None else argv)
    for item in items:
        token = str(item)
        if token == "--suri" or token.startswith("--suri="):
            raise SystemExit(SURI_CLI_DISABLED_MESSAGE)


def _gateway_timeout(gateway: str, remaining_s: Optional[float] = None) -> tuple[float, float]:
    if "127.0.0.1" in gateway or "localhost" in gateway:
        connect_s, read_s = 1.5, LOCAL_IPFS_TIMEOUT_S
    else:
        timeout = ipfs_timeout_s()
        connect_s, read_s = min(5.0, timeout), timeout
    if remaining_s is not None:
        budget = max(float(remaining_s), 0.1)
        connect_s = min(connect_s, budget)
        read_s = min(read_s, budget)
    return (connect_s, read_s)


def _ipfs_deadline_remaining(deadline: float, cid: str) -> float:
    remaining = float(deadline) - time.monotonic()
    if remaining <= 0:
        raise RuntimeError(
            f"IPFS download for {cid} exceeded {ipfs_wall_clock_s():.0f}s wall-clock deadline"
        )
    return remaining


def ipfs_cache_dir() -> Path:
    override = os.environ.get("BITAI_IPFS_CACHE", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "bitai-ipfs"


def pinata_jwt() -> str:
    return (os.environ.get("PINATA_JWT") or "").strip()


def apply_wallet_env_overrides() -> None:
    """Load optional miner settings such as PINATA_JWT from .wallet.env."""
    path = wallet_env_path()
    if not path.is_file():
        return
    try:
        values = parse_wallet_env(path)
    except OSError:
        return
    jwt = (values.get("PINATA_JWT") or "").strip()
    if jwt and not os.environ.get("PINATA_JWT"):
        os.environ["PINATA_JWT"] = jwt


def trained_output_path(round_index: int, account: str) -> Path:
    safe_account = re.sub(r"[^A-Za-z0-9]", "", account or "") or "unknown"
    return ipfs_cache_dir() / "outputs" / f"round_{int(round_index)}_{safe_account}.safetensors"


def export_round_output_safetensors(model_path: Path, *, round_index: int, account: str) -> Path:
    """Copy trained weights to ~/.cache/bitai-ipfs/outputs/round_<round>_<account>.safetensors."""
    assert_safe_model_path(model_path, must_exist=True)
    dest = trained_output_path(round_index, account)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = model_path.read_bytes()
    assert_safe_safetensors_bytes(payload, name=dest.name)
    atomic_write_bytes(dest, payload)
    assert_safe_model_path(dest, must_exist=True)
    LOG.info("exported trained weights to %s", dest)
    prune_round_outputs()
    return dest


def prune_round_outputs(*, keep: int = OUTPUT_KEEP_COUNT) -> list[Path]:
    """Keep only the newest local output checkpoints under ~/.cache/bitai-ipfs/outputs/."""
    outputs = ipfs_cache_dir() / "outputs"
    if not outputs.is_dir():
        return []
    keep_n = max(0, int(keep))
    files: list[Path] = []
    try:
        candidates = list(outputs.iterdir())
    except OSError as exc:
        LOG.warning("cannot list output checkpoints in %s: %s", outputs, exc)
        return []
    for path in candidates:
        if path.is_file() and OUTPUT_CHECKPOINT_RE.fullmatch(path.name):
            files.append(path)

    def _sort_key(path: Path) -> tuple[float, int, str]:
        try:
            mtime = path.stat().st_mtime
        except OSError:
            mtime = 0.0
        round_index = 0
        parts = path.name.split("_", 2)
        if len(parts) >= 2:
            try:
                round_index = int(parts[1])
            except ValueError:
                round_index = 0
        return (mtime, round_index, path.name)

    files.sort(key=_sort_key, reverse=True)
    removed: list[Path] = []
    for path in files[keep_n:]:
        try:
            path.unlink()
            removed.append(path)
        except OSError as exc:
            LOG.warning("cannot prune old output checkpoint %s: %s", path, exc)
    if removed:
        LOG.info("pruned %s old output checkpoint(s); keeping the %s most recent", len(removed), keep_n)
    return removed


def ipfs_cache_path(cid: str) -> Path:
    return ipfs_cache_dir() / f"{cid}.safetensors"


def ipfs_dataset_cache_path(cid: str) -> Path:
    return ipfs_cache_dir() / f"{cid}.dataset"


def _validate_cached_safetensors(path: Path, *, cid: str, limit: int) -> Optional[bytes]:
    """Return cached bytes only when size and safetensors header checks pass."""
    try:
        if not path.is_file():
            return None
        size = path.stat().st_size
        if size <= 0 or size > limit:
            return None
        data = path.read_bytes()
        if len(data) != size or len(data) > limit:
            return None
        assert_parsed_safetensors_bytes(data, name=f"cache:{cid}")
        return data
    except (OSError, RuntimeError):
        return None


def cacheable_artifact_locator(cid: str) -> Optional[str]:
    """Return a cache key for a safe IPFS CID or a Hugging Face locator."""
    value = (cid or "").strip()
    if is_safe_cid(value) or looks_like_hf_locator(value):
        return artifact_cache_key(value)
    return None


def read_ipfs_cache(cid: str, *, max_bytes: Optional[int] = None) -> Optional[bytes]:
    """Load a previously downloaded CID from disk without any network request."""
    value = (cid or "").strip()
    key = cacheable_artifact_locator(value)
    if key is None:
        return None
    limit = ipfs_max_bytes() if max_bytes is None else max(1, int(max_bytes))
    return _validate_cached_safetensors(ipfs_cache_path(key), cid=value, limit=limit)


def write_ipfs_cache(cid: str, payload: bytes) -> None:
    """Persist a validated safetensors payload under ~/.cache/bitai-ipfs/<cid>.safetensors."""
    value = (cid or "").strip()
    key = cacheable_artifact_locator(value)
    if key is None:
        return
    try:
        assert_parsed_safetensors_bytes(payload, name=f"ipfs:{value}")
    except RuntimeError:
        return
    dest = ipfs_cache_path(key)
    try:
        atomic_write_bytes(dest, payload)
    except OSError as exc:
        LOG.warning("cannot write IPFS cache for %s: %s", value, exc)


def _download_gateway_bytes(
    url: str,
    gateway: str,
    *,
    cid: str,
    limit: int,
    deadline: Optional[float] = None,
) -> bytes:
    headers = {"User-Agent": IPFS_USER_AGENT, "Accept": "application/octet-stream"}
    remaining = None if deadline is None else _ipfs_deadline_remaining(deadline, cid)
    with requests.get(
        url,
        stream=True,
        timeout=_gateway_timeout(gateway, remaining),
        headers=headers,
    ) as response:
        if response.status_code == 429:
            raise RuntimeError(f"{url} returned HTTP 429")
        if response.status_code != 200:
            raise RuntimeError(f"{url} returned HTTP {response.status_code}")
        length_header = response.headers.get("Content-Length")
        if length_header:
            try:
                declared = int(length_header)
            except ValueError:
                declared = -1
            if declared > limit:
                raise RuntimeError(f"IPFS payload for {cid} exceeds {limit} bytes")
        chunks: list[bytes] = []
        total = 0
        for chunk in response.iter_content(chunk_size=IPFS_CHUNK_BYTES):
            if deadline is not None:
                _ipfs_deadline_remaining(deadline, cid)
            if not chunk:
                continue
            total += len(chunk)
            if total > limit:
                raise RuntimeError(f"IPFS payload for {cid} exceeds {limit} bytes")
            chunks.append(chunk)
        if deadline is not None:
            _ipfs_deadline_remaining(deadline, cid)
        return b"".join(chunks)


def fetch_ipfs_bytes(
    cid: str,
    *,
    max_bytes: Optional[int] = None,
    allow_encrypted: bool = False,
) -> bytes:
    """Download a CID from cache or configured IPFS gateways with a hard size cap."""
    value = (cid or "").strip()
    if not is_safe_cid(value):
        raise RuntimeError(f"refusing unsafe IPFS CID: {cid!r}")
    limit = ipfs_max_bytes() if max_bytes is None else max(1, int(max_bytes))
    cached = read_ipfs_cache(value, max_bytes=limit)
    if cached is not None:
        LOG.info("loaded IPFS CID %s from local cache", value)
        return cached
    last_error: Optional[Exception] = None
    deadline = time.monotonic() + ipfs_wall_clock_s()
    for gateway in ipfs_gateways():
        try:
            _ipfs_deadline_remaining(deadline, value)
        except RuntimeError as exc:
            last_error = exc
            break
        url = f"{gateway.rstrip('/')}/{value}"
        attempts = 1 + IPFS_429_RETRIES
        for attempt in range(attempts):
            try:
                payload = _download_gateway_bytes(
                    url, gateway, cid=value, limit=limit, deadline=deadline
                )
                if allow_encrypted and is_encrypted_model_bytes(payload):
                    if len(payload) <= len(BITAI_ENC_MAGIC):
                        raise RuntimeError(f"encrypted IPFS payload for {value} is truncated")
                    return payload
                assert_parsed_safetensors_bytes(payload, name=f"ipfs:{value}")
                write_ipfs_cache(value, payload)
                return payload
            except RuntimeError as exc:
                message = str(exc)
                if "exceeds" in message:
                    raise
                last_error = exc
                if "wall-clock deadline" in message:
                    raise
                if "HTTP 429" in message and attempt + 1 < attempts:
                    delay = IPFS_429_BACKOFF_S * (attempt + 1)
                    remaining = _ipfs_deadline_remaining(deadline, value)
                    if delay >= remaining:
                        raise RuntimeError(
                            f"IPFS download for {value} exceeded {ipfs_wall_clock_s():.0f}s wall-clock deadline"
                        ) from exc
                    LOG.warning(
                        "IPFS gateway rate-limited %s (attempt %s/%s); retrying in %.2fs",
                        url,
                        attempt + 1,
                        attempts,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                break
            except requests.RequestException as exc:
                last_error = exc
                break
    raise RuntimeError(f"cannot fetch IPFS CID {value}: {last_error}")


def download_ipfs_safetensors(cid: str, dest: Path) -> Path:
    """Fetch a CID, reject unsafe bytes, and write a local `.safetensors` file."""
    payload = fetch_ipfs_bytes(cid)
    assert_parsed_safetensors_bytes(payload, name=f"ipfs:{cid}")
    atomic_write_bytes(dest, payload)
    assert_safe_model_path(dest, must_exist=True)
    write_ipfs_cache(cid, payload)
    return dest


def _validate_cached_dataset(path: Path, *, cid: str, limit: int) -> Optional[bytes]:
    try:
        if not path.is_file():
            return None
        size = path.stat().st_size
        if size <= 0 or size > limit:
            return None
        data = path.read_bytes()
        if len(data) != size or len(data) > limit:
            return None
        assert_safe_dataset_bytes(data, name=f"cache:{cid}")
        return data
    except (OSError, RuntimeError):
        return None


def read_ipfs_dataset_cache(cid: str, *, max_bytes: Optional[int] = None) -> Optional[bytes]:
    value = (cid or "").strip()
    key = cacheable_artifact_locator(value)
    if key is None:
        return None
    limit = ipfs_max_bytes() if max_bytes is None else max(1, int(max_bytes))
    cached = _validate_cached_dataset(ipfs_dataset_cache_path(key), cid=value, limit=limit)
    if cached is not None:
        return cached
    return _validate_cached_dataset(ipfs_cache_path(key), cid=value, limit=limit)


def write_ipfs_dataset_cache(cid: str, payload: bytes) -> None:
    value = (cid or "").strip()
    key = cacheable_artifact_locator(value)
    if key is None:
        return
    try:
        fmt = assert_safe_dataset_bytes(payload, name=f"ipfs:{value}")
    except RuntimeError:
        return
    dest = ipfs_cache_path(key) if fmt == "safetensors" else ipfs_dataset_cache_path(key)
    try:
        atomic_write_bytes(dest, payload)
    except OSError as exc:
        LOG.warning("cannot write IPFS dataset cache for %s: %s", value, exc)


def fetch_ipfs_dataset_bytes(cid: str, *, max_bytes: Optional[int] = None) -> bytes:
    """Download a dataset CID, accepting safetensors, parquet, jsonl, csv, and txt."""
    value = (cid or "").strip()
    if not is_safe_cid(value):
        raise RuntimeError(f"refusing unsafe IPFS CID: {cid!r}")
    limit = ipfs_max_bytes() if max_bytes is None else max(1, int(max_bytes))
    cached = read_ipfs_dataset_cache(value, max_bytes=limit)
    if cached is not None:
        LOG.info("loaded IPFS dataset CID %s from local cache", value)
        return cached
    last_error: Optional[Exception] = None
    deadline = time.monotonic() + ipfs_wall_clock_s()
    for gateway in ipfs_gateways():
        try:
            _ipfs_deadline_remaining(deadline, value)
        except RuntimeError as exc:
            last_error = exc
            break
        url = f"{gateway.rstrip('/')}/{value}"
        attempts = 1 + IPFS_429_RETRIES
        for attempt in range(attempts):
            try:
                payload = _download_gateway_bytes(
                    url, gateway, cid=value, limit=limit, deadline=deadline
                )
                assert_safe_dataset_bytes(payload, name=f"ipfs:{value}")
                write_ipfs_dataset_cache(value, payload)
                return payload
            except RuntimeError as exc:
                message = str(exc)
                if "exceeds" in message:
                    raise
                last_error = exc
                if "wall-clock deadline" in message:
                    raise
                if "HTTP 429" in message and attempt + 1 < attempts:
                    delay = IPFS_429_BACKOFF_S * (attempt + 1)
                    remaining = _ipfs_deadline_remaining(deadline, value)
                    if delay >= remaining:
                        raise RuntimeError(
                            f"IPFS download for {value} exceeded {ipfs_wall_clock_s():.0f}s wall-clock deadline"
                        ) from exc
                    LOG.warning(
                        "IPFS gateway rate-limited %s (attempt %s/%s); retrying in %.2fs",
                        url,
                        attempt + 1,
                        attempts,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                break
            except requests.RequestException as exc:
                last_error = exc
                break
    raise RuntimeError(f"cannot fetch IPFS CID {value}: {last_error}")


def download_ipfs_dataset(cid: str, artifact_dir: Path) -> tuple[Path, bytes, str]:
    payload = fetch_ipfs_dataset_bytes(cid)
    fmt = assert_safe_dataset_bytes(payload, name=f"ipfs:{cid}")
    suffix = {
        "safetensors": ".safetensors",
        "parquet": ".parquet",
        "jsonl": ".jsonl",
        "json": ".json",
        "csv": ".csv",
        "txt": ".txt",
    }.get(fmt, ".txt")
    dest = Path(artifact_dir) / f"task_data{suffix}"
    atomic_write_bytes(dest, payload)
    assert_safe_dataset_path(dest, must_exist=True)
    write_ipfs_dataset_cache(cid, payload)
    return dest, payload, fmt


def hf_offline_mode() -> bool:
    if os.environ.get("BITAI_HF_OFFLINE", "").strip() == "1":
        return True
    return bool(os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("BITAI_HF_ALLOW_DOWNLOAD", "").strip() != "1")


def _hf_host_allowed(host: str) -> bool:
    lowered = (host or "").strip().lower().rstrip(".")
    if lowered in {"huggingface.co", "www.huggingface.co"}:
        return True
    return any(lowered.endswith(suffix) for suffix in HF_ALLOWED_HOST_SUFFIXES)


def _assert_hf_response_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not _hf_host_allowed(parsed.hostname or ""):
        raise RuntimeError(f"refusing Hugging Face redirect to {url}")


def _hf_headers() -> dict[str, str]:
    return {"User-Agent": IPFS_USER_AGENT, "Accept": "application/json, application/octet-stream"}


def list_hf_repo_files(repo_id: str, *, dataset: bool) -> list[str]:
    """List files in a Hugging Face repo. Never enables remote code execution."""
    repo = validate_hf_repo_id(repo_id)
    if hf_offline_mode():
        raise RuntimeError(f"Hugging Face download disabled for {repo}")
    kind = "datasets" if dataset else "models"
    url = f"https://huggingface.co/api/{kind}/{repo}"
    try:
        response = requests.get(url, timeout=ipfs_timeout_s(), headers=_hf_headers(), allow_redirects=True)
    except requests.RequestException as exc:
        raise RuntimeError(f"cannot list Hugging Face repo {repo}: {exc}") from exc
    _assert_hf_response_url(str(response.url))
    if response.status_code != 200:
        raise RuntimeError(f"Hugging Face repo {repo} returned HTTP {response.status_code}")
    try:
        payload = response.json()
    except ValueError as exc:
        raise RuntimeError(f"Hugging Face repo {repo} returned invalid JSON") from exc
    siblings = payload.get("siblings") if isinstance(payload, dict) else None
    if not isinstance(siblings, list):
        raise RuntimeError(f"Hugging Face repo {repo} did not list files")
    files: list[str] = []
    for item in siblings:
        if not isinstance(item, dict):
            continue
        name = str(item.get("rfilename") or "").strip().replace("\\", "/")
        if not name or name.startswith("/") or ".." in name.split("/"):
            continue
        files.append(name)
    return files


def _hf_resolve_url(repo_id: str, filename: str, *, dataset: bool) -> str:
    repo = validate_hf_repo_id(repo_id)
    name = str(filename or "").strip().replace("\\", "/")
    if not name or name.startswith("/") or ".." in name.split("/"):
        raise RuntimeError(f"rejected unsafe Hugging Face filename: {filename}")
    prefix = f"https://huggingface.co/datasets/{repo}" if dataset else f"https://huggingface.co/{repo}"
    return f"{prefix}/resolve/main/{name}"


def download_hf_file_bytes(repo_id: str, filename: str, *, dataset: bool, max_bytes: Optional[int] = None) -> bytes:
    """Download one Hugging Face file over HTTPS with a hard size cap."""
    if hf_offline_mode():
        raise RuntimeError(f"Hugging Face download disabled for {repo_id}/{filename}")
    limit = ipfs_max_bytes() if max_bytes is None else max(1, int(max_bytes))
    url = _hf_resolve_url(repo_id, filename, dataset=dataset)
    try:
        with requests.get(
            url,
            stream=True,
            timeout=ipfs_timeout_s(),
            headers=_hf_headers(),
            allow_redirects=True,
        ) as response:
            _assert_hf_response_url(str(response.url))
            if response.status_code != 200:
                raise RuntimeError(f"{url} returned HTTP {response.status_code}")
            length_header = response.headers.get("Content-Length")
            if length_header:
                try:
                    declared = int(length_header)
                except ValueError:
                    declared = -1
                if declared > limit:
                    raise RuntimeError(f"Hugging Face payload for {repo_id}/{filename} exceeds {limit} bytes")
            chunks: list[bytes] = []
            total = 0
            for chunk in response.iter_content(chunk_size=IPFS_CHUNK_BYTES):
                if not chunk:
                    continue
                total += len(chunk)
                if total > limit:
                    raise RuntimeError(f"Hugging Face payload for {repo_id}/{filename} exceeds {limit} bytes")
                chunks.append(chunk)
            return b"".join(chunks)
    except requests.RequestException as exc:
        raise RuntimeError(f"cannot fetch Hugging Face file {repo_id}/{filename}: {exc}") from exc


def estimate_hf_file_bytes(repo_id: str, filename: str, *, dataset: bool) -> Optional[int]:
    if hf_offline_mode():
        return None
    url = _hf_resolve_url(repo_id, filename, dataset=dataset)
    try:
        response = requests.head(url, timeout=8.0, headers=_hf_headers(), allow_redirects=True)
    except requests.RequestException:
        return None
    try:
        _assert_hf_response_url(str(response.url))
    except RuntimeError:
        return None
    if response.status_code != 200:
        return None
    length_header = response.headers.get("Content-Length")
    if not length_header:
        return None
    try:
        size = int(length_header)
    except ValueError:
        return None
    return size if size > 0 else None


def select_hf_model_files(files: list[str]) -> list[str]:
    """Pick safetensors weights only. `.bin` / pickle files are never selected."""
    lowered = {name.lower(): name for name in files}
    for candidate in HF_SAFETENSORS_CANDIDATES:
        if candidate in lowered:
            return [lowered[candidate]]
    safetensors = sorted(
        name for name in files if name.lower().endswith(".safetensors") and not name.lower().endswith(".bin")
    )
    shards = [
        name
        for name in safetensors
        if re.search(r"-\d{5}-of-\d{5}\.safetensors$", name.lower())
    ]
    if shards:
        return shards
    if len(safetensors) == 1:
        return safetensors
    if safetensors:
        return [safetensors[0]]
    raise RuntimeError("Hugging Face model repo has no .safetensors weights")


def select_hf_dataset_files(files: list[str]) -> list[str]:
    """Pick safe dataset files. Pickle and `.bin` payloads are never selected."""
    safe = [
        name
        for name in files
        if name.lower().endswith(HF_DATASET_SUFFIXES)
        and not name.lower().endswith((".pkl", ".pickle", ".bin", ".pt", ".pth"))
    ]
    lowered = {name.lower(): name for name in safe}
    for candidate in HF_DATASET_FILE_CANDIDATES:
        if candidate in lowered:
            chosen = lowered[candidate]
            if chosen.lower().endswith(".parquet"):
                shards = sorted(name for name in safe if name.lower().endswith(".parquet"))
                return shards or [chosen]
            return [chosen]
    for suffix in HF_DATASET_SUFFIXES:
        matches = sorted(name for name in safe if name.lower().endswith(suffix))
        if matches:
            return matches
    raise RuntimeError("Hugging Face dataset repo has no safe .parquet/.jsonl/.csv/.txt/.safetensors files")


def merge_safetensors_payloads(payloads: list[bytes]) -> bytes:
    if not payloads:
        raise RuntimeError("no safetensors payloads to merge")
    if len(payloads) == 1:
        assert_parsed_safetensors_bytes(payloads[0], name="hf-model")
        return payloads[0]
    merged: dict[str, torch.Tensor] = {}
    metadata: dict[str, str] = {}
    for index, payload in enumerate(payloads):
        assert_parsed_safetensors_bytes(payload, name=f"hf-model-shard-{index}")
        merged.update(load_safetensors_bytes(payload))
        shard_meta = read_safetensors_metadata(payload)
        if shard_meta:
            metadata.update(shard_meta)
    combined = save_safetensors_bytes(merged, metadata=metadata or None)
    assert_parsed_safetensors_bytes(combined, name="hf-model-merged")
    return combined


def concat_parquet_payloads(payloads: list[bytes]) -> bytes:
    require_pyarrow()
    if not payloads:
        raise RuntimeError("no parquet payloads to merge")
    if len(payloads) == 1:
        return payloads[0]
    tables = [pq.read_table(io.BytesIO(payload)) for payload in payloads]
    merged = pa.concat_tables(tables)
    sink = io.BytesIO()
    pq.write_table(merged, sink)
    return sink.getvalue()


def ensure_hf_model_vram_budget(
    *,
    locator: str,
    profile: Optional[HardwareProfile],
    weight_bytes: Optional[int],
) -> None:
    """Skip oversized Hugging Face model locators before they are loaded into GPU memory."""
    if profile is None:
        return
    available = available_training_memory_bytes(profile)
    if available is None:
        return
    size = int(weight_bytes or 0)
    if size <= 0:
        size = 1
    required = size * VRAM_TRAINING_COPIES
    usable = int(available * (1.0 - VRAM_SAFETY_MARGIN))
    if required > usable:
        message = (
            f"Hugging Face model {locator} needs about {required} bytes, "
            f"exceeding available GPU memory {available} bytes; skipping round"
        )
        _warn_vram_skip(message)
        raise RuntimeError(message)


def fetch_hf_model_bytes(locator: str, *, profile: Optional[HardwareProfile] = None) -> bytes:
    """Download safetensors weights for a Hugging Face model locator."""
    repo, kind = parse_hf_locator(locator, role="model")
    if kind != "model":
        raise RuntimeError(f"rejected dataset locator for a model CID: {locator}")
    cached = read_ipfs_cache(locator)
    if cached is not None:
        LOG.info("loaded Hugging Face model %s from local cache", locator)
        return cached
    files = select_hf_model_files(list_hf_repo_files(repo, dataset=False))
    estimated = 0
    for filename in files:
        size = estimate_hf_file_bytes(repo, filename, dataset=False)
        if size:
            estimated += size
    ensure_hf_model_vram_budget(locator=locator, profile=profile, weight_bytes=estimated or None)
    payloads = [download_hf_file_bytes(repo, filename, dataset=False) for filename in files]
    payload = merge_safetensors_payloads(payloads)
    write_ipfs_cache(locator, payload)
    return payload


def fetch_hf_dataset_bytes(locator: str) -> bytes:
    """Download a safe dataset payload for a Hugging Face dataset locator."""
    repo, kind = parse_hf_locator(locator, role="dataset")
    cached = read_ipfs_dataset_cache(locator)
    if cached is not None:
        LOG.info("loaded Hugging Face dataset %s from local cache", locator)
        return cached
    files = select_hf_dataset_files(list_hf_repo_files(repo, dataset=(kind == "dataset")))
    payloads = [download_hf_file_bytes(repo, filename, dataset=(kind == "dataset")) for filename in files]
    if all(name.lower().endswith(".parquet") for name in files):
        payload = concat_parquet_payloads(payloads)
        name = "dataset.parquet"
    elif len(payloads) == 1:
        payload = payloads[0]
        name = files[0]
    else:
        raise RuntimeError(f"Hugging Face dataset {locator} has multiple non-parquet files")
    assert_safe_dataset_bytes(payload, name=name)
    write_ipfs_dataset_cache(locator, payload)
    return payload


def download_task_model_safetensors(
    cid: str,
    dest: Path,
    *,
    profile: Optional[HardwareProfile] = None,
) -> Path:
    """Fetch a model CID or Hugging Face locator and write a local `.safetensors` file."""
    value = (cid or "").strip()
    if looks_like_hf_locator(value):
        payload = fetch_hf_model_bytes(value, profile=profile)
        assert_parsed_safetensors_bytes(payload, name=f"hf:{value}")
        atomic_write_bytes(dest, payload)
        assert_safe_model_path(dest, must_exist=True)
        write_ipfs_cache(value, payload)
        return dest
    return download_ipfs_safetensors(value, dest)


def download_task_dataset(cid: str, artifact_dir: Path) -> tuple[Path, bytes, str]:
    """Fetch a dataset CID or Hugging Face locator into the round artifact directory."""
    value = (cid or "").strip()
    if looks_like_hf_locator(value):
        payload = fetch_hf_dataset_bytes(value)
        fmt = assert_safe_dataset_bytes(payload, name=f"hf:{value}")
        suffix = {
            "safetensors": ".safetensors",
            "parquet": ".parquet",
            "jsonl": ".jsonl",
            "json": ".json",
            "csv": ".csv",
            "txt": ".txt",
        }.get(fmt, ".txt")
        dest = Path(artifact_dir) / f"task_data{suffix}"
        atomic_write_bytes(dest, payload)
        assert_safe_dataset_path(dest, must_exist=True)
        write_ipfs_dataset_cache(value, payload)
        return dest, payload, fmt
    return download_ipfs_dataset(value, artifact_dir)


def load_dataset_safetensors(
    path: Path,
    *,
    preserve_label_dtype: bool = True,
    require_feature_matrix: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert_safe_model_path(path, must_exist=True)
    tensors = load_file(str(path), device="cpu")
    features = next((tensors[key] for key in DATASET_FEATURE_KEYS if key in tensors), None)
    labels = next((tensors[key] for key in DATASET_LABEL_KEYS if key in tensors), None)
    if features is None or labels is None:
        raise RuntimeError(
            "dataset .safetensors must contain feature tensors "
            f"{DATASET_FEATURE_KEYS} and label tensors {DATASET_LABEL_KEYS}"
        )
    if require_feature_matrix and features.ndim != 2:
        raise RuntimeError("dataset features must be a 2-D tensor")
    if features.ndim == 0:
        raise RuntimeError("dataset features must include a batch dimension")
    if preserve_label_dtype:
        labels = labels.contiguous()
        label_n = int(labels.shape[0]) if labels.ndim >= 1 else 1
    else:
        labels = labels.reshape(-1).to(dtype=torch.int64).contiguous()
        label_n = int(labels.size(0))
    feature_n = int(features.shape[0]) if features.ndim >= 1 else 1
    if feature_n != label_n or feature_n < 1:
        raise RuntimeError("dataset feature/label length mismatch")
    features = features.to(dtype=torch.float32)
    return features.contiguous(), labels


def _payload_suffix(name: str) -> str:
    return Path(str(name or "")).suffix.lower()


def _looks_like_parquet(data: bytes, *, name: str = "") -> bool:
    if data.startswith(PARQUET_MAGIC):
        return True
    return _payload_suffix(name) == ".parquet"


def _decode_dataset_text(data: bytes, *, name: str) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RuntimeError(f"dataset payload is not valid UTF-8 text: {name}") from exc


def assert_safe_dataset_bytes(data: bytes, *, name: str = "dataset") -> str:
    """Return the detected dataset format after rejecting pickle and unsafe suffixes."""
    if not data:
        raise RuntimeError(f"empty dataset payload rejected: {name}")
    suffix = _payload_suffix(name)
    lowered = Path(str(name or "dataset")).name.lower()
    if suffix in FORBIDDEN_DATASET_SUFFIXES or lowered.endswith(".pkl") or ".pkl." in lowered:
        raise RuntimeError(f"forbidden unsafe dataset format: {name}")
    header = data[:16]
    if _looks_like_parquet(data, name=name):
        if not data.startswith(PARQUET_MAGIC):
            raise RuntimeError(f"file is not valid Apache Parquet: {name}")
        return "parquet"
    if _looks_like_safetensors(header):
        assert_safe_safetensors_bytes(data, name=name)
        return "safetensors"
    if data.startswith(PICKLE_MAGIC_PREFIXES) or header[:1] == b"\x80":
        raise RuntimeError(f"rejected pickle/pkl content in dataset {name}")
    if suffix in {".jsonl", ".json"}:
        return "jsonl" if suffix == ".jsonl" else "json"
    if suffix == ".csv":
        return "csv"
    if suffix == ".txt":
        return "txt"
    text = data.lstrip()[:1]
    if text in {b"{", b"["}:
        return "jsonl"
    if suffix and suffix not in ALLOWED_DATASET_SUFFIXES:
        raise RuntimeError(
            "only .safetensors, .parquet, .jsonl, .txt, and .csv datasets are loaded, "
            f"got: {name}"
        )
    return "txt"


def assert_safe_dataset_path(path: Path, *, must_exist: bool = False) -> str:
    """Allow safe dataset suffixes and reject pickle-backed `.pt` / `.pkl` / `.bin` files."""
    dest = Path(path)
    suffix = dest.suffix.lower()
    lowered = dest.name.lower()
    if suffix in FORBIDDEN_DATASET_SUFFIXES or lowered.endswith(".pkl") or ".pkl." in lowered:
        raise RuntimeError(f"forbidden unsafe dataset format: {dest.name}")
    if suffix and suffix not in ALLOWED_DATASET_SUFFIXES:
        raise RuntimeError(
            "only .safetensors, .parquet, .jsonl, .txt, and .csv datasets are loaded, "
            f"got: {dest.name}"
        )
    if must_exist or dest.exists():
        if not dest.is_file():
            raise RuntimeError(f"dataset is not a file: {dest}")
        return assert_safe_dataset_bytes(dest.read_bytes(), name=dest.name)
    if suffix == ".parquet":
        return "parquet"
    if suffix == ".safetensors":
        return "safetensors"
    if suffix in {".jsonl", ".json"}:
        return "jsonl" if suffix == ".jsonl" else "json"
    if suffix == ".csv":
        return "csv"
    return "txt"


def require_pyarrow() -> None:
    if pq is None or pa is None:
        LOG.error(
            "pyarrow is required to load Apache Parquet datasets. "
            "Install miner-client/requirements.txt (pip install pyarrow)."
        )
        raise RuntimeError("pyarrow is required for .parquet datasets")


def _stringify_dataset_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip()
    if isinstance(value, (list, tuple)):
        return " ".join(_stringify_dataset_value(item) for item in value if item is not None).strip()
    return str(value).strip()


def extract_training_sample_from_mapping(row: dict[str, Any]) -> Optional[str]:
    """Build one training string from standard Hugging Face dataset columns."""
    if not isinstance(row, dict):
        text = _stringify_dataset_value(row)
        return text or None
    lowered = {str(key).strip().lower(): value for key, value in row.items()}
    text = _stringify_dataset_value(lowered.get(HF_TEXT_COLUMN))
    if text:
        return text
    prompt = _stringify_dataset_value(lowered.get(HF_PROMPT_COMPLETION_COLUMNS[0]))
    completion = _stringify_dataset_value(lowered.get(HF_PROMPT_COMPLETION_COLUMNS[1]))
    if prompt or completion:
        return f"{prompt}\n{completion}".strip()
    instruction = _stringify_dataset_value(lowered.get(HF_INSTRUCTION_OUTPUT_COLUMNS[0]))
    output = _stringify_dataset_value(lowered.get(HF_INSTRUCTION_OUTPUT_COLUMNS[1]))
    if instruction and output:
        return f"{instruction}\n{output}".strip()
    source = _stringify_dataset_value(lowered.get(HF_INPUT_OUTPUT_COLUMNS[0]))
    if source and output:
        return f"{source}\n{output}".strip()
    if instruction:
        return instruction
    if source:
        return source
    if output:
        return output
    return None


def sort_training_samples(samples: Iterable[str]) -> list[str]:
    """Return samples in deterministic sorted order for miner/validator parity."""
    cleaned = [str(item).strip() for item in samples if str(item).strip()]
    return sorted(cleaned)


def load_parquet_training_samples(source: Path | bytes, *, name: str = "dataset.parquet") -> list[str]:
    """Read a Parquet dataset with pyarrow and extract deterministic HF text samples."""
    require_pyarrow()
    if isinstance(source, (bytes, bytearray)):
        payload = bytes(source)
        assert_safe_dataset_bytes(payload, name=name)
        table = pq.read_table(io.BytesIO(payload))
    else:
        path = Path(source)
        assert_safe_dataset_path(path, must_exist=True)
        table = pq.read_table(str(path))
    rows = table.to_pylist()
    samples: list[str] = []
    for row in rows:
        sample = extract_training_sample_from_mapping(row if isinstance(row, dict) else {"text": row})
        if sample:
            samples.append(sample)
    ordered = sort_training_samples(samples)
    if not ordered:
        raise RuntimeError(
            "parquet dataset has no usable Hugging Face text columns "
            "(text, prompt+completion, instruction+output, or input+output)"
        )
    LOG.info("loaded %s parquet training samples from %s", len(ordered), name)
    return ordered


def _json_objects_from_text(text: str, *, jsonl: bool) -> list[Any]:
    stripped = text.strip()
    if not stripped:
        return []
    if not jsonl:
        parsed = json.loads(stripped)
        if isinstance(parsed, list):
            return parsed
        return [parsed]
    objects: list[Any] = []
    for line in stripped.splitlines():
        item = line.strip()
        if not item:
            continue
        objects.append(json.loads(item))
    return objects


def load_text_training_samples(data: bytes, *, fmt: str, name: str) -> list[str]:
    text = _decode_dataset_text(data, name=name)
    samples: list[str] = []
    if fmt in {"jsonl", "json"}:
        for item in _json_objects_from_text(text, jsonl=(fmt == "jsonl" or "\n" in text.strip())):
            if isinstance(item, dict):
                sample = extract_training_sample_from_mapping(item)
            else:
                sample = _stringify_dataset_value(item)
            if sample:
                samples.append(sample)
    elif fmt == "csv":
        reader = csv.DictReader(io.StringIO(text))
        if reader.fieldnames:
            for row in reader:
                sample = extract_training_sample_from_mapping(dict(row))
                if sample:
                    samples.append(sample)
        else:
            for line in text.splitlines():
                value = line.strip()
                if value:
                    samples.append(value)
    else:
        for line in text.splitlines():
            value = line.strip()
            if value:
                samples.append(value)
    ordered = sort_training_samples(samples)
    if not ordered:
        raise RuntimeError(f"{fmt} dataset has no usable training samples: {name}")
    return ordered


def load_training_samples_from_bytes(data: bytes, *, name: str = "dataset") -> list[str]:
    fmt = assert_safe_dataset_bytes(data, name=name)
    if fmt == "parquet":
        return load_parquet_training_samples(data, name=name)
    if fmt == "safetensors":
        raise RuntimeError(f"safetensors datasets use tensor loading, not text samples: {name}")
    return load_text_training_samples(data, fmt=fmt, name=name)


def _hash_feature_vector(text: str, *, dim: int, seed: bytes) -> np.ndarray:
    width = max(int(dim), 1)
    values = np.zeros(width, dtype=np.float32)
    material = seed + text.encode("utf-8")
    digest = hashlib.blake2b(material, digest_size=64).digest()
    for index in range(width):
        start = (index * 4) % max(len(digest) - 3, 1)
        chunk = digest[start : start + 4]
        if len(chunk) < 4:
            chunk = hashlib.blake2b(material + bytes([index]), digest_size=4).digest()
        raw = int.from_bytes(chunk, "little")
        values[index] = ((raw % 20001) / 10000.0) - 1.0
        digest = hashlib.blake2b(digest + bytes([index]), digest_size=64).digest()
    return values


def text_samples_to_feature_tensors(
    samples: list[str],
    *,
    feature_dim: int,
    seed: bytes,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not samples:
        raise RuntimeError("text dataset produced no training samples")
    dim = max(int(feature_dim), 1)
    features = np.stack([_hash_feature_vector(sample, dim=dim, seed=seed) for sample in samples], axis=0)
    labels = np.asarray(
        [int(hashlib.blake2b(seed + sample.encode("utf-8"), digest_size=8).digest()[0] % 2) for sample in samples],
        dtype=np.int64,
    )
    return torch.from_numpy(features).contiguous(), torch.from_numpy(labels).contiguous()


def _hash_token_ids(text: str, *, seed: bytes, vocab: int, length: int) -> list[int]:
    size = max(int(length), 2)
    modulus = max(int(vocab), 2)
    ids: list[int] = []
    digest = hashlib.blake2b(seed + text.encode("utf-8"), digest_size=64).digest()
    while len(ids) < size:
        for offset in range(0, len(digest), 2):
            if len(ids) >= size:
                break
            ids.append(int.from_bytes(digest[offset : offset + 2], "little") % modulus)
        digest = hashlib.blake2b(digest + text.encode("utf-8"), digest_size=64).digest()
    return ids


def text_samples_to_lora_tensors(
    samples: list[str],
    *,
    seed: bytes,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not samples:
        raise RuntimeError("LoRA text dataset produced no training samples")
    rows = [_hash_token_ids(sample, seed=seed, vocab=LORA_TOKEN_VOCAB, length=LORA_TOKEN_LENGTH) for sample in samples]
    tokens = torch.tensor(rows, dtype=torch.int64)
    return tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()


def load_dataset_from_bytes(
    data: bytes,
    *,
    name: str = "dataset",
    seed: bytes = b"\x00" * 32,
    feature_dim: int = TEXT_DATASET_FEATURE_DIM,
    preserve_label_dtype: bool = True,
    require_feature_matrix: bool = True,
    for_lora: bool = False,
    artifact_dir: Optional[Path] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load tensors from safetensors or hashed/tokenized samples from text datasets."""
    fmt = assert_safe_dataset_bytes(data, name=name)
    if fmt == "safetensors":
        dest_dir = Path(artifact_dir) if artifact_dir is not None else ARTIFACT_ROOT
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / "task_data.safetensors"
        atomic_write_bytes(dest, data)
        return load_dataset_safetensors(
            dest,
            preserve_label_dtype=preserve_label_dtype,
            require_feature_matrix=require_feature_matrix,
        )
    samples = load_training_samples_from_bytes(data, name=name)
    if for_lora:
        return text_samples_to_lora_tensors(samples, seed=seed)
    return text_samples_to_feature_tensors(samples, feature_dim=feature_dim, seed=seed)


def validate_lora_base_model(value: Any) -> str:
    """Allow only `org/name` Hugging Face repo ids. Reject paths, URLs, and `..`."""
    text = str(value or "").strip()
    if not text:
        raise RuntimeError("LoRA base_model is empty")
    lowered = text.lower()
    if (
        ".." in text
        or text.startswith(("/", "\\", ".", "~"))
        or "\\" in text
        or "://" in text
        or lowered.startswith(("http:", "https:", "file:", "hf:"))
        or text.count("/") != 1
    ):
        raise RuntimeError(f"rejected unsafe LoRA base_model: {text}")
    if not HF_REPO_ID_RE.fullmatch(text):
        raise RuntimeError(f"rejected unsafe LoRA base_model: {text}")
    org, name = text.split("/", 1)
    if org in {".", ".."} or name in {".", ".."} or ".." in org or ".." in name:
        raise RuntimeError(f"rejected unsafe LoRA base_model: {text}")
    return text


def parse_lora_target_modules(value: Any) -> list[str]:
    raw = str(value or "").strip()
    if not raw:
        raise RuntimeError("LoRA target_modules is empty")
    items: list[str]
    if raw.startswith("["):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError("LoRA target_modules is not valid JSON") from exc
        if not isinstance(parsed, list) or not parsed:
            raise RuntimeError("LoRA target_modules must be a non-empty list")
        items = [str(item).strip() for item in parsed]
    else:
        items = [part.strip() for part in raw.split(",") if part.strip()]
    modules: list[str] = []
    for item in items:
        if not LORA_TARGET_MODULE_RE.fullmatch(item) or ".." in item:
            raise RuntimeError(f"rejected unsafe LoRA target module: {item}")
        modules.append(item)
    if not modules:
        raise RuntimeError("LoRA target_modules is empty")
    return modules


def parse_lora_metadata(meta: dict[str, str]) -> dict[str, Any]:
    missing = [key for key in LORA_METADATA_KEYS if not str(meta.get(key) or "").strip()]
    if missing:
        raise RuntimeError(f"incomplete LoRA metadata; missing {missing}")
    try:
        lora_r = int(str(meta["lora_r"]).strip())
        lora_alpha = float(str(meta["lora_alpha"]).strip())
        learning_rate = float(str(meta["learning_rate"]).strip())
    except (TypeError, ValueError) as exc:
        raise RuntimeError("LoRA metadata has invalid numeric fields") from exc
    if lora_r < 1 or lora_r > 256:
        raise RuntimeError(f"LoRA lora_r out of range: {lora_r}")
    if not math.isfinite(lora_alpha) or lora_alpha <= 0:
        raise RuntimeError(f"LoRA lora_alpha is invalid: {lora_alpha}")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise RuntimeError(f"LoRA learning_rate is invalid: {learning_rate}")
    parsed = {
        "base_model": validate_lora_base_model(meta["base_model"]),
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "target_modules": parse_lora_target_modules(meta["target_modules"]),
        "learning_rate": learning_rate,
    }
    encrypt_to = normalize_x25519_key_hex(meta.get(BITAI_ENCRYPT_TO_META, ""))
    if encrypt_to:
        parsed[BITAI_ENCRYPT_TO_META] = encrypt_to
    return parsed


def is_lora_adapter_metadata(meta: dict[str, str]) -> bool:
    return bool(str(meta.get("base_model") or "").strip())


def lora_export_metadata(parsed: dict[str, Any]) -> dict[str, str]:
    modules = parsed.get("target_modules") or []
    out = {
        "base_model": str(parsed["base_model"]),
        "lora_r": str(int(parsed["lora_r"])),
        "lora_alpha": str(parsed["lora_alpha"]),
        "target_modules": json.dumps(list(modules), separators=(",", ":")),
        "learning_rate": str(parsed["learning_rate"]),
        "format": "lora-adapter-safetensors",
    }
    encrypt_to = parsed.get(BITAI_ENCRYPT_TO_META)
    if encrypt_to:
        out[BITAI_ENCRYPT_TO_META] = str(encrypt_to)
    return out


class LoRALinear(nn.Module):
    """Frozen base Linear plus trainable LoRA A/B matrices."""

    def __init__(self, base: nn.Linear, *, r: int, alpha: float) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise RuntimeError("LoRA can wrap nn.Linear modules only")
        self.base = base
        for param in self.base.parameters():
            param.requires_grad = False
        self.r = int(r)
        self.scale = float(alpha) / float(max(self.r, 1))
        self.lora_A = nn.Parameter(torch.empty(self.r, int(base.in_features)))
        self.lora_B = nn.Parameter(torch.zeros(int(base.out_features), self.r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.base.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = self.base(x)
        update = F.linear(F.linear(x, self.lora_A), self.lora_B)
        return result + update * self.scale


def _module_by_name(root: nn.Module, name: str) -> nn.Module:
    current: nn.Module = root
    if not name:
        return current
    for part in name.split("."):
        current = getattr(current, part)
    return current


def _set_module_by_name(root: nn.Module, name: str, module: nn.Module) -> None:
    parts = name.split(".")
    parent = _module_by_name(root, ".".join(parts[:-1])) if len(parts) > 1 else root
    setattr(parent, parts[-1], module)


def inject_lora_adapters(
    base_model: nn.Module,
    *,
    target_modules: list[str],
    r: int,
    alpha: float,
) -> list[str]:
    wrapped: list[str] = []
    for name, module in list(base_model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in target_modules and name not in target_modules:
            continue
        _set_module_by_name(base_model, name, LoRALinear(module, r=r, alpha=alpha))
        wrapped.append(name)
    if not wrapped:
        raise RuntimeError(
            "LoRA target_modules did not match any nn.Linear layers: "
            + ",".join(target_modules)
        )
    return wrapped


def load_hf_base_model_safetensors(repo_id: str) -> nn.Module:
    """Load a Hugging Face base model with pickle `.bin` fallback disabled."""
    repo = validate_lora_base_model(repo_id)
    if HF_FROM_PRETRAINED_KWARGS.get("use_safetensors") is not True:
        raise RuntimeError("refusing to load a Hugging Face model without use_safetensors=True")
    try:
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        LOG.error(
            "transformers is required to load LoRA base models with use_safetensors=True. "
            "Install miner-client/requirements.txt."
        )
        raise RuntimeError("transformers is required for LoRA .safetensors adapters") from exc
    kwargs = dict(HF_FROM_PRETRAINED_KWARGS)
    if kwargs.get("use_safetensors") is not True:
        raise RuntimeError("refusing to load a Hugging Face model without use_safetensors=True")
    try:
        model = AutoModelForCausalLM.from_pretrained(repo, **kwargs)
    except Exception:
        try:
            from transformers import AutoModel
        except ImportError as exc:
            raise RuntimeError("transformers is required for LoRA .safetensors adapters") from exc
        model = AutoModel.from_pretrained(repo, **kwargs)
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model


def estimate_hf_repo_weight_bytes(repo_id: str) -> Optional[int]:
    """Best-effort Content-Length of the remote `.safetensors` weights."""
    repo = validate_lora_base_model(repo_id)
    if os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("BITAI_LORA_ALLOW_DOWNLOAD", "").strip() != "1":
        return None
    headers = {"User-Agent": IPFS_USER_AGENT, "Accept": "application/octet-stream"}
    for filename in HF_SAFETENSORS_CANDIDATES:
        url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
        try:
            response = requests.head(url, timeout=8.0, headers=headers, allow_redirects=True)
        except requests.RequestException:
            continue
        if response.status_code != 200:
            continue
        length_header = response.headers.get("Content-Length")
        if not length_header:
            continue
        try:
            size = int(length_header)
        except ValueError:
            continue
        if size > 0:
            return size
    return None


def ensure_lora_vram_budget(
    *,
    repo_id: str,
    profile: Optional[HardwareProfile],
    adapter_bytes: int = 0,
) -> None:
    """Skip oversized LoRA base models before they are loaded into GPU memory."""
    if profile is None:
        return
    available = available_training_memory_bytes(profile)
    if available is None:
        return
    weight_bytes = estimate_hf_repo_weight_bytes(repo_id)
    if weight_bytes is None:
        weight_bytes = max(int(adapter_bytes), 1) * 32
    required = int(weight_bytes) * VRAM_TRAINING_COPIES
    usable = int(available * (1.0 - VRAM_SAFETY_MARGIN))
    if required > usable:
        message = (
            f"LoRA base model {repo_id} needs about {required} bytes, "
            f"exceeding available GPU memory {available} bytes; skipping round"
        )
        _warn_vram_skip(message)
        raise RuntimeError(message)


class LoraAdapterModel(nn.Module):
    """Train only LoRA adapter weights on top of a frozen safetensors base model."""

    def __init__(
        self,
        base_model: nn.Module,
        *,
        metadata: dict[str, Any],
        adapter_state: Optional[dict[str, torch.Tensor]] = None,
        seed: bytes,
        tier: str,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.lora_config = dict(metadata)
        self.learning_rate = float(metadata["learning_rate"])
        self.seed = bytes(seed)
        self.tier = tier if tier in TIER_ORDER else "Tier1"
        self.wrapped_modules = inject_lora_adapters(
            self.base_model,
            target_modules=list(metadata["target_modules"]),
            r=int(metadata["lora_r"]),
            alpha=float(metadata["lora_alpha"]),
        )
        if adapter_state:
            self.load_adapter_state(adapter_state)
        self.train(True)

    def train(self, mode: bool = True) -> "LoraAdapterModel":
        super().train(mode)
        self.base_model.eval()
        for module in self.modules():
            if isinstance(module, LoRALinear):
                module.base.eval()
                module.train(mode)
        return self

    def adapter_state_dict(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for name, module in self.named_modules():
            if isinstance(module, LoRALinear):
                prefix = name[len("base_model.") :] if name.startswith("base_model.") else name
                out[f"{prefix}.lora_A.weight"] = module.lora_A.detach()
                out[f"{prefix}.lora_B.weight"] = module.lora_B.detach()
        if not out:
            raise RuntimeError("LoRA adapter has no trainable weights")
        return out

    def export_metadata(self) -> dict[str, str]:
        return lora_export_metadata(self.lora_config)

    def load_adapter_state(self, state: dict[str, torch.Tensor]) -> None:
        named = dict(self.named_modules())
        for key, tensor in state.items():
            if not torch.is_tensor(tensor) or not tensor.is_floating_point():
                continue
            target_name = None
            attr = None
            if key.endswith(".lora_A.weight") or key.endswith(".lora_A"):
                target_name = key[: -len(".lora_A.weight")] if key.endswith(".lora_A.weight") else key[: -len(".lora_A")]
                attr = "lora_A"
            elif key.endswith(".lora_B.weight") or key.endswith(".lora_B"):
                target_name = key[: -len(".lora_B.weight")] if key.endswith(".lora_B.weight") else key[: -len(".lora_B")]
                attr = "lora_B"
            if not target_name or attr is None:
                continue
            module = named.get(target_name) or named.get(f"base_model.{target_name}")
            if not isinstance(module, LoRALinear):
                continue
            dest = getattr(module, attr)
            if tuple(dest.shape) != tuple(tensor.shape):
                continue
            with torch.no_grad():
                dest.copy_(tensor.to(dtype=dest.dtype))

    def _token_ids(self, inputs: torch.Tensor) -> torch.Tensor:
        values = inputs.to(dtype=torch.long)
        if values.ndim == 1:
            values = values.unsqueeze(0)
        elif values.ndim > 2:
            values = values.reshape(values.shape[0], -1)
        values = torch.remainder(values, LORA_TOKEN_VOCAB)
        return values

    def _forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        try:
            outputs = self.base_model(input_ids)
        except TypeError:
            outputs = self.base_model(input_ids=input_ids)
        if torch.is_tensor(outputs):
            logits = outputs
        elif hasattr(outputs, "logits"):
            logits = outputs.logits
        elif isinstance(outputs, (tuple, list)) and outputs:
            logits = outputs[0]
        elif hasattr(outputs, "last_hidden_state"):
            logits = outputs.last_hidden_state
        else:
            raise RuntimeError("LoRA base model did not return logits or hidden states")
        if logits.ndim == 2:
            logits = logits.unsqueeze(1)
        return logits

    def projection_loss(self) -> torch.Tensor:
        device = next(self.parameters()).device
        rng = np.random.default_rng(seed_from_bytes(self.seed + self.tier.encode("utf-8")) % (2 ** 32))
        tokens = torch.from_numpy(
            rng.integers(0, LORA_TOKEN_VOCAB, size=(2, LORA_TOKEN_LENGTH - 1), dtype=np.int64)
        ).to(device=device)
        logits = self._forward_logits(tokens)
        target = torch.from_numpy(
            rng.normal(0.0, 0.05, size=tuple(logits.shape)).astype(np.float32)
        ).to(device=device, dtype=logits.dtype)
        return torch.mean((torch.tanh(logits) - target).pow(2))

    def dataset_loss(
        self,
        inputs: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        input_ids = self._token_ids(inputs).to(device=next(self.parameters()).device)
        logits = self._forward_logits(input_ids)
        if targets is None:
            return torch.mean(torch.tanh(logits).pow(2)) + self.projection_loss()
        labels = targets.to(device=logits.device)
        if labels.dtype.is_floating_point:
            aligned = labels
            if aligned.ndim == 1:
                aligned = aligned.unsqueeze(-1)
            while aligned.ndim < logits.ndim:
                aligned = aligned.unsqueeze(-1)
            aligned = aligned.expand_as(logits)
            data_term = F.mse_loss(torch.tanh(logits), torch.tanh(aligned.to(dtype=logits.dtype)))
        else:
            labels = torch.remainder(labels.to(dtype=torch.long), max(int(logits.shape[-1]), 1))
            if labels.ndim == 1:
                labels = labels.unsqueeze(-1).expand(logits.shape[0], logits.shape[1])
            elif labels.shape != logits.shape[:2]:
                labels = labels.reshape(logits.shape[0], -1)
                if labels.shape[1] != logits.shape[1]:
                    labels = labels[:, : logits.shape[1]]
                    if labels.shape[1] < logits.shape[1]:
                        pad = logits.shape[1] - labels.shape[1]
                        labels = F.pad(labels, (0, pad))
            vocab = int(logits.shape[-1])
            data_term = F.cross_entropy(
                logits.reshape(-1, vocab),
                torch.remainder(labels.reshape(-1), vocab),
            )
        return data_term + 0.01 * self.projection_loss()

    def forward(
        self,
        x: Optional[torch.Tensor] = None,
        targets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if x is None:
            return self.projection_loss()
        return self.dataset_loss(x, targets)


def load_lora_adapter_model(
    path: Path,
    *,
    seed: bytes,
    tier: str,
    profile: Optional[HardwareProfile] = None,
) -> LoraAdapterModel:
    assert_safe_model_path(path, must_exist=True)
    payload = path.read_bytes()
    meta = read_safetensors_metadata(payload)
    parsed = parse_lora_metadata(meta)
    ensure_lora_vram_budget(repo_id=str(parsed["base_model"]), profile=profile, adapter_bytes=len(payload))
    adapter_state = read_safetensors_state(path)
    base = load_hf_base_model_safetensors(str(parsed["base_model"]))
    model = LoraAdapterModel(
        base,
        metadata=parsed,
        adapter_state=adapter_state,
        seed=seed,
        tier=tier,
    )
    LOG.info(
        "loaded LoRA adapter for base_model %s (r=%s alpha=%s modules=%s)",
        parsed["base_model"],
        parsed["lora_r"],
        parsed["lora_alpha"],
        ",".join(parsed["target_modules"]),
    )
    return model


def maybe_load_task_model(model: nn.Module, model_cid: str, artifact_dir: Path) -> bool:
    """Load task weights from IPFS. Return False to keep synthetic initialization."""
    cid = (model_cid or "").strip()
    if is_placeholder_cid(cid):
        LOG.info("using synthetic model weights for placeholder CID %s", cid or "<empty>")
        return False
    dest = artifact_dir / "task_model.safetensors"
    try:
        download_task_model_safetensors(cid, dest)
        load_model_safetensors(model, dest)
    except requests.RequestException as exc:
        LOG.warning("IPFS model fetch failed (%s); falling back to synthetic weights", exc)
        return False
    except (RuntimeError, OSError, ValueError) as exc:
        message = str(exc).lower()
        if "cannot fetch ipfs cid" in message:
            LOG.warning("IPFS model %s unavailable (%s); falling back to synthetic weights", cid, exc)
            return False
        LOG.warning("IPFS model %s is unusable (%s); falling back to synthetic weights", cid, exc)
        return False
    LOG.info("loaded task model from IPFS CID %s", cid)
    return True


def default_baseline_model_path() -> Path:
    return ipfs_cache_dir() / DEFAULT_BASELINE_MODEL_FILENAME


def default_baseline_checksum_path() -> Path:
    return default_baseline_model_path().with_name(DEFAULT_BASELINE_MODEL_FILENAME + ".sha256")


def baseline_download_enabled() -> bool:
    """Download the Hugging Face baseline unless the client is offline or under pytest."""
    if ipfs_offline_mode():
        return False
    if os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("BITAI_BASELINE_ALLOW_DOWNLOAD", "").strip() != "1":
        return False
    return True


def _read_recorded_baseline_sha256() -> str:
    path = default_baseline_checksum_path()
    try:
        return path.read_text(encoding="utf-8").strip().lower()
    except OSError:
        return ""


def _write_recorded_baseline_sha256(digest: str) -> None:
    path = default_baseline_checksum_path()
    atomic_write_bytes(path, (digest.lower() + "\n").encode("utf-8"))


def _baseline_file_sha256(path: Path) -> str:
    return _sha256_file(path)


def _cached_baseline_is_valid(path: Path) -> bool:
    """True when the immutable baseline file matches the pinned and recorded SHA256."""
    try:
        if not path.is_file():
            return False
        size = path.stat().st_size
        if size <= 0 or size > DEFAULT_BASELINE_MODEL_MAX_BYTES:
            return False
        assert_safe_model_path(path, must_exist=True)
        digest = _baseline_file_sha256(path)
    except (OSError, RuntimeError):
        return False
    expected = (DEFAULT_BASELINE_MODEL_SHA256 or "").strip().lower()
    if expected and digest != expected:
        LOG.warning("cached baseline model checksum mismatch: expected %s, got %s", expected, digest)
        return False
    recorded = _read_recorded_baseline_sha256()
    if recorded and recorded != digest:
        LOG.warning("cached baseline model does not match recorded SHA256 %s", recorded)
        return False
    if not recorded:
        try:
            _write_recorded_baseline_sha256(digest)
        except OSError as exc:
            LOG.warning("cannot record baseline model SHA256: %s", exc)
    return True


def _make_baseline_readonly(path: Path) -> None:
    try:
        path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    except OSError:
        pass


def _download_url_bytes(url: str, *, limit: int, timeout_s: float) -> bytes:
    headers = {"User-Agent": IPFS_USER_AGENT, "Accept": "application/octet-stream"}
    with requests.get(
        url,
        stream=True,
        timeout=(8.0, timeout_s),
        headers=headers,
        allow_redirects=True,
    ) as response:
        if response.status_code != 200:
            raise RuntimeError(f"{url} returned HTTP {response.status_code}")
        length_header = response.headers.get("Content-Length")
        if length_header:
            try:
                declared = int(length_header)
            except ValueError:
                declared = -1
            if declared > limit:
                raise RuntimeError(f"baseline model exceeds {limit} bytes")
        chunks: list[bytes] = []
        total = 0
        for chunk in response.iter_content(chunk_size=IPFS_CHUNK_BYTES):
            if not chunk:
                continue
            total += len(chunk)
            if total > limit:
                raise RuntimeError(f"baseline model exceeds {limit} bytes")
            chunks.append(chunk)
        return b"".join(chunks)


def _download_default_baseline_bytes() -> bytes:
    """Fetch the pinned bert-tiny `.safetensors` payload from Hugging Face."""
    last_error: Optional[Exception] = None
    for url in DEFAULT_BASELINE_MODEL_URLS:
        try:
            LOG.info("downloading default baseline Hugging Face model from %s", url)
            payload = _download_url_bytes(
                url,
                limit=DEFAULT_BASELINE_MODEL_MAX_BYTES,
                timeout_s=DEFAULT_BASELINE_DOWNLOAD_TIMEOUT_S,
            )
            assert_safe_safetensors_bytes(payload, name="bert-tiny baseline")
            digest = hashlib.sha256(payload).hexdigest()
            expected = (DEFAULT_BASELINE_MODEL_SHA256 or "").strip().lower()
            if expected and digest != expected:
                raise RuntimeError(
                    f"baseline model checksum mismatch: expected {expected}, got {digest}"
                )
            return payload
        except (RuntimeError, requests.RequestException, OSError) as exc:
            last_error = exc
            LOG.warning("baseline model download failed from %s: %s", url, exc)
    raise RuntimeError(f"cannot download default baseline Hugging Face model: {last_error}")


def ensure_default_baseline_model() -> Optional[Path]:
    """Return the cached immutable bert-tiny checkpoint, downloading it once if needed."""
    dest = default_baseline_model_path()
    if _cached_baseline_is_valid(dest):
        _make_baseline_readonly(dest)
        return dest
    if dest.exists():
        try:
            dest.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)
            dest.unlink()
        except OSError as exc:
            LOG.warning("cannot replace invalid baseline model %s: %s", dest, exc)
            return None
    if not baseline_download_enabled():
        return None
    try:
        payload = _download_default_baseline_bytes()
    except (RuntimeError, requests.RequestException, OSError) as exc:
        LOG.warning("default baseline Hugging Face model unavailable (%s); skipping fallback round", exc)
        return None
    digest = hashlib.sha256(payload).hexdigest()
    try:
        atomic_write_bytes(dest, payload)
        _write_recorded_baseline_sha256(digest)
        _make_baseline_readonly(dest)
        assert_safe_model_path(dest, must_exist=True)
    except (OSError, RuntimeError) as exc:
        LOG.warning("cannot cache default baseline model: %s", exc)
        tmp_path = atomic_temp_path(dest)
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        return None
    LOG.info("cached default baseline Hugging Face model at %s sha256=%s", dest, digest)
    return dest


def load_default_baseline_model(*, seed: bytes, tier: str) -> Optional[UniversalSafetensorsModel]:
    """Load the shared immutable bert-tiny weights through UniversalSafetensorsModel."""
    path = ensure_default_baseline_model()
    if path is None:
        return None
    try:
        state = read_safetensors_state(path)
        model = UniversalSafetensorsModel(state, seed=seed, tier=tier)
    except (OSError, RuntimeError) as exc:
        LOG.warning("cannot load default baseline Hugging Face model (%s); skipping fallback round", exc)
        return None
    LOG.info(DEFAULT_BASELINE_LOAD_LOG)
    return model


def resolve_round_model(
    *,
    input_dim: int,
    hidden: int,
    layers: int,
    model_cid: str,
    artifact_dir: Path,
    seed: bytes,
    tier: str,
    fallback: bool = False,
    profile: Optional[HardwareProfile] = None,
) -> nn.Module:
    """Build TinyMLP or UniversalSafetensorsModel from the task CID checkpoint."""
    tiny = TinyMLP(input_dim, hidden, layers)
    if fallback:
        baseline = load_default_baseline_model(seed=seed, tier=tier)
        if baseline is not None:
            return baseline
        raise RuntimeError(
            "pinned baseline bert-tiny .safetensors unavailable; skipping fallback round"
        )
    cid = (model_cid or "").strip()
    if is_placeholder_cid(cid):
        LOG.info("using synthetic model weights for placeholder CID %s", cid or "<empty>")
        return tiny
    dest = artifact_dir / "task_model.safetensors"
    try:
        if looks_like_hf_locator(cid):
            parse_hf_locator(cid, role="model")
        download_task_model_safetensors(cid, dest, profile=profile)
        payload = dest.read_bytes()
        metadata = read_safetensors_metadata(payload)
        if is_lora_adapter_metadata(metadata):
            return load_lora_adapter_model(dest, seed=seed, tier=tier, profile=profile)
        state = read_safetensors_state(dest)
        if looks_like_hf_locator(cid):
            ensure_hf_model_vram_budget(locator=cid, profile=profile, weight_bytes=len(payload))
    except requests.RequestException as exc:
        LOG.warning(
            "paid task model CID %s fetch failed (%s); skipping round",
            cid,
            exc,
        )
        raise RuntimeError(
            f"paid task model CID {cid} unavailable; skipping round"
        ) from exc
    except (RuntimeError, OSError, ValueError) as exc:
        message = str(exc).lower()
        if "skipping round" in message:
            raise
        if (
            "cannot fetch ipfs cid" in message
            or "cannot fetch hugging face" in message
            or "hugging face download disabled" in message
            or "unavailable" in message
        ):
            LOG.warning(
                "paid task model CID %s unavailable (%s); skipping round",
                cid,
                exc,
            )
            raise RuntimeError(
                f"paid task model CID {cid} unavailable; skipping round"
            ) from exc
        LOG.warning(
            "paid task model CID %s is corrupted or unreadable (%s); skipping round",
            cid,
            exc,
        )
        raise RuntimeError(
            f"paid task model CID {cid} is corrupted; skipping round"
        ) from exc
    model = load_state_dict(
        state,
        input_dim=input_dim,
        hidden=hidden,
        layers=layers,
        seed=seed,
        tier=tier,
    )
    if isinstance(model, UniversalSafetensorsModel):
        LOG.info(
            "loaded universal safetensors model from IPFS CID %s (%s float tensors)",
            cid,
            len(model.param_names),
        )
    else:
        LOG.info("loaded task model from IPFS CID %s", cid)
    return model


def maybe_load_task_dataset(
    data_cid: str,
    seed: bytes,
    input_dim: int,
    artifact_dir: Path,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load a task dataset from IPFS, or build the seeded synthetic set."""
    cid = (data_cid or "").strip()
    if is_placeholder_cid(cid):
        return make_dataset(seed, n=4096, input_dim=input_dim)
    try:
        dest, payload, fmt = download_task_dataset(cid, artifact_dir)
        if fmt == "safetensors":
            features, labels = load_dataset_safetensors(dest, preserve_label_dtype=False)
        else:
            features, labels = load_dataset_from_bytes(
                payload,
                name=dest.name,
                seed=seed,
                feature_dim=input_dim,
                preserve_label_dtype=False,
                require_feature_matrix=True,
                artifact_dir=artifact_dir,
            )
    except requests.RequestException as exc:
        LOG.warning("paid task dataset %s fetch failed (%s); skipping round", cid, exc)
        raise RuntimeError(f"paid task dataset {cid} unavailable; skipping round") from exc
    except (RuntimeError, OSError, ValueError) as exc:
        LOG.warning("paid task dataset %s unavailable or unreadable (%s); skipping round", cid, exc)
        raise RuntimeError(f"paid task dataset {cid} unavailable; skipping round") from exc
    if features.ndim < 2 or features.size(1) != input_dim:
        raise RuntimeError(
            f"dataset input_dim {features.size(-1)} does not match task architecture {input_dim}"
        )
    LOG.info("loaded task dataset from IPFS CID %s  n=%s", cid, features.size(0))
    return features, labels


def safetensors_has_dataset_keys(path: Path) -> bool:
    """True when a `.safetensors` payload includes both feature and label tensors."""
    assert_safe_model_path(path, must_exist=True)
    tensors = load_file(str(path), device="cpu")
    has_features = any(key in tensors for key in DATASET_FEATURE_KEYS)
    has_labels = any(key in tensors for key in DATASET_LABEL_KEYS)
    return has_features and has_labels


def safetensors_has_float_weights(path: Path) -> bool:
    """True when a `.safetensors` payload contains at least one non-empty float tensor."""
    assert_safe_model_path(path, must_exist=True)
    tensors = load_file(str(path), device="cpu")
    return any(
        torch.is_tensor(tensor) and tensor.is_floating_point() and int(tensor.numel()) > 0
        for tensor in tensors.values()
    )


def maybe_load_universal_dataset(
    data_cid: str,
    artifact_dir: Path,
    *,
    model_cid: str = "",
    seed: bytes = b"\x00" * 32,
    for_lora: bool = False,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Load a paid custom-task dataset, preserving original label dtypes.

    When `data_cid` matches `model_cid`, or the downloaded payload is a weights-only
    checkpoint without feature/label tensors, return None so training falls back to
    deterministic `projection_loss` on the loaded model weights.
    """
    cid = (data_cid or "").strip()
    model = (model_cid or "").strip()
    if is_placeholder_cid(cid):
        return None
    if model and cid == model:
        LOG.info(
            "data_cid equals model_cid (%s); falling back to projection_loss on the loaded model weights",
            cid,
        )
        return None
    try:
        if looks_like_hf_locator(cid):
            parse_hf_locator(cid, role="dataset")
        dest, payload, fmt = download_task_dataset(cid, artifact_dir)
    except (requests.RequestException, RuntimeError, OSError, ValueError) as exc:
        LOG.warning("paid task dataset CID %s unavailable or corrupted (%s); skipping round", cid, exc)
        raise RuntimeError(f"paid task dataset CID {cid} unavailable; skipping round") from exc
    if fmt == "safetensors":
        if not safetensors_has_dataset_keys(dest) and safetensors_has_float_weights(dest):
            LOG.info(
                "data_cid %s contains float model weights without feature/label keys; "
                "falling back to projection_loss on the loaded model weights",
                cid,
            )
            return None
        try:
            features, labels = load_dataset_safetensors(
                dest,
                preserve_label_dtype=True,
                require_feature_matrix=False,
            )
        except (RuntimeError, OSError, ValueError) as exc:
            LOG.warning("paid task dataset CID %s is unreadable (%s); skipping round", cid, exc)
            raise RuntimeError(f"paid task dataset CID {cid} unreadable; skipping round") from exc
    else:
        try:
            features, labels = load_dataset_from_bytes(
                payload,
                name=dest.name,
                seed=seed,
                feature_dim=TEXT_DATASET_FEATURE_DIM,
                preserve_label_dtype=True,
                require_feature_matrix=False,
                for_lora=for_lora,
                artifact_dir=artifact_dir,
            )
        except (RuntimeError, OSError, ValueError) as exc:
            LOG.warning("paid task dataset CID %s is unreadable (%s); skipping round", cid, exc)
            raise RuntimeError(f"paid task dataset CID {cid} unreadable; skipping round") from exc
    LOG.info(
        "loaded paid task dataset from IPFS CID %s  n=%s  label_dtype=%s",
        cid,
        int(features.shape[0]),
        labels.dtype,
    )
    return features, labels


def universal_param_count(model: nn.Module) -> int:
    return sum(int(param.numel()) for param in model.parameters())


def estimate_universal_training_vram_bytes(param_count: int) -> int:
    """Estimate training VRAM: 4 bytes/param times weights, grads, and Adam states."""
    return max(0, int(param_count)) * VRAM_BYTES_PER_PARAM * VRAM_TRAINING_COPIES


def available_training_memory_bytes(profile: HardwareProfile) -> Optional[int]:
    """Return currently usable GPU memory, or a test/profile budget when provided."""
    if profile.device.type == "cuda" and torch.cuda.is_available():
        try:
            free_bytes, _total = torch.cuda.mem_get_info()
            return int(free_bytes)
        except Exception:
            if profile.vram_bytes:
                return int(profile.vram_bytes)
            return None
    if int(profile.vram_bytes or 0) > 0:
        return int(profile.vram_bytes)
    return None


def _warn_vram_skip(message: str) -> None:
    LOG.warning(message)
    if DASHBOARD is not None:
        DASHBOARD.set_status("VRAM skip")


def ensure_universal_vram_budget(model: nn.Module, profile: HardwareProfile) -> None:
    available = available_training_memory_bytes(profile)
    if available is None:
        return
    required = estimate_universal_training_vram_bytes(universal_param_count(model))
    usable = int(available * (1.0 - VRAM_SAFETY_MARGIN))
    if required > usable:
        message = (
            f"estimated VRAM {required} bytes exceeds available GPU memory {available} bytes "
            f"with a {int(VRAM_SAFETY_MARGIN * 100)}% safety margin; skipping round"
        )
        _warn_vram_skip(message)
        raise RuntimeError(message)


def is_cuda_oom_error(exc: BaseException) -> bool:
    oom_type = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_type is not None and isinstance(exc, oom_type):
        return True
    return "out of memory" in str(exc).lower()


def skip_universal_oom_round(profile: HardwareProfile, exc: BaseException) -> None:
    release_host_and_device_memory()
    message = "CUDA OOM during universal model training; skipping round"
    _warn_vram_skip(message)
    raise RuntimeError(message) from exc


def release_host_and_device_memory() -> None:
    """Drop cached CPU/GPU allocations after training so WSL2 hosts are not OOM-killed."""
    gc.collect()
    cuda_available = False
    try:
        cuda_available = bool(torch.cuda.is_available())
    except Exception:
        cuda_available = False
    if not cuda_available:
        return
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    try:
        ipc_collect = getattr(torch.cuda, "ipc_collect", None)
        if callable(ipc_collect):
            ipc_collect()
    except Exception:
        pass


def local_ipfs_reachable() -> bool:
    api = ipfs_api_url()
    try:
        response = requests.post(f"{api}/api/v0/id", timeout=1.5)
        return response.status_code == 200
    except requests.RequestException:
        return False


def ipfs_auto_bootstrap_enabled() -> bool:
    if ipfs_offline_mode():
        return False
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    flag = os.environ.get("BITAI_IPFS_AUTO", "1").strip().lower()
    return flag not in {"0", "false", "no", "off"}


def bundled_ipfs_root() -> Path:
    return ipfs_cache_dir()


def bundled_ipfs_bin() -> Path:
    return bundled_ipfs_root() / "bin" / "ipfs"


def bundled_ipfs_repo() -> Path:
    return bundled_ipfs_root() / "repo"


def bundled_ipfs_pid_file() -> Path:
    return bundled_ipfs_root() / "ipfs.pid"


def bundled_ipfs_log_file() -> Path:
    return bundled_ipfs_root() / "ipfs.log"


def kubo_platform_id() -> Optional[str]:
    system = platform.system().lower()
    machine = platform.machine().lower()
    if machine in {"x86_64", "amd64"}:
        arch = "amd64"
    elif machine in {"aarch64", "arm64"}:
        arch = "arm64"
    elif machine in {"riscv64"}:
        arch = "riscv64"
    else:
        return None
    if system == "linux":
        return f"linux-{arch}"
    if system == "darwin" and arch in {"amd64", "arm64"}:
        return f"darwin-{arch}"
    return None


def find_ipfs_binary() -> Optional[Path]:
    found = shutil.which("ipfs")
    if found:
        return Path(found)
    bundled = bundled_ipfs_bin()
    if bundled.is_file() and os.access(bundled, os.X_OK):
        return bundled
    return None


def _kubo_download_urls(platform_id: str) -> list[str]:
    filename = f"kubo_{KUBO_VERSION}_{platform_id}.tar.gz"
    return [
        f"https://github.com/ipfs/kubo/releases/download/{KUBO_VERSION}/{filename}",
        f"https://dist.ipfs.tech/kubo/{KUBO_VERSION}/{filename}",
    ]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def install_bundled_kubo() -> Optional[Path]:
    """Download the official Kubo binary into ~/.cache/bitai-ipfs/bin/ipfs."""
    platform_id = kubo_platform_id()
    expected = KUBO_SHA256.get(platform_id or "")
    if not platform_id or not expected:
        LOG.warning("automatic IPFS install is not available on this platform")
        return None
    dest = bundled_ipfs_bin()
    dest.parent.mkdir(parents=True, exist_ok=True)
    archive = dest.parent / f"kubo_{KUBO_VERSION}_{platform_id}.tar.gz"
    last_error: Optional[Exception] = None
    for url in _kubo_download_urls(platform_id):
        try:
            LOG.info("downloading official Kubo IPFS %s from %s", KUBO_VERSION, url)
            with requests.get(url, stream=True, timeout=(8.0, KUBO_DOWNLOAD_TIMEOUT_S)) as response:
                response.raise_for_status()
                with archive.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
            actual = _sha256_file(archive)
            if actual != expected:
                raise RuntimeError(f"Kubo checksum mismatch: expected {expected}, got {actual}")
            with tarfile.open(archive, "r:gz") as tar:
                member = next(
                    (
                        item
                        for item in tar.getmembers()
                        if item.isfile() and Path(item.name).name == "ipfs"
                    ),
                    None,
                )
                if member is None:
                    raise RuntimeError("Kubo archive does not contain an ipfs binary")
                extracted = tar.extractfile(member)
                if extracted is None:
                    raise RuntimeError("cannot extract Kubo ipfs binary")
                tmp_path = dest.with_name("ipfs.tmp")
                with tmp_path.open("wb") as handle:
                    shutil.copyfileobj(extracted, handle)
                tmp_path.chmod(tmp_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
                tmp_path.replace(dest)
            dest.chmod(dest.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            LOG.info("installed Kubo IPFS binary at %s", dest)
            return dest
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            LOG.warning("Kubo download failed from %s: %s", url, exc)
        finally:
            try:
                if archive.exists():
                    archive.unlink()
            except OSError:
                pass
    LOG.warning("cannot install Kubo IPFS automatically: %s", last_error)
    return None


def _ipfs_env_for(binary: Path) -> dict[str, str]:
    env = os.environ.copy()
    bundled = bundled_ipfs_bin()
    try:
        using_bundled = binary.resolve() == bundled.resolve()
    except OSError:
        using_bundled = binary == bundled
    if using_bundled or not (Path.home() / ".ipfs" / "config").is_file():
        repo = bundled_ipfs_repo()
        repo.mkdir(parents=True, exist_ok=True)
        env["IPFS_PATH"] = str(repo)
    return env


def _ipfs_repo_ready(env: dict[str, str]) -> bool:
    repo = Path(env.get("IPFS_PATH") or (Path.home() / ".ipfs"))
    return (repo / "config").is_file()


def _run_ipfs(binary: Path, args: list[str], env: dict[str, str], timeout_s: float = 30.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(binary), *args],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )


def init_ipfs_repo(binary: Path) -> bool:
    env = _ipfs_env_for(binary)
    if not _ipfs_repo_ready(env):
        LOG.info("initializing IPFS repo for %s", binary)
        result = _run_ipfs(binary, ["init", "--profile=server"], env, timeout_s=60.0)
        if result.returncode != 0:
            LOG.warning("ipfs init failed: %s", (result.stderr or result.stdout or "").strip())
            return False
    api = _run_ipfs(binary, ["config", "Addresses.API", "/ip4/127.0.0.1/tcp/5001"], env)
    gateway = _run_ipfs(binary, ["config", "Addresses.Gateway", "/ip4/127.0.0.1/tcp/8080"], env)
    if api.returncode != 0 or gateway.returncode != 0:
        LOG.warning(
            "cannot bind IPFS API/gateway to localhost: %s %s",
            (api.stderr or "").strip(),
            (gateway.stderr or "").strip(),
        )
    return True


def _ipfs_pid_running() -> bool:
    pid_file = bundled_ipfs_pid_file()
    if not pid_file.is_file():
        return False
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def start_ipfs_daemon(binary: Path) -> bool:
    if local_ipfs_reachable():
        return True
    env = _ipfs_env_for(binary)
    log_path = bundled_ipfs_log_file()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if _ipfs_pid_running():
        LOG.info("waiting for the existing IPFS daemon to open %s", ipfs_api_url())
    else:
        LOG.info("starting IPFS daemon on 127.0.0.1:5001")
        log_handle = log_path.open("ab")
        try:
            process = subprocess.Popen(
                [str(binary), "daemon", "--migrate=true"],
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            log_handle.close()
            LOG.warning("cannot start IPFS daemon: %s", exc)
            return False
        bundled_ipfs_pid_file().write_text(str(process.pid), encoding="utf-8")
        # Keep the log handle open in the child; close our copy.
        log_handle.close()
    deadline = time.time() + IPFS_DAEMON_WAIT_S
    while time.time() < deadline:
        if local_ipfs_reachable():
            LOG.info("local IPFS daemon is ready at %s", ipfs_api_url())
            return True
        time.sleep(0.5)
    LOG.warning("IPFS daemon did not become ready at %s", ipfs_api_url())
    return False


def ensure_local_ipfs_daemon() -> bool:
    """Make a local Kubo daemon available so trained models can be published."""
    global _IPFS_BOOTSTRAP_DONE
    if local_ipfs_reachable():
        _IPFS_BOOTSTRAP_DONE = True
        return True
    if not ipfs_auto_bootstrap_enabled():
        return False
    with _IPFS_BOOTSTRAP_LOCK:
        if local_ipfs_reachable():
            _IPFS_BOOTSTRAP_DONE = True
            return True
        binary = find_ipfs_binary()
        if binary is None:
            binary = install_bundled_kubo()
        if binary is None:
            return False
        if not init_ipfs_repo(binary):
            return False
        ready = start_ipfs_daemon(binary)
        _IPFS_BOOTSTRAP_DONE = ready
        return ready


def _remember_uploaded_checkpoint(path: Path, cid: str) -> None:
    try:
        payload = path.read_bytes()
        if is_encrypted_model_bytes(payload):
            return
        write_ipfs_cache(cid, payload)
    except OSError as exc:
        LOG.warning("cannot cache uploaded checkpoint %s: %s", cid, exc)


def upload_to_local_ipfs(path: Path) -> Optional[str]:
    """Pin a local `.safetensors` or encrypted `.bitai.enc` artifact and return the daemon CID."""
    assert_publishable_model_path(path, must_exist=True)
    api = ipfs_api_url()
    try:
        with path.open("rb") as handle:
            response = requests.post(
                f"{api}/api/v0/add",
                params={"pin": "true", "cid-version": "1"},
                files={"file": (path.name, handle, "application/octet-stream")},
                timeout=max(ipfs_timeout_s(), 60.0),
            )
        response.raise_for_status()
    except (OSError, requests.RequestException) as exc:
        LOG.warning("local IPFS upload failed: %s", exc)
        return None
    lines = [line for line in response.text.splitlines() if line.strip()]
    if not lines:
        return None
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError:
        return None
    cid = str(payload.get("Hash") or payload.get("Cid") or "").strip()
    if cid and is_safe_cid(cid) and len(cid.encode("utf-8")) <= 128:
        _remember_uploaded_checkpoint(path, cid)
        return cid
    return None


def upload_to_pinata(path: Path) -> Optional[str]:
    """Pin a `.safetensors` or encrypted `.bitai.enc` artifact through Pinata and return the IPFS CID."""
    jwt = pinata_jwt()
    if not jwt:
        return None
    assert_publishable_model_path(path, must_exist=True)
    headers = {"Authorization": f"Bearer {jwt}"}
    metadata = json.dumps({"name": path.name})
    try:
        with path.open("rb") as handle:
            response = requests.post(
                PINATA_PIN_URL,
                headers=headers,
                files={"file": (path.name, handle, "application/octet-stream")},
                data={"pinataMetadata": metadata},
                timeout=max(ipfs_timeout_s(), PINATA_UPLOAD_TIMEOUT_S),
            )
        response.raise_for_status()
        payload = response.json()
    except (OSError, ValueError, requests.RequestException) as exc:
        LOG.warning("Pinata IPFS upload failed: %s", exc)
        return None
    cid = str(payload.get("IpfsHash") or payload.get("cid") or payload.get("Hash") or "").strip()
    if cid and is_safe_cid(cid) and len(cid.encode("utf-8")) <= 128:
        _remember_uploaded_checkpoint(path, cid)
        return cid
    LOG.warning("Pinata IPFS upload returned an unusable CID")
    return None


def publish_model_cid(path: Path) -> str:
    """Upload trained weights to IPFS when possible, else return a content-hash CID."""
    if not ipfs_offline_mode():
        uploaded = None
        pinata_cid = None
        try:
            if local_ipfs_reachable() or ensure_local_ipfs_daemon():
                uploaded = upload_to_local_ipfs(path)
            pinata_cid = upload_to_pinata(path) if pinata_jwt() else None
            uploaded = uploaded or pinata_cid
        except Exception as exc:  # noqa: BLE001
            LOG.warning("IPFS publish failed (%s); falling back to a local content-hash CID", exc)
            uploaded = None
        if uploaded:
            LOG.info("uploaded trained model to IPFS: %s", uploaded)
            if pinata_cid and pinata_cid != uploaded:
                LOG.info("also pinned trained model to Pinata: %s", pinata_cid)
            elif pinata_cid:
                LOG.info("pinned trained model to Pinata as an extra public copy")
            return uploaded
        LOG.warning("IPFS publish unavailable; falling back to a local content-hash CID")
    return model_cid_from_file(path)


def _bound_index_tensor(index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """Map any integer index into the closed range [0, dim_size - 1]."""
    size = int(dim_size)
    idx = index.to(dtype=torch.long)
    if size <= 0:
        return torch.zeros_like(idx)
    wrapped = torch.remainder(idx, size)
    return wrapped.clamp(0, size - 1)


def _safe_linspace_indices(dim_size: int, count: int) -> torch.Tensor:
    """Deterministic sample coordinates that never equal `dim_size`.

    `torch.linspace(...).long()` uses float32 by default. For large flattened
    gradients such as MiniLM's 22,713,216 elements, the last sample can round
    up to `dim_size` and raise IndexError.
    """
    size = max(int(dim_size), 1)
    steps = max(int(count), 1)
    if size == 1 or steps == 1:
        return torch.zeros(steps, dtype=torch.long)
    raw = torch.linspace(0, size - 1, steps, dtype=torch.float64)
    idx = raw.round().to(dtype=torch.long)
    return _bound_index_tensor(idx, size)


def exact_gradient_sketch(values: list[int]) -> list[int]:
    """Pad or trim a sketch to the v2.1 `MaxGradientLen` of 64 elements."""
    cleaned = [int(v) for v in values] or [1]
    if len(cleaned) > MAX_GRADIENT_LEN:
        cleaned = cleaned[:MAX_GRADIENT_LEN]
    seed = list(cleaned)
    index = 0
    while len(cleaned) < MAX_GRADIENT_LEN:
        mixed = seed[index % len(seed)] + (index + 1) * 1_000_003
        cleaned.append(max(-2_147_483_648, min(2_147_483_647, int(mixed))))
        index += 1
    return cleaned


def gradient_sketch(model: nn.Module) -> list[int]:
    chunks: list[torch.Tensor] = []
    for param in model.parameters():
        if param.grad is None:
            continue
        chunks.append(param.grad.detach().float().reshape(-1).cpu())
    if not chunks:
        return exact_gradient_sketch([1])
    flat = torch.cat(chunks)
    flat = torch.nan_to_num(flat, nan=0.0, posinf=0.0, neginf=0.0)
    flat = torch.clamp(flat, min=-1.0e6, max=1.0e6)
    if flat.numel() > MAX_GRADIENT_LEN:
        # Deterministic stride so miner and validator keep the same coordinates.
        idx = _safe_linspace_indices(int(flat.numel()), MAX_GRADIENT_LEN)
        flat = flat.index_select(0, idx)
    values = []
    for item in flat.tolist():
        value = float(item)
        if not (value == value) or value in (float("inf"), float("-inf")):
            value = 0.0
        scaled = int(round(value * GRAD_SCALE))
        scaled = max(-2_147_483_648, min(2_147_483_647, scaled))
        values.append(scaled)
    return exact_gradient_sketch(values or [1])


def loss_to_u64(loss: float) -> int:
    scaled = int(round(max(loss, 0.0) * LOSS_SCALE))
    return max(0, min(scaled, 2 ** 64 - 1))


@dataclass
class TrainResult:
    loss_before: int
    loss_after: int
    gradient: list[int]
    iterations: int
    merkle: bytes
    model_path: Path
    checkpoints: list[dict[str, Any]]
    last_loss: float = 0.0
    it_per_s: float = 0.0
    tflops: float = 0.0


def train_round(
    profile: HardwareProfile,
    seed: bytes,
    iterations: int,
    task_tier: str,
    artifact_dir: Path,
    progress: Optional[Callable[[int, int, float, float, float], None]] = None,
    model_cid: str = "",
    data_cid: str = "",
    fallback: bool = False,
) -> TrainResult:
    hardware_rank = TIER_ORDER.get(profile.tier, 1)
    task_rank = TIER_ORDER.get(task_tier, 1)
    if task_rank > hardware_rank:
        raise RuntimeError(
            f"refusing task tier {task_tier} on {profile.tier} hardware"
        )
    arch_tier = task_tier if task_tier in TIER_ORDER else profile.tier
    hidden, layers, input_dim, _ = _arch_for_tier(arch_tier)
    enable_consensus_determinism()
    torch.manual_seed(seed_from_bytes(seed))
    np.random.seed(seed_from_bytes(seed) % (2 ** 32))
    if profile.device.type == "cuda":
        torch.cuda.manual_seed_all(seed_from_bytes(seed))

    model = resolve_round_model(
        input_dim=input_dim,
        hidden=hidden,
        layers=layers,
        model_cid=model_cid,
        artifact_dir=artifact_dir,
        seed=seed,
        tier=arch_tier,
        fallback=fallback,
        profile=profile,
    )
    lora = isinstance(model, LoraAdapterModel)
    universal = isinstance(model, UniversalSafetensorsModel) or lora
    if isinstance(model, UniversalSafetensorsModel):
        ensure_universal_vram_budget(model, profile)
    elif lora:
        ensure_universal_vram_budget(model, profile)
    try:
        model = model.to(profile.device)
    except RuntimeError as exc:
        if universal and is_cuda_oom_error(exc):
            skip_universal_oom_round(profile, exc)
        raise
    paid_dataset: Optional[tuple[torch.Tensor, torch.Tensor]] = None
    if universal and not fallback:
        paid_dataset = maybe_load_universal_dataset(
            data_cid,
            artifact_dir,
            model_cid=model_cid,
            seed=seed,
            for_lora=lora,
        )
    export_metadata: Optional[dict[str, str]] = None
    if lora:
        export_metadata = model.export_metadata()
        trainable = [param for param in model.parameters() if param.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=float(model.learning_rate))
        criterion = None
        if paid_dataset is not None:
            features, labels = paid_dataset
            dataset_n = int(features.shape[0])
        else:
            features = None
            labels = None
            dataset_n = 0
    elif universal:
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        criterion = None
        if paid_dataset is not None:
            features, labels = paid_dataset
            dataset_n = int(features.shape[0])
        else:
            features = None
            labels = None
            dataset_n = 0
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()
        features, labels = maybe_load_task_dataset(data_cid, seed, input_dim, artifact_dir)
        dataset_n = features.size(0)

    micro = max(1, profile.micro_batch)
    accum = max(1, profile.accum_steps)
    # Consensus-checked sketches must match across GPU/CPU validators, so AMP stays off.
    use_amp = False
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def run_eval() -> float:
        model.eval()
        if universal:
            with torch.no_grad():
                if features is not None and labels is not None and dataset_n > 0:
                    eval_n = min(dataset_n, 256)
                    value = float(
                        model.dataset_loss(
                            features[:eval_n].to(profile.device),
                            labels[:eval_n].to(profile.device),
                        ).item()
                    )
                else:
                    value = float(model.projection_loss().item())
            model.train()
            return value
        total = 0.0
        count = 0
        with torch.no_grad():
            for start in range(0, dataset_n, 256):
                end = min(start + 256, dataset_n)
                xb = features[start:end].to(profile.device)
                yb = labels[start:end].to(profile.device)
                logits = model(xb)
                total += float(criterion(logits, yb).item()) * xb.size(0)
                count += xb.size(0)
        model.train()
        return total / max(count, 1)

    try:
        loss_before_f = run_eval()
    except RuntimeError as exc:
        if universal and is_cuda_oom_error(exc):
            skip_universal_oom_round(profile, exc)
        raise
    leaves: list[bytes] = []
    checkpoints: list[dict[str, Any]] = []
    model.train()
    optimizer.zero_grad(set_to_none=True)

    step = 0
    sample_cursor = 0
    oom_retries = 0
    last_sketch = [1]
    last_loss = loss_before_f
    params = sum(int(p.numel()) for p in model.parameters())
    train_started = time.perf_counter()
    last_report = 0.0
    it_per_s = 0.0
    tflops = 0.0

    if DASHBOARD is not None:
        DASHBOARD.set_status("Training")
        DASHBOARD.set_training(step=0, iterations=iterations, loss=loss_before_f, it_per_s=0.0, tflops=0.0)
    if INTENSITY is not None:
        INTENSITY.begin_training()

    try:
        while step < iterations:
            step_started = time.perf_counter()
            try:
                if universal:
                    if features is not None and labels is not None and dataset_n > 0:
                        if sample_cursor >= dataset_n or sample_cursor + micro > dataset_n:
                            sample_cursor = 0
                        end = min(sample_cursor + micro, dataset_n)
                        xb = features[sample_cursor:end].to(profile.device)
                        yb = labels[sample_cursor:end].to(profile.device)
                        sample_cursor = end
                        loss = model.dataset_loss(xb, yb)
                    else:
                        loss = model.projection_loss()
                    loss.backward()
                else:
                    for _accum_i in range(accum):
                        if sample_cursor >= dataset_n or sample_cursor + micro > dataset_n:
                            sample_cursor = 0
                        end = min(sample_cursor + micro, dataset_n)
                        xb = features[sample_cursor:end].to(profile.device)
                        yb = labels[sample_cursor:end].to(profile.device)
                        sample_cursor = end
                        with torch.amp.autocast("cuda", enabled=use_amp):
                            logits = model(xb)
                            loss = criterion(logits, yb) / accum
                        scaler.scale(loss).backward()
                if use_amp:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                for param in model.parameters():
                    if param.grad is not None:
                        param.grad.data = torch.nan_to_num(
                            param.grad.data, nan=0.0, posinf=0.0, neginf=0.0
                        )
                scaler.step(optimizer)
                scaler.update()
                last_sketch = gradient_sketch(model)
                optimizer.zero_grad(set_to_none=True)
                step += 1
                last_loss = float(loss.detach().float().item() * (1 if universal else accum))
                if INTENSITY is not None:
                    INTENSITY.after_train_step(time.perf_counter() - step_started)

                elapsed = max(time.perf_counter() - train_started, 1e-6)
                it_per_s = step / elapsed
                samples = max(1, micro * accum)
                # Forward + backward is roughly 6 FLOPs per parameter per sample.
                tflops = (6.0 * params * samples * it_per_s) / 1e12
                now = time.perf_counter()
                if progress is not None and (step == 1 or step == iterations or now - last_report >= 1.0):
                    progress(step, iterations, last_loss, it_per_s, tflops)
                    last_report = now
                elif DASHBOARD is not None and (step == 1 or step == iterations or now - last_report >= 1.0):
                    DASHBOARD.set_training(
                        step=step,
                        iterations=iterations,
                        loss=last_loss,
                        it_per_s=it_per_s,
                        tflops=tflops,
                    )
                    last_report = now

                if step == 1 or step == iterations or step % max(1, iterations // 16) == 0:
                    ckpt = {
                        "step": step,
                        "loss": last_loss,
                        "gradient": last_sketch,
                    }
                    checkpoints.append(ckpt)
                    leaves.append(json.dumps(ckpt, separators=(",", ":"), sort_keys=True).encode("utf-8"))
                    if DEBUG_MODE:
                        LOG.info("step %s/%s loss=%.6f  %.2f it/s  %.3f TFLOPS", step, iterations, last_loss, it_per_s, tflops)
            except RuntimeError as exc:
                if universal and is_cuda_oom_error(exc):
                    skip_universal_oom_round(profile, exc)
                message = str(exc).lower()
                if "out of memory" not in message or oom_retries >= 6:
                    raise
                oom_retries += 1
                if profile.device.type == "cuda":
                    torch.cuda.empty_cache()
                micro = max(1, micro // 2)
                accum = accum * 2
                optimizer.zero_grad(set_to_none=True)
                LOG.warning("OOM: reducing micro-batch to %s, accumulation=%s", micro, accum)

    finally:
        if INTENSITY is not None:
            INTENSITY.end_training()

    try:
        loss_after_f = run_eval()
    except RuntimeError as exc:
        if universal and is_cuda_oom_error(exc):
            skip_universal_oom_round(profile, exc)
        raise
    except Exception:
        release_host_and_device_memory()
        raise
    if not (loss_after_f == loss_after_f) or loss_after_f in (float("inf"), float("-inf")):
        LOG.warning("eval loss is non-finite after training; treating the round as not improved")
        loss_after_f = loss_before_f
    if loss_after_f >= loss_before_f:
        LOG.warning(
            "eval loss did not improve (%.6f -> %.6f); proof will not be submitted",
            loss_before_f,
            loss_after_f,
        )

    LOG.info(
        "training complete  loss %.6f -> %.6f  %.2f it/s  %.3f TFLOPS",
        loss_before_f,
        loss_after_f,
        it_per_s,
        tflops,
    )
    cpu_state = snapshot_model_state_dict(model)
    if export_metadata is None and isinstance(model, LoraAdapterModel):
        export_metadata = model.export_metadata()
    _release_train_round_objects(
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        criterion=criterion,
        features=features,
        labels=labels,
        paid_dataset=paid_dataset,
    )
    model = None
    optimizer = None
    scaler = None
    criterion = None
    features = None
    labels = None
    paid_dataset = None

    model_path = artifact_dir / "model.safetensors"
    if export_metadata:
        save_state_dict_safetensors(cpu_state, model_path, metadata=export_metadata)
    else:
        save_state_dict_safetensors(cpu_state, model_path)
    cpu_state = None
    root = merkle_root(leaves)
    (artifact_dir / "merkle.json").write_text(
        json.dumps(
            {
                "root": hex_of(root),
                "checkpoints": checkpoints,
                "loss_before": loss_before_f,
                "loss_after": loss_after_f,
                "iterations": iterations,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if DASHBOARD is not None:
        DASHBOARD.set_training(
            step=iterations,
            iterations=iterations,
            loss=loss_after_f,
            it_per_s=it_per_s,
            tflops=tflops,
        )
        DASHBOARD.set_status("Proof ready")
    return TrainResult(
        loss_before=loss_to_u64(loss_before_f),
        loss_after=loss_to_u64(loss_after_f),
        gradient=last_sketch,
        iterations=iterations,
        merkle=root,
        model_path=model_path,
        checkpoints=checkpoints,
        last_loss=loss_after_f,
        it_per_s=it_per_s,
        tflops=tflops,
    )


def _release_train_round_objects(
    *,
    model: Any = None,
    optimizer: Any = None,
    scaler: Any = None,
    criterion: Any = None,
    features: Any = None,
    labels: Any = None,
    paid_dataset: Any = None,
) -> None:
    try:
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
    except Exception:
        pass
    try:
        if model is not None:
            model.to("cpu")
    except Exception:
        pass
    del model, optimizer, scaler, criterion, features, labels, paid_dataset
    release_host_and_device_memory()


# ---------------------------------------------------------------------------
# Chain client
# ---------------------------------------------------------------------------

def resolve_pallet_name(substrate: SubstrateInterface) -> str:
    names = []
    try:
        names = [item.get("name") for item in substrate.get_metadata_modules()]
    except Exception:
        names = []
    for candidate in (PALLET, "BitaiPouw", "Pouw", "BitAIPouw"):
        if candidate in names:
            return candidate
    for name in names:
        if name and "pouw" in name.lower():
            return name
    raise RuntimeError(
        "node is missing pallet-bitai-pouw in metadata. Available pallets: "
        + ", ".join(str(n) for n in names)
        + ". Rebuild and start the current node."
    )


class ChainClient:
    def __init__(self, url: str) -> None:
        self.url = url
        self.substrate: Optional[SubstrateInterface] = None
        self.pallet = PALLET
        self._submit_lock = threading.RLock()

    def connect(self, timeout_s: float = 60.0, *, quiet: bool = False) -> SubstrateInterface:
        deadline = time.time() + timeout_s
        last_error: Optional[Exception] = None
        if DASHBOARD is not None and not quiet:
            DASHBOARD.set_rpc("CONNECTING")
            DASHBOARD.set_status("Connecting to node")
        while time.time() < deadline:
            try:
                substrate = SubstrateInterface(url=self.url, ss58_format=SS58_FORMAT)
                substrate.init_runtime()
                self.substrate = substrate
                self.pallet = resolve_pallet_name(substrate)
                if DASHBOARD is not None:
                    DASHBOARD.set_rpc("ONLINE")
                if not quiet:
                    LOG.info("connected to %s, pallet %s", self.url, self.pallet)
                return substrate
            except Exception as exc:  # noqa: BLE001 - reconnect until the node is up
                last_error = exc
                if DASHBOARD is not None and not quiet:
                    DASHBOARD.set_rpc("OFFLINE")
                if not quiet:
                    LOG.warning("waiting for node at %s (%s)", self.url, exc)
                time.sleep(2)
        if DASHBOARD is not None and not quiet:
            DASHBOARD.set_rpc("OFFLINE")
        raise RuntimeError(f"cannot connect to {self.url}: {last_error}")

    @property
    def api(self) -> SubstrateInterface:
        if self.substrate is None:
            return self.connect()
        return self.substrate

    def close(self) -> None:
        substrate = self.substrate
        self.substrate = None
        if substrate is None:
            return
        close = getattr(substrate, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

    def reconnect(self, timeout_s: float = 30.0) -> SubstrateInterface:
        LOG.warning("reconnecting miner RPC to %s", self.url)
        self.close()
        return self.connect(timeout_s=timeout_s, quiet=True)

    def run(self, fn: Callable[[SubstrateInterface], Any], *, retry: bool = True) -> Any:
        try:
            return fn(self.api)
        except Exception as exc:  # noqa: BLE001
            if not retry or not is_transport_error(exc):
                raise
            LOG.warning("RPC transport failed (%s); reconnecting once", exc)
            self.reconnect()
            return fn(self.api)

    def query(self, storage: str, params: Optional[list[Any]] = None) -> Any:
        def _query(substrate: SubstrateInterface) -> Any:
            return unwrap(substrate.query(self.pallet, storage, params or []))

        return self.run(_query)

    def query_map(self, storage: str, params: Optional[list[Any]] = None) -> Any:
        def _query_map(substrate: SubstrateInterface) -> Any:
            return substrate.query_map(self.pallet, storage, params or [])

        return self.run(_query_map)

    def block_number(self) -> int:
        def _header(substrate: SubstrateInterface) -> int:
            header = substrate.get_block_header()
            number = header["header"]["number"]
            if isinstance(number, str):
                return int(number, 16) if number.startswith("0x") else int(number)
            return int(number)

        return self.run(_header)

    def wait_for_block_after(self, block: int, timeout_s: float = 90.0) -> int:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            now = self.block_number()
            if now > block:
                return now
            time.sleep(1)
        raise TimeoutError(f"block after #{block} did not arrive")

    def account_is_open(self, address: str) -> bool:
        try:
            info = unwrap(
                self.run(lambda substrate: substrate.query("System", "Account", [address]))
            )
        except Exception:
            return False
        if not isinstance(info, dict):
            return False
        providers = int(info.get("providers") or 0)
        sufficients = int(info.get("sufficients") or 0)
        return providers > 0 or sufficients > 0

    def account_balance(self, address: str) -> dict[str, int]:
        info = unwrap(
            self.run(lambda substrate: substrate.query("System", "Account", [address]))
        )
        return parse_account_balance(info)

    def submit_unsigned(self, call_function: str, params: dict[str, Any]) -> Any:
        def _submit(substrate: SubstrateInterface) -> Any:
            call = substrate.compose_call(
                call_module=self.pallet,
                call_function=call_function,
                call_params=params,
            )
            extrinsic = substrate.create_unsigned_extrinsic(call=call)
            receipt = substrate.submit_extrinsic(extrinsic, wait_for_inclusion=True)
            if receipt.is_success:
                LOG.info("%s included in block %s", call_function, receipt.block_hash)
                return receipt
            raise RuntimeError(f"{call_function} failed: {receipt.error_message}")

        with self._submit_lock:
            return self.run(_submit)

    def _pending_nonce(self, address: str) -> Optional[int]:
        try:
            value = self.rpc_result("system_accountNextIndex", [address])
            return int(value or 0)
        except Exception as exc:  # noqa: BLE001
            if DEBUG_MODE:
                LOG.debug("pending nonce unavailable for %s: %s", address, exc)
            return None

    def _create_signed_extrinsic(
        self,
        substrate: SubstrateInterface,
        call: Any,
        keypair: Keypair,
        nonce: Optional[int],
    ) -> Any:
        if nonce is None:
            return substrate.create_signed_extrinsic(call=call, keypair=keypair)
        try:
            return substrate.create_signed_extrinsic(call=call, keypair=keypair, nonce=nonce)
        except TypeError:
            return substrate.create_signed_extrinsic(call=call, keypair=keypair)

    def submit(self, keypair: Keypair, call_function: str, params: dict[str, Any]) -> Any:
        last_error: Optional[Exception] = None
        variants = [params]
        if "tier" in params and isinstance(params["tier"], str):
            alt = dict(params)
            alt["tier"] = {params["tier"]: None}
            variants.append(alt)
        with self._submit_lock:
            for variant in variants:
                retried_priority = False
                while True:
                    try:
                        def _submit(substrate: SubstrateInterface, call_params: dict[str, Any] = variant) -> Any:
                            call = substrate.compose_call(
                                call_module=self.pallet,
                                call_function=call_function,
                                call_params=call_params,
                            )
                            nonce = self._pending_nonce(keypair.ss58_address)
                            extrinsic = self._create_signed_extrinsic(substrate, call, keypair, nonce)
                            return substrate.submit_extrinsic(extrinsic, wait_for_inclusion=True)

                        receipt = self.run(_submit)
                        if receipt.is_success:
                            if call_function in {"reveal_proof", "verify_proof"}:
                                ui_accepted("%s included in block %s", call_function, receipt.block_hash)
                            else:
                                LOG.info("%s included in block %s", call_function, receipt.block_hash)
                            return receipt
                        last_error = RuntimeError(f"{call_function} failed: {receipt.error_message}")
                        if (not retried_priority) and is_priority_too_low_error(receipt.error_message):
                            retried_priority = True
                            LOG.warning(
                                "%s rejected (%s); refreshing pending nonce and retrying once",
                                call_function,
                                receipt.error_message,
                            )
                            time.sleep(PRIORITY_RETRY_BACKOFF_S)
                            continue
                        break
                    except (SubstrateRequestException, ValueError, TypeError, RuntimeError) as exc:
                        last_error = exc
                        if (not retried_priority) and is_priority_too_low_error(exc):
                            retried_priority = True
                            LOG.warning(
                                "%s rejected (%s); refreshing pending nonce and retrying once",
                                call_function,
                                exc,
                            )
                            time.sleep(PRIORITY_RETRY_BACKOFF_S)
                            continue
                        break
        raise RuntimeError(str(last_error))

    def rpc_result(self, method: str, params: Optional[list[Any]] = None) -> Any:
        def _rpc(substrate: SubstrateInterface) -> Any:
            response = substrate.rpc_request(method, params or [])
            if isinstance(response, dict) and "error" in response and response.get("result") is None:
                raise RuntimeError(f"{method} failed: {response['error']}")
            if isinstance(response, dict) and "result" in response:
                return unwrap(response["result"])
            return unwrap(response)

        return self.run(_rpc)

    def max_miner_slots(self) -> int:
        for constant in ("MaxActiveMiners", "MaxMinerSlots"):
            try:
                value = unwrap(
                    self.run(lambda substrate, name=constant: substrate.get_constant(self.pallet, name))
                )
                slots = int(value or 0)
                if slots > 0:
                    return slots
            except Exception:
                continue
        return DEFAULT_MINER_SLOTS

    def count_round_commits(self, round_index: int) -> Optional[int]:
        try:
            mapped = self.query_map("Commits", [round_index])
        except Exception:
            return None
        count = 0
        try:
            for _key, _value in mapped:
                count += 1
        except Exception:
            return None
        return count

    def network_snapshot(self) -> dict[str, Any]:
        health = {}
        try:
            health = self.rpc_result("system_health") or {}
        except Exception:
            health = {}
        if not isinstance(health, dict):
            health = {}

        peer_count: Optional[int] = None
        if "peers" in health:
            try:
                peer_count = int(health.get("peers") or 0)
            except (TypeError, ValueError):
                peer_count = None
        if peer_count is None:
            try:
                peers = self.rpc_result("system_peers") or []
                if isinstance(peers, list):
                    peer_count = len(peers)
            except Exception:
                peer_count = None

        syncing = bool(health.get("isSyncing"))
        current_round = int(self.query("CurrentRound") or 0)
        difficulty = int(self.query("Difficulty") or 0)
        block = self.block_number()
        active_miners = None
        for storage in ("ActiveMiners", "MinerCount"):
            try:
                active_miners = int(self.query(storage) or 0)
                break
            except Exception:
                continue
        if active_miners is None:
            active_miners = self.count_round_commits(current_round)
        return {
            "rpc_status": "ONLINE",
            "sync_status": "Syncing" if syncing else "Synced",
            "peer_count": peer_count,
            "active_miners": active_miners,
            "miner_slots": self.max_miner_slots(),
            "round": current_round,
            "block": block,
            "difficulty": difficulty,
        }

    def round_state(self) -> dict[str, Any]:
        current_round = int(self.query("CurrentRound") or 0)
        task_id = int(self.query("CurrentTaskId") or 0)
        task = self.query("Tasks", [task_id]) or {}
        miner_tier_required = enum_name(task.get("tier", "Tier1")) if isinstance(task, dict) else "Tier1"
        return {
            "block": self.block_number(),
            "round": current_round,
            "round_start": int(self.query("RoundStartBlock") or 0),
            "seed": as_bytes32(self.query("RoundSeed")),
            "difficulty": int(self.query("Difficulty") or 1000),
            "task_id": task_id,
            "fallback": bool(self.query("FallbackActive")),
            "bond_required": bool(self.query("BondRequired")),
            "task": task if isinstance(task, dict) else {},
            "task_tier": miner_tier_required,
            "model_cid": decode_cid(task.get("model_cid")) if isinstance(task, dict) else "",
            "data_cid": decode_cid(task.get("data_cid")) if isinstance(task, dict) else "",
        }

    def miner_info(self, address: str) -> Optional[dict[str, Any]]:
        # commit_proof reads BitaiPouw.Miners (MinerInfo). OpenedMinerAccounts is not registration.
        info = unwrap(
            self.run(lambda substrate: substrate.query(self.pallet, MINERS_STORAGE, [address]))
        )
        return info if isinstance(info, dict) else None

    def remaining_blocks(self, block: int) -> int:
        return BLOCKS_PER_ROUND - (block % BLOCKS_PER_ROUND)


def looks_like_mnemonic(wallet: str) -> bool:
    words = wallet.split()
    return len(words) in MNEMONIC_WORD_COUNTS and all(word.isalpha() for word in words)


def load_keypair(wallet: str) -> Keypair:
    wallet = wallet.strip()
    if not wallet:
        raise ValueError("wallet is not set")
    if looks_like_mnemonic(wallet):
        return Keypair.create_from_mnemonic(wallet, ss58_format=SS58_FORMAT)
    if wallet.startswith("//") or " " in wallet:
        return Keypair.create_from_uri(wallet, ss58_format=SS58_FORMAT)
    if wallet.startswith("0x") and len(wallet) == 66:
        return Keypair.create_from_seed(wallet, ss58_format=SS58_FORMAT)
    # SS58 address alone cannot sign. Treat unknown strings as URI/mnemonic.
    try:
        return Keypair.create_from_uri(wallet, ss58_format=SS58_FORMAT)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(
            "signing requires a URI (e.g. //Alice), a mnemonic, or a 0x seed; "
            f"an SS58 address alone is not enough ({exc})"
        ) from exc


def wallet_env_path() -> Path:
    override = os.environ.get("BITAI_WALLET_FILE", "").strip()
    return Path(override) if override else WALLET_ENV_PATH


def parse_wallet_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def restrict_wallet_permissions(path: Path) -> None:
    # Native Windows cannot represent Unix mode 0o600; NTFS uses ACLs instead.
    if os.name == "nt":
        return
    try:
        os.chmod(path, 0o600)
    except OSError as exc:
        raise RuntimeError(f"cannot set private permissions on {path}: {exc}") from exc
    mode = path.stat().st_mode & 0o777
    if mode != 0o600:
        raise RuntimeError(f"{path} must be chmod 600, found {oct(mode)}")


def load_saved_wallet(path: Optional[Path] = None) -> Optional[str]:
    wallet_path = path or wallet_env_path()
    if not wallet_path.is_file():
        return None
    restrict_wallet_permissions(wallet_path)
    values = parse_wallet_env(wallet_path)
    suri = (values.get("BITAI_SURI") or values.get("SURI") or "").strip()
    if not suri:
        raise RuntimeError(
            f"{wallet_path} exists but does not contain BITAI_SURI. "
            "Restore the file from backup or delete it to create a new wallet."
        )
    load_keypair(suri)
    return suri


def write_wallet_env(path: Path, suri: str, address: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    extras: dict[str, str] = {}
    if path.is_file():
        try:
            extras = parse_wallet_env(path)
        except OSError:
            extras = {}
    extras.pop("BITAI_SURI", None)
    extras.pop("SURI", None)
    extras.pop("BITAI_ADDRESS", None)
    extra_lines = "".join(
        f'{key}="{value}"\n' for key, value in extras.items() if key and value
    )
    content = (
        "# bitAI miner wallet. Keep this file private. Never commit it to Git.\n"
        f'BITAI_SURI="{suri}"\n'
        f'BITAI_ADDRESS="{address}"\n'
        f"{extra_lines}"
    )
    old_umask = os.umask(0o077)
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.chmod(tmp_path, 0o600)
        tmp_path.replace(path)
        restrict_wallet_permissions(path)
    finally:
        os.umask(old_umask)
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def generate_wallet() -> tuple[str, Keypair]:
    mnemonic = Keypair.generate_mnemonic()
    keypair = Keypair.create_from_mnemonic(mnemonic, ss58_format=SS58_FORMAT)
    return mnemonic, keypair


def _wallet_console() -> Any:
    if Console is None:
        return None
    return Console(highlight=False, soft_wrap=True)


def display_new_wallet(address: str, mnemonic: str) -> None:
    words = mnemonic.split()
    numbered = [f"{index:2d}. {word}" for index, word in enumerate(words, start=1)]
    rows = []
    for start in range(0, len(numbered), 3):
        rows.append("   ".join(f"{item:<18}" for item in numbered[start : start + 3]).rstrip())
    phrase_block = "\n".join(rows)
    warning = (
        "Write these 12 words down offline on paper and store them somewhere safe.\n"
        "Never share them. Anyone with this phrase can control this wallet.\n"
        "bitAI will not show this recovery phrase again."
    )
    console = _wallet_console()
    if console is not None and Panel is not None and Text is not None and box is not None:
        body = Text()
        body.append("Public BTAI Address\n", style="bold cyan")
        body.append(f"{address}\n\n", style="bold white")
        body.append("12-Word Secret Recovery Phrase\n", style="bold yellow")
        body.append(f"{phrase_block}\n\n", style="bold white")
        body.append(warning, style="bold red")
        console.print()
        console.print(
            Panel(
                body,
                title="[bold yellow] FIRST-RUN WALLET — SAVE THIS NOW [/bold yellow]",
                border_style="bold red",
                box=box.DOUBLE,
                padding=(1, 2),
            )
        )
        console.print()
        return

    width = 74
    line = "═" * width
    print()
    print(f"╔{line}╗")
    print(f"║{' FIRST-RUN WALLET — SAVE THIS NOW ':^{width}}║")
    print(f"╠{line}╣")
    print(f"║{' Public BTAI Address':<{width}}║")
    print(f"║ {address:<{width - 1}}║")
    print(f"║{'':<{width}}║")
    print(f"║{' 12-Word Secret Recovery Phrase':<{width}}║")
    for row in rows:
        print(f"║ {row:<{width - 1}}║")
    print(f"║{'':<{width}}║")
    for warning_line in warning.splitlines():
        print(f"║ {warning_line:<{width - 1}}║")
    print(f"╚{line}╝")
    print()


def confirm_recovery_phrase_saved() -> None:
    prompt = "Type START once you have safely written down your 12-word recovery phrase: "
    if not sys.stdin.isatty():
        raise RuntimeError(
            "first-run wallet setup needs an interactive terminal so you can confirm START"
        )
    while True:
        try:
            answer = input(prompt)
        except EOFError as exc:
            raise RuntimeError("wallet confirmation was cancelled") from exc
        if answer == WALLET_CONFIRMATION:
            return
        print("Please type START exactly, in capital letters, after you have written the 12 words down.")


def onboard_wallet(path: Optional[Path] = None) -> str:
    wallet_path = path or wallet_env_path()
    saved = load_saved_wallet(wallet_path)
    if saved:
        address = load_keypair(saved).ss58_address
        print(f"Using saved wallet {address}")
        print("The recovery phrase stays in .wallet.env and is not shown again.")
        return saved

    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise RuntimeError(
            "no local wallet found. Run ./start-miner.sh in a terminal to create one, "
            "or pass a development account such as ./start-miner.sh --dev //Alice"
        )

    mnemonic, keypair = generate_wallet()
    display_new_wallet(keypair.ss58_address, mnemonic)
    confirm_recovery_phrase_saved()
    write_wallet_env(wallet_path, mnemonic, keypair.ss58_address)
    print(f"Wallet saved to {wallet_path} with private permissions (chmod 600).")
    print(f"Public BTAI Address: {keypair.ss58_address}")
    return mnemonic


def resolve_suri(explicit: Optional[str] = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    env_suri = os.environ.get("BITAI_SURI", "").strip()
    if env_suri:
        return env_suri
    saved = load_saved_wallet()
    if saved:
        return saved
    return onboard_wallet()


def ensure_wallet_cli() -> int:
    try:
        suri = onboard_wallet()
        address = load_keypair(suri).ss58_address
    except Exception as exc:  # noqa: BLE001
        print(f"Wallet setup failed: {exc}", file=sys.stderr)
        return 1
    print(f"Wallet ready: {address}")
    return 0


def ensure_account_open(chain: ChainClient, keypair: Keypair) -> None:
    if chain.account_is_open(keypair.ss58_address):
        return
    LOG.info("opening Fair Launch account with 0 BTAI for %s", keypair.ss58_address)
    chain.submit_unsigned("open_miner_account", {"who": keypair.ss58_address})


def validator_info(chain: ChainClient, address: str) -> Optional[dict[str, Any]]:
    info = chain.query("Validators", [address])
    return info if isinstance(info, dict) else None


SESSION_KEY_SETUP_LOGGED: set[str] = set()


def validator_has_session_keys(chain: ChainClient, address: str) -> bool:
    try:
        keys = unwrap(
            chain.run(lambda substrate: substrate.query("Session", "NextKeys", [address]))
        )
    except Exception:
        return False
    return bool(keys)


def log_session_key_setup(address: str) -> None:
    if address in SESSION_KEY_SETUP_LOGGED:
        return
    SESSION_KEY_SETUP_LOGGED.add(address)
    LOG.warning(
        "validator %s is registered for proof checks, but it has no Aura/GRANDPA session keys yet",
        address,
    )
    LOG.warning(
        "to enter permissionless block production, run the local node with --validator and "
        "--rpc-methods unsafe, then call author_rotateKeys and submit session.setKeys"
    )
    LOG.warning(
        'curl -H "Content-Type: application/json" '
        '-d \'{"id":1,"jsonrpc":"2.0","method":"author_rotateKeys","params":[]}\' '
        "http://127.0.0.1:9944"
    )
    LOG.warning(
        "submit session.setKeys in Polkadot.js Apps with the returned Aura (Sr25519) and "
        "GRANDPA (Ed25519) public keys plus the ownership proof; keys apply after the "
        "session delay, then pallet_session rotates the set every 50 blocks"
    )


def ensure_validator_session_keys(chain: ChainClient, keypair: Keypair) -> None:
    if validator_has_session_keys(chain, keypair.ss58_address):
        return
    log_session_key_setup(keypair.ss58_address)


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
    wait_until_local_synced(chain)
    result = local_author_rpc(chain.url, "author_rotateKeys")
    LOG.info("author_rotateKeys returned %s", result)
    return str(result)


def ensure_block_producer_session_keys(chain: ChainClient, keypair: Keypair) -> None:
    local_author_http_url(chain.url)
    wait_until_local_synced(chain)
    aura, grandpa = session_keypairs()
    keys_hex = "0x" + (aura.public_key + grandpa.public_key).hex()
    next_keys = None
    try:
        next_keys = unwrap(
            chain.run(lambda substrate: substrate.query("Session", "NextKeys", [keypair.ss58_address]))
        )
    except Exception:
        next_keys = None
    on_chain_hex = _session_key_hex(next_keys)
    if on_chain_hex and on_chain_hex.lower() == keys_hex.lower() and local_keystore_has_session_keys(
        chain.url, keys_hex
    ):
        LOG.info("session keys already match the local keystore; skipping author_rotateKeys")
        return
    if on_chain_hex and local_keystore_has_session_keys(chain.url, on_chain_hex):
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
    wait_until_local_synced(chain)
    ensure_block_producer_session_keys(chain, keypair)
    if block_producer_info(chain, keypair.ss58_address) is not None:
        LOG.info("block producer %s is already registered", keypair.ss58_address)
        return
    submit_with_pending_nonce(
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


def miner_record_present(info: Optional[dict[str, Any]]) -> bool:
    """True only when Miners holds an active MinerInfo record.

    `commit_proof` returns NotMiner when the record is missing or `active` is false.
    """
    if not isinstance(info, dict) or not info:
        return False
    if not all(key in info for key in ("tier", "bonded", "active")):
        return False
    return bool(info.get("active"))


def miner_record_inactive(info: Optional[dict[str, Any]]) -> bool:
    """True when Miners still holds a stale record with active == False."""
    if not isinstance(info, dict) or not info:
        return False
    if not all(key in info for key in ("tier", "bonded", "active")):
        return False
    return info.get("active") is False


def extrinsic_error_message(receipt: Any = None, exc: Optional[BaseException] = None) -> str:
    if receipt is not None:
        message = getattr(receipt, "error_message", None)
        if message:
            return str(message)
    if exc is not None:
        return str(exc)
    return "unknown error"


def account_balance_is_zero(chain: ChainClient, address: str) -> bool:
    try:
        balance = chain.account_balance(address)
    except Exception:
        return False
    free = int(balance.get("free") or 0)
    total = int(balance.get("total") or 0)
    return free == 0 and total == 0


def required_miner_bond_planck(active_miners: int) -> int:
    """Return the staged MinerBond in planck for the current active miner count."""
    count = max(0, int(active_miners))
    if count < MINER_BOND_TIER_MID_MINERS:
        return 1 * UNIT
    if count < MINER_BOND_TIER_HIGH_MINERS:
        return 100 * UNIT
    return 1_000 * UNIT


def required_miner_bond_btai(active_miners: int) -> int:
    return required_miner_bond_planck(active_miners) // UNIT


def active_miner_count(chain: ChainClient) -> int:
    try:
        return int(chain.query("MinerCount") or 0)
    except Exception:
        return 0


def log_register_miner_failure(chain: ChainClient, address: str, error_message: str) -> None:
    LOG.error("register_miner failed: %s", error_message)
    lowered = error_message.lower()
    if any(
        token in error_message or token.lower() in lowered
        for token in ("Inability to pay some fees", "BadOrigin", "Module")
    ):
        LOG.error("register_miner extrinsic error: %s", error_message)
    if any(token in error_message for token in ("InsufficientBond", "InsufficientBalance")):
        active = active_miner_count(chain)
        bond_btai = required_miner_bond_btai(active)
        LOG.error(
            "register_miner requires the current staged MinerBond of %s BTAI "
            "(%s active miners; tiers 1 / 100 / 1,000 BTAI)",
            bond_btai,
            active,
        )
    if account_balance_is_zero(chain, address):
        LOG.error("%s", ZERO_BALANCE_REGISTER_HINT)


def log_register_miner_receipt(receipt: Any) -> None:
    """Always surface the exact register_miner inclusion result in logs / TUI Events."""
    success = getattr(receipt, "is_success", None)
    error_message = getattr(receipt, "error_message", None)
    block_hash = getattr(receipt, "block_hash", None)
    LOG.info(
        "register_miner receipt is_success=%s error_message=%s block_hash=%s",
        success,
        error_message,
        block_hash,
    )


def submit_register_miner(chain: ChainClient, keypair: Keypair, tier: str) -> Any:
    """Submit register_miner and wait until the extrinsic is included in a block."""
    variants: list[dict[str, Any]] = [{"tier": tier}, {"tier": {tier: None}}]
    last_error: Optional[BaseException] = None
    last_message = "unknown error"
    address = keypair.ss58_address
    for index, params in enumerate(variants):
        try:
            def _register(substrate: SubstrateInterface, call_params: dict[str, Any] = params) -> Any:
                call = substrate.compose_call(
                    call_module=chain.pallet,
                    call_function="register_miner",
                    call_params=call_params,
                )
                nonce = chain._pending_nonce(keypair.ss58_address)
                extrinsic = chain._create_signed_extrinsic(substrate, call, keypair, nonce)
                return substrate.submit_extrinsic(extrinsic, wait_for_inclusion=True)

            retried_priority = False
            while True:
                try:
                    with chain._submit_lock:
                        receipt = chain.run(_register)
                    break
                except (SubstrateRequestException, ValueError, TypeError, RuntimeError) as retry_exc:
                    if (not retried_priority) and is_priority_too_low_error(retry_exc):
                        retried_priority = True
                        LOG.warning(
                            "register_miner rejected (%s); refreshing pending nonce and retrying once",
                            retry_exc,
                        )
                        time.sleep(PRIORITY_RETRY_BACKOFF_S)
                        continue
                    raise
        except (SubstrateRequestException, ValueError, TypeError) as exc:
            last_error = exc
            last_message = extrinsic_error_message(exc=exc)
            LOG.error(
                "register_miner receipt is_success=False error_message=%s",
                last_message,
            )
            encoding_error = isinstance(exc, (ValueError, TypeError))
            if encoding_error and index + 1 < len(variants):
                continue
            log_register_miner_failure(chain, address, last_message)
            raise RuntimeError(f"register_miner failed: {last_message}") from exc

        if receipt is None:
            last_message = "register_miner returned no receipt"
            LOG.error("register_miner receipt is_success=False error_message=%s", last_message)
            log_register_miner_failure(chain, address, last_message)
            raise RuntimeError(last_message)

        log_register_miner_receipt(receipt)
        if receipt.is_success:
            LOG.info("register_miner included in block %s", receipt.block_hash)
            return receipt

        last_message = extrinsic_error_message(receipt=receipt)
        log_register_miner_failure(chain, address, last_message)
        info = chain.miner_info(address)
        if miner_record_present(info):
            LOG.info("register_miner already present in Miners for %s", address)
            return receipt
        if miner_record_inactive(info) or "AlreadyMiner" in last_message:
            LOG.warning(
                "register_miner failed with %s for %s; stale inactive Miners record will be cleared",
                last_message,
                address,
            )
        raise RuntimeError(f"register_miner failed: {last_message}")

    log_register_miner_failure(chain, address, last_message)
    raise RuntimeError(f"register_miner failed: {last_message}") from last_error


def wait_for_miner_registration(
    chain: ChainClient,
    address: str,
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        info = chain.miner_info(address)
        if miner_record_present(info):
            return info  # type: ignore[return-value]
        time.sleep(1)
    raise TimeoutError(f"register_miner for {address} was not included on chain")


def is_not_miner_error(exc: BaseException) -> bool:
    return "NotMiner" in str(exc)


def not_miner_backoff_seconds(attempt: int) -> float:
    step = max(0, int(attempt))
    delay = NOT_MINER_BACKOFF_BASE_S * (2 ** min(step, 4))
    return min(NOT_MINER_BACKOFF_MAX_S, delay)


def _storage_flag(value: Any) -> bool:
    if isinstance(value, dict):
        if "jailed" in value:
            return bool(value.get("jailed"))
        if "slashed" in value:
            return bool(value.get("slashed"))
        return bool(value)
    return bool(value)


def validator_is_jailed(chain: ChainClient, address: str) -> bool:
    try:
        value = chain.query("JailedValidators", [address])
    except Exception as exc:  # noqa: BLE001
        if is_validator_jailed_error(exc):
            return True
        if DEBUG_MODE:
            LOG.debug("cannot read JailedValidators for %s: %s", address, exc)
        return False
    return _storage_flag(value)


def validator_is_slashed(chain: ChainClient, address: str) -> bool:
    try:
        value = chain.query("SlashedValidators", [address])
    except Exception as exc:  # noqa: BLE001
        if "ValidatorSlashed" in str(exc):
            return True
        if DEBUG_MODE:
            LOG.debug("cannot read SlashedValidators for %s: %s", address, exc)
        return False
    return _storage_flag(value)


def validator_cannot_resume(chain: ChainClient, address: str) -> bool:
    """True only for a current on-chain jail or slash, never for past downtime."""
    return validator_is_jailed(chain, address) or validator_is_slashed(chain, address)


def log_jailed_validator_guidance(role: str) -> None:
    if role == "both":
        LOG.error(
            "account is jailed for validation; downgrading --role both to miner-only so GPU mining continues uninterrupted"
        )
        LOG.error("%s", VALIDATOR_JAIL_GUIDANCE)
        return
    LOG.error("%s", VALIDATOR_JAIL_GUIDANCE)


def apply_startup_jail_policy(chain: ChainClient, keypair: Keypair, role: str) -> str:
    if role not in ("validator", "both"):
        return role
    address = keypair.ss58_address
    if not validator_cannot_resume(chain, address):
        info = validator_info(chain, address)
        if info is not None:
            LOG.info(
                "validator %s is eligible to resume validation after downtime or a v2.2.2 jail clear",
                address,
            )
        return role
    log_jailed_validator_guidance(role)
    if role == "both":
        return "miner"
    raise ValidatorJailedError(VALIDATOR_JAIL_GUIDANCE)


def ensure_registered_validator(chain: ChainClient, keypair: Keypair, bond_required: bool) -> None:
    ensure_account_open(chain, keypair)
    if validator_cannot_resume(chain, keypair.ss58_address):
        raise ValidatorJailedError(VALIDATOR_JAIL_GUIDANCE)
    info = validator_info(chain, keypair.ss58_address)
    if info is None:
        LOG.info("registering validator")
        try:
            chain.submit(keypair, "register_validator", {})
        except Exception as exc:  # noqa: BLE001
            if is_validator_jailed_error(exc):
                raise ValidatorJailedError(VALIDATOR_JAIL_GUIDANCE) from exc
            raise
        info = validator_info(chain, keypair.ss58_address)
    elif info.get("active") is False:
        LOG.info(
            "validator %s is registered but inactive after downtime; resuming validation on this round",
            keypair.ss58_address,
        )
    else:
        LOG.info("validator %s already registered; resuming validation", keypair.ss58_address)
    if bond_required and info is not None:
        bonded = info.get("bonded", 0)
        if int(bonded or 0) == 0:
            LOG.info("validator bond is required after bootstrap")
    ensure_validator_session_keys(chain, keypair)


def submit_unregister_miner(chain: ChainClient, keypair: Keypair) -> Any:
    """Submit unregister_miner and wait until the extrinsic is included."""
    address = keypair.ss58_address
    LOG.info("submitting unregister_miner for %s", address)
    try:
        receipt = chain.submit(keypair, "unregister_miner", {})
    except Exception as exc:  # noqa: BLE001
        message = extrinsic_error_message(exc=exc)
        LOG.error(
            "unregister_miner receipt is_success=False error_message=%s",
            message,
        )
        raise RuntimeError(f"unregister_miner failed: {message}") from exc
    LOG.info(
        "unregister_miner receipt is_success=True error_message=%s",
        getattr(receipt, "error_message", None),
    )
    return receipt


def clear_inactive_miner_and_reregister(
    chain: ChainClient,
    keypair: Keypair,
    tier: str,
) -> dict[str, Any]:
    """Drop a stale inactive Miners record, then register again."""
    address = keypair.ss58_address
    LOG.warning(
        "Miners record for %s has active=False; submitting unregister_miner then register_miner(%s)",
        address,
        tier,
    )
    submit_unregister_miner(chain, keypair)
    info = chain.miner_info(address)
    if miner_record_present(info) or miner_record_inactive(info):
        raise RuntimeError(f"unregister_miner for {address} did not clear the Miners record")
    submit_register_miner(chain, keypair, tier)
    info = wait_for_miner_registration(chain, address)
    if not miner_record_present(info):
        raise RuntimeError(f"register_miner for {address} was not included on chain")
    return info


def reregister_miner(chain: ChainClient, keypair: Keypair, tier: str, bond_required: bool) -> None:
    """Force unregister_miner -> register_miner, then post the bond if required."""
    ensure_account_open(chain, keypair)
    address = keypair.ss58_address
    info = chain.miner_info(address)
    if miner_record_present(info) or miner_record_inactive(info):
        submit_unregister_miner(chain, keypair)
    submit_register_miner(chain, keypair, tier)
    info = wait_for_miner_registration(chain, address)
    if not miner_record_present(info):
        raise RuntimeError(f"register_miner for {address} was not included on chain")
    if bond_required:
        bonded = info.get("bonded", 0) if isinstance(info, dict) else 0
        if int(bonded or 0) == 0:
            LOG.info("submitting mandatory MinerBond")
            chain.submit(keypair, "post_miner_bond", {})


def ensure_registered_miner(chain: ChainClient, keypair: Keypair, tier: str, bond_required: bool) -> None:
    ensure_account_open(chain, keypair)
    address = keypair.ss58_address
    info = chain.miner_info(address)
    if miner_record_inactive(info):
        info = clear_inactive_miner_and_reregister(chain, keypair, tier)
    elif not miner_record_present(info):
        active = active_miner_count(chain)
        LOG.info(
            "registering miner as %s; staged MinerBond %s BTAI (%s active miners)",
            tier,
            required_miner_bond_btai(active),
            active,
        )
        try:
            submit_register_miner(chain, keypair, tier)
        except RuntimeError as exc:
            latest = chain.miner_info(address)
            if "AlreadyMiner" in str(exc) and miner_record_inactive(latest):
                info = clear_inactive_miner_and_reregister(chain, keypair, tier)
            else:
                raise
        else:
            info = wait_for_miner_registration(chain, address)
        if not miner_record_present(info):
            raise RuntimeError(f"register_miner for {address} was not included on chain")
    if bond_required and miner_record_present(info):
        bonded = info.get("bonded", 0) if isinstance(info, dict) else 0
        if int(bonded or 0) == 0:
            LOG.info("submitting mandatory MinerBond")
            chain.submit(keypair, "post_miner_bond", {})


def ensure_registered_roles(
    chain: ChainClient,
    keypair: Keypair,
    role: str,
    tier: str,
    bond_required: bool,
) -> None:
    if role in ("miner", "both"):
        ensure_registered_miner(chain, keypair, tier, bond_required)
    if role == "both":
        if not miner_record_present(chain.miner_info(keypair.ss58_address)):
            raise RuntimeError("register_miner is not included yet; refusing validator-only registration")
        LOG.info("register_miner included; registering validator for --role both")
    if role in ("validator", "both"):
        ensure_registered_validator(chain, keypair, bond_required)


# Keep the historical helper names used by existing tests and call sites.
ensure_registered = ensure_registered_miner
ensure_validator_registered = ensure_registered_validator


def already_committed(chain: ChainClient, round_index: int, address: str) -> bool:
    return chain.query("Commits", [round_index, address]) is not None


def already_revealed(chain: ChainClient, round_index: int, address: str) -> bool:
    return chain.query("Reveals", [round_index, address]) is not None


def reveal_is_verified(chain: ChainClient, round_index: int, address: str) -> bool:
    record = chain.query("Reveals", [round_index, address])
    if not isinstance(record, dict):
        return False
    return bool(record.get("verified"))


def count_active_validators(chain: ChainClient) -> Optional[int]:
    try:
        mapped = chain.query_map("Validators")
    except Exception as exc:  # noqa: BLE001
        if DEBUG_MODE:
            LOG.debug("cannot count validators: %s", exc)
        return None
    count = 0
    try:
        for _key, value in mapped:
            info = unwrap(value)
            if isinstance(info, dict):
                if info.get("active", True):
                    count += 1
            elif info:
                count += 1
    except Exception as exc:  # noqa: BLE001
        if DEBUG_MODE:
            LOG.debug("cannot iterate validators: %s", exc)
        return None
    return count


def multiple_validators_active(chain: ChainClient) -> bool:
    count = count_active_validators(chain)
    if count is None:
        return True
    return count > 1


def proof_verify_jitter_seconds(validator: str, miner: str, round_index: int) -> float:
    """Spread verify_proof submissions when several validators are racing."""
    seed = f"{validator}|{round_index}|{miner}|{secrets.token_hex(4)}"
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    frac = int.from_bytes(digest[:8], "big") / float((1 << 64) - 1)
    delay = VERIFY_JITTER_MIN_S + frac * (VERIFY_JITTER_MAX_S - VERIFY_JITTER_MIN_S)
    return min(VERIFY_JITTER_MAX_S, max(VERIFY_JITTER_MIN_S, delay))


def maybe_mark_accepted(chain: ChainClient, keypair: Keypair, round_index: int, role: str) -> None:
    if DASHBOARD is None:
        return
    try:
        if reveal_is_verified(chain, round_index, keypair.ss58_address):
            already = round_index in DASHBOARD._accepted_seen
            DASHBOARD.note_accepted(round_index, role)
            if not already:
                ui_accepted("round %s proof verified", round_index)
    except Exception as exc:  # noqa: BLE001
        if DEBUG_MODE:
            LOG.warning("cannot read verification status: %s", exc)


def mine_one_round(
    chain: ChainClient,
    keypair: Keypair,
    profile: HardwareProfile,
    state: dict[str, Any],
) -> None:
    remaining = chain.remaining_blocks(state["block"])
    if INTENSITY is not None:
        INTENSITY.begin_round_work(remaining)
        INTENSITY.set_remaining_blocks(remaining)
    if DASHBOARD is not None:
        DASHBOARD.set_chain(state["round"], state["block"], state.get("difficulty"))
    round_start = int(state.get("round_start") or 0)
    if remaining < 4 or round_too_late_to_start(int(state["block"]), round_start):
        LOG.info(
            "too few blocks left in the round (%s, block %s, start %s), waiting for the next one",
            remaining,
            state["block"],
            round_start,
        )
        if DASHBOARD is not None:
            DASHBOARD.set_status("Waiting for next round")
        if INTENSITY is not None:
            INTENSITY.end_round_work()
        return
    if TIER_ORDER.get(profile.tier, 1) < TIER_ORDER.get(state["task_tier"], 1):
        LOG.warning(
            "hardware %s is below task requirement %s, skipping mining",
            profile.tier,
            state["task_tier"],
        )
        if INTENSITY is not None:
            INTENSITY.end_round_work()
        return
    if already_revealed(chain, state["round"], keypair.ss58_address):
        LOG.info("round %s is already revealed for this account", state["round"])
        maybe_mark_accepted(chain, keypair, state["round"], "miner")
        if INTENSITY is not None:
            INTENSITY.mark_proof_submitted()
        return

    iterations = max(int(state["difficulty"]), 1)
    artifact_dir = ARTIFACT_ROOT / f"round_{state['round']}"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    LOG.info(
        "round %s  task %s  difficulty %s  fallback=%s",
        state["round"],
        state["task_id"],
        iterations,
        state["fallback"],
    )
    if DEBUG_MODE:
        LOG.info("cid=%s/%s seed=%s", state["model_cid"], state["data_cid"], hex_of(state["seed"]))

    proof_path = artifact_dir / "proof.json"
    saved = None
    if proof_path.exists():
        try:
            saved = json.loads(proof_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            saved = None
    committed = already_committed(chain, state["round"], keypair.ss58_address)
    saved_ok = bool(saved) and saved_proof_matches_chain(saved, state, keypair)
    if committed and not saved_ok:
        LOG.error("commit exists, but local proof.json is missing or does not match this round seed")
        if INTENSITY is not None:
            INTENSITY.end_round_work()
        return
    if saved_ok:
        merkle = as_bytes32(saved["merkle_root"])
        loss_before = int(saved["loss_before"])
        loss_after = int(saved["loss_after"])
        gradient = [int(x) for x in saved["gradient"]]
        iterations_done = int(saved["iterations"])
        nonce = int(saved["nonce"])
        commitment = as_bytes32(saved["commitment"])
        model_path = Path(saved.get("model") or (artifact_dir / "model.safetensors"))
        assert_safe_model_path(model_path, must_exist=True)
        model_cid = str(saved.get("model_cid") or model_cid_from_file(model_path))
        LOG.info("using saved proof from %s", proof_path)
    else:
        if saved:
            LOG.warning(
                "ignoring stale proof.json for round %s; retraining for the current seed",
                state["round"],
            )
        try:
            result = train_round(
                profile,
                state["seed"],
                iterations,
                state["task_tier"],
                artifact_dir,
                model_cid=str(state.get("model_cid") or ""),
                data_cid=str(state.get("data_cid") or ""),
                fallback=bool(state.get("fallback")),
            )
        except RuntimeError as exc:
            LOG.warning("skipping round %s: %s", state["round"], exc)
            release_host_and_device_memory()
            if INTENSITY is not None:
                INTENSITY.end_round_work()
            return
        except Exception as exc:  # noqa: BLE001
            LOG.warning("skipping round %s after unexpected training error: %s", state["round"], exc)
            release_host_and_device_memory()
            if INTENSITY is not None:
                INTENSITY.end_round_work()
            return
        if result.loss_after >= result.loss_before:
            LOG.warning(
                "round %s loss did not improve (%s -> %s); skipping proof submission",
                state["round"],
                result.loss_before,
                result.loss_after,
            )
            if INTENSITY is not None:
                INTENSITY.end_round_work()
            return
        merkle = result.merkle
        loss_before = result.loss_before
        loss_after = result.loss_after
        gradient = result.gradient
        iterations_done = result.iterations
        nonce = secrets.randbits(64)
        try:
            output_path = prepare_round_publish_path(
                result.model_path,
                artifact_dir,
                round_index=int(state["round"]),
                account=keypair.ss58_address,
            )
        except Exception as exc:  # noqa: BLE001
            LOG.warning("skipping round %s: cannot prepare trained output (%s)", state["round"], exc)
            if INTENSITY is not None:
                INTENSITY.end_round_work()
            return
        try:
            model_cid = publish_model_cid(output_path)
        except Exception as exc:  # noqa: BLE001
            LOG.warning("IPFS upload failed for round %s (%s); using content-hash CID", state["round"], exc)
            try:
                model_cid = model_cid_from_file(output_path)
            except Exception as hash_exc:  # noqa: BLE001
                LOG.warning("skipping round %s: cannot hash trained output (%s)", state["round"], hash_exc)
                if INTENSITY is not None:
                    INTENSITY.end_round_work()
                return
        prune_round_outputs()
        commitment = proof_commitment(
            bytes(keypair.public_key),
            state["round"],
            merkle,
            loss_before,
            loss_after,
            gradient,
            iterations_done,
            nonce,
            model_cid.encode("utf-8"),
            state["seed"],
        )
        proof_path.write_text(
            json.dumps(
                {
                    "round": state["round"],
                    "merkle_root": hex_of(merkle),
                    "loss_before": loss_before,
                    "loss_after": loss_after,
                    "gradient": gradient,
                    "iterations": iterations_done,
                    "nonce": nonce,
                    "commitment": hex_of(commitment),
                    "model": str(result.model_path),
                    "output_path": str(output_path),
                    "model_cid": model_cid,
                    "seed": hex_of(state["seed"]),
                    "account": keypair.ss58_address,
                    "task_id": state["task_id"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    latest = chain.round_state()
    if latest["round"] != state["round"]:
        LOG.warning("round changed during training, aborting commit")
        if INTENSITY is not None:
            INTENSITY.end_round_work()
        return

    if DASHBOARD is not None:
        DASHBOARD.set_status("Submitting commit")
    if not already_committed(chain, state["round"], keypair.ss58_address):
        try:
            chain.submit(keypair, "commit_proof", {"commitment": hex_of(commitment)})
        except Exception as exc:  # noqa: BLE001
            if already_committed(chain, state["round"], keypair.ss58_address):
                LOG.info("commit_proof landed despite transport error: %s", exc)
            elif not is_not_miner_error(exc):
                raise
            else:
                LOG.warning("commit_proof failed: NotMiner; registering miner and retrying once")
                ensure_registered_miner(chain, keypair, profile.tier, bool(state.get("bond_required")))
                chain.submit(keypair, "commit_proof", {"commitment": hex_of(commitment)})
    commit_record = chain.query("Commits", [state["round"], keypair.ss58_address]) or {}
    commit_block = int(commit_record.get("block", chain.block_number()))
    LOG.info("commit_proof included in block %s", commit_block)

    if DASHBOARD is not None:
        DASHBOARD.set_status("Waiting to reveal")
    reveal_block = chain.wait_for_block_after(commit_block)
    if reveal_block <= commit_block:
        reveal_block = chain.wait_for_block_after(commit_block)
    latest = chain.round_state()
    if latest["round"] != state["round"]:
        LOG.warning("round closed before reveal_proof")
        if INTENSITY is not None:
            INTENSITY.end_round_work()
        return
    if already_revealed(chain, state["round"], keypair.ss58_address):
        maybe_mark_accepted(chain, keypair, state["round"], "miner")
        if INTENSITY is not None:
            INTENSITY.mark_proof_submitted()
        return

    if DASHBOARD is not None:
        DASHBOARD.set_status("Submitting reveal")
    chain.submit(
        keypair,
        "reveal_proof",
        {
            "merkle_root": hex_of(merkle),
            "loss_before": loss_before,
            "loss_after": loss_after,
            "gradient": bounded_vec_param(gradient),
            "iterations": iterations_done,
            "nonce": nonce,
            "model_cid": bounded_vec_param(list(model_cid.encode("utf-8"))),
        },
    )
    ui_accepted(
        "reveal_proof accepted in block %s  loss %s -> %s",
        reveal_block,
        loss_before,
        loss_after,
    )
    if DEBUG_MODE:
        LOG.info("merkle=%s", hex_of(merkle))
    if DASHBOARD is not None:
        DASHBOARD.note_accepted(int(state["round"]), "miner")
        DASHBOARD.set_status("Proof submitted")
    if INTENSITY is not None:
        INTENSITY.mark_proof_submitted()
    maybe_mark_accepted(chain, keypair, state["round"], "miner")


def iter_reveals(chain: ChainClient, round_index: int) -> list[tuple[str, dict[str, Any]]]:
    found: list[tuple[str, dict[str, Any]]] = []
    try:
        mapped = chain.query_map("Reveals", [round_index])
    except Exception as exc:  # noqa: BLE001
        LOG.warning("cannot read Reveals: %s", exc)
        return found
    for key, value in mapped:
        miner = unwrap(key)
        record = unwrap(value)
        if isinstance(miner, (list, tuple)):
            miner = miner[0] if miner else ""
        if isinstance(record, dict):
            found.append((str(miner), record))
    return found


def verify_canary_if_needed(
    chain: ChainClient,
    keypair: Keypair,
    state: dict[str, Any],
    gradient: list[int],
) -> None:
    canary = chain.query("Canary")
    if not canary:
        return
    voted = chain.query("CanaryVotes", [state["round"], keypair.ss58_address])
    if voted:
        return
    # Honest validators attest an independent recomputed gradient; copying the canary is slashed.
    canary_gradient = flatten_gradient((canary or {}).get("gradient"))
    local_gradient = exact_gradient_sketch(gradient)
    canary_similarity = (
        cosine_similarity_ppm(local_gradient, canary_gradient) if canary_gradient else 0
    )
    if canary_similarity >= SIMILARITY_THRESHOLD_PPM:
        LOG.warning(
            "local gradient matches the canary (%s ppm); refusing verify_canary to avoid a slash",
            canary_similarity,
        )
        return
    LOG.info(
        "canary round %s loss %s -> %s, submitting independent gradient sketch",
        state["round"],
        int((canary or {}).get("loss_before") or 0),
        int((canary or {}).get("loss_after") or 0),
    )
    try:
        chain.submit(
            keypair,
            "verify_canary",
            {"gradient": bounded_vec_param(exact_gradient_sketch(gradient))},
        )
    except Exception as exc:  # noqa: BLE001
        if is_validator_jailed_error(exc):
            raise ValidatorJailedError(VALIDATOR_JAIL_GUIDANCE) from exc
        LOG.warning("verify_canary failed: %s", exc)


def validate_round(
    chain: ChainClient,
    keypair: Keypair,
    profile: HardwareProfile,
    state: dict[str, Any],
) -> None:
    if DASHBOARD is not None:
        DASHBOARD.set_status("Validating")
        DASHBOARD.set_chain(state["round"], state["block"], state.get("difficulty"))
    if INTENSITY is not None:
        INTENSITY.begin_round_work(chain.remaining_blocks(state["block"]))
    reveals = iter_reveals(chain, state["round"])
    local: Optional[TrainResult] = None
    attempted: set[tuple[int, str]] = getattr(validate_round, "_attempted", set())
    validate_round._attempted = attempted  # type: ignore[attr-defined]

    def ensure_local() -> Optional[TrainResult]:
        nonlocal local
        if local is not None:
            return local
        artifact_dir = ARTIFACT_ROOT / f"validate_round_{state['round']}"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        try:
            local = train_round(
                profile,
                state["seed"],
                max(int(state["difficulty"]), 1),
                state["task_tier"],
                artifact_dir,
                model_cid=str(state.get("model_cid") or ""),
                data_cid=str(state.get("data_cid") or ""),
                fallback=bool(state.get("fallback")),
            )
        except RuntimeError as exc:
            LOG.warning("validator cannot train this round: %s", exc)
            return None
        return local

    try:
        trained = ensure_local()
        if trained is not None:
            verify_canary_if_needed(chain, keypair, state, trained.gradient)
        if not reveals:
            return
        apply_jitter = multiple_validators_active(chain)
        round_index = int(state["round"])
        for miner, record in reveals:
            if record.get("verified"):
                continue
            key = (round_index, str(miner))
            if key in attempted:
                continue
            LOG.info("validator checking proof from miner %s", miner)
            trained_local = ensure_local()
            if trained_local is None:
                return
            reported = flatten_gradient(record.get("gradient"))
            similarity = cosine_similarity_ppm(trained_local.gradient, reported)
            loss_before = int(record.get("loss_before") or 0)
            loss_after = int(record.get("loss_after") or 0)
            if loss_after >= loss_before:
                similarity = 0
            LOG.info("cosine similarity = %s ppm (threshold %s)", similarity, SIMILARITY_THRESHOLD_PPM)
            if similarity < SIMILARITY_THRESHOLD_PPM or loss_after >= loss_before:
                LOG.warning(
                    "skipping verify_proof for %s: similarity=%s ppm loss %s -> %s",
                    miner,
                    similarity,
                    loss_before,
                    loss_after,
                )
                attempted.add(key)
                continue
            if apply_jitter:
                delay = proof_verify_jitter_seconds(keypair.ss58_address, str(miner), round_index)
                LOG.debug("verify jitter %.3fs before checking miner %s", delay, miner)
                time.sleep(delay)
            if reveal_is_verified(chain, round_index, str(miner)):
                LOG.info("proof for %s already verified by another validator", miner)
                attempted.add(key)
                continue
            try:
                chain.submit(
                    keypair,
                    "verify_proof",
                    {"miner": miner, "gradient": bounded_vec_param(trained_local.gradient)},
                )
                attempted.add(key)
                ui_accepted("validator accepted proof from %s  similarity=%s ppm", miner, similarity)
                if DASHBOARD is not None:
                    DASHBOARD.note_accepted(round_index, "validator")
            except Exception as exc:  # noqa: BLE001
                if is_validator_jailed_error(exc):
                    raise ValidatorJailedError(VALIDATOR_JAIL_GUIDANCE) from exc
                if reveal_is_verified(chain, round_index, str(miner)):
                    LOG.info("proof for %s already verified by another validator", miner)
                    attempted.add(key)
                else:
                    LOG.warning("verify_proof failed for %s: %s", miner, exc)
    finally:
        if INTENSITY is not None:
            INTENSITY.end_round_work()


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    reject_suri_cli_flag(argv)
    parser = argparse.ArgumentParser(description="bitAI miner / validator client")
    parser.add_argument(
        "--url",
        "--rpc",
        dest="url",
        default=os.environ.get("BITAI_URL", DEFAULT_URL),
        help="WebSocket RPC endpoint. Defaults to the public mainnet RPC; use ws://127.0.0.1:9944 for a local node",
    )
    parser.add_argument(
        "--role",
        choices=("miner", "validator", "both"),
        default="both",
        help="miner, validator, or both (default: both)",
    )
    parser.add_argument("--max-rounds", type=int, default=0, help="0 = run indefinitely")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--debug", action="store_true", help="Show raw stack traces and extra diagnostics")
    parser.add_argument("--no-dashboard", action="store_true", help="Disable the live Rich dashboard")
    parser.add_argument(
        "--intensity",
        choices=INTENSITY_MODES,
        default=(os.environ.get("BITAI_INTENSITY") or "auto").strip().lower() or "auto",
        help="GPU intensity: light, medium, high, or auto (default: auto). Does not change training math.",
    )
    parser.add_argument(
        "--ensure-wallet",
        action="store_true",
        help="Create or load miner-client/.wallet.env, then exit",
    )
    parser.add_argument(
        "--ensure-ipfs",
        action="store_true",
        help="Install and start a local Kubo IPFS daemon if needed, then exit",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Local development mode: skip public IPFS gateways; baseline rounds use a cached bert-tiny checkpoint and skip the round when it is unavailable",
    )
    parser.add_argument(
        "--unregister-validator",
        action="store_true",
        help="Submit unregister_validator, wait for inclusion, recover the stored ValidatorBond, then exit",
    )
    parser.add_argument(
        "--re-register",
        action="store_true",
        help="Submit unregister_miner then register_miner, wait for inclusion, and exit",
    )
    parser.add_argument(
        "--register-block-producer",
        action="store_true",
        help="Wait for local sync, install session keys, and submit register_block_producer",
    )
    parser.add_argument(
        "--unregister-block-producer",
        action="store_true",
        help="Submit unregister_block_producer, wait for inclusion, then exit",
    )
    parser.add_argument(
        "--withdraw-block-producer-bond",
        action="store_true",
        help="Submit withdraw_block_producer_bond after the two-session cooldown, then exit",
    )
    parser.add_argument(
        "--rotate-keys",
        action="store_true",
        help="Call author_rotateKeys on http://127.0.0.1:9944 after local sync, then exit",
    )
    return parser.parse_args(argv)


def configure_logging(debug: bool, log_level: str) -> None:
    level = logging.DEBUG if debug else getattr(logging, log_level.upper(), logging.INFO)
    LOG.handlers.clear()
    LOG.setLevel(level)
    LOG.propagate = False
    logging.getLogger("substrateinterface").setLevel(logging.DEBUG if debug else logging.WARNING)
    if debug:
        logging.basicConfig(
            level=logging.DEBUG,
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
            force=True,
        )
        LOG.propagate = True
        return
    handler = DashboardLogHandler()
    handler.setLevel(level)
    LOG.addHandler(handler)


def refresh_dashboard_balance(chain: ChainClient, address: str) -> None:
    if DASHBOARD is None or not address:
        return
    try:
        balance = chain.account_balance(address)
        DASHBOARD.set_balance(
            free_planck=int(balance["free"]),
            reserved_planck=int(balance["reserved"]),
            total_planck=int(balance["total"]),
        )
    except Exception as exc:  # noqa: BLE001
        if DEBUG_MODE:
            LOG.debug("balance query failed: %s", exc)


class NetworkPoller:
    """Keep Network Status live while training occupies the main thread."""

    def __init__(
        self,
        url: str,
        dashboard: MinerDashboard,
        interval_s: float = 2.0,
        address: str = "",
    ) -> None:
        self.url = url
        self.dashboard = dashboard
        self.interval_s = interval_s
        self.address = address
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._chain = ChainClient(url)

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="bitai-network-poller", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        substrate = self._chain.substrate
        if substrate is not None:
            try:
                substrate.close()
            except Exception:
                pass
            self._chain.substrate = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                if self._chain.substrate is None:
                    self.dashboard.set_rpc("CONNECTING")
                    self._chain.connect(timeout_s=4.0, quiet=True)
                snap = self._chain.network_snapshot()
                self.dashboard.set_network(
                    rpc_status=str(snap["rpc_status"]),
                    sync_status=str(snap["sync_status"]),
                    peer_count=snap["peer_count"],
                    active_miners=snap["active_miners"],
                    miner_slots=int(snap["miner_slots"]),
                    round_index=int(snap["round"]),
                    block_number=int(snap["block"]),
                    difficulty=int(snap["difficulty"]),
                )
                if self.address:
                    try:
                        balance = self._chain.account_balance(self.address)
                        self.dashboard.set_balance(
                            free_planck=int(balance["free"]),
                            reserved_planck=int(balance["reserved"]),
                            total_planck=int(balance["total"]),
                        )
                    except Exception as exc:  # noqa: BLE001
                        if DEBUG_MODE:
                            LOG.debug("balance poll failed: %s", exc)
            except Exception as exc:  # noqa: BLE001
                self.dashboard.set_rpc("OFFLINE")
                if DEBUG_MODE:
                    LOG.debug("network poll failed: %s", exc)
                substrate = self._chain.substrate
                if substrate is not None:
                    try:
                        substrate.close()
                    except Exception:
                        pass
                    self._chain.substrate = None
            self._stop.wait(self.interval_s)


def install_shutdown_signals() -> None:
    def _handle_stop(signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    for signum in (getattr(signal, "SIGINT", None), getattr(signal, "SIGTERM", None), getattr(signal, "SIGBREAK", None)):
        if signum is None:
            continue
        try:
            signal.signal(signum, _handle_stop)
        except Exception:
            pass


def graceful_unregister_validator(
    chain: Optional[ChainClient],
    keypair: Optional[Keypair],
    role: str,
    *,
    timeout_s: float = SHUTDOWN_UNREGISTER_TIMEOUT_S,
) -> bool:
    """Best-effort unregister_validator bounded by timeout_s so shutdown never hangs."""
    if chain is None or keypair is None:
        return False
    if role not in ("validator", "both"):
        return False
    if _VALIDATOR_UNREGISTER_DONE.is_set():
        return True

    outcome: dict[str, Any] = {"ok": False, "skipped": False, "error": None}

    def _worker() -> None:
        try:
            info = validator_info(chain, keypair.ss58_address)
            if info is None:
                outcome["skipped"] = True
                outcome["ok"] = True
                return
            LOG.info("shutdown: submitting unregister_validator for %s", keypair.ss58_address)
            chain.submit(keypair, "unregister_validator", {})
            LOG.info("shutdown: unregister_validator included; validator will not be marked offline")
            outcome["ok"] = True
        except Exception as exc:  # noqa: BLE001
            outcome["error"] = exc

    worker = threading.Thread(target=_worker, name="bitai-unregister-validator", daemon=True)
    worker.start()
    worker.join(timeout=max(0.1, float(timeout_s)))
    if worker.is_alive():
        LOG.warning(
            "unregister_validator timed out after %.0fs; exiting without waiting for RPC",
            timeout_s,
        )
        _VALIDATOR_UNREGISTER_DONE.set()
        return False
    if outcome["ok"]:
        _VALIDATOR_UNREGISTER_DONE.set()
        if outcome["skipped"]:
            LOG.info("shutdown: no Validators record to unregister")
        return True
    LOG.warning("shutdown: unregister_validator failed: %s", outcome["error"])
    _VALIDATOR_UNREGISTER_DONE.set()
    return False


def poll_accepted_rounds(chain: ChainClient, keypair: Keypair, current_round: int, role: str) -> None:
    if DASHBOARD is None or role == "validator":
        return
    start = max(0, int(current_round) - 8)
    for round_index in range(start, int(current_round) + 1):
        maybe_mark_accepted(chain, keypair, round_index, "miner" if role == "miner" else "both")


def main(argv: Optional[list[str]] = None) -> int:
    global DASHBOARD, DEBUG_MODE, INTENSITY
    args = parse_args(argv)
    if args.ensure_wallet:
        return ensure_wallet_cli()
    apply_wallet_env_overrides()
    if args.ensure_ipfs:
        configure_logging(bool(args.debug), args.log_level)
        if args.dev:
            os.environ["BITAI_DEV"] = "1"
        ready = ensure_local_ipfs_daemon()
        if ready:
            LOG.info("IPFS publishing is ready at %s", ipfs_api_url())
            return 0
        LOG.warning("IPFS daemon is not ready; trained models may fall back to content-hash CIDs")
        return 1
    if args.dev:
        os.environ["BITAI_DEV"] = "1"
    DEBUG_MODE = bool(args.debug or args.log_level.upper() == "DEBUG" or os.environ.get("BITAI_DEBUG") == "1")

    try:
        suri = resolve_suri(None)
        keypair = load_keypair(suri)
    except Exception as exc:  # noqa: BLE001
        configure_logging(DEBUG_MODE, "DEBUG" if DEBUG_MODE else args.log_level)
        if DEBUG_MODE:
            LOG.exception("startup failed: %s", exc)
        else:
            LOG.error("startup failed: %s", exc)
        return 1

    configure_logging(DEBUG_MODE, "DEBUG" if DEBUG_MODE else args.log_level)

    if args.unregister_validator:
        chain = ChainClient(args.url)
        try:
            chain.connect()
            LOG.info("submitting unregister_validator for %s", keypair.ss58_address)
            chain.submit(keypair, "unregister_validator", {})
            LOG.info("unregister_validator included; stored ValidatorBond recovered")
            return 0
        except Exception as exc:  # noqa: BLE001
            LOG.error("unregister_validator failed: %s", exc)
            return 1

    if args.rotate_keys:
        chain = ChainClient(args.url)
        try:
            chain.connect()
            rotate_keys_cli(chain)
            return 0
        except Exception as exc:  # noqa: BLE001
            LOG.error("rotate-keys failed: %s", exc)
            return 1

    if args.unregister_block_producer:
        chain = ChainClient(args.url)
        try:
            chain.connect()
            unregister_block_producer_cli(chain, keypair)
            return 0
        except Exception as exc:  # noqa: BLE001
            LOG.error("unregister_block_producer failed: %s", exc)
            return 1

    if args.withdraw_block_producer_bond:
        chain = ChainClient(args.url)
        try:
            chain.connect()
            withdraw_block_producer_bond_cli(chain, keypair)
            return 0
        except Exception as exc:  # noqa: BLE001
            LOG.error("withdraw_block_producer_bond failed: %s", exc)
            return 1

    if args.re_register:
        chain = ChainClient(args.url)
        try:
            chain.connect()
            profile = detect_hardware()
            boot_state = chain.round_state()
            LOG.info("re-registering miner %s as %s", keypair.ss58_address, profile.tier)
            reregister_miner(
                chain,
                keypair,
                profile.tier,
                bool(boot_state.get("bond_required")),
            )
            LOG.info("re-register complete; miner is active in Miners")
            return 0
        except Exception as exc:  # noqa: BLE001
            LOG.error("re-register failed: %s", exc)
            return 1

    install_shutdown_signals()
    _VALIDATOR_UNREGISTER_DONE.clear()

    profile = detect_hardware()
    gpu = GpuMonitor(profile)
    dashboard = MinerDashboard(profile, gpu)
    if args.no_dashboard:
        dashboard.enabled = False
    DASHBOARD = dashboard
    intensity = IntensityController(mode=args.intensity, gpu=gpu)
    hotkeys = IntensityHotkeys(intensity)
    INTENSITY = intensity
    intensity.start()
    hotkeys.start()
    atexit.register(hotkeys.stop)
    atexit.register(intensity.stop)

    poller: Optional[NetworkPoller] = None
    dashboard.set_identity(keypair.ss58_address, args.role, args.url)
    dashboard.start()
    if dashboard.enabled:
        poller = NetworkPoller(args.url, dashboard, address=keypair.ss58_address)
        poller.start()
    if ipfs_auto_bootstrap_enabled():
        if ensure_local_ipfs_daemon():
            LOG.info("IPFS publishing ready at %s", ipfs_api_url())
        else:
            LOG.warning("local IPFS daemon is not ready; Pinata remains available when PINATA_JWT is set")
    LOG.info("device %s  backend %s  %s", profile.device_name, profile.backend, tier_label(profile.tier))
    if DEBUG_MODE:
        LOG.info(
            "micro_batch=%s accum=%s mixed_precision=%s",
            profile.micro_batch,
            profile.accum_steps,
            profile.mixed_precision,
        )
        for note in profile.notes:
            LOG.info("hardware: %s", note)
    LOG.info("account %s  role=%s", keypair.ss58_address, dashboard.role)
    LOG.info("GPU intensity %s", intensity.dashboard_label())

    chain = ChainClient(args.url)
    role = args.role
    try:
        chain.connect()
        ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)

        try:
            boot_state = chain.round_state()
            role = apply_startup_jail_policy(chain, keypair, role)
            if role != args.role:
                dashboard.set_identity(keypair.ss58_address, role, args.url)
            if role == "both":
                LOG.info("startup --role both: register miner first, then validator")
            ensure_registered_roles(
                chain,
                keypair,
                role,
                profile.tier,
                bool(boot_state["bond_required"]),
            )
        except ValidatorJailedError:
            log_jailed_validator_guidance(args.role)
            if args.role == "validator":
                return 0
            role = "miner"
            dashboard.set_identity(keypair.ss58_address, role, args.url)
        except Exception as exc:  # noqa: BLE001
            if is_validator_jailed_error(exc):
                log_jailed_validator_guidance(args.role)
                if args.role == "validator":
                    return 0
                role = "miner"
                dashboard.set_identity(keypair.ss58_address, role, args.url)
            else:
                LOG.error("startup registration incomplete: %s", exc)
                LOG.error(
                    "register_miner receipt is_success=False error_message=%s",
                    exc,
                )

        if args.register_block_producer:
            try:
                register_block_producer_cli(chain, keypair)
            except Exception as exc:  # noqa: BLE001
                LOG.error("register_block_producer failed: %s", exc)
                return 1

        completed_rounds = 0
        last_seen_round = -1
        acted_round = -1
        not_miner_attempts = 0
        while True:
            try:
                state = chain.round_state()
                dashboard.set_rpc("ONLINE")
                dashboard.set_chain(state["round"], state["block"], state["difficulty"])
                refresh_dashboard_balance(chain, keypair.ss58_address)
                try:
                    snap = chain.network_snapshot()
                    dashboard.set_network(
                        rpc_status="ONLINE",
                        sync_status=str(snap["sync_status"]),
                        peer_count=snap["peer_count"],
                        active_miners=snap["active_miners"],
                        miner_slots=int(snap["miner_slots"]),
                        round_index=int(snap["round"]),
                        block_number=int(snap["block"]),
                        difficulty=int(snap["difficulty"]),
                    )
                except Exception as exc:  # noqa: BLE001
                    if DEBUG_MODE:
                        LOG.debug("network snapshot failed: %s", exc)
                if state["round"] != last_seen_round:
                    LOG.info(
                        "active round %s  block %s  difficulty %s",
                        state["round"],
                        state["block"],
                        state["difficulty"],
                    )
                    last_seen_round = state["round"]
                    poll_accepted_rounds(chain, keypair, state["round"], role)

                if role == "both":
                    dashboard.set_status("Mining")
                    ensure_registered_miner(chain, keypair, profile.tier, state["bond_required"])
                    if not miner_record_present(chain.miner_info(keypair.ss58_address)):
                        raise RuntimeError(
                            "register_miner is not included yet; refusing validator-only registration"
                        )
                    try:
                        ensure_registered_validator(chain, keypair, state["bond_required"])
                    except ValidatorJailedError:
                        log_jailed_validator_guidance("both")
                        role = "miner"
                        dashboard.set_identity(keypair.ss58_address, role, args.url)
                    if not already_revealed(chain, state["round"], keypair.ss58_address):
                        mine_one_round(chain, keypair, profile, state)
                    else:
                        maybe_mark_accepted(chain, keypair, state["round"], "miner")
                    if role == "both":
                        try:
                            validate_round(chain, keypair, profile, chain.round_state())
                        except ValidatorJailedError:
                            log_jailed_validator_guidance("both")
                            role = "miner"
                            dashboard.set_identity(keypair.ss58_address, role, args.url)
                elif role == "miner":
                    dashboard.set_status("Mining")
                    ensure_registered_miner(chain, keypair, profile.tier, state["bond_required"])
                    if not already_revealed(chain, state["round"], keypair.ss58_address):
                        mine_one_round(chain, keypair, profile, state)
                    else:
                        maybe_mark_accepted(chain, keypair, state["round"], "miner")
                elif role == "validator":
                    try:
                        ensure_registered_validator(chain, keypair, state["bond_required"])
                        validate_round(chain, keypair, profile, chain.round_state())
                    except ValidatorJailedError:
                        log_jailed_validator_guidance("validator")
                        return 0

                if state["round"] != acted_round:
                    acted_round = state["round"]
                    completed_rounds += 1
                    if args.max_rounds and completed_rounds >= args.max_rounds:
                        LOG.info("reached --max-rounds=%s", args.max_rounds)
                        return 0

                not_miner_attempts = 0
                dashboard.set_status("Idle")
                time.sleep(6)
            except KeyboardInterrupt:
                LOG.info("miner stopped")
                return 0
            except ValidatorJailedError:
                log_jailed_validator_guidance(role)
                if role == "validator" or args.role == "validator":
                    return 0
                role = "miner"
                dashboard.set_identity(keypair.ss58_address, role, args.url)
                continue
            except Exception as exc:  # noqa: BLE001
                dashboard.set_rpc("OFFLINE")
                dashboard.set_status("Error")
                if is_not_miner_error(exc):
                    delay = not_miner_backoff_seconds(not_miner_attempts)
                    not_miner_attempts += 1
                    LOG.warning(
                        "NotMiner from chain; backing off %.0fs instead of retrying immediately (%s)",
                        delay,
                        exc,
                    )
                    time.sleep(delay)
                    continue
                if DEBUG_MODE:
                    LOG.exception("error in loop: %s", exc)
                else:
                    LOG.warning("error in loop: %s", exc)
                time.sleep(4)
                if is_transport_error(exc):
                    try:
                        chain.reconnect(timeout_s=30)
                    except Exception as reconnect_exc:  # noqa: BLE001
                        LOG.warning("RPC reconnect failed: %s", reconnect_exc)
    except KeyboardInterrupt:
        LOG.info("miner stopped")
        return 0
    except Exception as exc:  # noqa: BLE001
        if DEBUG_MODE:
            LOG.exception("startup failed: %s", exc)
        else:
            LOG.error("startup failed: %s", exc)
        return 1
    finally:
        try:
            graceful_unregister_validator(chain, keypair, args.role)
        except Exception as exc:  # noqa: BLE001
            LOG.warning("shutdown unregister_validator failed: %s", exc)
        if poller is not None:
            poller.stop()
        try:
            hotkeys.stop()
        except Exception:
            pass
        try:
            intensity.stop()
        except Exception:
            pass
        dashboard.stop()
        gpu.close()
        DASHBOARD = None
        INTENSITY = None


if __name__ == "__main__":
    sys.exit(main())
