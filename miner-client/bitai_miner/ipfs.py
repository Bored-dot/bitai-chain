"""Kubo bootstrap, multi-gateway IPFS fetch, Pinata pinning, and payload safety."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import requests
import torch
from safetensors.torch import load as load_safetensors_bytes

from bitai_miner.constants import *  # noqa: F403
from bitai_miner.hardware import HardwareProfile
from bitai_miner.scale import unwrap
from bitai_miner._compat import api as _api

LOG = logging.getLogger("bitai-miner")
_IPFS_BOOTSTRAP_LOCK = threading.Lock()
_IPFS_BOOTSTRAP_DONE = False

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
    _api.assert_safe_model_path(dest, must_exist=must_exist)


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
    if not _api.ipfs_offline_mode():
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
            f"IPFS download for {cid} exceeded {_api.ipfs_wall_clock_s():.0f}s wall-clock deadline"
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
    _api.assert_safe_model_path(model_path, must_exist=True)
    dest = trained_output_path(round_index, account)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = model_path.read_bytes()
    assert_safe_safetensors_bytes(payload, name=dest.name)
    atomic_write_bytes(dest, payload)
    _api.assert_safe_model_path(dest, must_exist=True)
    LOG.info("exported trained weights to %s", dest)
    _api.prune_round_outputs()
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
    deadline = time.monotonic() + _api.ipfs_wall_clock_s()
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
                            f"IPFS download for {value} exceeded {_api.ipfs_wall_clock_s():.0f}s wall-clock deadline"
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
    _api.assert_safe_model_path(dest, must_exist=True)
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
    deadline = time.monotonic() + _api.ipfs_wall_clock_s()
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
                            f"IPFS download for {value} exceeded {_api.ipfs_wall_clock_s():.0f}s wall-clock deadline"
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
        payload = _api.fetch_hf_model_bytes(value, profile=profile)
        assert_parsed_safetensors_bytes(payload, name=f"hf:{value}")
        atomic_write_bytes(dest, payload)
        _api.assert_safe_model_path(dest, must_exist=True)
        write_ipfs_cache(value, payload)
        return dest
    return download_ipfs_safetensors(value, dest)


def download_task_dataset(cid: str, artifact_dir: Path) -> tuple[Path, bytes, str]:
    """Fetch a dataset CID or Hugging Face locator into the round artifact directory."""
    value = (cid or "").strip()
    if looks_like_hf_locator(value):
        payload = _api.fetch_hf_dataset_bytes(value)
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

def local_ipfs_reachable() -> bool:
    api = ipfs_api_url()
    try:
        response = requests.post(f"{api}/api/v0/id", timeout=1.5)
        return response.status_code == 200
    except requests.RequestException:
        return False


def ipfs_auto_bootstrap_enabled() -> bool:
    if _api.ipfs_offline_mode():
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
    if _api.local_ipfs_reachable():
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
        if _api.local_ipfs_reachable():
            LOG.info("local IPFS daemon is ready at %s", ipfs_api_url())
            return True
        time.sleep(0.5)
    LOG.warning("IPFS daemon did not become ready at %s", ipfs_api_url())
    return False


def ensure_local_ipfs_daemon() -> bool:
    """Make a local Kubo daemon available so trained models can be published."""
    global _IPFS_BOOTSTRAP_DONE
    if _api.local_ipfs_reachable():
        _IPFS_BOOTSTRAP_DONE = True
        return True
    if not ipfs_auto_bootstrap_enabled():
        return False
    with _IPFS_BOOTSTRAP_LOCK:
        if _api.local_ipfs_reachable():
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
    jwt = _api.pinata_jwt()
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
    if not _api.ipfs_offline_mode():
        uploaded = None
        pinata_cid = None
        try:
            if _api.local_ipfs_reachable() or ensure_local_ipfs_daemon():
                uploaded = _api.upload_to_local_ipfs(path)
            pinata_cid = upload_to_pinata(path) if _api.pinata_jwt() else None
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


# Late imports break the training/wallet cycle after this module is defined.
from bitai_miner.training import (  # noqa: E402
    _warn_vram_skip,
    atomic_temp_path,
    atomic_write_bytes,
    available_training_memory_bytes,
    is_encrypted_model_bytes,
    read_safetensors_metadata,
    require_pyarrow,
    save_safetensors_bytes,
)
from bitai_miner.wallet import parse_wallet_env, wallet_env_path  # noqa: E402

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:  # pragma: no cover
    pa = None  # type: ignore[assignment]
    pq = None  # type: ignore[assignment]
