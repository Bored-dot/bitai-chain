"""Deterministic PyTorch training, LoRA adapters, safetensors I/O, and SealedBox encryption."""

from __future__ import annotations

import csv
import gc
import hashlib
import io
import json
import logging
import math
import os
import re
import stat
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load as load_safetensors_bytes
from safetensors.torch import load_file, save as save_safetensors_bytes, save_file

from bitai_miner.constants import *  # noqa: F403
from bitai_miner.hardware import *  # noqa: F403
from bitai_miner.hardware import _arch_for_tier
from bitai_miner.ipfs import *  # noqa: F403
from bitai_miner.ipfs import _decode_dataset_text, _sha256_file
from bitai_miner.scale import *  # noqa: F403
from bitai_miner._compat import api as _api

try:
    from nacl.exceptions import CryptoError
    from nacl.public import PrivateKey, PublicKey, SealedBox
except ImportError:  # pragma: no cover - installed via requirements.txt
    CryptoError = Exception  # type: ignore[misc,assignment]
    PrivateKey = None  # type: ignore[assignment]
    PublicKey = None  # type: ignore[assignment]
    SealedBox = None  # type: ignore[assignment]

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:  # pragma: no cover - installed via requirements.txt
    pa = None  # type: ignore[assignment]
    pq = None  # type: ignore[assignment]

LOG = logging.getLogger("bitai-miner")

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
    _api.assert_safe_model_path(path)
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
    _api.assert_safe_model_path(path, must_exist=True)


def save_model_safetensors(model: nn.Module, path: Path) -> None:
    _api.save_state_dict_safetensors(snapshot_model_state_dict(model), path)


def read_safetensors_state(path: Path) -> dict[str, torch.Tensor]:
    _api.assert_safe_model_path(path, must_exist=True)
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
    output_path = _api.export_round_output_safetensors(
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
    _api.prune_round_outputs()
    return enc_path

def load_dataset_safetensors(
    path: Path,
    *,
    preserve_label_dtype: bool = True,
    require_feature_matrix: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    _api.assert_safe_model_path(path, must_exist=True)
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
        dest_dir = Path(artifact_dir) if artifact_dir is not None else _api.ARTIFACT_ROOT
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
    weight_bytes = _api.estimate_hf_repo_weight_bytes(repo_id)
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
    _api.assert_safe_model_path(path, must_exist=True)
    payload = path.read_bytes()
    meta = read_safetensors_metadata(payload)
    parsed = parse_lora_metadata(meta)
    ensure_lora_vram_budget(repo_id=str(parsed["base_model"]), profile=profile, adapter_bytes=len(payload))
    adapter_state = read_safetensors_state(path)
    base = _api.load_hf_base_model_safetensors(str(parsed["base_model"]))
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
    if _api.ipfs_offline_mode():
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
        _api.assert_safe_model_path(path, must_exist=True)
        digest = _baseline_file_sha256(path)
    except (OSError, RuntimeError):
        return False
    expected = (_api.DEFAULT_BASELINE_MODEL_SHA256 or "").strip().lower()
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
            expected = (_api.DEFAULT_BASELINE_MODEL_SHA256 or "").strip().lower()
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
    if not _api.baseline_download_enabled():
        return None
    try:
        payload = _api._download_default_baseline_bytes()
    except (RuntimeError, requests.RequestException, OSError) as exc:
        LOG.warning("default baseline Hugging Face model unavailable (%s); skipping fallback round", exc)
        return None
    digest = hashlib.sha256(payload).hexdigest()
    try:
        atomic_write_bytes(dest, payload)
        _write_recorded_baseline_sha256(digest)
        _make_baseline_readonly(dest)
        _api.assert_safe_model_path(dest, must_exist=True)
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
    path = _api.ensure_default_baseline_model()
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
    _api.assert_safe_model_path(path, must_exist=True)
    tensors = load_file(str(path), device="cpu")
    has_features = any(key in tensors for key in DATASET_FEATURE_KEYS)
    has_labels = any(key in tensors for key in DATASET_LABEL_KEYS)
    return has_features and has_labels


def safetensors_has_float_weights(path: Path) -> bool:
    """True when a `.safetensors` payload contains at least one non-empty float tensor."""
    _api.assert_safe_model_path(path, must_exist=True)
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
    if _api.DASHBOARD is not None:
        _api.DASHBOARD.set_status("VRAM skip")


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
    _api.release_host_and_device_memory()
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
    _api.enable_consensus_determinism()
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

    if _api.DASHBOARD is not None:
        _api.DASHBOARD.set_status("Training")
        _api.DASHBOARD.set_training(step=0, iterations=iterations, loss=loss_before_f, it_per_s=0.0, tflops=0.0)
    if _api.INTENSITY is not None:
        _api.INTENSITY.begin_training()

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
                if _api.INTENSITY is not None:
                    _api.INTENSITY.after_train_step(time.perf_counter() - step_started)

                elapsed = max(time.perf_counter() - train_started, 1e-6)
                it_per_s = step / elapsed
                samples = max(1, micro * accum)
                # Forward + backward is roughly 6 FLOPs per parameter per sample.
                tflops = (6.0 * params * samples * it_per_s) / 1e12
                now = time.perf_counter()
                if progress is not None and (step == 1 or step == iterations or now - last_report >= 1.0):
                    progress(step, iterations, last_loss, it_per_s, tflops)
                    last_report = now
                elif _api.DASHBOARD is not None and (step == 1 or step == iterations or now - last_report >= 1.0):
                    _api.DASHBOARD.set_training(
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
        if _api.INTENSITY is not None:
            _api.INTENSITY.end_training()

    try:
        loss_after_f = run_eval()
    except RuntimeError as exc:
        if universal and is_cuda_oom_error(exc):
            skip_universal_oom_round(profile, exc)
        raise
    except Exception:
        _api.release_host_and_device_memory()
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
        _api.save_state_dict_safetensors(cpu_state, model_path, metadata=export_metadata)
    else:
        _api.save_state_dict_safetensors(cpu_state, model_path)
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
    if _api.DASHBOARD is not None:
        _api.DASHBOARD.set_training(
            step=iterations,
            iterations=iterations,
            loss=loss_after_f,
            it_per_s=it_per_s,
            tflops=tflops,
        )
        _api.DASHBOARD.set_status("Proof ready")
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
    _api.release_host_and_device_memory()
