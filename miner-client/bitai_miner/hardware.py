"""Hardware detection, NVML / nvidia-smi telemetry, and GPU intensity control."""

from __future__ import annotations

import logging
import os
import platform
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import torch
from substrateinterface.exceptions import SubstrateRequestException

from bitai_miner.constants import *  # noqa: F403
from bitai_miner.scale import unwrap
from bitai_miner._compat import api as _api

try:
    import pynvml
except ImportError:  # pragma: no cover - AMD / CPU hosts
    pynvml = None  # type: ignore[assignment]

LOG = logging.getLogger("bitai-miner")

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
    payload = _api.unwrap(info) if info is not None else {}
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
        if _api.DASHBOARD is not None:
            try:
                return remaining_blocks_in_round(_api.DASHBOARD.block_number)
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
