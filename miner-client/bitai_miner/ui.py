"""Rich terminal dashboard and interactive GPU intensity hotkeys."""

from __future__ import annotations

import atexit
import logging
import os
import select
import sys
import threading
import time
from collections import deque
from typing import Any, Optional

from bitai_miner.constants import *  # noqa: F403
from bitai_miner.hardware import (  # noqa: F401
    GpuMonitor,
    HardwareProfile,
    IntensityController,
    estimate_round_reward_btai,
    format_btai,
    format_gb,
    normalize_intensity,
    remaining_blocks_in_round,
    tier_label,
)
from bitai_miner._compat import api as _api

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

LOG = logging.getLogger("bitai-miner")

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

def ui_accepted(message: str, *args: Any) -> None:
    LOG.log(ACCEPTED_LEVEL, message, *args)


class DashboardLogHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = record.getMessage()
        except Exception:
            message = str(record.msg)
        if _api.DASHBOARD is not None:
            _api.DASHBOARD.add_event(record.levelno, message)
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
        if _api.INTENSITY is not None:
            _api.INTENSITY.set_remaining_blocks(remaining_blocks_in_round(block_number))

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
        if _api.INTENSITY is not None:
            _api.INTENSITY.set_remaining_blocks(remaining_blocks_in_round(block_number))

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
        if _api.INTENSITY is not None:
            intensity_label = _api.INTENSITY.dashboard_label()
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
