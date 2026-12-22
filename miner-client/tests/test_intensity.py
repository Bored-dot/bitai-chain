"""Consensus-safe GPU intensity modes, deadline guard, and TTY hotkey safety."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import miner  # noqa: E402


def _cpu_profile() -> miner.HardwareProfile:
    detected = miner.detect_hardware()
    return miner.HardwareProfile(
        backend="cpu",
        device=torch.device("cpu"),
        device_name="CPU",
        vram_bytes=0,
        tier="Tier1",
        mixed_precision=False,
        micro_batch=2,
        accum_steps=2,
        hidden=detected.hidden,
        layers=detected.layers,
        input_dim=detected.input_dim,
        target_batch=8,
        notes=["intensity-test"],
    )


def test_parse_args_intensity_default_auto(monkeypatch) -> None:
    monkeypatch.delenv("BITAI_INTENSITY", raising=False)
    args = miner.parse_args([])
    assert args.intensity == "auto"


def test_parse_args_intensity_modes() -> None:
    for mode in miner.INTENSITY_MODES:
        args = miner.parse_args(["--intensity", mode])
        assert args.intensity == mode


def test_sleep_table_matches_calibrated_ranges() -> None:
    assert miner.INTENSITY_SLEEP_S["high"] == 0.0
    assert 0.015 <= miner.INTENSITY_SLEEP_S["medium"] <= 0.020
    assert 0.045 <= miner.INTENSITY_SLEEP_S["light"] <= 0.060


def test_hotkeys_are_noop_when_stdin_is_not_a_tty(monkeypatch) -> None:
    controller = miner.IntensityController(mode="light")
    hotkeys = miner.IntensityHotkeys(controller)
    monkeypatch.setattr(miner.sys.stdin, "isatty", lambda: False)
    assert hotkeys.start() is False
    hotkeys.stop()
    hotkeys.stop()
    assert controller.requested_mode == "light"


def test_hotkeys_survive_isatty_errors(monkeypatch) -> None:
    controller = miner.IntensityController(mode="auto")
    hotkeys = miner.IntensityHotkeys(controller)

    def boom() -> bool:
        raise RuntimeError("stdin closed")

    monkeypatch.setattr(miner.sys.stdin, "isatty", boom)
    assert hotkeys.start() is False
    hotkeys.stop()


def test_deadline_guard_overrides_light_to_high_until_proof() -> None:
    remaining = {"blocks": 11}
    controller = miner.IntensityController(
        mode="light",
        remaining_fn=lambda: remaining["blocks"],
    )
    controller.begin_round_work(11)
    controller.begin_training()
    assert controller.deadline_override_active() is True
    assert controller.effective_mode() == "high"
    assert controller.current_sleep_s() == 0.0
    controller.end_training()
    assert controller.deadline_override_active() is True
    assert controller.current_sleep_s() == 0.0
    controller.mark_proof_submitted()
    assert controller.deadline_override_active() is False
    controller.set_mode("light")
    assert controller.current_sleep_s() == miner.INTENSITY_SLEEP_S["light"]


def test_deadline_guard_stays_off_with_enough_blocks() -> None:
    controller = miner.IntensityController(mode="light", remaining_fn=lambda: 12)
    controller.begin_round_work(12)
    controller.begin_training()
    assert controller.deadline_override_active() is False
    assert controller.effective_mode() == "light"
    assert controller.current_sleep_s() == miner.INTENSITY_SLEEP_S["light"]
    controller.end_training()
    controller.end_round_work()


def test_auto_falls_back_to_medium_without_sensors() -> None:
    controller = miner.IntensityController(mode="auto")
    snap = miner.GpuSnapshot(name="CPU", backend="cpu", source="cpu")
    controller.update_auto_from_snapshot(snap)
    assert controller.telemetry_ok is False
    assert controller.effective_mode() == "medium"
    assert controller.current_sleep_s() == miner.INTENSITY_SLEEP_S["medium"]
    assert "MEDIUM" in controller.dashboard_label()


def test_auto_throttles_and_ramps_from_telemetry() -> None:
    controller = miner.IntensityController(mode="auto")
    hot = miner.GpuSnapshot(temp_c=76.0, fan_pct=80.0, power_w=90.0, power_limit_w=100.0)
    cool = miner.GpuSnapshot(temp_c=60.0, fan_pct=40.0, power_w=40.0, power_limit_w=100.0)
    start = controller.auto_sleep_s
    controller.update_auto_from_snapshot(hot)
    assert controller.auto_sleep_s > start
    throttled = controller.auto_sleep_s
    controller.update_auto_from_snapshot(cool)
    assert controller.auto_sleep_s < throttled


def test_gradients_are_identical_across_intensity_modes(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(miner.time, "sleep", lambda _seconds: None)
    profile = _cpu_profile()
    seed = b"\x5a" * 32
    results = {}
    previous = miner.INTENSITY
    try:
        for mode in miner.INTENSITY_MODES:
            controller = miner.IntensityController(mode=mode, remaining_fn=lambda: 40)
            if mode == "auto":
                controller.update_auto_from_snapshot(miner.GpuSnapshot())
            miner.INTENSITY = controller
            artifact_dir = tmp_path / mode
            artifact_dir.mkdir()
            results[mode] = miner.train_round(profile, seed, 4, "Tier1", artifact_dir)
            controller.end_round_work()
    finally:
        miner.INTENSITY = previous

    baseline = results["high"].gradient
    baseline_loss = (results["high"].loss_before, results["high"].loss_after)
    for mode, result in results.items():
        assert result.gradient == baseline, f"{mode} gradient diverged from high"
        assert (result.loss_before, result.loss_after) == baseline_loss
        assert result.iterations == 4
        similarity = miner.cosine_similarity_ppm(baseline, result.gradient)
        assert similarity == miner.SIMILARITY_SCALE


def test_deadline_guard_does_not_change_gradients(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(miner.time, "sleep", lambda _seconds: None)
    profile = _cpu_profile()
    seed = b"\x33" * 32
    previous = miner.INTENSITY
    try:
        miner.INTENSITY = miner.IntensityController(mode="high", remaining_fn=lambda: 40)
        high = miner.train_round(profile, seed, 3, "Tier1", tmp_path / "high")
        miner.INTENSITY = miner.IntensityController(mode="light", remaining_fn=lambda: 8)
        miner.INTENSITY.begin_round_work(8)
        guarded = miner.train_round(profile, seed, 3, "Tier1", tmp_path / "guarded")
    finally:
        miner.INTENSITY = previous
    assert guarded.gradient == high.gradient
    assert miner.cosine_similarity_ppm(high.gradient, guarded.gradient) == miner.SIMILARITY_SCALE


def test_dashboard_label_reports_auto_load() -> None:
    controller = miner.IntensityController(mode="auto")
    controller.telemetry_ok = True
    controller.auto_sleep_s = 0.0
    controller.last_step_s = 0.05
    assert controller.dashboard_label() == "AUTO (Load: 100%)"
    controller.set_mode("light")
    assert controller.dashboard_label() == "LIGHT"


def test_hotkey_map_covers_one_through_four() -> None:
    assert miner.HOTKEY_TO_INTENSITY == {
        "1": "light",
        "2": "medium",
        "3": "high",
        "4": "auto",
    }


def test_remaining_blocks_helper_matches_fifty_block_round() -> None:
    assert miner.remaining_blocks_in_round(0) == 50
    assert miner.remaining_blocks_in_round(39) == 11
    assert miner.remaining_blocks_in_round(49) == 1
    dummy = SimpleNamespace(block_number=39)
    assert miner.BLOCKS_PER_ROUND - (dummy.block_number % miner.BLOCKS_PER_ROUND) == 11
