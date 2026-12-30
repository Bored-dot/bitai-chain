"""v2.2.1 launcher and client guards for H4 and M4/M5."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))

import miner  # noqa: E402


def test_h4_prebuilt_node_install_is_fail_closed_without_sha256() -> None:
    linux = (ROOT / "start-miner.sh").read_text(encoding="utf-8")
    assert "refusing to install an unverified node" in linux
    assert 'if ! download_file "$NODE_RELEASE_SHA_URL" "$checksum_file"; then' in linux
    assert 'if [[ -z "$expected" || "$actual" != "$expected" ]]; then' in linux
    checksum_block = linux.split("download_prebuilt_node()")[1].split("build_node_from_source()")[0]
    assert "skip" not in checksum_block.lower()
    assert "unverified" in checksum_block


def test_m4_m5_linux_launcher_keeps_suri_off_python_argv() -> None:
    linux = (ROOT / "start-miner.sh").read_text(encoding="utf-8")
    root_launcher = (REPO / "start-miner.sh").read_text(encoding="utf-8")
    assert 'export BITAI_SURI="$EXPLICIT_WALLET"' in linux
    assert 'MINER_ARGS=(--url "$URL" --role "$ROLE" --intensity "$INTENSITY" --log-level "$LOG_LEVEL")' in linux
    exec_line = [line for line in linux.splitlines() if line.startswith("exec python")][-1]
    assert "--suri" not in exec_line
    assert 'exec python "$ROOT/miner.py" "${MINER_ARGS[@]}" "${DEBUG_ARGS[@]}" "${FILTERED_PASSTHROUGH[@]}"' in linux
    assert "--suri is disabled" in linux
    assert "BITAI_SURI" in linux
    assert 'exec "$ROOT/miner-client/start-miner.sh" "$@"' in root_launcher
    assert "--rpc-external" not in " ".join(
        line for line in linux.splitlines() if not line.lstrip().startswith("echo ")
    )
    assert "never --rpc-external" in linux


def test_m4_m5_docker_and_windows_launchers_keep_suri_in_env() -> None:
    docker = (ROOT / "docker-entrypoint.sh").read_text(encoding="utf-8")
    windows = (REPO / "start-windows.bat").read_text(encoding="utf-8")
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert 'export BITAI_SURI="$WALLET"' in docker
    assert "--suri" not in docker
    assert "BITAI_PASTED_SURI" in windows
    assert "miner.py --url %RPC_URL% --role %ROLE%" in windows
    assert "--suri" not in windows
    assert "BITAI_SURI" in compose
    assert "--suri" not in compose
    assert "Do not add --rpc-external" in windows


def test_m4_m5_miner_defaults_to_env_suri(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BITAI_SURI", "//Alice")
    monkeypatch.delenv("SURI", raising=False)
    args = miner.parse_args(["--url", "ws://127.0.0.1:9944"])
    assert not hasattr(args, "suri")
    assert miner.resolve_suri() == "//Alice"
    assert os.environ["BITAI_SURI"] == "//Alice"


def test_suri_cli_flag_is_rejected() -> None:
    with pytest.raises(SystemExit, match="BITAI_SURI"):
        miner.parse_args(["--suri", "//Alice"])
    with pytest.raises(SystemExit, match="BITAI_SURI"):
        miner.parse_args(["--suri=//Alice"])
