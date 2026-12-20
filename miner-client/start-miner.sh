#!/usr/bin/env bash
# Create a local venv, install miner dependencies and start the bitAI client.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# WSL often mounts /tmp as a small tmpfs; CUDA wheels need more scratch space.
export TMPDIR="${TMPDIR:-$ROOT/.tmp}"
mkdir -p "$TMPDIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-$ROOT/.venv}"
URL="${BITAI_URL:-ws://127.0.0.1:9944}"
ROLE="${BITAI_ROLE:-both}"
LOG_LEVEL="${BITAI_LOG_LEVEL:-INFO}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python 3 was not found. Install python3 and python3-venv."
  exit 1
fi

if [[ ! -d "$VENV_DIR" ]]; then
  echo "Creating virtual environment: $VENV_DIR"
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip -q

install_torch() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "NVIDIA GPU detected, installing PyTorch with CUDA support."
    python -m pip install torch --index-url https://download.pytorch.org/whl/cu128 \
      || python -m pip install torch
  elif [[ -d /opt/rocm ]] || command -v rocminfo >/dev/null 2>&1 || command -v rocm-smi >/dev/null 2>&1; then
    echo "AMD ROCm detected, installing PyTorch with ROCm support."
    python -m pip install torch --index-url https://download.pytorch.org/whl/rocm6.3 \
      || python -m pip install torch --index-url https://download.pytorch.org/whl/rocm6.2 \
      || python -m pip install torch
  else
    echo "No GPU found, installing the CPU build of PyTorch."
    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu \
      || python -m pip install torch
  fi
}

install_torch
python -m pip install -q -r "$ROOT/requirements.txt"
python -c "import rich, pynvml" >/dev/null

WALLET="${1:-${BITAI_SURI:-}}"
if [[ -z "$WALLET" ]]; then
  echo
  echo "Enter a wallet URI for signing (e.g. //Alice for local testing)."
  echo "You can also enter a mnemonic. An SS58 address alone is not enough because the client must sign transactions."
  read -r -p "Wallet [//Alice]: " WALLET
  WALLET="${WALLET:-//Alice}"
fi

DEBUG_ARGS=()
if [[ "${BITAI_DEBUG:-}" == "1" ]]; then
  DEBUG_ARGS+=(--debug)
fi

echo "RPC   $URL"
echo "Role  $ROLE"

exec python "$ROOT/miner.py" --url "$URL" --suri "$WALLET" --role "$ROLE" --log-level "$LOG_LEVEL" "${DEBUG_ARGS[@]}"
