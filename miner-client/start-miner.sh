#!/usr/bin/env bash
# Create a local venv, install miner dependencies, onboard a wallet, connect to
# the public mainnet RPC by default, and launch the bitAI client. A local node
# is started only when --url points at ws://127.0.0.1:9944.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$ROOT/.." && pwd)"
cd "$ROOT"

# WSL often mounts /tmp as a small tmpfs; CUDA wheels need more scratch space.
export TMPDIR="${TMPDIR:-$ROOT/.tmp}"
mkdir -p "$TMPDIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-$ROOT/.venv}"
PUBLIC_URL="wss://compete-goals-lodge-suits.trycloudflare.com"
LOCAL_URL="ws://127.0.0.1:9944"
URL="${BITAI_URL:-$PUBLIC_URL}"
URL_EXPLICIT=0
if [[ -n "${BITAI_URL:-}" ]]; then
  URL_EXPLICIT=1
fi
ROLE="${BITAI_ROLE:-miner}"
LOG_LEVEL="${BITAI_LOG_LEVEL:-INFO}"
WALLET_FILE="${BITAI_WALLET_FILE:-$ROOT/.wallet.env}"
NODE_LOG="${BITAI_NODE_LOG:-$ROOT/.node.log}"
NODE_PID_FILE="${BITAI_NODE_PID_FILE:-$ROOT/.node.pid}"
NODE_WAIT_SECONDS="${BITAI_NODE_WAIT_SECONDS:-90}"
DEV_MODE=0
EXPLICIT_WALLET=""
PASSTHROUGH=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --rpc|--url)
      if [[ $# -lt 2 || -z "${2:-}" ]]; then
        echo "Missing value for $1. Example: ./start-miner.sh --rpc $PUBLIC_URL"
        exit 1
      fi
      URL="$2"
      URL_EXPLICIT=1
      shift 2
      ;;
    --rpc=*|--url=*)
      URL="${1#*=}"
      URL_EXPLICIT=1
      shift
      ;;
    --role)
      if [[ $# -lt 2 || -z "${2:-}" ]]; then
        echo "Missing value for --role. Use miner, validator, or both."
        exit 1
      fi
      ROLE="$2"
      shift 2
      ;;
    --role=*)
      ROLE="${1#*=}"
      shift
      ;;
    --dev)
      DEV_MODE=1
      PASSTHROUGH+=("$1")
      shift
      ;;
    --help|-h)
      echo "Usage: ./start-miner.sh [--rpc URL] [--role miner|validator|both] [--dev] [wallet]"
      echo "  --rpc, --url   Connect to a local or public WebSocket RPC"
      echo "  --role         miner (default), validator, or both"
      echo "  --dev          Start a local development chain instead of --chain mainnet"
      echo "  wallet         Optional development account such as //Alice"
      echo
      echo "Default RPC: $PUBLIC_URL"
      echo "Local node:  ./start-miner.sh --url $LOCAL_URL"
      echo "The default role is miner so a new account with 0 BTAI does not pay the validator registration fee."
      echo
      echo "Examples:"
      echo "  ./start-miner.sh"
      echo "  ./start-miner.sh --role both"
      echo "  ./start-miner.sh --url $LOCAL_URL"
      echo "  ./start-miner.sh --role both --dev //Alice"
      echo "  ./start-miner.sh --rpc $PUBLIC_URL"
      exit 0
      ;;
    --)
      shift
      PASSTHROUGH+=("$@")
      break
      ;;
    -*)
      PASSTHROUGH+=("$1")
      shift
      ;;
    *)
      if [[ -z "$EXPLICIT_WALLET" ]]; then
        EXPLICIT_WALLET="$1"
      else
        PASSTHROUGH+=("$1")
      fi
      shift
      ;;
  esac
done

case "$ROLE" in
  miner|validator|both) ;;
  *)
    echo "Unknown role '$ROLE'. Use miner, validator, or both."
    exit 1
    ;;
esac

# --dev is a local test chain. Keep the public mainnet default unless the user
# already chose an RPC with --url/--rpc or BITAI_URL.
if [[ "$DEV_MODE" == "1" && "$URL_EXPLICIT" == "0" ]]; then
  URL="$LOCAL_URL"
fi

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

rpc_host_port() {
  python - "$URL" <<'PY'
import sys
from urllib.parse import urlparse

parsed = urlparse(sys.argv[1])
host = parsed.hostname or "127.0.0.1"
port = parsed.port or (443 if parsed.scheme == "wss" else 9944)
print(f"{host} {port}")
PY
}

is_local_rpc() {
  local host port
  read -r host port < <(rpc_host_port)
  [[ "$port" == "9944" && ( "$host" == "127.0.0.1" || "$host" == "localhost" ) ]]
}

rpc_reachable() {
  python - "$URL" <<'PY'
import socket
import sys
from urllib.parse import urlparse

parsed = urlparse(sys.argv[1])
host = parsed.hostname or "127.0.0.1"
port = parsed.port or (443 if parsed.scheme == "wss" else 9944)
sock = socket.socket()
sock.settimeout(1.5)
try:
    sock.connect((host, port))
except OSError:
    sys.exit(1)
finally:
    sock.close()
PY
}

find_node_binary() {
  local candidate
  for candidate in \
    "${BITAI_NODE_BIN:-}" \
    "$REPO_ROOT/target/release/bitai-node" \
    "$REPO_ROOT/target/debug/bitai-node" \
    "$REPO_ROOT/target/release/solochain-template-node" \
    "$REPO_ROOT/target/debug/solochain-template-node"
  do
    if [[ -n "$candidate" && -x "$candidate" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  return 1
}

node_pid_running() {
  local pid
  [[ -f "$NODE_PID_FILE" ]] || return 1
  pid="$(tr -d '[:space:]' < "$NODE_PID_FILE" || true)"
  [[ -n "$pid" ]] && kill -0 "$pid" >/dev/null 2>&1
}

wait_for_rpc() {
  local waited=0
  while (( waited < NODE_WAIT_SECONDS )); do
    if rpc_reachable; then
      return 0
    fi
    if [[ -f "$NODE_PID_FILE" ]] && ! node_pid_running; then
      echo "The local bitAI node exited before RPC became ready."
      if [[ -f "$NODE_LOG" ]]; then
        echo "Last node log lines:"
        tail -n 40 "$NODE_LOG" || true
      fi
      return 1
    fi
    sleep 1
    waited=$((waited + 1))
  done
  echo "Timed out waiting for the local node at $URL"
  if [[ -f "$NODE_LOG" ]]; then
    echo "Last node log lines:"
    tail -n 40 "$NODE_LOG" || true
  fi
  return 1
}

prompt_to_build_node() {
  echo
  echo "Local bitAI node is not reachable at $URL"
  echo "The node binary is not built yet."
  echo
  echo "From the repository root, build it with:"
  echo "  cargo build --release"
  echo
  if [[ -t 0 ]]; then
    read -r -p "Press Enter after the build finishes, or Ctrl+C to cancel: "
  fi
}

ensure_local_node() {
  if ! is_local_rpc; then
    echo "RPC   $URL"
    return 0
  fi

  if rpc_reachable; then
    echo "Local node is reachable at $URL"
    return 0
  fi

  local node_bin=""
  if ! node_bin="$(find_node_binary)"; then
    prompt_to_build_node
    if ! node_bin="$(find_node_binary)"; then
      echo "Still cannot find target/release/bitai-node."
      echo "Build the node, then run ./start-miner.sh again."
      exit 1
    fi
  fi

  if node_pid_running; then
    echo "Waiting for the local bitAI node to open $URL"
    wait_for_rpc
    echo "Local node is reachable at $URL"
    return 0
  fi

  echo "Starting local bitAI node in the background"
  echo "Node binary  $node_bin"
  echo "Node log     $NODE_LOG"
  if [[ "$DEV_MODE" == "1" ]]; then
    echo "Chain        --dev"
    nohup "$node_bin" --dev --rpc-cors all >"$NODE_LOG" 2>&1 &
  else
    echo "Chain        --chain mainnet"
    nohup "$node_bin" --chain mainnet --rpc-cors all >"$NODE_LOG" 2>&1 &
  fi
  echo $! >"$NODE_PID_FILE"
  wait_for_rpc
  echo "Local node is reachable at $URL"
}

MINER_ARGS=(--url "$URL" --role "$ROLE" --log-level "$LOG_LEVEL")

if [[ -n "$EXPLICIT_WALLET" ]]; then
  MINER_ARGS+=(--suri "$EXPLICIT_WALLET")
  echo "Using development wallet from the command line."
elif [[ -n "${BITAI_SURI:-}" ]]; then
  echo "Using wallet from BITAI_SURI."
else
  export BITAI_WALLET_FILE="$WALLET_FILE"
  python "$ROOT/miner.py" --ensure-wallet
  if [[ -f "$WALLET_FILE" ]]; then
    chmod 600 "$WALLET_FILE"
  fi
fi

DEBUG_ARGS=()
if [[ "${BITAI_DEBUG:-}" == "1" ]]; then
  DEBUG_ARGS+=(--debug)
fi

if [[ -z "${PINATA_JWT:-}" && -f "$WALLET_FILE" ]]; then
  PINATA_JWT="$(python - "$WALLET_FILE" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
jwt = ""
for raw_line in path.read_text(encoding="utf-8").splitlines():
    line = raw_line.strip()
    if not line or line.startswith("#") or "=" not in line:
        continue
    key, value = line.split("=", 1)
    if key.strip() == "PINATA_JWT":
        jwt = value.strip().strip('"').strip("'")
        break
print(jwt)
PY
)"
  if [[ -n "${PINATA_JWT:-}" ]]; then
    export PINATA_JWT
  fi
fi

ipfs_publish_status() {
  if python - <<'PY'
import sys
try:
    import requests
except ImportError:
    sys.exit(1)
try:
    response = requests.post("http://127.0.0.1:5001/api/v0/id", timeout=1.5)
except requests.RequestException:
    sys.exit(1)
sys.exit(0 if response.status_code == 200 else 1)
PY
  then
    echo "IPFS  local daemon reachable; trained .safetensors checkpoints can be published"
  elif [[ -n "${PINATA_JWT:-}" ]]; then
    echo "IPFS  PINATA_JWT is set; trained .safetensors checkpoints can be published"
  else
    echo "IPFS  no local daemon or PINATA_JWT; output CIDs stay deterministic content hashes"
  fi
}

ensure_local_node

echo "RPC   $URL"
echo "Role  $ROLE"
ipfs_publish_status

exec python "$ROOT/miner.py" "${MINER_ARGS[@]}" "${DEBUG_ARGS[@]}" "${PASSTHROUGH[@]}"
