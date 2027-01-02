#!/usr/bin/env bash
# Create a local venv, install miner dependencies, onboard a wallet, and launch
# the bitAI client. Interactive runs choose Fast Start (public RPC) or Full Node
# + Miner (local P2P node). Non-interactive runs and Enter default to Fast Start.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$ROOT/.." && pwd)"
cd "$ROOT"

# WSL often mounts /tmp as a small tmpfs; CUDA wheels need more scratch space.
export TMPDIR="${TMPDIR:-$ROOT/.tmp}"
mkdir -p "$TMPDIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-$ROOT/.venv}"
PUBLIC_URL="wss://rpc.bitaichain.org"
LOCAL_URL="ws://127.0.0.1:9944"
BOOTNODE_MULTIADDR="${BITAI_BOOTNODE:-/dns4/boot1.bitaichain.org/tcp/30333/ws/p2p/12D3KooWSEiQYheHxeFKzSCYPtJaWRYDEMPDPg6T33TtxJJ774D9}"
URL="${BITAI_URL:-$PUBLIC_URL}"
URL_EXPLICIT=0
if [[ -n "${BITAI_URL:-}" ]]; then
  URL_EXPLICIT=1
fi
ROLE="${BITAI_ROLE:-both}"
INTENSITY="${BITAI_INTENSITY:-}"
INTENSITY_EXPLICIT=0
if [[ -n "${BITAI_INTENSITY:-}" ]]; then
  INTENSITY_EXPLICIT=1
fi
LOG_LEVEL="${BITAI_LOG_LEVEL:-INFO}"
WALLET_FILE="${BITAI_WALLET_FILE:-$ROOT/.wallet.env}"
NODE_CACHE_DIR="${BITAI_NODE_CACHE:-$HOME/.cache/bitai-node}"
NODE_DATA_DIR="${BITAI_NODE_DATA:-$HOME/.local/share/bitai-node}"
NODE_RELEASE_URL="${BITAI_NODE_RELEASE_URL:-https://github.com/Bored-dot/bitai-chain/releases/download/latest/bitai-node-linux-x86_64.tar.gz}"
NODE_RELEASE_SHA_URL="${BITAI_NODE_RELEASE_SHA_URL:-${NODE_RELEASE_URL}.sha256}"
NODE_PREBUILT_BIN="$NODE_CACHE_DIR/solochain-template-node"
NODE_LOG="${BITAI_NODE_LOG:-$ROOT/.node.log}"
NODE_PID_FILE="${BITAI_NODE_PID_FILE:-$ROOT/.node.pid}"
NODE_WAIT_SECONDS="${BITAI_NODE_WAIT_SECONDS:-90}"
DEV_MODE=0
FULL_NODE_MODE=0
BLOCK_PRODUCER_MODE=0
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
    --intensity)
      if [[ $# -lt 2 || -z "${2:-}" ]]; then
        echo "Missing value for --intensity. Use light, medium, high, or auto."
        exit 1
      fi
      INTENSITY="$2"
      INTENSITY_EXPLICIT=1
      shift 2
      ;;
    --intensity=*)
      INTENSITY="${1#*=}"
      INTENSITY_EXPLICIT=1
      shift
      ;;
    --dev)
      DEV_MODE=1
      PASSTHROUGH+=("$1")
      shift
      ;;
    --suri|--suri=*)
      echo "--suri is disabled. Set BITAI_SURI in the environment so the secret never appears in process argv."
      exit 1
      ;;
    --help|-h)
      echo "Usage: ./start-miner.sh [--rpc URL] [--role miner|validator|both] [--intensity light|medium|high|auto] [--dev] [wallet]"
      echo "  --rpc, --url   Connect to a local or public WebSocket RPC"
      echo "  --role         both (default), miner, or validator"
      echo "  --intensity    GPU intensity: light, medium, high, or auto (default)"
      echo "  --dev          Start a local development chain instead of --chain mainnet"
      echo "  wallet         Optional development account such as //Alice"
      echo
      echo "Default RPC: $PUBLIC_URL"
      echo "Fast Start:  ./start-miner.sh          # [1], also the Enter / non-interactive default"
      echo "Full Node:   choose [2] at the prompt, or ./start-miner.sh --url $LOCAL_URL"
      echo "             starts bitai-node with --sync full --bootnodes $BOOTNODE_MULTIADDR --in-peers 50 --out-peers 50"
      echo "Producer:    choose [3] Full Node + Block Producer"
      echo "             starts the local node with --validator --rpc-methods unsafe, waits for sync, then registers"
      echo "The local node applies its embedded v2.2 WASM runtime automatically; no --wasm-override flag is required."
      echo "The default role is both: GPU mining plus PoUW proof checks. Pass --role miner or --role validator to use a single role."
      echo
      echo "Examples:"
      echo "  ./start-miner.sh"
      echo "  ./start-miner.sh --role miner"
      echo "  ./start-miner.sh --url $LOCAL_URL"
      echo "  ./start-miner.sh --role validator --dev //Bob"
      echo "  ./start-miner.sh --rpc $PUBLIC_URL"
      echo "  ./start-miner.sh --intensity light"
      echo "  ./start-miner.sh --intensity auto"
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

choose_start_mode() {
  local choice=""
  echo
  echo "Connection mode:"
  echo "  [1] Fast Start (Recommended — Connect to Public Mainnet RPC)"
  echo "      Uses the public wss:// endpoint immediately (zero chain sync wait)."
  echo "  [2] Full Node + Miner (Decentralized P2P Node)"
  echo "      Downloads the prebuilt node, starts it locally with full sync against the EU bootnode, and mines against $LOCAL_URL."
  echo "  [3] Full Node + Block Producer"
  echo "      Starts the local node with --validator and --rpc-methods unsafe, waits until isSyncing is false, then registers as a block producer."
  if [[ -t 0 ]]; then
    read -r -p "Choice [1]: " choice || true
  fi
  case "${choice:-1}" in
    1|"")
      URL="$PUBLIC_URL"
      FULL_NODE_MODE=0
      BLOCK_PRODUCER_MODE=0
      ;;
    2)
      URL="$LOCAL_URL"
      URL_EXPLICIT=1
      FULL_NODE_MODE=1
      BLOCK_PRODUCER_MODE=0
      ;;
    3)
      URL="$LOCAL_URL"
      URL_EXPLICIT=1
      FULL_NODE_MODE=1
      BLOCK_PRODUCER_MODE=1
      ;;
    *)
      echo "Unknown choice '$choice'. Using Fast Start."
      URL="$PUBLIC_URL"
      FULL_NODE_MODE=0
      BLOCK_PRODUCER_MODE=0
      ;;
  esac
}

if [[ "$DEV_MODE" != "1" && "$URL_EXPLICIT" != "1" ]]; then
  if [[ -t 0 ]]; then
    choose_start_mode
  else
    URL="$PUBLIC_URL"
    FULL_NODE_MODE=0
  fi
fi

if [[ "$FULL_NODE_MODE" == "1" ]]; then
  mkdir -p "$NODE_CACHE_DIR" "$NODE_DATA_DIR"
  if [[ -z "${BITAI_NODE_LOG:-}" ]]; then
    NODE_LOG="$NODE_CACHE_DIR/node.log"
  fi
  if [[ -z "${BITAI_NODE_PID_FILE:-}" ]]; then
    NODE_PID_FILE="$NODE_CACHE_DIR/node.pid"
  fi
  if [[ -z "${BITAI_NODE_WAIT_SECONDS:-}" ]]; then
    NODE_WAIT_SECONDS=180
  fi
fi

choose_intensity() {
  local choice=""
  echo
  echo "GPU intensity mode (training math stays identical in every mode):"
  echo "  1) light   quieter GPU, longer inter-step sleeps"
  echo "  2) medium  balanced sleeps"
  echo "  3) high    full speed, no extra sleeps"
  echo "  4) auto    thermal/power closed loop (default)"
  if [[ -t 0 ]]; then
    read -r -p "Choice [4]: " choice || true
  fi
  case "${choice:-4}" in
    1|light|LIGHT) INTENSITY="light" ;;
    2|medium|MEDIUM) INTENSITY="medium" ;;
    3|high|HIGH) INTENSITY="high" ;;
    4|auto|AUTO|"") INTENSITY="auto" ;;
    *)
      echo "Unknown intensity '$choice'. Using auto."
      INTENSITY="auto"
      ;;
  esac
}

if [[ "$INTENSITY_EXPLICIT" != "1" ]]; then
  if [[ -t 0 ]]; then
    choose_intensity
  else
    INTENSITY="auto"
  fi
fi
INTENSITY="$(printf '%s' "$INTENSITY" | tr '[:upper:]' '[:lower:]')"
case "$INTENSITY" in
  light|medium|high|auto) ;;
  *)
    echo "Unknown intensity '$INTENSITY'. Use light, medium, high, or auto."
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

REQ_HASH_FILE="$VENV_DIR/.req_hash"

requirements_sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$ROOT/requirements.txt" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$ROOT/requirements.txt" | awk '{print $1}'
  else
    "$PYTHON_BIN" - "$ROOT/requirements.txt" <<'PY'
import hashlib
import sys
from pathlib import Path

print(hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest())
PY
  fi
}

# Hardware indexes do not publish the same torch builds as PyPI. Keep exact pins
# that exist on each index and still support Python 3.10+.
TORCH_PYPI_PIN="torch==2.14.1"
TORCH_CPU_PIN="torch==2.14.1"
TORCH_CUDA_PIN="torch==2.6.0"
TORCH_ROCM63_PIN="torch==2.9.1"
TORCH_ROCM62_PIN="torch==2.5.1"
PIP_PIN="pip==26.3.1"

install_torch() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "NVIDIA GPU detected, installing PyTorch with CUDA support."
    python -m pip install "${TORCH_CUDA_PIN}" --index-url https://download.pytorch.org/whl/cu124 \
      || python -m pip install "${TORCH_PYPI_PIN}"
  elif [[ -d /opt/rocm ]] || command -v rocminfo >/dev/null 2>&1 || command -v rocm-smi >/dev/null 2>&1; then
    echo "AMD ROCm detected, installing PyTorch with ROCm support."
    python -m pip install "${TORCH_ROCM63_PIN}" --index-url https://download.pytorch.org/whl/rocm6.3 \
      || python -m pip install "${TORCH_ROCM62_PIN}" --index-url https://download.pytorch.org/whl/rocm6.2 \
      || python -m pip install "${TORCH_PYPI_PIN}"
  else
    echo "No GPU found, installing the CPU build of PyTorch."
    python -m pip install "${TORCH_CPU_PIN}" --index-url https://download.pytorch.org/whl/cpu \
      || python -m pip install "${TORCH_PYPI_PIN}"
  fi
}

CURRENT_REQ_HASH="$(requirements_sha256)"
STORED_REQ_HASH=""
if [[ -f "$REQ_HASH_FILE" ]]; then
  STORED_REQ_HASH="$(tr -d '[:space:]' < "$REQ_HASH_FILE" || true)"
fi

if [[ -n "$CURRENT_REQ_HASH" && "$STORED_REQ_HASH" == "$CURRENT_REQ_HASH" ]]; then
  echo "requirements.txt unchanged ($CURRENT_REQ_HASH); skipping pip install."
else
  python -m pip install --upgrade "${PIP_PIN}" -q
  install_torch
  python -m pip install -q -r "$ROOT/requirements.txt"
  # requirements.txt pins the PyPI torch build; restore the hardware wheel after.
  install_torch
  python -c "import rich, pynvml" >/dev/null
  printf '%s\n' "$CURRENT_REQ_HASH" > "$REQ_HASH_FILE"
fi

ensure_optional_python_package() {
  local module="$1"
  local requirement="$2"
  local purpose="$3"
  if python -c "import ${module}" >/dev/null 2>&1; then
    echo "${module} is installed."
    return 0
  fi
  echo "${module} is missing. ${purpose} Installing ${requirement}."
  python -m pip install -q "${requirement}" || true
  if python -c "import ${module}" >/dev/null 2>&1; then
    echo "${module} is installed."
    return 0
  fi
  echo "${module} is still missing. ${purpose}"
  echo "Install with: python -m pip install -r \"$ROOT/requirements.txt\""
  echo "Baseline mining can continue; paid .parquet / LoRA rounds need this package."
}

ensure_optional_python_package "pyarrow" "pyarrow==25.0.1" "Apache Parquet datasets need miner-client/requirements.txt."
ensure_optional_python_package "transformers" "transformers==5.20.2" "LoRA .safetensors adapters need miner-client/requirements.txt."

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
    "$NODE_PREBUILT_BIN" \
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

host_is_linux_x86_64() {
  local os arch
  os="$(uname -s | tr '[:upper:]' '[:lower:]')"
  arch="$(uname -m)"
  [[ "$os" == "linux" && ( "$arch" == "x86_64" || "$arch" == "amd64" ) ]]
}

download_prebuilt_node() {
  local archive checksum_file expected actual extract_dir
  if ! host_is_linux_x86_64; then
    echo "Prebuilt bitAI node is published for Linux x86_64 only ($(uname -s) $(uname -m))." >&2
    return 1
  fi

  mkdir -p "$NODE_CACHE_DIR"
  archive="$NODE_CACHE_DIR/bitai-node-linux-x86_64.tar.gz"
  checksum_file="$NODE_CACHE_DIR/bitai-node-linux-x86_64.tar.gz.sha256"
  extract_dir="$NODE_CACHE_DIR/extract"
  echo "Downloading prebuilt bitAI node from GitHub Releases" >&2
  echo "  $NODE_RELEASE_URL" >&2
  if ! download_file "$NODE_RELEASE_URL" "$archive"; then
    echo "Could not download the prebuilt node archive." >&2
    rm -f "$archive"
    return 1
  fi

  if ! download_file "$NODE_RELEASE_SHA_URL" "$checksum_file"; then
    echo "Checksum file was unavailable; refusing to install an unverified node." >&2
    rm -f "$archive" "$checksum_file"
    return 1
  fi
  expected="$(awk '{print $1}' "$checksum_file" | tr -d '[:space:]')"
  actual="$(sha256_file "$archive")"
  if [[ -z "$expected" || "$actual" != "$expected" ]]; then
    echo "Prebuilt node checksum mismatch." >&2
    echo "  expected  $expected" >&2
    echo "  actual    $actual" >&2
    rm -f "$archive" "$checksum_file"
    return 1
  fi
  echo "SHA256     $actual" >&2

  rm -rf "$extract_dir"
  mkdir -p "$extract_dir"
  if ! tar -xzf "$archive" -C "$extract_dir"; then
    echo "Could not extract $archive" >&2
    rm -rf "$extract_dir" "$archive"
    return 1
  fi
  if [[ ! -f "$extract_dir/solochain-template-node" ]]; then
    echo "The release archive did not contain solochain-template-node." >&2
    rm -rf "$extract_dir" "$archive"
    return 1
  fi
  mv "$extract_dir/solochain-template-node" "$NODE_PREBUILT_BIN"
  chmod 755 "$NODE_PREBUILT_BIN"
  rm -rf "$extract_dir" "$archive"
  echo "Installed prebuilt node at $NODE_PREBUILT_BIN" >&2
  return 0
}

build_node_from_source() {
  if ! command -v cargo >/dev/null 2>&1; then
    echo "cargo was not found, so the node cannot be built from source." >&2
    echo "Install Rust from https://rustup.rs, then run: cargo build --release" >&2
    return 1
  fi
  echo "Building the bitAI node from source with cargo build --release" >&2
  echo "This fallback is used when the prebuilt binary is unavailable or this machine is ARM64." >&2
  (cd "$REPO_ROOT" && cargo build --release) >&2
}

ensure_node_binary() {
  local node_bin=""
  if [[ -n "${BITAI_NODE_BIN:-}" && -x "${BITAI_NODE_BIN}" ]]; then
    printf '%s\n' "$BITAI_NODE_BIN"
    return 0
  fi
  if [[ -x "$NODE_PREBUILT_BIN" ]]; then
    printf '%s\n' "$NODE_PREBUILT_BIN"
    return 0
  fi
  if download_prebuilt_node; then
    printf '%s\n' "$NODE_PREBUILT_BIN"
    return 0
  fi
  if node_bin="$(find_node_binary)"; then
    printf '%s\n' "$node_bin"
    return 0
  fi
  if build_node_from_source && node_bin="$(find_node_binary)"; then
    printf '%s\n' "$node_bin"
    return 0
  fi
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

ensure_local_node() {
  if ! is_local_rpc; then
    echo "RPC   $URL"
    return 0
  fi

  if rpc_reachable; then
    echo "Local node is reachable at $URL"
    if [[ "$BLOCK_PRODUCER_MODE" == "1" ]]; then
      if ! python - <<'PY'
import json, sys, urllib.request
req = urllib.request.Request(
    "http://127.0.0.1:9944",
    data=json.dumps({"id":1,"jsonrpc":"2.0","method":"author_hasSessionKeys","params":["0x" + "00"*64]}).encode(),
    headers={"Content-Type": "application/json"},
)
try:
    with urllib.request.urlopen(req, timeout=5) as resp:
        payload = json.loads(resp.read().decode())
except Exception:
    sys.exit(1)
sys.exit(0 if isinstance(payload, dict) and "result" in payload else 1)
PY
      then
        echo "Option 3 needs a local validator node with --validator and --rpc-methods unsafe."
        echo "Stop the existing node on 127.0.0.1:9944, then rerun and choose [3]."
        exit 1
      fi
    fi
    return 0
  fi

  local node_bin=""
  if ! node_bin="$(ensure_node_binary)"; then
    echo "Could not download or build a local bitAI node binary."
    echo "On Linux x86_64 the launcher uses:"
    echo "  $NODE_RELEASE_URL"
    echo "Otherwise install Rust and run cargo build --release from the repository root."
    exit 1
  fi

  if node_pid_running; then
    echo "Waiting for the local bitAI node to open $URL"
    wait_for_rpc
    echo "Local node is reachable at $URL"
    return 0
  fi

  mkdir -p "$(dirname "$NODE_LOG")" "$(dirname "$NODE_PID_FILE")"
  echo "Starting local bitAI node in the background"
  echo "Node binary  $node_bin"
  echo "WASM         embedded v2.2 runtime override (no --wasm-override flag)"
  echo "Node log     $NODE_LOG"
  if [[ "$DEV_MODE" == "1" ]]; then
    echo "Chain        --dev"
    if [[ "$BLOCK_PRODUCER_MODE" == "1" ]]; then
      nohup "$node_bin" --dev --validator --rpc-methods unsafe --rpc-cors all >"$NODE_LOG" 2>&1 &
    else
      nohup "$node_bin" --dev --rpc-cors all >"$NODE_LOG" 2>&1 &
    fi
  elif [[ "$FULL_NODE_MODE" == "1" ]]; then
    mkdir -p "$NODE_DATA_DIR"
    echo "Chain        --chain mainnet"
    echo "Base path    $NODE_DATA_DIR"
    echo "P2P port     30333"
    echo "RPC port     9944"
    echo "Sync         --sync full"
    echo "Bootnode     $BOOTNODE_MULTIADDR"
    echo "Peers        --in-peers 50 --out-peers 50"
    if [[ "$BLOCK_PRODUCER_MODE" == "1" ]]; then
      echo "Role         --validator --rpc-methods unsafe (loopback RPC only; never --rpc-external)"
      nohup "$node_bin" \
        --base-path "$NODE_DATA_DIR" \
        --chain mainnet \
        --validator \
        --port 30333 \
        --rpc-port 9944 \
        --rpc-methods unsafe \
        --sync full \
        --bootnodes "$BOOTNODE_MULTIADDR" \
        --in-peers 50 \
        --out-peers 50 \
        >"$NODE_LOG" 2>&1 &
    else
      nohup "$node_bin" \
        --base-path "$NODE_DATA_DIR" \
        --chain mainnet \
        --port 30333 \
        --rpc-port 9944 \
        --sync full \
        --bootnodes "$BOOTNODE_MULTIADDR" \
        --in-peers 50 \
        --out-peers 50 \
        >"$NODE_LOG" 2>&1 &
    fi
  else
    echo "Chain        --chain mainnet"
    nohup "$node_bin" --chain mainnet --rpc-cors all >"$NODE_LOG" 2>&1 &
  fi
  echo $! >"$NODE_PID_FILE"
  wait_for_rpc
  echo "Local node is reachable at $URL"
}

MINER_ARGS=(--url "$URL" --role "$ROLE" --intensity "$INTENSITY" --log-level "$LOG_LEVEL")
if [[ "$BLOCK_PRODUCER_MODE" == "1" ]]; then
  MINER_ARGS+=(--register-block-producer)
fi

if [[ -n "$EXPLICIT_WALLET" ]]; then
  export BITAI_SURI="$EXPLICIT_WALLET"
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

IPFS_CACHE_DIR="${BITAI_IPFS_CACHE:-$HOME/.cache/bitai-ipfs}"
IPFS_BIN_DIR="$IPFS_CACHE_DIR/bin"
IPFS_BUNDLED_BIN="$IPFS_BIN_DIR/ipfs"
IPFS_REPO_DIR="$IPFS_CACHE_DIR/repo"
IPFS_PID_FILE="$IPFS_CACHE_DIR/ipfs.pid"
IPFS_LOG_FILE="$IPFS_CACHE_DIR/ipfs.log"
KUBO_VERSION="v0.43.2"

ipfs_api_ready() {
  python - <<'PY'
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
}

kubo_platform_id() {
  local os arch
  os="$(uname -s | tr '[:upper:]' '[:lower:]')"
  arch="$(uname -m)"
  case "$arch" in
    x86_64|amd64) arch="amd64" ;;
    aarch64|arm64) arch="arm64" ;;
    riscv64) arch="riscv64" ;;
    *) return 1 ;;
  esac
  case "$os" in
    linux) printf 'linux-%s\n' "$arch" ;;
    darwin)
      [[ "$arch" == "amd64" || "$arch" == "arm64" ]] || return 1
      printf 'darwin-%s\n' "$arch"
      ;;
    *) return 1 ;;
  esac
}

kubo_sha256() {
  case "$1" in
    linux-amd64) echo "94b3199660350530438be8bebf51e1e995d0bfae57184294c2f35b9a128378ca" ;;
    linux-arm64) echo "5a9115f2d2ce64c60c3a9d0743c3e47d723bcd9b0fff76af730eab0b49c0be62" ;;
    linux-riscv64) echo "0ffcfc4a0730e9dcae78a7d6b1ed6487cca37fc3ee6165cd2c2f3b7405a7f924" ;;
    darwin-amd64) echo "134fd3c2923936ff0b725986a86123d7d735fc6847cfc0f9a14881207f03a169" ;;
    darwin-arm64) echo "62a0d2cdfdc831bb9e21b89d8d6c7cd1f3187ab42efc8a359482e7d9be75679a" ;;
    *) return 1 ;;
  esac
}

download_file() {
  local url="$1"
  local dest="$2"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL --connect-timeout 8 --retry 2 --retry-delay 1 -o "$dest" "$url"
  elif command -v wget >/dev/null 2>&1; then
    wget -q -O "$dest" "$url"
  else
    python - "$url" "$dest" <<'PY'
import sys
import urllib.request
urllib.request.urlretrieve(sys.argv[1], sys.argv[2])
PY
  fi
}

sha256_file() {
  local path="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$path" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$path" | awk '{print $1}'
  else
    python - "$path" <<'PY'
import hashlib, sys
from pathlib import Path
digest = hashlib.sha256()
with Path(sys.argv[1]).open("rb") as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(chunk)
print(digest.hexdigest())
PY
  fi
}

install_bundled_kubo() {
  local platform expected archive url actual
  platform="$(kubo_platform_id)" || {
    echo "IPFS  automatic Kubo install is not available on this platform" >&2
    return 1
  }
  expected="$(kubo_sha256 "$platform")" || return 1
  mkdir -p "$IPFS_BIN_DIR"
  archive="$IPFS_BIN_DIR/kubo_${KUBO_VERSION}_${platform}.tar.gz"
  for url in \
    "https://github.com/ipfs/kubo/releases/download/${KUBO_VERSION}/kubo_${KUBO_VERSION}_${platform}.tar.gz" \
    "https://dist.ipfs.tech/kubo/${KUBO_VERSION}/kubo_${KUBO_VERSION}_${platform}.tar.gz"
  do
    echo "IPFS  downloading official Kubo ${KUBO_VERSION} (${platform})" >&2
    if download_file "$url" "$archive"; then
      actual="$(sha256_file "$archive")"
      if [[ "$actual" != "$expected" ]]; then
        echo "IPFS  Kubo checksum mismatch from $url" >&2
        rm -f "$archive"
        continue
      fi
      tar -xzf "$archive" -C "$IPFS_BIN_DIR"
      if [[ ! -f "$IPFS_BIN_DIR/kubo/ipfs" ]]; then
        echo "IPFS  Kubo archive did not contain kubo/ipfs" >&2
        rm -rf "$IPFS_BIN_DIR/kubo" "$archive"
        continue
      fi
      mv "$IPFS_BIN_DIR/kubo/ipfs" "$IPFS_BUNDLED_BIN"
      rm -rf "$IPFS_BIN_DIR/kubo" "$archive"
      chmod 755 "$IPFS_BUNDLED_BIN"
      echo "IPFS  installed Kubo at $IPFS_BUNDLED_BIN" >&2
      return 0
    fi
    rm -f "$archive"
  done
  echo "IPFS  could not download the official Kubo binary" >&2
  return 1
}

resolve_ipfs_bin() {
  if command -v ipfs >/dev/null 2>&1; then
    command -v ipfs
    return 0
  fi
  if [[ -x "$IPFS_BUNDLED_BIN" ]]; then
    printf '%s\n' "$IPFS_BUNDLED_BIN"
    return 0
  fi
  install_bundled_kubo || return 1
  printf '%s\n' "$IPFS_BUNDLED_BIN"
}

ipfs_env_for() {
  local binary="$1"
  if [[ "$binary" == "$IPFS_BUNDLED_BIN" || ! -f "$HOME/.ipfs/config" ]]; then
    mkdir -p "$IPFS_REPO_DIR"
    export IPFS_PATH="$IPFS_REPO_DIR"
  fi
}

ensure_ipfs_daemon() {
  if [[ "$DEV_MODE" == "1" || "${BITAI_IPFS_OFFLINE:-}" == "1" || "${BITAI_IPFS_AUTO:-1}" == "0" ]]; then
    echo "IPFS  automatic daemon startup skipped"
    return 0
  fi
  if ipfs_api_ready; then
    echo "IPFS  local daemon already reachable at 127.0.0.1:5001"
    return 0
  fi

  local ipfs_bin=""
  if ! ipfs_bin="$(resolve_ipfs_bin)"; then
    echo "IPFS  Kubo is unavailable; mining will continue and Pinata is used when PINATA_JWT is set"
    return 0
  fi

  mkdir -p "$IPFS_CACHE_DIR"
  ipfs_env_for "$ipfs_bin"
  if [[ ! -f "${IPFS_PATH:-$HOME/.ipfs}/config" ]]; then
    echo "IPFS  initializing repo at ${IPFS_PATH:-$HOME/.ipfs}"
    if ! "$ipfs_bin" init --profile=server >/dev/null; then
      echo "IPFS  init failed; mining will continue without a local daemon"
      return 0
    fi
  fi
  "$ipfs_bin" config Addresses.API /ip4/127.0.0.1/tcp/5001 >/dev/null || true
  "$ipfs_bin" config Addresses.Gateway /ip4/127.0.0.1/tcp/8080 >/dev/null || true

  if [[ -f "$IPFS_PID_FILE" ]]; then
    local old_pid
    old_pid="$(tr -d '[:space:]' < "$IPFS_PID_FILE" || true)"
    if [[ -n "$old_pid" ]] && kill -0 "$old_pid" >/dev/null 2>&1; then
      echo "IPFS  waiting for the existing daemon to open 127.0.0.1:5001"
    else
      old_pid=""
    fi
  else
    old_pid=""
  fi

  if [[ -z "${old_pid:-}" ]]; then
    echo "IPFS  starting daemon in the background on 127.0.0.1:5001"
    nohup "$ipfs_bin" daemon --migrate=true >>"$IPFS_LOG_FILE" 2>&1 &
    echo $! >"$IPFS_PID_FILE"
  fi

  local waited=0
  while (( waited < 45 )); do
    if ipfs_api_ready; then
      echo "IPFS  local daemon ready at 127.0.0.1:5001"
      return 0
    fi
    sleep 1
    waited=$((waited + 1))
  done
  echo "IPFS  daemon did not become ready; see $IPFS_LOG_FILE"
  return 0
}

ipfs_publish_status() {
  if ipfs_api_ready; then
    echo "IPFS  local daemon reachable; trained .safetensors checkpoints publish to the public IPFS network"
  elif [[ -n "${PINATA_JWT:-}" ]]; then
    echo "IPFS  PINATA_JWT is set; trained .safetensors checkpoints can be published"
  else
    echo "IPFS  no local daemon or PINATA_JWT; output CIDs stay deterministic content hashes"
  fi
}

ensure_local_node
ensure_ipfs_daemon

echo "RPC   $URL"
echo "Role  $ROLE"
echo "GPU   intensity $INTENSITY"
ipfs_publish_status

FILTERED_PASSTHROUGH=()
for arg in "${PASSTHROUGH[@]}"; do
  if [[ "$arg" == "--suri" || "$arg" == --suri=* ]]; then
    echo "--suri is disabled. Set BITAI_SURI in the environment so the secret never appears in process argv."
    exit 1
  fi
  FILTERED_PASSTHROUGH+=("$arg")
done

# Replace this shell so Ctrl+C / SIGTERM reach miner.py for validator unregistration.
exec python "$ROOT/miner.py" "${MINER_ARGS[@]}" "${DEBUG_ARGS[@]}" "${FILTERED_PASSTHROUGH[@]}"
