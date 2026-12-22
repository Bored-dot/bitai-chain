#!/usr/bin/env bash
# One command for any miner: NVIDIA GPU when the Container Toolkit is present, otherwise CPU.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [[ ! -f .env && -f .env.example ]]; then
  cp .env.example .env
  echo "Created .env from .env.example. Set BITAI_SURI before real mining."
fi

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

if [[ -z "${BITAI_SURI:-}" ]]; then
  echo "Set BITAI_SURI in .env or the environment (mnemonic, URI, or 0x seed)."
  exit 1
fi

profile="cpu"
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  if docker info 2>/dev/null | grep -qi nvidia; then
    profile="gpu"
  else
    echo "NVIDIA GPU found, but Docker has no NVIDIA runtime. Starting the CPU fallback."
    echo "For GPU support, install the NVIDIA Container Toolkit: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html"
  fi
fi

echo "Starting bitAI miner (profile=$profile) on ${BITAI_URL:-wss://compete-goals-lodge-suits.trycloudflare.com}"
export COMPOSE_PROFILES="$profile"
exec docker compose up --build "$@"
