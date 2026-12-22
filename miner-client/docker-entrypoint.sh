#!/usr/bin/env bash
# Map Docker environment variables onto miner.py flags.
set -euo pipefail

URL="${BITAI_URL:-wss://compete-goals-lodge-suits.trycloudflare.com}"
ROLE="${BITAI_ROLE:-miner}"
LOG_LEVEL="${BITAI_LOG_LEVEL:-INFO}"
WALLET="${BITAI_SURI:-}"

if [[ -z "$WALLET" ]]; then
  echo "BITAI_SURI is not set."
  echo "Set a URI, mnemonic, or 0x seed, for example:"
  echo "  BITAI_SURI='your twelve word mnemonic here' docker compose --profile cpu up --build"
  echo "For a local --dev chain you can use BITAI_SURI=//Alice"
  exit 1
fi

echo "bitAI miner  url=$URL  role=$ROLE"
exec python /app/miner.py --url "$URL" --suri "$WALLET" --role "$ROLE" --log-level "$LOG_LEVEL"
