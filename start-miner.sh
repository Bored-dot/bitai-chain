#!/usr/bin/env bash
# Repository-root wrapper for the Linux miner launcher.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$ROOT/miner-client/start-miner.sh" "$@"
