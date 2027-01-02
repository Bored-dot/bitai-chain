<p align="center">
  <img src="./logo.png" alt="bitAI (BTAI) logo" width="128" height="128" />
</p>

# bitAI (BTAI)

[![Tests](https://github.com/Bored-dot/bitai-chain/actions/workflows/test.yml/badge.svg)](https://github.com/Bored-dot/bitai-chain/actions/workflows/test.yml)

bitAI is a Substrate Layer-1 blockchain that implements Proof of Useful Work (PoUW) for verifiable model and LoRA fine-tuning. Training artifacts are accepted only as `.safetensors`. Live **Mainnet v2.2.2** (`spec_version` 112, live-compat override `106`) runs Aura + GRANDPA block production with a 50-block AI round.

- Explorer: [https://bitaichain.org](https://bitaichain.org)
- Source: [https://github.com/Bored-dot/bitai-chain](https://github.com/Bored-dot/bitai-chain)
- Telegram: [https://t.me/bitai_network](https://t.me/bitai_network)
- Discord: [https://discord.gg/88xX7sQhVP](https://discord.gg/88xX7sQhVP)
- Specification: [ARCHITECTURE.md](./ARCHITECTURE.md)

Public RPC: `wss://rpc.bitaichain.org` · Local RPC: `ws://127.0.0.1:9944`  
Chain ID: `bitai_mainnet` · Token: `BTAI` · Decimals: `12` · SS58: `42`

## On-chain security

The runtime rules live in [`pallets/bitai-pouw`](./pallets/bitai-pouw). The adversarial suite in [`pallets/bitai-pouw/src/adversarial.rs`](./pallets/bitai-pouw/src/adversarial.rs) is 1,300+ lines and covers inflation, Sybil/spam, front-running, replay, collusion, and bootstrap/DAA edge cases.

- **Commit-Reveal bound to `RoundSeed`.** Miners commit a hash of the proof, then reveal. The commitment is bound to the miner account, round index, and `RoundSeed`, which blocks mempool front-running and cross-round replay.
- **On-chain canary honeypots.** Each round can install a canary. Honest validators must reject it with `verify_canary`. Accepting the canary payload slashes and jails the validator.
- **Whistleblower fraud reports.** `report_fraud` is open during the 100-block `CoinbaseMaturity` window. A successful reporter receives 50% of the seized miner bond; the remainder is burned. A reporter who attests the honest miner sketch is slashed immediately.
- **Strict serialization and adapter privacy.** The pallet and miner reject pickle payloads (`.pkl`, `.bin`, `.pt`, and renamed copies). Models and LoRA adapters must be `.safetensors`. LoRA outputs may be sealed with the submitter X25519 `SealedBox`.

## Quick Start

You do not need to compile the Rust node to mine. The client talks to the public mainnet RPC by default.

### 1. Install prerequisites

**Windows 10/11:** install an NVIDIA driver if you have a GPU, [Python 3.10+](https://www.python.org/downloads/windows/) with `python.exe` on PATH, and [Git for Windows](https://git-scm.com/download/win).

**Linux / WSL2 Ubuntu:**

```sh
sudo apt update
sudo apt install -y git python3 python3-venv python3-pip
```

CPU mining works without a GPU. If `nvidia-smi` is present, the launchers install CUDA PyTorch from `https://download.pytorch.org/whl/cu124`.

### 2. Clone and start

Windows:

```bat
git clone https://github.com/Bored-dot/bitai-chain.git
cd bitai-chain
start-windows.bat
```

Linux / WSL:

```sh
git clone https://github.com/Bored-dot/bitai-chain.git
cd bitai-chain
./start-miner.sh
```

`start-windows.bat` and `./start-miner.sh` create `miner-client/.venv`, install the client, and start `miner.py`. Choose `[1] Fast Start` to mine against `wss://rpc.bitaichain.org`. Choose `[2]` to run a local full node. Choose `[3]` for Aura + GRANDPA production; see [docs/block-producer.md](./docs/block-producer.md).

### 3. Save the wallet

On first launch the client generates a BTAI wallet offline and prints the public `5...` address and a 12-word recovery phrase. Write the phrase down, then type `START`. Later runs reuse `miner-client/.wallet.env`. Keep that file private. The client loads the signing secret from `BITAI_SURI` or the wallet file.

Default role is `--role both` (mine and validate). Default intensity is `auto`. Details: [docs/miner-advanced.md](./docs/miner-advanced.md) and [miner-client/README.md](./miner-client/README.md).

## Network parameters and tokenomics

| Parameter | Value |
| --- | --- |
| Consensus | Aura block production + GRANDPA finality |
| Block time | 12 seconds |
| Round / session | 50 blocks |
| Hard cap | 100,000,000 BTAI |
| Genesis | Fair Launch, 0 pre-mine, `sudo` key `null` |
| Initial round reward | 100 BTAI |
| Halving | Linear interpolation across 210,000 rounds |
| Reward split | 84% miners / 15% proof validators / 0.5% block authors / 0.5% maintenance |
| Coinbase maturity | 100 blocks (`btaicbse`) |
| Bootstrap | First 10,000 blocks: miner bond optional; successful validator calls feeless |
| Miner bond after bootstrap | 1 BTAI (0–99 miners), 100 BTAI (100–2,047), 1,000 BTAI (2,048+) |
| Validator bond | 10 BTAI |
| Block producer bond | 500 BTAI |
| Similarity threshold | 995,000 ppm (0.995) |
| Gradient sketch | 64 `i32` values |
| Max miner slots | 4,096 |

Genesis block #0 inscribes:

`NYT 22/Dec/2026: U.S. Seizes Second Oil Tanker Off Venezuela`

Maintenance account: `5HW4bZgvQk5ZVBbyF5iXJgyiQoNqdLcQfL1HmeHu9LorE12p`

## Repository

| Path | Role |
| --- | --- |
| [`node/`](./node) | Node, P2P, chain spec |
| [`runtime/`](./runtime) | Runtime wiring, `spec_version` 112 / live-compat 106 |
| [`pallets/bitai-pouw/`](./pallets/bitai-pouw) | PoUW rounds, Commit-Reveal, canaries, fraud reports, producer rotation |
| [`miner-client/`](./miner-client) | Python miner/validator (`miner.py` CLI, `bitai_miner` package) |
| [`faucet-service/`](./faucet-service) | Rate-limited Starter Faucet |
| [`docs/`](./docs) | Operator guides |
| [`ARCHITECTURE.md`](./ARCHITECTURE.md) | Protocol constants and runtime behavior |

## Documentation

- [docs/rust-setup.md](./docs/rust-setup.md) — Rust / Substrate build dependencies
- [docs/block-producer.md](./docs/block-producer.md) — Aura + GRANDPA setup, session keys, unbonding
- [docs/faucet-setup.md](./docs/faucet-setup.md) — Starter Faucet deployment and systemd
- [docs/miner-advanced.md](./docs/miner-advanced.md) — CLI flags, GPU thermal control, Docker, wallet setup
- [miner-client/README.md](./miner-client/README.md) — miner client reference
- [ARCHITECTURE.md](./ARCHITECTURE.md) — live mainnet architecture

Build the node from source with `cargo build --release` after [docs/rust-setup.md](./docs/rust-setup.md). Prebuilt Linux x86_64 binaries are published as `bitai-node-linux-x86_64.tar.gz` on the [`latest` release](https://github.com/Bored-dot/bitai-chain/releases/tag/latest).

## License

See [LICENSE](./LICENSE).
