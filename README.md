<p align="center">
  <img src="./website/assets/bitai-logo.svg" alt="bitAI (BTAI) logo" width="128" height="128" />
</p>

# bitAI (BTAI)

Decentralized Layer-1 blockchain on the Polkadot SDK (Substrate) with **Proof of Useful Work** consensus. GPU miners train AI models, validators check proofs, and rewards are split according to Fair Launch rules.

Source code: [https://github.com/Bored-dot/bitai-chain](https://github.com/Bored-dot/bitai-chain)

Official Telegram community: [https://t.me/bitai_network](https://t.me/bitai_network)

Technical specification: [ARCHITECTURE.md](./ARCHITECTURE.md)

## Clone

```sh
git clone https://github.com/Bored-dot/bitai-chain.git
cd bitai-chain
```

## Fair Launch

- **0 pre-mine.** Genesis starts with 0 BTAI in circulation. Tokens are created only as round rewards.
- **100,000,000 BTAI** maximum supply, 12 decimals, locked in the runtime.
- Reward split for each AI round (50 blocks): **84% miners / 15% validators / 1% founder**.
- Initial reward: 100 BTAI per round, then a halving every 210,000 rounds.
- Mainnet genesis has no `sudo` key.
- Genesis block #0 inscribes the immutable NYT timestamp proof:
  `NYT 22/Dec/2026: U.S. Seizes Second Oil Tanker Off Venezuela`
- For the first 10,000 blocks, miners do not need a bond. After that, `MinerBond` is 1,000 BTAI.
- New tokens mature for 100 blocks before they can be spent.

Public RPC: `wss://bitai-node.duckdns.org`  
Local RPC: `ws://127.0.0.1:9944`  
Chain ID: `bitai_mainnet` · Name: `bitAI Mainnet` · Token: `BTAI` · Decimals: `12`

## Repository structure

| Directory | Role |
| --- | --- |
| [`/node`](./node) | Node, P2P network, chain spec (dev / local / mainnet) |
| [`/runtime`](./runtime) | Tokenomics, rounds, pallet wiring |
| [`/pallets/bitai-pouw`](./pallets/bitai-pouw) | PoUW: DAA, Commit-Reveal, PoL, VRAM tiers |
| [`/miner-client`](./miner-client) | Python miner/validator (PyTorch, CUDA/CPU, Docker) |
| [`/website`](./website) | Public single-page site with live network status |

The node binary is `bitai-node`. A compatibility binary named `solochain-template-node` is also produced by the same build.

## Prerequisites

### Node (Rust)

- Rust stable + `wasm32-unknown-unknown` (`rustup` according to [`env-setup/rust-toolchain.toml`](./env-setup/rust-toolchain.toml))
- Ubuntu/Debian:

```sh
sudo apt update
sudo apt install -y git clang curl libssl-dev llvm libudev-dev protobuf-compiler pkg-config
```

Details: [docs/rust-setup.md](./docs/rust-setup.md)

### Miner (Python or Docker)

- Python 3.10+ **or** Docker
- For GPU: NVIDIA driver; for Docker GPU also [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
- Without a GPU the client runs on CPU

## Starting the node

From the repository root:

```sh
cargo build --release
```

Anyone can run a verifying **Full Node**. No BTAI stake and no permission are required to download, sync, and verify blocks.

Hardware target: Raspberry Pi 5 or an entry-level laptop with a small SSD.

Runtime limits that keep verification cheap:

- `MAX_BLOCK_LENGTH`: 512 KiB per 12-second block (~15× Bitcoin throughput)
- `MaximumBlockWeight`: 2 seconds of compute per block

Default node settings for a live network:

- `--state-pruning 256` (keep state for the last 256 blocks)
- `--sync warp` (verify GRANDPA finality proofs and sync in seconds)

### Verifying full node (`--chain mainnet`)

```sh
./target/release/bitai-node --chain mainnet
```

Archive node (keeps every historical state; uses full sync):

```sh
./target/release/bitai-node --chain mainnet --pruning archive --sync full
```

### Local development chain (`--dev`)

Does not persist state, uses Alice/Bob, suitable for testing the miner. Development and local testnets keep full sync so the first node can produce blocks immediately:

```sh
./target/release/bitai-node --dev --rpc-cors all
```

RPC WebSocket: `ws://127.0.0.1:9944`  
P2P: `30333`

Clear development state:

```sh
./target/release/bitai-node purge-chain --dev
```

Persistent local state:

```sh
mkdir -p my-chain-state
./target/release/bitai-node --dev --base-path ./my-chain-state --rpc-cors all
```

### Local testnet (Alice + Bob)

```sh
./target/release/bitai-node --chain local --alice --rpc-cors all
```

Second node:

```sh
./target/release/bitai-node --chain local --bob --port 30334 --rpc-port 9934 --ws-port 9945
```

### Public / mainnet validator

The mainnet chain spec is Fair Launch (0 pre-mine, no sudo). `--chain mainnet` loads Chain ID `bitai_mainnet`. The public bootnode is `/dns/bitai-node.duckdns.org/tcp/30333/p2p/12D3KooWNDMTaf4Jw2prHVA4yugYu6m7A82pFHEdFxPkhWCqvnAZ`.

A validator still needs `--validator` and session keys. Running a verifying full node does not. Block production is permissionless: after you register, set session keys, and satisfy the protocol rules, `pallet_session` rotates the Aura + GRANDPA set every 50 blocks with no founder approval.

```sh
./target/release/bitai-node \
  --chain mainnet \
  --base-path /var/lib/bitai \
  --name bitai-validator-1 \
  --validator \
  --rpc-methods unsafe \
  --rpc-cors all
```

Keep `--rpc-methods unsafe` bound to localhost. Then:

1. Create or unlock a BTAI account and keep a little BTAI for fees. After the 10,000-block bootstrap window, `register_validator` also reserves the 500 BTAI `ValidatorBond`.
2. Register the account with `bitaiPouw.registerValidator`.
3. Generate Aura and GRANDPA session keys on the running node:

```sh
curl -H "Content-Type: application/json" \
  -d '{"id":1,"jsonrpc":"2.0","method":"author_rotateKeys","params":[]}' \
  http://127.0.0.1:9944
```

4. Submit `session.setKeys` with the returned public keys and a proof from `author_hasSessionKeys` / Polkadot.js Apps (`Developer → Extrinsics → session → setKeys`).
5. Wait for the session delay. `pallet_session` queues new keys for one session and activates them on the following 50-block boundary. The runtime rebuilds the validator set from every registered, bonded, non-jailed operator that has session keys. Equivocation, canary failure, and skipped canary liveness checks slash and jail the offender.

The initial mainnet Pi 5 session keys are Aura `5DSLbBQPxFFyDKwKqwXQsd7egwtXGpyKKEihjf6demKVXg4L` and GRANDPA `5HnMw77M83Rwq3zoTfrggW8QCddGtCg5x3QsD5nUY3N7GTyb`. Genesis authorities remain only as a fallback if the live validator set would otherwise be empty.

For the explorer and website, the node must listen on WebSocket. Do not expose `--rpc-methods unsafe` on the public internet.

Node Docker image (existing root `Dockerfile`):

```sh
docker build -t bitai-node .
docker run --rm -p 9944:9944 -p 30333:30333 bitai-node --chain mainnet
```

Local Docker development node:

```sh
docker run --rm -p 9944:9944 -p 30333:30333 bitai-node --dev --rpc-external --ws-external --rpc-cors all
```

Command overview:

```sh
./target/release/bitai-node -h
```

Polkadot.js Apps (local):  
[https://polkadot.js.org/apps/?rpc=ws%3A%2F%2F127.0.0.1%3A9944](https://polkadot.js.org/apps/?rpc=ws%3A%2F%2F127.0.0.1%3A9944)

## Starting the miner

The miner connects to the node, registers an account, trains a seeded model, and submits Commit-Reveal proofs. Artifacts go to `miner-client/artifacts/` and are exclusively `.safetensors`.

### Docker — one command

Any miner with Docker:

```sh
cd miner-client
cp .env.example .env
# edit BITAI_SURI (mnemonic, URI, or 0x seed)
./docker-start.sh
```

`docker-start.sh` selects an NVIDIA GPU if `nvidia-smi` and the Docker NVIDIA runtime work; otherwise CPU.

Manually:

```sh
cd miner-client
# CPU, any machine
BITAI_SURI='your twelve word mnemonic here' docker compose --profile cpu up --build

# NVIDIA GPU
BITAI_SURI='your twelve word mnemonic here' docker compose --profile gpu up --build
```

The default RPC in Docker is `wss://bitai-node.duckdns.org`. For a local node:

```sh
BITAI_URL=ws://host.docker.internal:9944 BITAI_SURI=//Alice docker compose --profile cpu up --build
```

`BITAI_SURI` must be able to sign. An SS58 address alone is not enough. Use `//Alice` only on a `--dev` chain. Do not commit `.env`.

### Python venv

Build the node once, then start mining with one command:

```sh
cargo build --release
cd miner-client
chmod +x start-miner.sh
./start-miner.sh
```

On the first run, `./start-miner.sh` creates a BTAI wallet, shows the public `5...` address and the 12-word recovery phrase, and waits until you type `START` after writing the words down on paper. The mnemonic is saved in `miner-client/.wallet.env` (`chmod 600`, gitignored). Later runs reuse that wallet and skip the recovery-phrase display.

If a local node is not already listening on `ws://127.0.0.1:9944`, the script starts `./target/release/bitai-node --chain mainnet` in the background. Pass `--dev` to start a local development chain instead. If the binary is not built yet, it asks you to run `cargo build --release` first.

Developer accounts still work for local testing:

```sh
./start-miner.sh --dev //Alice
```

`./start-miner.sh` defaults to the miner role, so a new account with 0 BTAI does not pay the validator registration fee. Opt in to validation with `--role`:

```sh
./start-miner.sh --role validator --dev //Bob
./start-miner.sh --role both
```

Manually:

```sh
source .venv/bin/activate
python miner.py --ensure-wallet
python miner.py --url ws://127.0.0.1:9944 --role both
```

Public network:

```sh
./start-miner.sh --rpc wss://bitai-node.duckdns.org
```

More: [miner-client/README.md](./miner-client/README.md)

## Wallet (Talisman / SubWallet)

1. Install [Talisman](https://www.talisman.xyz/) or [SubWallet](https://www.subwallet.app/).
2. Add a custom network:
   - RPC: `wss://bitai-node.duckdns.org` (locally: `ws://127.0.0.1:9944`)
   - Token: `BTAI`, 12 decimals
   - SS58: `42`
3. For mining, the miner needs the mnemonic / seed of the same account, not only the public address.
4. `./start-miner.sh` can create this wallet on first run. Import the 12-word recovery phrase into Talisman or SubWallet if you want the same account in a browser extension.

## Website

The static page is in [`website/index.html`](./website/index.html): overview, Fair Launch, 3 steps to start mining, live network status, and the official [Telegram community](https://t.me/bitai_network).

```sh
cd website
python3 -m http.server 8080
```

Open [http://127.0.0.1:8080](http://127.0.0.1:8080). The default public RPC is `wss://bitai-node.duckdns.org`. Status first tries `ws://127.0.0.1:9944`, then that public RPC. Switch bitpool to Local for `ws://127.0.0.1:9944`. Start the local node with `--rpc-cors all`. HTTPS hosting cannot call `ws://` (mixed content); in that case use the public `wss://` RPC. The bitpool Genesis / Network Proof card shows the immutable NYT launch headline from chain storage.

## Testing the project

### 1. Rust tests

```sh
cargo test
```

PoUW pallet only:

```sh
cargo test -p pallet-bitai-pouw
```

### 2. Node produces blocks

```sh
./target/release/bitai-node --dev --rpc-cors all
```

In another terminal:

```sh
curl -H "Content-Type: application/json" \
  -d '{"id":1,"jsonrpc":"2.0","method":"system_health","params":[]}' \
  http://127.0.0.1:9944
```

Expect JSON with `peers` and `isSyncing`.

### 3. Miner on a local chain

```sh
cd miner-client
./start-miner.sh
```

The first run creates a wallet, then starts the local node if needed. For a pre-funded development account:

```sh
./start-miner.sh --dev //Alice
```

The log should show hardware detection, the active round, `commit_proof`, and `reveal_proof`. Files: `miner-client/artifacts/round_<n>/model.safetensors`.

Short one-round test:

```sh
python miner.py --url ws://127.0.0.1:9944 --suri //Alice --role both --max-rounds 1
```

### 4. Docker miner (CPU)

```sh
cd miner-client
BITAI_URL=ws://host.docker.internal:9944 BITAI_SURI=//Alice BITAI_ROLE=both \
  docker compose --profile cpu up --build
```

On Linux without Docker Desktop, if `host.docker.internal` does not work, use the host IP or `network_mode: host` with `BITAI_URL=ws://127.0.0.1:9944`.

### 5. Web status

Start the node and `python3 -m http.server 8080` in `website/`. The **Live network status** card should show the chain name and an increasing block number.

## Useful notes

- Runtime difficulty starts at 1,000 iterations per round; the DAA adjusts it every 20 rounds.
- The client rejects `.pkl`, `.pt`, and other pickle formats.
- For the first 10,000 blocks, `open_miner_account` can open an account with 0 BTAI.
- Alice and Bob are pre-funded only on `--dev` / `local` genesis, not on mainnet.

## License

See [LICENSE](./LICENSE).
