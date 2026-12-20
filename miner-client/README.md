# bitAI miner-client

Python 3.10+ client for mining and validation on the bitAI chain. It connects to a local node, follows AI rounds from `pallet-bitai-pouw` (including Fallback tasks), trains a small PyTorch network, and submits Commit-Reveal proofs.

Repository: [https://github.com/Bored-dot/bitai-chain](https://github.com/Bored-dot/bitai-chain)

```sh
git clone https://github.com/Bored-dot/bitai-chain.git
cd bitai-chain/miner-client
```

## Prerequisites

- A local node running at `ws://127.0.0.1:9944`, built from the current source with the `BitaiPouw` pallet:

```sh
cargo build --release
./target/release/solochain-template-node --dev
```

- Python 3.10 or newer
- For GPU: NVIDIA driver + CUDA, or AMD ROCm. If no GPU is available, the client runs on CPU.

## Docker (recommended for public mining)

```sh
cp .env.example .env
# set BITAI_SURI
./docker-start.sh
```

CPU: `docker compose --profile cpu up --build`  
NVIDIA GPU: `docker compose --profile gpu up --build` (requires NVIDIA Container Toolkit)

The default RPC is `wss://rpc.bitai.network`. For a local node, set `BITAI_URL=ws://host.docker.internal:9944`.

## Starting

From the `miner-client` directory:

```sh
chmod +x start-miner.sh
./start-miner.sh
```

The script:

1. creates a Python `venv` in `.venv`
2. installs packages from `requirements.txt` (`substrate-interface`, `torch`, `safetensors`, `numpy`)
3. prompts for a wallet

For local testing, enter `//Alice`. You can also pass it immediately:

```sh
./start-miner.sh //Alice
```

The same account can mine and validate (`--role both`, the default). Miner-only or validator-only:

```sh
BITAI_ROLE=miner ./start-miner.sh //Alice
BITAI_ROLE=validator ./start-miner.sh //Bob
```

Manually, after activating the venv:

```sh
source .venv/bin/activate
python miner.py --url ws://127.0.0.1:9944 --suri //Alice --role both
```

## What the client does

1. Detects NVIDIA CUDA, AMD ROCm, or CPU and reads VRAM.
2. Selects a Tier:
   - **Tier 1:** up to 6 GB VRAM or CPU
   - **Tier 2:** 8–12 GB
   - **Tier 3:** 16 GB and above
3. Adjusts micro-batch and Gradient Accumulation so memory stays within budget; on OOM it reduces the batch and retries.
4. Registers the miner (`register_miner`) and, after the bootstrap phase, submits `post_miner_bond`.
5. Reads the active round, `RoundSeed`, difficulty, and task. If there are no paid tasks, it runs the Fallback task (`task_id = 0`).
6. Trains an MLP whose data is seeded from the round hash (`RoundSeed`, the parent hash at round start).
7. Stores intermediate results in a Merkle tree and the model exclusively as `.safetensors`. Loading and saving reject `.pkl` / pickle and all other formats; the file magic header is also checked.
8. If the account has 0 BTAI, it first submits unsigned `open_miner_account`, then feeless `commit_proof` and `reveal_proof` (with a per-account/block rate limit).
9. In one block it submits `commit_proof`, and in the next block `reveal_proof` with the Merkle root, `loss_before` / `loss_after`, a gradient sketch, iteration count, nonce, and the model IPFS CID.
10. The validator repeats the same seeded training, computes gradient cosine similarity, and submits `verify_proof` (threshold 0.995). It also rejects the honeypot/canary task (`verify_canary`); accepting the canary slashes a lazy validator.

Artifacts are saved in `artifacts/round_<n>/`.

## Notes

- Signing transactions requires a URI (`//Alice`), a mnemonic, or a `0x` seed. An SS58 address alone is not enough.
- Alice and Bob are pre-funded on the `--dev` chain.
- For the first 10,000 blocks a bond is optional. After that, 1,000 BTAI is required for `MinerBond`.
- Runtime difficulty starts at 1,000 iterations per round.
