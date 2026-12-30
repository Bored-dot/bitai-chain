# bitAI miner-client

Python 3.10+ client for mining and validation on the bitAI chain. By default it connects to the public mainnet RPC, runs as both a GPU miner and a PoUW validator (`--role both`), follows AI rounds from `pallet-bitai-pouw` (including Fallback tasks), trains a small PyTorch network, and submits Commit-Reveal proofs. No local node compilation is required. This client matches live **Mainnet v2.2.2** (`spec_version` 112 / live-compat 106).

- Live explorer: [https://bitaichain.org](https://bitaichain.org)
- Repository: [https://github.com/Bored-dot/bitai-chain](https://github.com/Bored-dot/bitai-chain)
- Telegram: [https://t.me/bitai_network](https://t.me/bitai_network)
- Discord: [https://discord.gg/88xX7sQhVP](https://discord.gg/88xX7sQhVP)

```sh
git clone https://github.com/Bored-dot/bitai-chain.git
cd bitai-chain/miner-client
```

## Prerequisites

- Python 3.10 or newer (`python3` and `python3-venv`)
- `git`
- For GPU: NVIDIA driver + CUDA, or AMD ROCm. If no GPU is available, the client runs on CPU.

The default RPC is the public mainnet endpoint `wss://rpc.bitaichain.org`. Interactive `./start-miner.sh` offers `[1] Fast Start` (public RPC, also the Enter / non-interactive default) and `[2] Full Node + Miner` (downloads the prebuilt Linux x86_64 node from GitHub Releases and mines against `ws://127.0.0.1:9944`). To mine against a local node instead:

```sh
./start-miner.sh --url ws://127.0.0.1:9944
```

A local development node can be started with:

```sh
./target/release/bitai-node --dev --rpc-cors all
```

## Docker (recommended for public mining)

```sh
cp .env.example .env
# set BITAI_SURI
./docker-start.sh
```

CPU: `docker compose --profile cpu up --build`  
NVIDIA GPU: `docker compose --profile gpu up --build` (requires NVIDIA Container Toolkit)

The default RPC is `wss://rpc.bitaichain.org`. For a local node, set `BITAI_URL=ws://host.docker.internal:9944`.

## Starting

From the `miner-client` directory, one command is enough:

```sh
chmod +x start-miner.sh
./start-miner.sh
```

The script:

1. creates a Python `venv` in `.venv`
2. installs packages from `requirements.txt` (`substrate-interface`, `torch`, `safetensors`, `numpy`, `requests`, `pyarrow`, `transformers`). If `nvidia-smi` is present, CUDA PyTorch is installed from `https://download.pytorch.org/whl/cu124`
3. on the first run, creates a new BTAI wallet and walks you through saving the recovery phrase
4. on an interactive terminal, asks for `[1] Fast Start` or `[2] Full Node + Miner` (Enter and non-interactive runs default to Fast Start / the public mainnet RPC)
5. for `[2]`, downloads the prebuilt node into `~/.cache/bitai-node/` when needed, starts it with chain data in `~/.local/share/bitai-node`, and mines against `ws://127.0.0.1:9944` (`--dev` starts a development chain instead)
6. if Kubo IPFS is missing, downloads the official binary into `~/.cache/bitai-ipfs/bin/ipfs`, initializes a repo if needed, and starts `ipfs daemon` on `127.0.0.1:5001`
7. launches `miner.py` with the saved wallet

### First-run wallet

If `miner-client/.wallet.env` does not exist yet, the client generates a BIP-39 12-word mnemonic and shows a security box with:

- your public BTAI address (`5...`)
- the 12-word secret recovery phrase

Write the 12 words down offline on paper and never share them. The miner continues only after you type `START`.

The mnemonic is then stored in `miner-client/.wallet.env` with `chmod 600`. That file is listed in `.gitignore` so the private key is not committed to GitHub. Later runs reuse the saved wallet and do not display the recovery phrase again. The client loads the signing secret from `BITAI_SURI` or that wallet file. `--suri` is rejected so the secret never appears in process argv.

### Developer accounts

For local `--dev` testing you can still pass a well-known account:

```sh
./start-miner.sh --dev //Alice
```

The default command already mines on the public network. To point at a local node:

```sh
./start-miner.sh --url ws://127.0.0.1:9944
```

`./start-miner.sh` and `python miner.py` default to `--role both`, so the client mines and validates proofs automatically. Pass `--role miner` or `--role validator` when you want a single role or separate wallets:

```sh
./start-miner.sh
./start-miner.sh --role miner
./start-miner.sh --role validator --dev //Bob
BITAI_ROLE=validator ./start-miner.sh --dev //Bob
```

Before submitting `verify_proof`, the validator re-reads on-chain storage. If another validator already verified that miner proof, the client logs `proof for <miner> already verified by another validator` and skips the duplicate transaction. When more than one validator is active, it waits a 0.1s–1.2s jitter so nodes do not collide in the same millisecond.

### GPU intensity modes

`./start-miner.sh` offers `light`, `medium`, `high`, or `auto` on startup and defaults to `auto`. Pass the mode explicitly when you do not want the prompt:

```sh
./start-miner.sh --intensity auto
python miner.py --intensity light
```

These modes only change calibrated inter-step sleeps and optional CUDA memory-fraction caps. They do **not** change batch tensors, model weights, or gradient-accumulation steps, so the submitted gradient stays identical for validator cosine-similarity checks.

| Mode | Inter-step sleep |
| --- | --- |
| `high` | 0 ms |
| `medium` | ~15–20 ms |
| `light` | ~45–60 ms |
| `auto` | thermal / power closed loop; falls back to `medium` without GPU sensors |

If fewer than 12 blocks remain in the current 50-block round and training is unfinished, the client overrides throttling to `high` until the round proof is submitted.

While the TUI is running on a TTY, press:

- `[1]` Light
- `[2]` Medium
- `[3]` High
- `[4]` Auto

Hotkeys stay disabled when `stdin` is not a terminal, so `nohup` and other background sessions keep running.

Manually, after activating the venv and creating a wallet:

```sh
source .venv/bin/activate
python miner.py --ensure-wallet
python miner.py
python miner.py --url ws://127.0.0.1:9944
python miner.py --rpc wss://rpc.bitaichain.org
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
6. When the task publishes a real `model_cid` / `data_cid`, downloads those payloads from configurable IPFS gateways (local `http://127.0.0.1:8080/ipfs/<cid>` first, then public gateways), with a 500 MB cap and timeout. Paid locators may also be Hugging Face URIs: `hf://org/repo`, `https://huggingface.co/org/repo`, `hf://datasets/org/repo`, or `https://huggingface.co/datasets/org/repo`. Dataset payloads may be `.parquet`, `.jsonl`, `.txt`, `.csv`, or `.safetensors`. Model payloads may be a full `.safetensors` checkpoint or a LoRA `.safetensors` adapter whose `__metadata__` includes `base_model`, `lora_r`, `lora_alpha`, `target_modules`, and `learning_rate`. `base_model` must be an `org/model` repo id, and Hugging Face loads use `use_safetensors=True` with `trust_remote_code=False`. If a paid model or dataset locator cannot be fetched or parsed, the round is skipped. On `fallback=True` baseline rounds the client instead loads the built-in open-source Hugging Face `prajjwal1/bert-tiny` `.safetensors` checkpoint, caches it once at `~/.cache/bitai-ipfs/default_baseline_bert_tiny.safetensors`, records and verifies its SHA256, and trains those real Transformer tensors through `UniversalSafetensorsModel`. Miners and validators share that immutable file so cosine-similarity checks stay deterministic. If the first download fails because the machine is offline, training falls back to the deterministic TinyMLP so mining continues.
7. Stores intermediate results in a Merkle tree and the model exclusively as `.safetensors`. Loading and saving reject `.pt`, `.pth`, `.bin`, `.pkl`, and `.pickle` payloads; the file magic header is also checked. After every round, including baseline fallback rounds, the client writes `~/.cache/bitai-ipfs/outputs/round_<round>_<account>.safetensors`, publishes the trained checkpoint through the local IPFS daemon, and keeps only the 10 most recent local output files. Private outputs can be sealed with the submitter X25519 `SealedBox`. `PINATA_JWT` remains an optional extra pinning target.
8. If the account has 0 BTAI, it first submits unsigned `open_miner_account`, then feeless `commit_proof` and `reveal_proof` (with a per-account/block rate limit).
9. In one block it submits `commit_proof`, and in the next block `reveal_proof` with the Merkle root, `loss_before` / `loss_after`, a gradient sketch, iteration count, nonce, and the model IPFS CID.
10. The validator registers with `register_validator`, repeats the same seeded training, and submits the attested gradient sketch in `verify_proof`. After bootstrap this reserves a **10 BTAI** `ValidatorBond`. The chain recomputes cosine similarity (threshold 0.995). On v2.2.2, ordinary PC downtime does not jail a proof validator. The validator also answers the honeypot/canary (`verify_canary`); copying the canary sketch slashes a lazy validator.
11. The default `--role both` verifies proofs after mining. `--role validator` verifies only. Aura + GRANDPA block production also needs a local `--validator` node, `author_rotateKeys`, and `session.setKeys`. If those session keys are missing, `miner.py` logs the setup commands and keeps verifying proofs.

Artifacts are saved in `artifacts/round_<n>/`.

## Notes

- Signing transactions requires a URI (`//Alice`), a mnemonic, or a `0x` seed. An SS58 address alone is not enough.
- Keep `.wallet.env` private. Anyone with the 12-word recovery phrase can control the account.
- Alice and Bob are pre-funded on the `--dev` chain.
- For the first 10,000 blocks a miner bond is optional. After that, the staged `MinerBond` is **1 BTAI** for 0–99 miners, **100 BTAI** for 100–2,047 miners, and **1,000 BTAI** from 2,048 miners.
- Proof validators reserve a **10 BTAI** `ValidatorBond`. Block producers reserve a **500 BTAI** `BlockProducerBond`.
- Runtime difficulty starts at 1,000 iterations per round.
- Root `./start-miner.sh` and `start-windows.bat` both use `cu124` CUDA wheels when an NVIDIA GPU is present.
