# Miner client: advanced operation

Community mining starts from the [README](../README.md) Quick Start. This page covers CLI flags, GPU intensity, Docker, datasets, and wallet setup. Client internals are also documented in [miner-client/README.md](../miner-client/README.md).

## CLI flags

```text
--url / --rpc URL
--role miner|validator|both  # default: both
--intensity light|medium|high|auto
--max-rounds N               # 0 = run indefinitely
--log-level LEVEL
--debug
--no-dashboard
--ensure-wallet
--ensure-ipfs
--dev
--unregister-validator
--re-register
--register-block-producer
--unregister-block-producer
--withdraw-block-producer-bond
--rotate-keys
```

`./start-miner.sh` accepts `--rpc` / `--url`, `--role`, `--intensity`, and `--dev`. Wallet secrets stay in `BITAI_SURI` or `miner-client/.wallet.env`; `--suri` is rejected so the secret never appears in process argv.

If you already run a local node:

```sh
./start-miner.sh --url ws://127.0.0.1:9944
```

## Roles

| Command | Role | Round rewards |
| --- | --- | --- |
| `./start-miner.sh` or `python miner.py` | Miner + PoUW Validator | **84% + 15%** |
| `./start-miner.sh --role miner` | Miner | **84%** of the round reward, split among verified miners |
| `./start-miner.sh --role validator` | PoUW Validator | **15%** validator share |

`miner.py` and `./start-miner.sh` default to `--role both`. If another validator already verified a proof, this client skips the duplicate `verify_proof` transaction. After the 10,000-block bootstrap window, a proof validator reserves a **10 BTAI** `ValidatorBond`. Ordinary PC downtime does not jail a proof validator on v2.2.2; the client also submits a best-effort `unregister_validator` on shutdown.

Aura + GRANDPA block production is a separate step. See [block-producer.md](./block-producer.md).

## GPU intensity and thermal control

`./start-miner.sh` asks for a GPU intensity mode on startup and defaults to `auto` if you press Enter.

```sh
./start-miner.sh --intensity auto
./start-miner.sh --intensity light
python miner.py --intensity medium
```

| Mode | GPU load control | Training math |
| --- | --- | --- |
| `light` | ~45–60 ms sleep after each optimizer step | Unchanged |
| `medium` | ~15–20 ms sleep after each optimizer step | Unchanged |
| `high` | 0 ms extra sleep | Unchanged |
| `auto` | Closed-loop sleeps from GPU temp, fan, and power | Unchanged |

Intensity never changes batch tensors, model weights, micro-batch size, or gradient-accumulation steps. Validators still compare the same gradient sketch with cosine similarity.

`auto` polls GPU temperature, power, and fan every 2 seconds. It adds sleep when temperature is at least 74 °C, fan is at least 78%, or power is at least 88% of TDP, and it ramps back toward `high` when temperature is at most 66 °C and fan is at most 65%. If those sensors are unavailable, `auto` falls back to `medium`.

If fewer than 12 blocks remain in the 50-block round and training is not finished, the miner temporarily switches to `high` until the round proof is submitted.

On an interactive terminal, live hotkeys work while the dashboard is running:

- `[1]` Light
- `[2]` Medium
- `[3]` High
- `[4]` Auto

Background, `nohup`, and other non-TTY sessions skip hotkeys and keep the selected `--intensity` mode.

## Datasets, LoRA adapters, and `.safetensors`

Paid-task locators may be a CIDv0/CIDv1 IPFS CID, an `ipfs://` CID, a Pinata gateway URL, or a Hugging Face locator: `hf://org/repo`, `https://huggingface.co/org/repo`, `hf://datasets/org/repo`, or `https://huggingface.co/datasets/org/repo`. Hugging Face repo ids must match `^[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+$`.

Paid-task **Dataset CID** payloads may be Apache Parquet (`.parquet`), JSON Lines (`.jsonl`), plain text (`.txt`), CSV (`.csv`), or `.safetensors` feature/label tensors. Training samples are taken from standard Hugging Face columns in deterministic sorted order: `text`, `prompt` + `completion`, `instruction` + `output`, or `input` + `output`. If a paid round names a real dataset locator and the miner cannot fetch or parse it, the round is skipped.

Paid-task **Model CID** payloads may be a full `.safetensors` checkpoint or a LoRA `.safetensors` adapter. A Hugging Face model locator loads `.safetensors` weights only. A LoRA adapter stores `base_model`, `lora_r`, `lora_alpha`, `target_modules`, and `learning_rate` in `__metadata__`. `base_model` must be a Hugging Face repo id. The client loads that base model only with `use_safetensors=True`. Before loading, the miner compares the estimated base-model size with local GPU VRAM and skips the round instead of risking an OOM crash.

The client refuses pickle-backed model and dataset files: `.pt`, `.pth`, `.bin`, `.pkl`, and `.pickle`, including renamed payloads. `.ckpt` and `.joblib` remain forbidden model suffixes. If the input adapter metadata includes `bitai_encrypt_to`, the trained adapter is sealed with the submitter X25519 `SealedBox`.

When a round has no paid user task (`fallback=True`), miners and validators train the built-in Hugging Face `prajjwal1/bert-tiny` `.safetensors` model, cached at `~/.cache/bitai-ipfs/default_baseline_bert_tiny.safetensors`. After each round the miner writes `~/.cache/bitai-ipfs/outputs/round_<round>_<account>.safetensors`, publishes it to IPFS, and keeps only the 10 most recent checkpoints. `./start-miner.sh` installs and starts a local Kubo daemon when needed. If you already have a Pinata JWT, add it to `miner-client/.wallet.env` as `PINATA_JWT=...`.

## Docker

```sh
cd miner-client
cp .env.example .env
# edit BITAI_SURI (mnemonic, URI, or 0x seed)
./docker-start.sh
```

The default Docker RPC is `wss://rpc.bitaichain.org`. For a local node:

```sh
BITAI_URL=ws://host.docker.internal:9944 BITAI_SURI='your twelve word mnemonic here' docker compose --profile cpu up --build
```

`BITAI_SURI` must be able to sign. An SS58 address alone is not enough. Keep the secret in the environment or `.env`. Do not commit `.env`.

CPU: `docker compose --profile cpu up --build`  
NVIDIA GPU: `docker compose --profile gpu up --build` (requires NVIDIA Container Toolkit)

## SubWallet / Polkadot.js

Use this custom network to view BTAI balances in [SubWallet](https://www.subwallet.app/) or [Polkadot.js Apps](https://polkadot.js.org/apps/?rpc=wss%3A%2F%2Frpc.bitaichain.org).

| Parameter | Value |
| --- | --- |
| Network name | `bitAI Mainnet` |
| RPC URL | `wss://rpc.bitaichain.org` |
| Symbol | `BTAI` |
| Decimals | `12` |
| Prefix (SS58) | `42` |

1. Install SubWallet or open Polkadot.js Apps.
2. Add a custom network with the table above.
3. Import the same 12-word recovery phrase that `./start-miner.sh` created, or create a new account and use that phrase with the miner.
4. The miner needs the mnemonic / seed to sign. Load that secret from `BITAI_SURI` or `miner-client/.wallet.env`.

Newly mined BTAI mature for **100 blocks** before they can be spent. Local node RPC: `ws://127.0.0.1:9944`.
