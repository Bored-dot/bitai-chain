<p align="center">
  <img src="./website/assets/bitai-logo.svg" alt="bitAI (BTAI) logo" width="128" height="128" />
</p>

# bitAI (BTAI)

Decentralized Layer-1 blockchain on the Polkadot SDK (Substrate) with **Proof of Useful Work** consensus. Live **Mainnet v2.2.2** (`spec_version` 112, live-compat override `106`) lets GPU and CPU miners train AI models, proof validators check work, and Aura + GRANDPA producers rotate under a safe quorum.

<p align="center">
  <a href="https://bitaichain.org"><img src="https://img.shields.io/badge/Live%20Explorer-bitAI-3dffb0?style=for-the-badge" alt="Live Explorer" /></a>
  <a href="https://t.me/bitai_network"><img src="https://img.shields.io/badge/Telegram-bitai__network-2CA5E0?style=for-the-badge&logo=telegram&logoColor=white" alt="Official Telegram" /></a>
  <a href="https://discord.gg/88xX7sQhVP"><img src="https://img.shields.io/badge/Discord-bitAI%20Network-5865F2?style=for-the-badge&logo=discord&logoColor=white" alt="Official Discord" /></a>
  <a href="https://github.com/Bored-dot/bitai-chain"><img src="https://img.shields.io/badge/GitHub-Bored--dot%2Fbitai--chain-181717?style=for-the-badge&logo=github" alt="GitHub repository" /></a>
</p>

- **Live Explorer:** [https://bitaichain.org](https://bitaichain.org) · [https://www.bitaichain.org](https://www.bitaichain.org)
- **Official Telegram:** [https://t.me/bitai_network](https://t.me/bitai_network)
- **Official Discord:** [https://discord.gg/88xX7sQhVP](https://discord.gg/88xX7sQhVP)
- **Source code:** [https://github.com/Bored-dot/bitai-chain](https://github.com/Bored-dot/bitai-chain)
- **Technical specification:** [ARCHITECTURE.md](./ARCHITECTURE.md)

## Community Links

- **Official Telegram:** [https://t.me/bitai_network](https://t.me/bitai_network)
- **Official Discord:** [https://discord.gg/88xX7sQhVP](https://discord.gg/88xX7sQhVP)
- **GitHub:** [https://github.com/Bored-dot/bitai-chain](https://github.com/Bored-dot/bitai-chain)

Public mainnet RPC: `wss://rpc.bitaichain.org`  
Local RPC: `ws://127.0.0.1:9944`  
Chain ID: `bitai_mainnet` · Token: `BTAI` · Decimals: `12` · SS58 prefix: `42`  
Canonical runtime: `spec_version` **112** · Live-compat override: **106** · Round / session: **50** blocks

---

## Quick Start (Mine with GPU/CPU in 2 Minutes — No Node Compilation Needed)

You do **not** need to compile the Rust node to start mining. The miner connects to the public mainnet RPC by default.

### 1. Install prerequisites

#### Windows 10/11 (native, recommended for NVIDIA GPUs)

1. Install a current NVIDIA driver if you have an NVIDIA GPU. CPU mining also works.
2. Install [Python 3.10+](https://www.python.org/downloads/windows/) and enable **Add python.exe to PATH**.
3. Install [Git for Windows](https://git-scm.com/download/win).
4. Clone the repository, then double-click `start-windows.bat` in the repository root, or run:

```bat
git clone https://github.com/Bored-dot/bitai-chain.git
cd bitai-chain
start-windows.bat
```

`start-windows.bat` checks Python 3.10+ and Git, fast-forwards `origin/main` when it can, creates `miner-client\.venv`, and starts `miner.py`. If `nvidia-smi` is present, the launcher installs CUDA PyTorch from `https://download.pytorch.org/whl/cu124` **before** `pip install -r miner-client\requirements.txt`, then re-checks `torch.cuda.is_available()` so a Windows NVIDIA GPU does not silently keep a CPU-only wheel. Choose `[1] Fast Start` to mine against `wss://rpc.bitaichain.org`, or `[2] Full Node` to start a local `bitai-node` with full sync against the live EU public bootnode and mine against `ws://127.0.0.1:9944`. Then choose `1` Miner, `2` Validator, or `3` Both. The miner wallet is stored in `miner-client\.wallet.env`; a validator-only wallet can use `miner-client\.validator.env`. Keep those files private.

#### Windows 10/11 (WSL2 Ubuntu)

1. Install a current NVIDIA driver on Windows if you have an NVIDIA GPU. CPU mining also works.
2. Open **PowerShell as Administrator** and install WSL2 with Ubuntu:

```powershell
wsl --install -d Ubuntu
```

3. Restart the PC if Windows asks you to, then open **Ubuntu** from the Start menu.
4. Inside Ubuntu, install Git and Python:

```sh
sudo apt update
sudo apt install -y git python3 python3-venv python3-pip
```

5. Optional GPU check inside Ubuntu:

```sh
nvidia-smi
```

If `nvidia-smi` prints your GPU, the miner will use CUDA. If it is missing, the miner falls back to CPU.

Native Windows users can skip WSL and use `start-windows.bat` instead.

#### Linux (Ubuntu/Debian)

```sh
sudo apt update
sudo apt install -y git python3 python3-venv python3-pip
```

If you have an NVIDIA GPU, install the official NVIDIA driver first, then confirm it with `nvidia-smi`. Without a GPU the client runs on CPU.

### 2. Clone the repository and start the miner

Copy and paste these commands into Ubuntu / Linux:

```sh
git clone https://github.com/Bored-dot/bitai-chain.git
cd bitai-chain
./start-miner.sh
```

That is enough for a first session. Root `./start-miner.sh` calls `miner-client/start-miner.sh`, creates a Python virtual environment, installs the client, starts mining and validation with the default `--role both`, and asks how you want to connect. If `nvidia-smi` is present, the Linux launcher installs CUDA PyTorch from `https://download.pytorch.org/whl/cu124`, matching `start-windows.bat`.

```
[1] Fast Start (Recommended — Connect to Public Mainnet RPC)
[2] Full Node + Miner (Decentralized P2P Node)
[3] Full Node + Block Producer
```

Press **Enter** or choose `[1]` to mine immediately against the public RPC:

`wss://rpc.bitaichain.org`

Non-interactive runs (`nohup`, pipes, CI) also default to `[1] Fast Start`.

Choose `[2] Full Node + Miner` to download the prebuilt Linux x86_64 node from GitHub Releases, start a local P2P node, and mine against `ws://127.0.0.1:9944`. On Linux x86_64 this needs **no Rust compilation**. ARM64 machines such as a Raspberry Pi fall back to `cargo build --release` only if you pick `[2]` on that host. Choose `[3] Full Node + Block Producer` for the Aura + GRANDPA producer path described below.

If you already run a local node, keep using the same script with a local RPC:

```sh
./start-miner.sh --url ws://127.0.0.1:9944
```

### 3. What happens on first launch

1. The miner generates a new BTAI wallet **offline**.
2. The terminal shows your public `5...` address and a **12-word recovery phrase**.
3. Write the 12 words down on paper. Anyone with this phrase can control the wallet. bitAI will not show the phrase again.
4. Type `START` in capital letters after the phrase is saved.
5. Mining and proof checks begin. The default role is `--role both`, so the client mines and validates automatically.

Later runs reuse `miner-client/.wallet.env` and skip the recovery-phrase screen. Keep that file private. Never commit it to Git. The client loads the signing secret from `BITAI_SURI` or that wallet file. Prefer the environment variable so the mnemonic never appears on process argv.

### 4. Choose your reward role

| Command | Role | Round rewards |
| --- | --- | --- |
| `./start-miner.sh` or `python miner.py` | Miner + PoUW Validator | **84% + 15%** (miner share plus validator share) |
| `./start-miner.sh --role miner` | Miner | **84%** of the round reward, split among verified miners |
| `./start-miner.sh --role validator` | PoUW Validator | **15%** validator share |

`miner.py` and `./start-miner.sh` default to `--role both`, so a new install mines and checks other miners' proofs out of the box. Pass `--role miner` or `--role validator` only if you want separate wallets for those jobs. If another validator already verified a proof, this client skips the duplicate `verify_proof` transaction. After the 10,000-block bootstrap window, a proof validator reserves a **10 BTAI** `ValidatorBond`. Ordinary PC downtime does not jail a proof validator on v2.2.2; the client also submits a best-effort `unregister_validator` on shutdown. Aura + GRANDPA block production is a separate advanced step and is **not** required to mine or validate. See [Run a Full Node & Block Producer (v2.2.2)](#run-a-full-node--block-producer-v222) and choose Option `[3]`.

### 5. Choose GPU intensity

`./start-miner.sh` asks for a GPU intensity mode on startup and defaults to `auto` if you press Enter. You can also pass the mode directly:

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

### Valid `miner.py` CLI flags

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

`./start-miner.sh` accepts `--rpc` / `--url`, `--role`, `--intensity`, and `--dev`. Wallet secrets stay in `BITAI_SURI` or `miner-client/.wallet.env`; `--suri` is rejected so the secret never appears in process argv. Option `[1]`, `[2]`, and `[3]` are the launcher connection modes.

### Safe AI datasets and LoRA `.safetensors` adapters

Paid-task locators may be a CIDv0/CIDv1 IPFS CID, an `ipfs://` CID, a Pinata gateway URL, or a Hugging Face locator: `hf://org/repo`, `https://huggingface.co/org/repo`, `hf://datasets/org/repo`, or `https://huggingface.co/datasets/org/repo`. Dataset locators also accept `hf://org/repo`. Hugging Face repo ids must match `^[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+$`.

Paid-task **Dataset CID** payloads may be Apache Parquet (`.parquet`), JSON Lines (`.jsonl`), plain text (`.txt`), CSV (`.csv`), or `.safetensors` feature/label tensors. The miner detects Parquet by the `.parquet` suffix or `PAR1` magic bytes and reads rows with `pyarrow`. Training samples are taken from standard Hugging Face columns in deterministic sorted order: `text`, `prompt` + `completion`, `instruction` + `output`, or `input` + `output`. If a paid round names a real dataset locator and the miner cannot fetch or parse it, the round is skipped instead of falling back to synthetic training data.

Paid-task **Model CID** payloads may be a full `.safetensors` checkpoint or a lightweight LoRA `.safetensors` adapter. A Hugging Face model locator loads `.safetensors` weights only; a failed download skips the paid round. A LoRA adapter stores these string fields in `__metadata__`:

- `base_model`
- `lora_r`
- `lora_alpha`
- `target_modules`
- `learning_rate`

Example adapter metadata:

```json
{
  "base_model": "org/model-name",
  "lora_r": "8",
  "lora_alpha": "16",
  "target_modules": "[\"q_proj\",\"v_proj\"]",
  "learning_rate": "0.0002"
}
```

`base_model` must be a Hugging Face repo id matching `^[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+$` (`org/model`). Local filesystem paths, `..`, and URLs are rejected. The client loads that base model only with `use_safetensors=True`, so Hugging Face `.bin` pickle fallback is never used. Before loading, the miner compares the estimated base-model size with local GPU VRAM and skips the round instead of risking an OOM crash. Miners and validators run the same deterministic LoRA training and 64-element gradient sketch. After training, the client exports only the LoRA adapter `.safetensors` weights. If the input adapter metadata includes `bitai_encrypt_to`, the trained adapter is still sealed with the submitter X25519 `SealedBox`.

The client refuses pickle-backed model and dataset files: `.pt`, `.pth`, `.bin`, `.pkl`, and `.pickle`, including renamed payloads. `.ckpt` and `.joblib` remain forbidden model suffixes.

`./start-miner.sh` and `start-windows.bat` install `pyarrow` and `transformers` from `miner-client/requirements.txt`. If either package is missing, the launcher retries that install, then prints a warning and continues baseline mining. Paid `.parquet` and LoRA rounds still need those packages. See [ARCHITECTURE.md](./ARCHITECTURE.md) for the same dataset and LoRA rules.

### Automatic downloadable trained `.safetensors` checkpoints

When a round has no paid user task (`fallback=True`), miners and validators train the built-in Hugging Face `prajjwal1/bert-tiny` `.safetensors` model. The client downloads that checkpoint once, caches it at `~/.cache/bitai-ipfs/default_baseline_bert_tiny.safetensors`, and verifies the recorded SHA256 so every node starts from the same immutable weights. After each round, including these baseline rounds, the miner writes the updated weights to `~/.cache/bitai-ipfs/outputs/round_<round>_<account>.safetensors`, publishes them to IPFS, and deletes older local outputs so only the 10 most recent checkpoints remain on disk. `./start-miner.sh` installs and starts a local Kubo daemon when needed, so miners do not need a Pinata account. The proof then submits the real IPFS CID and the log prints `uploaded trained model to IPFS: <cid>`. If the first baseline download cannot complete because the machine is offline, training falls back to TinyMLP and mining continues.

If you already have a Pinata JWT, you can still add it to `miner-client/.wallet.env` as an extra pinning target (keep the file private):

```sh
PINATA_JWT=your_pinata_jwt_here
```

---

## Run a Full Node & Block Producer (v2.2.2)

This path is for operators who want a 24/7 Aura + GRANDPA producer. GPU mining is optional. The same launchers used for mining expose Option `[3] Full Node + Block Producer`.

### Requirements

- Any 24/7 Linux or Windows PC or VPS with **2+ vCPU**, **4 GB RAM**, and **40 GB SSD**. No GPU is required.
- **505 BTAI** on the producer wallet: **500 BTAI** refundable producer bond plus **5 BTAI** fee buffer.
- A dedicated SubWallet sub-account, separate from a running GPU miner wallet, so producer keys and miner keys stay isolated.

### Linux: start Option 3

From the repository root:

```sh
git clone https://github.com/Bored-dot/bitai-chain.git
cd bitai-chain
./start-miner.sh
```

Then choose:

```
[3] Full Node + Block Producer
```

### Windows: start Option 3

From the repository root:

```bat
git clone https://github.com/Bored-dot/bitai-chain.git
cd bitai-chain
start-windows.bat
```

Then choose:

```
[3] Full Node + Block Producer
```

### Dedicated producer wallet

On first launch the client creates a BTAI wallet. To keep the producer isolated from a GPU miner, create a SubWallet sub-account, fund it, and import that mnemonic into `miner-client/.wallet.env` before starting Option 3. Send **505 BTAI** to the producer public `5...` address. If registration waited on funds, rerun Option 3 after the transfer confirms. Keep `.wallet.env` and `.session-keys.env` private.

### Automated onboarding

Option 3 starts the local node with `--validator` and localhost-only `--rpc-methods unsafe`, then:

1. Syncs from the live EU bootnode `boot1.bitaichain.org`.
2. Waits until `isSyncing == false`.
3. Generates Aura + GRANDPA session keys locally with `author_rotateKeys`.
4. Registers those keys and the producer bond on-chain to the operator's BTAI wallet.

Keep unsafe RPC bound to `127.0.0.1`. Do not expose it on the public internet. Leave the node and launcher running 24/7. The local node applies its embedded v2.2.2 WASM runtime automatically, including the live-compat `spec_version` 106 blob. No `--wasm-override` flag is required.

### Rewards and quorum

The **0.5%** block-author share is paid automatically to the registered BTAI wallet address when the round settles. Multi-producer rotation becomes active once **4** eligible producers join the quorum (`MinMultiAuthorityQuorum = 4`). After that, the set stays multi-authority until eligible producers drop **below 3** (`MultiAuthorityExitQuorum = 3`). Below quorum, the captured `FallbackAuthority` keeps Aura + GRANDPA producing. From 4 to 20 eligible producers, every eligible node authors. Above 20 eligible producers, each 50-block session selects 20 nodes with a deterministic partial Fisher-Yates shuffle seeded from the historical block hash at `now - 5`, `RoundProofEntropy`, and the session index.

### Unbonding

Stop producing with `--unregister-block-producer`. The bond stays locked for a **2-session / 100-block** unbonding cooldown. After that cooldown, recover it with `--withdraw-block-producer-bond`. Keep the local node reachable on `ws://127.0.0.1:9944` while you submit these calls.

Linux:

```sh
cd miner-client
.venv/bin/python miner.py --url ws://127.0.0.1:9944 --unregister-block-producer
```

Wait for the 2-session / 100-block cooldown, then:

```sh
cd miner-client
.venv/bin/python miner.py --url ws://127.0.0.1:9944 --withdraw-block-producer-bond
```

Windows:

```bat
cd miner-client
.venv\Scripts\python.exe miner.py --url ws://127.0.0.1:9944 --unregister-block-producer
```

Wait for the 2-session / 100-block cooldown, then:

```bat
cd miner-client
.venv\Scripts\python.exe miner.py --url ws://127.0.0.1:9944 --withdraw-block-producer-bond
```

---

## Wallet Setup (SubWallet / Polkadot.js)

Use this custom network to view BTAI balances in [SubWallet](https://www.subwallet.app/) or [Polkadot.js Apps](https://polkadot.js.org/apps/?rpc=wss%3A%2F%2Frpc.bitaichain.org).

| Parameter | Value |
| --- | --- |
| Network name | `bitAI Mainnet` |
| RPC URL | `wss://rpc.bitaichain.org` |
| Symbol | `BTAI` |
| Decimals | `12` |
| Prefix (SS58) | `42` |

How to add the wallet:

1. Install [SubWallet](https://www.subwallet.app/) or open [Polkadot.js Apps](https://polkadot.js.org/apps/).
2. Add a custom network with the table above.
3. Import the same 12-word recovery phrase that `./start-miner.sh` created, or create a new account and use that phrase with the miner.
4. The miner needs the mnemonic / seed to sign. A public `5...` address alone cannot mine. Load that secret from `BITAI_SURI` or `miner-client/.wallet.env`.

**Coinbase maturity:** newly mined BTAI mature for **100 blocks** before they can be spent. A balance can appear as immature until that window finishes.

Local node RPC, if you run one yourself: `ws://127.0.0.1:9944`.

---

## Fair Launch

- **0 pre-mine.** Genesis starts with 0 BTAI in circulation. Tokens are created only as round rewards.
- **100,000,000 BTAI** maximum supply, 12 decimals, locked in the runtime.
- Reward split for each AI round (50 blocks): **84% GPU miners / 15% GPU proof validators / 0.5% block authors / 0.5% network maintenance**.
- Initial reward: 100 BTAI per round, then a smooth interpolation toward each halving every 210,000 rounds, capped at 100,000,000 BTAI.
- Mainnet genesis has no `sudo` key.
- Genesis block #0 inscribes the immutable NYT timestamp proof:
  `NYT 22/Dec/2026: U.S. Seizes Second Oil Tanker Off Venezuela`
- For the first 10,000 blocks, miners do not need a bond. After that, the staged miner bond is **1 BTAI** for 0–99 miners, **100 BTAI** for 100–2,047 miners, and **1,000 BTAI** from 2,048 miners.
- Proof validators post a **10 BTAI** `ValidatorBond`. Block producers post a **500 BTAI** `BlockProducerBond`.
- New tokens mature for 100 blocks before they can be spent.

---

## Optional: Running a Full Node & Permissionless Validator Rotation

This section is for node operators. Mining from the Quick Start above does **not** require it. The v2.2.2 producer path is Option `[3]` in the launchers; see [Run a Full Node & Block Producer (v2.2.2)](#run-a-full-node--block-producer-v222).

Anyone can run a verifying **Full Node**. No BTAI stake and no permission are required to download, sync, and verify blocks. A stock `bitai-node --chain mainnet` defaults to `--state-pruning 256` and `--sync warp`, and it writes the embedded v2.2.2 WASM override, including the live-compat blob that still reports `spec_version` 106.

Live EU public bootnode:

```
/dns4/boot1.bitaichain.org/tcp/30333/ws/p2p/12D3KooWSEiQYheHxeFKzSCYPtJaWRYDEMPDPg6T33TtxJJ774D9
```

Option `[2] Full Node` in `./start-miner.sh` and `start-windows.bat` starts `bitai-node` with `--sync full --bootnodes` that multiaddr, plus `--in-peers 50 --out-peers 50`, so a new community node discovers the P2P network and syncs from block #0.

### One-command Full Node + Miner

On Linux x86_64 you do **not** need to compile Rust. GitHub Actions publishes `bitai-node-linux-x86_64.tar.gz` to the [`latest` release](https://github.com/Bored-dot/bitai-chain/releases/tag/latest) whenever `main` changes `node/`, `runtime/`, `pallets/`, or `Cargo.*`.

```sh
cd bitai-chain/miner-client
./start-miner.sh
```

Then choose:

```
[2] Full Node + Miner (Decentralized P2P Node)
```

The launcher:

1. Downloads `https://github.com/Bored-dot/bitai-chain/releases/download/latest/bitai-node-linux-x86_64.tar.gz` into `~/.cache/bitai-node/` and checks the published SHA256 file.
2. Starts `bitai-node` in the background with `--base-path ~/.local/share/bitai-node --chain mainnet --port 30333 --rpc-port 9944 --sync full --bootnodes /dns4/boot1.bitaichain.org/tcp/30333/ws/p2p/12D3KooWSEiQYheHxeFKzSCYPtJaWRYDEMPDPg6T33TtxJJ774D9 --in-peers 50 --out-peers 50`.
3. Writes node logs to `~/.cache/bitai-node/node.log`.
4. Points `miner.py` at `ws://127.0.0.1:9944`.

The first `[2]` start still has to sync the chain over P2P from the live EU bootnode. Fast Start `[1]` skips that wait and uses the public RPC.

On native Windows, `start-windows.bat` option `[2] Full Node` uses the same bootnode and sync flags. It starts `target\release\bitai-node.exe` when that binary is already built.

If the prebuilt archive is missing, or the machine is ARM64, the launcher falls back to `cargo build --release`.

### Build the node from source

Ubuntu/Debian build packages:

```sh
sudo apt update
sudo apt install -y git clang curl libssl-dev llvm libudev-dev protobuf-compiler pkg-config
```

Install Rust as described in [docs/rust-setup.md](./docs/rust-setup.md), then from the repository root:

```sh
cargo build --release
```

### Verifying full node

```sh
./target/release/bitai-node --chain mainnet \
  --sync full \
  --bootnodes /dns4/boot1.bitaichain.org/tcp/30333/ws/p2p/12D3KooWSEiQYheHxeFKzSCYPtJaWRYDEMPDPg6T33TtxJJ774D9 \
  --in-peers 50 \
  --out-peers 50
```

Local RPC: `ws://127.0.0.1:9944`

To let the explorer read a local node:

```sh
./target/release/bitai-node --chain mainnet --rpc-cors all \
  --sync full \
  --bootnodes /dns4/boot1.bitaichain.org/tcp/30333/ws/p2p/12D3KooWSEiQYheHxeFKzSCYPtJaWRYDEMPDPg6T33TtxJJ774D9 \
  --in-peers 50 \
  --out-peers 50
```

### Permissionless validator rotation

Block production is permissionless. After you register, set session keys, and satisfy the protocol rules, `pallet_session` rotates the Aura + GRANDPA set every 50 blocks with no founder approval.

`[2] Full Node + Miner` is enough to sync, verify, and mine. Joining Aura + GRANDPA block production is optional. Prefer Option `[3] Full Node + Block Producer`, which syncs, waits for `isSyncing == false`, generates session keys, and registers the producer automatically. The manual steps below remain available for operators who want to run those calls themselves.

Keep `--rpc-methods unsafe` bound to localhost. Do not expose it on the public internet.

```sh
./target/release/bitai-node \
  --chain mainnet \
  --base-path ~/.local/share/bitai-node \
  --name bitai-validator-1 \
  --validator \
  --port 30333 \
  --rpc-port 9944 \
  --rpc-methods unsafe \
  --rpc-cors all
```

Then:

1. Create or unlock a BTAI account and keep a little BTAI for fees. After the 10,000-block bootstrap window, `register_block_producer` reserves the **500 BTAI** `BlockProducerBond`. Proof-validator registration is a separate call and reserves the **10 BTAI** `ValidatorBond`.
2. Generate Aura and GRANDPA session keys on the running node:

```sh
curl -H "Content-Type: application/json" \
  -d '{"id":1,"jsonrpc":"2.0","method":"author_rotateKeys","params":[]}' \
  http://127.0.0.1:9944
```

3. Submit `session.setKeys` with the returned public keys and a proof from `author_hasSessionKeys` / Polkadot.js Apps (`Developer → Extrinsics → session → setKeys`).
4. Register the producer with `bitaiPouw.registerBlockProducer` (`call_index` 14). The call requires those session keys.
5. Wait for the session delay. `pallet_session` queues new keys for one session and activates them on the following 50-block boundary.

The Python client already mines and validates proofs with the default `--role both`. Aura + GRANDPA block production remains optional:

```sh
cd miner-client
./start-miner.sh
```

---

## Optional: Docker miner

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

---

## Repository structure

| Directory | Role |
| --- | --- |
| [`/node`](./node) | Node, P2P network, chain spec (dev / local / mainnet) |
| [`/runtime`](./runtime) | Tokenomics, rounds, `spec_version` 112 / live-compat 106, pallet wiring |
| [`/pallets/bitai-pouw`](./pallets/bitai-pouw) | PoUW: DAA, Commit-Reveal, PoL, VRAM tiers, safe-quorum producer rotation |
| [`/miner-client`](./miner-client) | Python miner/validator (PyTorch, CUDA/CPU, Docker) |
| [`/start-miner.sh`](./start-miner.sh) | Repository-root Linux / WSL launcher (`cu124` CUDA wheels, `BITAI_SURI` only) |
| [`/start-windows.bat`](./start-windows.bat) | Native Windows 1-click launcher with CUDA-safe PyTorch install |
| [`/faucet-service`](./faucet-service) | Rate-limited Starter Faucet HTTP API for miners and AI developers |
| [`/website`](./website) | Public single-page site with live network status |
| [`/index.html`](./index.html) | Live explorer, including Round History & Wallet Audit |

More miner details: [miner-client/README.md](./miner-client/README.md)

---

## Starter Faucet

The dual-purpose Starter Faucet sends a one-time BTAI drip to a new GPU miner or to an AI developer who wants to test `.safetensors` model training. The website widget talks to `https://faucet.bitaichain.org`. The backend process listens on `127.0.0.1:8787` and signs transfers from a dedicated faucet wallet.

Each wallet can claim once, from either tier. Miner claims pause automatically when 100 miners are already active. Developer claims stay available so training jobs can still be tested.

### 1. Generate the faucet wallet

On the faucet host:

```sh
cd bitai-chain/faucet-service
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 - <<'PY'
from substrateinterface import Keypair
mnemonic = Keypair.generate_mnemonic()
keypair = Keypair.create_from_mnemonic(mnemonic, ss58_format=42)
print("Public faucet address:", keypair.ss58_address)
print("12-word recovery phrase:", mnemonic)
PY
```

Write the 12 words down offline. Anyone with that phrase can spend the faucet wallet.

Copy the example env file and put the mnemonic in `FAUCET_SURI`. Never commit `.faucet.env`.

```sh
cp .faucet.env.example .faucet.env
chmod 600 .faucet.env
```

Edit `.faucet.env`:

```sh
FAUCET_URL=ws://127.0.0.1:9944
FAUCET_SURI="word1 word2 word3 word4 word5 word6 word7 word8 word9 word10 word11 word12"
FAUCET_MINER_DRIP_BTAI=1.5
FAUCET_DEV_DRIP_BTAI=15.0
```

`FAUCET_MINER_DRIP_BTAI` defaults to `1.5`. Set `1005.0` only if you intentionally want that miner drip.

### 2. Fund the faucet with 400 BTAI

Keep a local synced node running with RPC on `ws://127.0.0.1:9944`. From a funded wallet, send **400 BTAI** to the public faucet address printed above. In Polkadot.js Apps that is Developer → Extrinsics → balances → transferKeepAlive.

Confirm the balance:

```sh
# after faucet.py is running
curl -s http://127.0.0.1:8787/status
```

`GET /status` reports the faucet address, remaining BTAI, both drip amounts, active miners as `X / 100`, and total claims served.

### 3. Run `faucet.py` as a systemd service

Create `/etc/systemd/system/bitai-faucet.service` and replace the user and paths with the faucet host values:

```ini
[Unit]
Description=bitAI Starter Faucet
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=bitai
Group=bitai
WorkingDirectory=/home/bitai/bitai-chain/faucet-service
EnvironmentFile=/home/bitai/bitai-chain/faucet-service/.faucet.env
ExecStart=/home/bitai/bitai-chain/faucet-service/.venv/bin/python faucet.py
Restart=on-failure
RestartSec=5
NoNewPrivileges=true
PrivateTmp=true

[Install]
WantedBy=multi-user.target
```

Then enable and start it:

```sh
sudo systemctl daemon-reload
sudo systemctl enable --now bitai-faucet.service
sudo systemctl status bitai-faucet.service
```

The process binds to `127.0.0.1:8787`. Put nginx, Caddy, or Cloudflare in front of it for `https://faucet.bitaichain.org`, and forward `CF-Connecting-IP` so the 24-hour IP limit can see the real client address.

Claim data is stored in `~/.local/share/bitai-faucet/claims.db`. Keep `FAUCET_SURI` and that directory private.

### 4. Run the unit tests

```sh
cd bitai-chain/faucet-service
source .venv/bin/activate
pytest
```

## License

See [LICENSE](./LICENSE).
