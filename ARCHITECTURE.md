# Project: bitAI (BTAI) — Master Technical Specification v4.0

## 1. Summary and time architecture
bitAI is a decentralized Layer-1 blockchain based on the Polkadot SDK (Substrate) framework that uses Proof of Useful Work (PoUW) consensus for democratic training of artificial intelligence models.
- **Block Time:** 12 seconds (produced by validators for fast transactions and chain security).
- **AI Round (Training Epoch):** 50 blocks (~10 minutes). Represents one cycle of AI training, verification, and reward distribution.
- **`MAX_BLOCK_LENGTH`:** 512 KiB per block (`512 * 1024`). About 15× Bitcoin throughput, while preventing multi-terabyte state bloat.
- **`MaximumBlockWeight`:** conservative 2 seconds of compute per 12-second block so Raspberry Pi 5 and entry-level laptop CPUs verify blocks effortlessly.

---

## 2. Tokenomics and monetary rules (100M Hard Cap)
- **Name and Ticker:** bitAI (`BTAI`), 12 decimals.
- **Maximum supply (Hard Cap):** 100,000,000 BTAI (strictly locked at the runtime level).
- **Genesis block (Block #0):** Fair Launch (0 BTAI pre-mine, block #0 reward unspendable, `sudo` removed on Mainnet, NYT launch timestamp message inscribed in `GenesisMessage`).
- **Initial reward per AI round (~10 min):** 100 BTAI.
- **Reward split for each round (84 / 15 / 1):**
  - **84% (84 BTAI):** GPU miners (proportional to the amount of confirmed AI work in the round).
  - **15% (15 BTAI):** Validators (for checking PoL proofs).
  - **1% (1 BTAI):** Fixed founder fee (`FOUNDER_ACCOUNT` — address defined in the runtime).
- **Emission curve:** Smooth halving every 210,000 rounds (~4 years) until the 100M BTAI limit is reached.
- **Bootstrap phase:** The first 10,000 blocks do not require a miner stake so the network can start with 0 tokens in circulation. After that, the mandatory `MinerBond` is activated.

---

## 3. Bitcoin protections adapted for bitAI
1. **Difficulty Adjustment Algorithm (DAA):** Every 20 rounds (1,000 blocks) the network automatically adjusts the required amount of AI iterations so a round always lasts ~10 minutes regardless of total network GPU power.
2. **Heaviest Chain Rule:** Consensus accepts the chain with the largest total sum of cryptographically confirmed AI work (*Cumulative Useful Work*).
3. **Merkle Checkpoints:** Miners store intermediate training results in a Merkle tree and write only the 32-byte Merkle Root to the blockchain.
4. **Block Hash Seed:** The previous block hash serves as a deterministic seed that selects the training data subset, which prevents precomputed cheating.
5. **Coinbase Maturity:** All newly created tokens (miners, validators, and the 1% founder share) are locked for 100 blocks before they can be spent.

---

## 4. Modern AI and network protections (production standard)
1. **Tolerant PoL verification (Cosine Similarity):** Validators check a random step from the Merkle tree. A proof is valid if the gradients match above the configured similarity threshold (> 0.995 cosine similarity) and if the loss reduction is real, which addresses nondeterminism across different GPU models.
2. **Commit-Reveal scheme:** Miners first submit a cryptographic digest of the solution (`Commit`), and only in the next block reveal the data (`Reveal`), which prevents theft of solutions from the mempool.
3. **Anti-Collusion, Honeypot & Reporters:**
   - The network inserts random trap tasks (*Canary tasks*) to catch lazy validators who only copy other validators' scores.
   - During the 100-block coinbase maturity window, any node (*Reporter*) can report a false proof and earn **50% of the seized bond (Slashing)** from cheaters, while the remainder is burned.
4. **Network limit (UID Slots):** At most 1,024 active miner slots per round to prevent Sybil congestion (the weakest nodes drop out at the end of the round).
5. **Fallback Baseline Tasks & Encryption:** When there are no paid tasks from external users, the network automatically assigns training of open reference models. Private tasks are encrypted with miners' public keys.
6. **Format security (`safetensors`):** The Python client strictly forbids unsafe `.pkl` and standard `.pt` files; it loads only `safetensors` models from IPFS.

---

## 5. Accessibility for all hardware (Low-End & High-End GPU support)
1. **Auto-VRAM detection and Tiered Sharding:** At startup, the Python client automatically reads free GPU memory and assigns the miner to the matching class:
   - **Tier 1 (4–6 GB VRAM):** Small models and LoRA adapters (e.g. GTX 1650, RTX 3050).
   - **Tier 2 (8–12 GB VRAM):** Medium models with quantization (e.g. RTX 3060, RTX 4060/4070, RX 6700 XT).
   - **Tier 3 (16–24+ GB VRAM):** Large models (e.g. RTX 3090, RTX 4090, A100).
2. **Gradient Accumulation & Mixed Precision (FP16/BF16/QLoRA):** The client automatically adjusts batch size (*micro-batch*) so cards with 4 GB of VRAM can still complete training steps without running out of memory.
3. **Support for NVIDIA (CUDA) and AMD (ROCm):** Automatic detection of both GPU vendors on Linux.
4. **Simple distribution (Open-Source Docker / GitHub):** The miner starts with a single command and a SHA-256 checksum check against the official GitHub repository.

---

## 6. Lightweight verifying full nodes
Anyone can run a verifying Full Node with no stake and no permission:
- Command: `./bitai-node --chain mainnet` (or the Docker image `bitai-node --chain mainnet`).
- Default `--state-pruning 256` keeps only the last 256 block states, which fits small SSDs.
- Default `--sync warp` verifies GRANDPA finality proofs and downloads the latest state so a new node syncs in seconds.
- `--pruning archive --sync full` remains available for operators who want a full archive node.
- Full nodes independently verify every new block after sync. Stake (`MinerBond` / `ValidatorBond`) applies only to mining and PoUW proof validation, not to running a verifying node.
- Target hardware: Raspberry Pi 5 or an entry-level laptop.
- Block production is permissionless. `pallet_session` rotates Aura + GRANDPA every 50 blocks from registered, bonded, non-jailed validators that have set session keys (`author_rotateKeys` + `session.setKeys`). Genesis authorities remain only if the live set would otherwise be empty. Equivocation, canary failure, and skipped canary liveness slash and jail the offender.

## 7. Directory structure in the project
- `/node` — Node configuration, P2P network, and `chain_spec.rs` (Genesis block #0). Default live-network flags: `--state-pruning 256` and `--sync warp`.
- `/runtime` — Tokenomics (100M cap, 84/15/1 split, `FOUNDER_ACCOUNT`), round rules, `MAX_BLOCK_LENGTH`, `MaximumBlockWeight`, and module wiring.
- `/pallets/bitai-pouw` — Main Rust module for AI rounds, DAA, Commit-Reveal, PoL verification, Honeypot/Reporters, VRAM tiers, and Fallback tasks.
- `/miner-client` — Python 3.10+ client (PyTorch + CUDA/ROCm + `safetensors` + `py-substrate-interface`) with automatic GPU memory adaptation.
