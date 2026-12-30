# bitAI (BTAI) — Live Mainnet Architecture v2.2.2

This document describes the live **bitAI Mainnet v2.2.2** runtime, node, miner client, and faucet as implemented in this repository. Every constant below is taken from the current source.

## 1. Network identity and time

| Parameter | Live value | Source |
| --- | --- | --- |
| Chain name / ID | `bitAI Mainnet` / `bitai_mainnet` | `node/src/chain_spec.rs` |
| Protocol ID | `bitai` | `node/src/chain_spec.rs` |
| Token | `BTAI`, 12 decimals, SS58 prefix `42` | `runtime/src/lib.rs`, chain spec |
| Public RPC | `wss://rpc.bitaichain.org` | miner client default |
| Local RPC | `ws://127.0.0.1:9944` | node / launchers |
| Block time | 12 seconds (`MILLI_SECS_PER_BLOCK = 12_000`) | `runtime/src/lib.rs` |
| AI round / session | 50 blocks (`BLOCKS_PER_ROUND`, `SessionPeriod`) | runtime + `runtime/src/configs/mod.rs` |
| `MAX_BLOCK_LENGTH` | `512 * 1024` (512 KiB) | `runtime/src/lib.rs` |
| `MaximumBlockWeight` | 2 seconds of compute | `runtime/src/lib.rs` |
| Existential deposit | `MILLI_UNIT` (0.001 BTAI) | `runtime/src/lib.rs` |
| Canonical `spec_version` | **112** | `runtime/src/lib.rs` (`SPEC_VERSION`, `VERSION`) |
| Live-compat `spec_version` | **106** (`live-compat-spec`) | `runtime/src/lib.rs` |
| `transaction_version` | 3 | `runtime/src/lib.rs` |
| `authoring_version` / `impl_version` | 1 / 1 | `runtime/src/lib.rs` |
| Pallet storage version | 7 (v2.2.2) | `pallets/bitai-pouw/src/lib.rs` |

Consensus is Aura block production plus GRANDPA finality. `pallet_session` rotates Aura + GRANDPA keys every 50 blocks.

### Runtime versions and live-compat WASM override

The canonical v2.2.2 runtime reports `spec_version = 112`. Live mainnet databases still execute an on-chain runtime that reports `specVersion` 106. Substrate applies a WASM override only when the blob `spec_version` matches the on-chain runtime, so the node also embeds a second blob built with the `live-compat-spec` feature. That blob keeps the same v2.2.2 rules and reports `spec_version = 106`.

On startup, `node/src/command.rs` and `node/src/service.rs` write both blobs into a local overrides directory:

- `bitai-runtime.wasm` — canonical blob (`spec_version` 112)
- `bitai-runtime-live.wasm` — live-compat blob (`spec_version` 106)

Full nodes then execute the matching override against the existing chain database. Operators do not need `--wasm-runtime-overrides` or `--wasm-override`.

## 2. Tokenomics and Fair Launch

- **Hard cap:** `MAX_SUPPLY = 100_000_000 * UNIT` (100,000,000 BTAI).
- **Genesis:** Fair Launch. Mainnet balances start empty, `sudo.key` is `null`, and block #0 inscribes  
  `NYT 22/Dec/2026: U.S. Seizes Second Oil Tanker Off Venezuela` in `GenesisMessage`.
- **Initial round reward:** `INITIAL_ROUND_REWARD = 100 BTAI`.
- **Emission:** `round_reward(round)` interpolates linearly from the current halving base toward the next half across `HalvingIntervalRounds = 210_000` rounds, then continues until the 100M cap. After 64 halvings the round reward is zero. Minting is capped by remaining supply.
- **Coinbase maturity:** newly minted rewards stay locked for `CoinbaseMaturity = 100` blocks under lock id `btaicbse`.
- **Bootstrap:** `BootstrapBlocks = 10_000`. Until that height, `MinerBond` is optional and successful validator registration / proof / canary calls are feeless. At block 10,000, `BondRequired` becomes true.

### Round reward split (84 / 15 / 0.5 / 0.5)

The runtime stores the split as `MINER_REWARD_PERCENT = 84`, `VALIDATOR_REWARD_PERCENT = 15`, and `FOUNDER_REWARD_PERCENT = 1`. Settlement then splits the 1% founder pool in half:

| Share | Initial round | Recipient |
| --- | --- | --- |
| 84% | 84 BTAI | GPU PoUW miners, proportional to confirmed work |
| 15% | 15 BTAI | GPU proof validators, proportional to honest `verify_proof` counts |
| 0.5% | 0.5 BTAI | Block authors recorded in `RoundAuthors` |
| 0.5% | 0.5 BTAI | Network maintenance (`FOUNDER_ACCOUNT`) |

`split_maintenance_reward` assigns `founder_pool / 2` to maintenance and the remainder to authors. If a settled round has no recorded authors, the author half is minted to `FOUNDER_ACCOUNT`.

Mainnet maintenance account:

`5HW4bZgvQk5ZVBbyF5iXJgyiQoNqdLcQfL1HmeHu9LorE12p`

### Bonds

| Role | Bond | Notes |
| --- | --- | --- |
| GPU miner | staged `1 -> 100 -> 1_000` BTAI | `current_miner_bond()`: 1 BTAI for 0–99 miners, 100 BTAI for 100–2,047, 1,000 BTAI (`MinerBondAmount`) from 2,048 miners |
| GPU proof validator | `ValidatorBondAmount = 10` BTAI | Reserved on `register_validator` after bootstrap |
| Aura / GRANDPA block producer | `BlockProducerBondAmount = 500` BTAI | Isolated from miner and validator bonds; requires installed session keys |
| Producer liveness slash | `ProducerLivenessSlashAmount = 5` BTAI | Applied only after a multi-authority session in which a selected producer authored 0 blocks |

After bootstrap, a miner with a zero bond cannot reveal. A validator with a zero bond re-reserves `ValidatorBond` on the next ready check.

## 3. Proof of Useful Work

Each 50-block round assigns either a paid task or the built-in fallback public task.

1. The miner trains against the round seed, builds a Merkle tree of intermediate results, and submits `commit_proof`.
2. In a later block the miner submits `reveal_proof` with the Merkle root, loss values, a 64-element gradient sketch (`MaxGradientLen = 64`), iteration count, nonce, and model CID.
3. Reveal is accepted only when the commitment matches, `loss_after < loss_before`, `iterations >= Difficulty`, the CID is present, and the miner tier can serve the task.
4. Registered validators recompute the same seeded run and call `verify_proof`. The on-chain score is cosine similarity of the two 64-element sketches. The proof is valid at `SimilarityThresholdPpm = 995_000` (0.995) with a real loss reduction.
5. Confirmed work is `Difficulty * tier.work_multiplier()` (`Tier1 = 1`, `Tier2 = 2`, `Tier3 = 4`). Self-reported loss and iteration counts cannot inflate the score.
6. At most `MAX_ACTIVE_MINERS = 4_096` miners may register. A miner that skips `reveal_proof` for `INACTIVITY_EVICTION_ROUNDS = 10` consecutive rounds is evicted.

### Difficulty adjustment

Every `DaaIntervalRounds = 20` rounds (1,000 blocks) the pallet retargets required iterations from observed completions versus `DaaTargetCompletions = 16` per round. Difficulty cannot move more than 4× in one window. Starting difficulty is `InitialDifficulty = 1_000`.

### Canary, fraud reports, and slashing

- Each round can install a honeypot canary. Honest validators must reject it with `verify_canary`. Accepting the canary payload above the similarity threshold slashes and jails the validator (`JailReason::CanaryFailure`).
- `report_fraud` is open for the 100-block coinbase window. A reporter sketch that still matches the honest miner sketch slashes the false reporter immediately. Otherwise the claim waits for `FRAUD_CONFIRM_QUORUM = 2` independent validator confirmations.
- A reveal is marked invalid only after `PROOF_REJECT_QUORUM = 2` independent validator rejections.
- A successful reporter receives `ReporterSharePercent = 50` of the seized miner bond; the remainder is burned.
- Equivocation (`JailReason::Equivocation`) slashes and jails the validator and also chills / slashes a matching block-producer bond through `slash_equivocating_validator`.

### v2.2.2 proof-validator downtime

Ordinary PC shutdown, power loss, network drop, or crash does **not** jail a proof validator. `JailReason::LivenessFailure` is retained only as a historical enum value. Storage version 7 runs `migrate_v222_clear_jailed_validators`, which clears up to `MAX_JAIL_MIGRATION_BATCH = 4_096` leftover `JailedValidators` entries and reactivates non-slashed validators. `ensure_validator_ready` also reactivates leftover inactive validator records so the operator can resume with zero downtime penalty. Slashing remains reserved for dishonest proof verification, canary failure, and equivocation.

## 4. Safe-quorum block-producer rotation

Block production is permissionless after `session.setKeys` and `register_block_producer`. Eligibility requires an active producer record, the full 500 BTAI bond, installed Aura + GRANDPA session keys, and a clean `ChilledProducers` / `JailedValidators` / `SlashedValidators` / `ProducerUnbonding` state.

### Quorum and hysteresis

| Constant | Value | Meaning |
| --- | --- | --- |
| `MinMultiAuthorityQuorum` / `MIN_MULTI_AUTHORITY_QUORUM` | 4 | Multi-authority sessions start at 4 eligible producers |
| `MultiAuthorityExitQuorum` / `MULTI_AUTHORITY_EXIT_QUORUM` | 3 | After multi-authority mode starts, the set stays multi until eligible producers drop below 3 |
| `FallbackAuthority` | 1 captured live authority | Used while the network is below quorum so Aura / GRANDPA never go empty |
| `MaxActiveBlockProducers` | 20 | Maximum producers selected for one 50-block session |
| `MaxRegisteredBlockProducers` | 4_096 | Registration cap |
| `MaxSessionValidators` | 32 | Session-manager bound |

Selection rules:

- Below quorum: the single `FallbackAuthority` (or genesis / current-session fallback) authors.
- 4 to 20 eligible producers: every eligible producer authors.
- More than 20 eligible producers: a deterministic partial Fisher-Yates sample selects 20.

The planned set is never returned empty. If planning would otherwise yield `[]`, the pallet returns `None` so `pallet_session` keeps the current authorities.

### Anti-grinding session seed

`SESSION_SEED_LOOKBACK = 5`. The shuffle seed is:

```text
hash(block_hash(now - 5), session_index, RoundProofEntropy)
```

`RoundProofEntropy` is an O(1) accumulator mixed from verified proof hashes and consumed at session planning. At a 50-block session boundary, `now - 5` is `session_start - 5`. Using that historical block hash, plus round entropy and the session index, prevents the last-block author from grinding `parent_hash`.

Eligible producers are read from the dense `EligibleProducerAt` / `EligibleProducerIndex` maps, then sorted before sampling so every honest node computes the same set.

### Unbonding, chill, and equivocation

- `unregister_block_producer` removes the producer from future selection immediately and writes `ProducerUnbonding` with `unlock_at = now + ProducerUnbondingBlocks` (`100` blocks / `ProducerUnbondingSessions = 2`).
- `withdraw_block_producer_bond` succeeds only after that cooldown and after the account is absent from `ActiveSessionProducers`.
- At `end_session`, if the session started in multi-authority mode with at least 4 producers, any selected producer that authored 0 blocks is chilled and slashed 5 BTAI (`ProducerLivenessSlash`).
- Equivocation chills the producer, removes it from the eligible index, and slashes the remaining producer bond.

## 5. `pallet_bitai_pouw` extrinsics

Pallet index in the runtime: **7**. Call indices are stable and must stay aligned with clients and the explorer.

| `call_index` | Extrinsic | Fee rule |
| --- | --- | --- |
| 0 | `register_miner` | pays fee |
| 1 | `post_miner_bond` | pays fee |
| 2 | `unregister_miner` | pays fee |
| 3 | `submit_task` | pays fee |
| 4 | `close_task` | pays fee |
| 5 | `activate_fallback_task` | pays fee |
| 6 | `commit_proof` | feeless on success (`Pays::No`) |
| 7 | `reveal_proof` | feeless on success (`Pays::No`) |
| 8 | `verify_proof` | feeless during bootstrap; otherwise pays fee |
| 9 | `report_fraud` | pays fee |
| 10 | `open_miner_account` | unsigned; opens a 0-balance Fair Launch account |
| 11 | `verify_canary` | feeless during bootstrap; otherwise pays fee |
| 12 | `register_validator` | feeless during bootstrap; otherwise pays fee |
| 13 | `unregister_validator` | pays fee |
| 14 | `register_block_producer` | pays fee; requires session keys and 500 BTAI |
| 15 | `unregister_block_producer` | pays fee; starts the 100-block unbonding lock |
| 16 | `withdraw_block_producer_bond` | pays fee; requires the cooldown to finish |

Failed feeless calls still pay the normal transaction fee. Feeless proof traffic is capped at `MaxFreeProofsPerAccountPerBlock = 2` and `MaxFreeProofsPerBlock = 2_048`.

## 6. Storage maps used by clients and operators

| Storage | Purpose |
| --- | --- |
| `CurrentRound`, `RoundStartBlock`, `RoundSeed`, `Difficulty` | Round clock, seed, and DAA |
| `Miners`, `MinerCount`, `ActiveMiners`, `MinerIdleRounds` | GPU miner set |
| `Validators`, `ValidatorWork`, `JailedValidators`, `SlashedValidators` | Proof-validator set |
| `Commits`, `Reveals`, `MinerWork`, `ProofApprover` | Commit-Reveal and confirmed work |
| `Tasks`, `CurrentTaskId`, `FallbackActive`, `BestModelCid` | Paid / fallback tasks and published model |
| `Canary`, `CanaryVotes` | Honeypot challenge |
| `PendingFraud`, `FraudConfirmers`, `FraudReported` | Fraud-report quorum |
| `ImmatureBalance`, `PendingUnlocks` | 100-block coinbase maturity |
| `GenesisMessage`, `GenesisAuthorities` | Fair Launch timestamp and last-resort authorities |
| `FallbackAuthority` | Captured live Aura / GRANDPA authority used below quorum |
| `RoundProofEntropy` | Session-shuffle entropy |
| `BlockProducers`, `BlockProducerCount` | Registered producers |
| `EligibleProducerAt`, `EligibleProducerIndex`, `EligibleProducerCount` | Dense eligible-producer index |
| `ActiveSessionProducers`, `PendingSessionProducers`, `SessionStartProducers` | Current / planned session set |
| `SessionStartedMultiAuthority`, `MultiAuthorityActive` | Quorum state |
| `SessionBlocksAuthored`, `RoundAuthors` | Liveness counters and author rewards |
| `ProducerUnbonding`, `ChilledProducers` | Unbonding lock and chill set |
| `BondRequired`, `OpenedMinerAccounts` | Bootstrap bond switch and Fair Launch accounts |

## 7. Full nodes and public bootnodes

Anyone can run a verifying full node with no stake.

Live node defaults (`node/src/command.rs`, `node/src/service.rs`):

- `--state-pruning 256` unless the operator sets pruning
- `--sync warp` on live networks unless the operator sets `--sync` or archive pruning
- `--pruning archive --sync full` remains available
- embedded v2.2.2 WASM override, including the live-compat 106 blob

Community launchers start a local node with `--sync full` against the public EU bootnode:

```text
/dns4/boot1.bitaichain.org/tcp/30333/ws/p2p/12D3KooWSEiQYheHxeFKzSCYPtJaWRYDEMPDPg6T33TtxJJ774D9
```

The compiled mainnet chain spec currently lists this built-in boot node:

```text
/dns/bitai-node.duckdns.org/tcp/30333/p2p/12D3KooWNDMTaf4Jw2prHVA4yugYu6m7A82pFHEdFxPkhWCqvnAZ
```

Launchers override discovery with the EU `boot1.bitaichain.org` multiaddr above. Target verifying hardware remains a Raspberry Pi 5 or an entry-level laptop.

The node crate publishes two binaries: `bitai-node` and `solochain-template-node`. Launchers prefer `target/release/bitai-node` and accept the template binary name as a fallback. The Linux x86_64 GitHub release archive currently contains `solochain-template-node`.

## 8. Miner client and infrastructure hardening

`miner-client/miner.py` defaults to `wss://rpc.bitaichain.org` and `--role both`. Launchers:

- Linux / WSL repository root: `./start-miner.sh` (wrapper around `miner-client/start-miner.sh`)
- Linux / WSL miner directory: `miner-client/start-miner.sh`
- Native Windows: `start-windows.bat`

If `nvidia-smi` is present, both the Linux and Windows launchers install CUDA PyTorch from `https://download.pytorch.org/whl/cu124` so miner and validator tensors stay aligned across operating systems.

Both expose:

- `[1] Fast Start` — public RPC
- `[2] Full Node + Miner` — local P2P node, then `ws://127.0.0.1:9944`
- `[3] Full Node + Block Producer` — local node with `--validator --rpc-methods unsafe`, wait for `isSyncing == false`, `author_rotateKeys`, `session.setKeys`, and `register_block_producer`

### Secrets

The signing secret is loaded from `BITAI_SURI` or `miner-client/.wallet.env`. `miner.py`, `./start-miner.sh`, and `miner-client/start-miner.sh` reject `--suri` so the secret never appears in process argv. Launchers copy an explicit development wallet argument such as `//Alice` into `BITAI_SURI`. Docker uses the same `BITAI_SURI` variable. The faucet loads `FAUCET_SURI` from the environment / `.faucet.env` and never hardcodes a seed.

### Submitter-only model encryption

Paid or private training artifacts can be sealed to the submitter with PyNaCl `X25519` `SealedBox`. The public key is stored in model metadata as `bitai_encrypt_to` (64 hex chars). Ciphertext is prefixed with `BITAIENC` and published as `*.bitai.enc`. Only the submitter private key can open the artifact.

### Memory, shutdown, and nonce safety

- After training, and after a CUDA OOM, the client calls `gc.collect()`, `torch.cuda.empty_cache()`, and `torch.cuda.ipc_collect()` so WSL2 hosts are not killed by leftover allocations.
- `SIGINT` / `SIGTERM` / `SIGBREAK` trigger a best-effort `unregister_validator` bounded by `SHUTDOWN_UNREGISTER_TIMEOUT_S = 8`. Combined with the v2.2.2 jail clear, a validator PC can go offline and resume later.
- Signed submissions take `ChainClient._submit_lock`, read the pending nonce (`system_accountNextIndex`), and retry once after a priority / nonce rejection.

### GPU intensity

`--intensity light|medium|high|auto` changes only post-step sleep. Training math, batch tensors, and cosine-similarity checks stay the same. `auto` throttles at 74 °C, 78% fan, or 88% TDP and ramps back at 66 °C / 65% fan. If fewer than 12 blocks remain in the round, the client switches to `high` until the proof is submitted.

### Safe datasets and LoRA adapters

Paid-task locators may be a CIDv0/CIDv1 IPFS CID or a Hugging Face locator: `hf://org/repo`, `https://huggingface.co/org/repo`, `hf://datasets/org/repo`, or `https://huggingface.co/datasets/org/repo`. Dataset locators also accept `hf://org/repo` without the `datasets/` prefix. Repo ids must match `^[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+$`. Hugging Face downloads use HTTPS, `trust_remote_code=False`, and never fall back to `.bin` / pickle weights.

Paid-task **Dataset CID** payloads may be Apache Parquet (`.parquet`), JSON Lines (`.jsonl`), plain text (`.txt`), CSV (`.csv`), or `.safetensors` feature/label tensors. The miner detects Parquet by the `.parquet` suffix or `PAR1` magic bytes and reads rows with `pyarrow`. Training samples are taken from standard Hugging Face columns in deterministic sorted order: `text`, `prompt` + `completion`, `instruction` + `output`, or `input` + `output`. If a paid round names a real non-placeholder dataset locator and the miner cannot fetch or parse it, the round is skipped. The client does not fall back to synthetic `projection_loss` for that missing paid dataset.

Paid-task **Model CID** payloads may be a full `.safetensors` checkpoint or a lightweight LoRA `.safetensors` adapter. A Hugging Face model locator is resolved to `.safetensors` weights only. If that download or load fails, the paid round is skipped instead of training synthetic TinyMLP weights. A LoRA adapter stores these string fields in `__metadata__`:

- `base_model`
- `lora_r`
- `lora_alpha`
- `target_modules`
- `learning_rate`

`base_model` must be a Hugging Face repo id matching `^[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+$` (`org/model`). Local filesystem paths, `..`, and URLs are rejected. The client loads that base model only with `use_safetensors=True`, so Hugging Face `.bin` pickle fallback is never used. Before loading, the miner compares the estimated base-model size with local GPU VRAM and skips the round instead of risking an OOM crash. Miners and validators run the same deterministic LoRA training and 64-element gradient sketch. After training, the client exports only the LoRA adapter `.safetensors` weights. If the input adapter metadata includes `bitai_encrypt_to`, the trained adapter is still sealed with the submitter X25519 `SealedBox`.

The client refuses pickle-backed model and dataset files: `.pt`, `.pth`, `.bin`, `.pkl`, and `.pickle`, including renamed payloads. `.ckpt` and `.joblib` remain forbidden model suffixes.

### Baseline checkpoints

Fallback rounds train Hugging Face `prajjwal1/bert-tiny` from a cached `.safetensors` file whose SHA-256 is `6b2bd012806ff8d9039974d3c3dea015c7c53b8b00573eceb712227898fff8dc`. The client refuses `.pkl`, `.pt`, `.pth`, `.bin`, `.ckpt`, and `.joblib` weights.

## 9. Starter faucet

`faucet-service/faucet.py` listens on `127.0.0.1:8787`. Defaults:

| Setting | Value |
| --- | --- |
| Miner drip | 1.5 BTAI |
| Developer drip | 15.0 BTAI |
| Daily cap | 100.0 BTAI |
| Miner pause | 100 active miners |
| IP cooldown | 24 hours |
| Challenge TTL | 300 seconds |
| Max existing balance | 20.0 BTAI |

Each wallet can claim once. The public widget talks to `https://faucet.bitaichain.org`.

## 10. Repository layout

| Path | Role |
| --- | --- |
| `/node` | Node service, chain spec, embedded WASM override |
| `/runtime` | Tokenomics, `spec_version` 112 / live-compat 106, pallet wiring |
| `/pallets/bitai-pouw` | Rounds, bonds, PoL, safe-quorum producer rotation |
| `/miner-client` | Python miner / validator / producer client |
| `/start-miner.sh` | Repository-root Linux / WSL launcher wrapper |
| `/start-windows.bat` | Native Windows launcher |
| `/faucet-service` | Rate-limited starter faucet |
| `/website`, `/index.html` | Public site and live explorer |

### `pallets/bitai-pouw/src` directory tree

```text
pallets/bitai-pouw/src/
├── lib.rs            # Config, storage, events, errors, hooks, call_index 0..16
├── types.rs          # VramTier, TaskInfo, BlockProducerInfo, codec/SCALE types
├── math.rs           # Fixed-point math, cosine similarity, reward/bond shares
├── session.rs        # Historical seed, Fisher-Yates rotation, quorum, equivocation
├── rounds.rs         # Round lifecycle, finalize_round, auto-resume, storage cleanup
├── mock.rs
├── tests.rs
├── adversarial.rs
├── weights.rs
└── benchmarking.rs
```

`lib.rs` re-exports `pub use types::*;` so existing crate-root imports stay valid.

Operator entry points: [README.md](./README.md), [https://bitaichain.org](https://bitaichain.org), [https://github.com/Bored-dot/bitai-chain](https://github.com/Bored-dot/bitai-chain), [https://t.me/bitai_network](https://t.me/bitai_network), [https://discord.gg/88xX7sQhVP](https://discord.gg/88xX7sQhVP).
