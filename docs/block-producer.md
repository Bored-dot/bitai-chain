# Block producer (Aura + GRANDPA)

This path is for operators who want a 24/7 Aura + GRANDPA producer. GPU mining is optional. The same launchers used for mining expose Option `[3] Full Node + Block Producer`.

Mining and proof validation do **not** require block production. See the [README](../README.md) Quick Start for the miner path.

## Requirements

- Any 24/7 Linux or Windows PC or VPS with **2+ vCPU**, **4 GB RAM**, and **40 GB SSD**. No GPU is required.
- **505 BTAI** on the producer wallet: **500 BTAI** refundable producer bond plus **5 BTAI** fee buffer.
- A dedicated SubWallet sub-account, separate from a running GPU miner wallet, so producer keys and miner keys stay isolated.

## Linux: start Option 3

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

## Windows: start Option 3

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

## Dedicated producer wallet

On first launch the client creates a BTAI wallet. To keep the producer isolated from a GPU miner, create a SubWallet sub-account, fund it, and import that mnemonic into `miner-client/.wallet.env` before starting Option 3. Send **505 BTAI** to the producer public `5...` address. If registration waited on funds, rerun Option 3 after the transfer confirms. Keep `.wallet.env` and `.session-keys.env` private.

## Automated onboarding

Option 3 starts the local node with `--validator` and localhost-only `--rpc-methods unsafe`, then:

1. Syncs from the live EU bootnode `boot1.bitaichain.org`.
2. Waits until `isSyncing == false`.
3. Generates Aura + GRANDPA session keys locally with `author_rotateKeys`.
4. Registers those keys and the producer bond on-chain to the operator's BTAI wallet.

Keep unsafe RPC bound to `127.0.0.1`. Do not expose it on the public internet. Leave the node and launcher running 24/7. The local node applies its embedded v2.2.2 WASM runtime automatically, including the live-compat `spec_version` 106 blob. No `--wasm-override` flag is required.

## Rewards and quorum

The **0.5%** block-author share is paid automatically to the registered BTAI wallet address when the round settles. Multi-producer rotation becomes active once **4** eligible producers join the quorum (`MinMultiAuthorityQuorum = 4`). After that, the set stays multi-authority until eligible producers drop **below 3** (`MultiAuthorityExitQuorum = 3`). Below quorum, the captured `FallbackAuthority` keeps Aura + GRANDPA producing. From 4 to 20 eligible producers, every eligible node authors. Above 20 eligible producers, each 50-block session selects 20 nodes with a deterministic partial Fisher-Yates shuffle seeded from the historical block hash at `now - 5`, `RoundProofEntropy`, and the session index.

## Unbonding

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

## Full node

Anyone can run a verifying full node. No BTAI stake and no permission are required to download, sync, and verify blocks. A stock `bitai-node --chain mainnet` defaults to `--state-pruning 256` and `--sync warp`, and it writes the embedded v2.2.2 WASM override, including the live-compat blob that still reports `spec_version` 106.

Live EU public bootnode:

```
/dns4/boot1.bitaichain.org/tcp/30333/ws/p2p/12D3KooWSEiQYheHxeFKzSCYPtJaWRYDEMPDPg6T33TtxJJ774D9
```

Option `[2] Full Node` in `./start-miner.sh` and `start-windows.bat` starts `bitai-node` with `--sync full --bootnodes` that multiaddr, plus `--in-peers 50 --out-peers 50`.

On Linux x86_64, GitHub Actions publishes `bitai-node-linux-x86_64.tar.gz` to the [`latest` release](https://github.com/Bored-dot/bitai-chain/releases/tag/latest). The launcher downloads that archive into `~/.cache/bitai-node/`, checks the published SHA256, and starts the node. If the archive is missing, or the machine is ARM64, the launcher falls back to `cargo build --release`.

Build from source after installing the packages in [rust-setup.md](./rust-setup.md):

```sh
cargo build --release
./target/release/bitai-node --chain mainnet \
  --sync full \
  --bootnodes /dns4/boot1.bitaichain.org/tcp/30333/ws/p2p/12D3KooWSEiQYheHxeFKzSCYPtJaWRYDEMPDPg6T33TtxJJ774D9 \
  --in-peers 50 \
  --out-peers 50
```

## Manual session keys

Prefer Option `[3]`. Operators who want to run the calls themselves:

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

Keep `--rpc-methods unsafe` bound to localhost.

1. Create or unlock a BTAI account and keep a little BTAI for fees. After the 10,000-block bootstrap window, `register_block_producer` reserves the **500 BTAI** `BlockProducerBond`.
2. Generate Aura and GRANDPA session keys:

```sh
curl -H "Content-Type: application/json" \
  -d '{"id":1,"jsonrpc":"2.0","method":"author_rotateKeys","params":[]}' \
  http://127.0.0.1:9944
```

3. Submit `session.setKeys` with the returned public keys and a proof from `author_hasSessionKeys` / Polkadot.js Apps (`Developer → Extrinsics → session → setKeys`).
4. Register the producer with `bitaiPouw.registerBlockProducer` (`call_index` 14). The call requires those session keys.
5. Wait for the session delay. `pallet_session` queues new keys for one session and activates them on the following 50-block boundary.

See also [ARCHITECTURE.md](../ARCHITECTURE.md) for quorum, hysteresis, and session-shuffle rules.
