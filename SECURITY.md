# Security Policy

## Supported versions

| Version | Supported |
| ------- | --------- |
| v2.2.2 Mainnet (`spec_version` 112 / live-compat 106) | Yes |
| Older releases | No |

Security fixes are applied to the current **v2.2.2 Mainnet** release of [Bored-dot/bitai-chain](https://github.com/Bored-dot/bitai-chain).

Official links:

- Live explorer: [https://bitaichain.org](https://bitaichain.org)
- Source: [https://github.com/Bored-dot/bitai-chain](https://github.com/Bored-dot/bitai-chain)
- Telegram: [https://t.me/bitai_network](https://t.me/bitai_network)
- Discord: [https://discord.gg/88xX7sQhVP](https://discord.gg/88xX7sQhVP)

## Current Mainnet security notes

- Proof validators reserve a **10 BTAI** `ValidatorBond`. On v2.2.2, ordinary PC shutdown does not jail a proof validator; the client auto-resumes when it reconnects.
- Block producers reserve a **500 BTAI** `BlockProducerBond` and receive the **0.5%** block-author reward. Multi-authority rotation starts at `MinMultiAuthorityQuorum = 4`, stays active until eligible producers drop below 3, and selects at most `MaxActiveBlockProducers = 20` producers per session.
- Paid tasks accept IPFS CIDs and Hugging Face locators (`hf://org/repo`, `https://huggingface.co/...`). A paid dataset or model that cannot be fetched is skipped; the miner does not substitute synthetic weights or data for that paid locator.
- LoRA adapters must store `base_model`, `lora_r`, `lora_alpha`, `target_modules`, and `learning_rate` in `.safetensors` `__metadata__`. `base_model` must be an `org/model` repo id, and Hugging Face loads use `use_safetensors=True`.
- The miner rejects `.pt`, `.pth`, `.bin`, `.pkl`, and `.pickle` model and dataset payloads, including renamed files.
- Private trained artifacts can be sealed with PyNaCl `X25519` `SealedBox`.
- Wallet secrets stay in `BITAI_SURI` or `miner-client/.wallet.env`. `--suri` is rejected so the secret never appears in process argv. Linux `./start-miner.sh` and Windows `start-windows.bat` install CUDA PyTorch from `cu124`.

## Reporting a vulnerability

Please **do not** open a public GitHub issue for security reports.

Report vulnerabilities privately using one of these channels:

1. **GitHub private vulnerability reporting:** [https://github.com/Bored-dot/bitai-chain/security/advisories/new](https://github.com/Bored-dot/bitai-chain/security/advisories/new)
2. **Telegram:** contact the maintainers via the official channel [https://t.me/bitai_network](https://t.me/bitai_network) and ask for a private security contact. Do not post exploit details in the public chat.

Include as much of the following as you can:

- Affected component (`node`, runtime pallet, miner client, faucet, or GitHub Actions)
- bitAI version or commit SHA
- Reproduction steps or a proof of concept
- Impact assessment and any suggested fix

## What to expect

- We aim to acknowledge private reports within 7 days.
- We will investigate, prepare a fix, and coordinate disclosure.
- Please give us a reasonable window to patch Mainnet services before any public write-up.

## Scope notes

- The Raspberry Pi 5 Mainnet node, public RPC, faucet, and miner client are in scope.
- Denial-of-service testing against public Mainnet infrastructure is out of scope unless we have agreed to it in writing.
