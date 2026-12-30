# Security Policy

## Supported versions

| Version | Supported |
| ------- | --------- |
| v2.2.2 Mainnet | Yes |
| Older releases | No |

Security fixes are applied to the current **v2.2.2 Mainnet** release of [Bored-dot/bitai-chain](https://github.com/Bored-dot/bitai-chain).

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
