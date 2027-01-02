# Starter Faucet

The dual-purpose Starter Faucet sends a one-time BTAI drip to a new GPU miner or to an AI developer who wants to test `.safetensors` model training. The website widget talks to `https://faucet.bitaichain.org`. The backend process listens on `127.0.0.1:8787` and signs transfers from a dedicated faucet wallet.

Each wallet can claim once, from either tier. Miner claims pause automatically when 100 miners are already active. Developer claims stay available so training jobs can still be tested.

## 1. Generate the faucet wallet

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

## 2. Fund the faucet with 400 BTAI

Keep a local synced node running with RPC on `ws://127.0.0.1:9944`. From a funded wallet, send **400 BTAI** to the public faucet address printed above. In Polkadot.js Apps that is Developer → Extrinsics → balances → transferKeepAlive.

Confirm the balance:

```sh
# after faucet.py is running
curl -s http://127.0.0.1:8787/status
```

`GET /status` reports the faucet address, remaining BTAI, both drip amounts, active miners as `X / 100`, and total claims served.

## 3. Run `faucet.py` as a systemd service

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

## 4. Run the unit tests

```sh
cd bitai-chain/faucet-service
source .venv/bin/activate
pytest
```
