"""Offline wallet generation, .wallet.env persistence, and SURI resolution."""

from __future__ import annotations

import logging
import os
import stat
import sys
from pathlib import Path
from typing import Any, Optional

from substrateinterface import Keypair, KeypairType

from bitai_miner.chain import ChainClient
from bitai_miner.constants import *  # noqa: F403
from bitai_miner.scale import unwrap
from bitai_miner._compat import api as _api

try:
    from rich import box
    from rich.console import Console
    from rich.panel import Panel
    from rich.text import Text
except ImportError:  # pragma: no cover
    box = None  # type: ignore[assignment]
    Console = None  # type: ignore[assignment]
    Panel = None  # type: ignore[assignment]
    Text = None  # type: ignore[assignment]

LOG = logging.getLogger("bitai-miner")

def looks_like_mnemonic(wallet: str) -> bool:
    words = wallet.split()
    return len(words) in MNEMONIC_WORD_COUNTS and all(word.isalpha() for word in words)


def load_keypair(wallet: str) -> Keypair:
    wallet = wallet.strip()
    if not wallet:
        raise ValueError("wallet is not set")
    if looks_like_mnemonic(wallet):
        return Keypair.create_from_mnemonic(wallet, ss58_format=SS58_FORMAT)
    if wallet.startswith("//") or " " in wallet:
        return Keypair.create_from_uri(wallet, ss58_format=SS58_FORMAT)
    if wallet.startswith("0x") and len(wallet) == 66:
        return Keypair.create_from_seed(wallet, ss58_format=SS58_FORMAT)
    # SS58 address alone cannot sign. Treat unknown strings as URI/mnemonic.
    try:
        return Keypair.create_from_uri(wallet, ss58_format=SS58_FORMAT)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(
            "signing requires a URI (e.g. //Alice), a mnemonic, or a 0x seed; "
            f"an SS58 address alone is not enough ({exc})"
        ) from exc


def wallet_env_path() -> Path:
    override = os.environ.get("BITAI_WALLET_FILE", "").strip()
    return Path(override) if override else WALLET_ENV_PATH


def parse_wallet_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def restrict_wallet_permissions(path: Path) -> None:
    # Native Windows cannot represent Unix mode 0o600; NTFS uses ACLs instead.
    if os.name == "nt":
        return
    try:
        os.chmod(path, 0o600)
    except OSError as exc:
        raise RuntimeError(f"cannot set private permissions on {path}: {exc}") from exc
    mode = path.stat().st_mode & 0o777
    if mode != 0o600:
        raise RuntimeError(f"{path} must be chmod 600, found {oct(mode)}")


def load_saved_wallet(path: Optional[Path] = None) -> Optional[str]:
    wallet_path = path or wallet_env_path()
    if not wallet_path.is_file():
        return None
    restrict_wallet_permissions(wallet_path)
    values = parse_wallet_env(wallet_path)
    suri = (values.get("BITAI_SURI") or values.get("SURI") or "").strip()
    if not suri:
        raise RuntimeError(
            f"{wallet_path} exists but does not contain BITAI_SURI. "
            "Restore the file from backup or delete it to create a new wallet."
        )
    _api.load_keypair(suri)
    return suri


def write_wallet_env(path: Path, suri: str, address: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    extras: dict[str, str] = {}
    if path.is_file():
        try:
            extras = parse_wallet_env(path)
        except OSError:
            extras = {}
    extras.pop("BITAI_SURI", None)
    extras.pop("SURI", None)
    extras.pop("BITAI_ADDRESS", None)
    extra_lines = "".join(
        f'{key}="{value}"\n' for key, value in extras.items() if key and value
    )
    content = (
        "# bitAI miner wallet. Keep this file private. Never commit it to Git.\n"
        f'BITAI_SURI="{suri}"\n'
        f'BITAI_ADDRESS="{address}"\n'
        f"{extra_lines}"
    )
    old_umask = os.umask(0o077)
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.chmod(tmp_path, 0o600)
        tmp_path.replace(path)
        restrict_wallet_permissions(path)
    finally:
        os.umask(old_umask)
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def generate_wallet() -> tuple[str, Keypair]:
    mnemonic = Keypair.generate_mnemonic()
    keypair = Keypair.create_from_mnemonic(mnemonic, ss58_format=SS58_FORMAT)
    return mnemonic, keypair


def _wallet_console() -> Any:
    if Console is None:
        return None
    return Console(highlight=False, soft_wrap=True)


def display_new_wallet(address: str, mnemonic: str) -> None:
    words = mnemonic.split()
    numbered = [f"{index:2d}. {word}" for index, word in enumerate(words, start=1)]
    rows = []
    for start in range(0, len(numbered), 3):
        rows.append("   ".join(f"{item:<18}" for item in numbered[start : start + 3]).rstrip())
    phrase_block = "\n".join(rows)
    warning = (
        "Write these 12 words down offline on paper and store them somewhere safe.\n"
        "Never share them. Anyone with this phrase can control this wallet.\n"
        "bitAI will not show this recovery phrase again."
    )
    console = _wallet_console()
    if console is not None and Panel is not None and Text is not None and box is not None:
        body = Text()
        body.append("Public BTAI Address\n", style="bold cyan")
        body.append(f"{address}\n\n", style="bold white")
        body.append("12-Word Secret Recovery Phrase\n", style="bold yellow")
        body.append(f"{phrase_block}\n\n", style="bold white")
        body.append(warning, style="bold red")
        console.print()
        console.print(
            Panel(
                body,
                title="[bold yellow] FIRST-RUN WALLET — SAVE THIS NOW [/bold yellow]",
                border_style="bold red",
                box=box.DOUBLE,
                padding=(1, 2),
            )
        )
        console.print()
        return

    width = 74
    line = "═" * width
    print()
    print(f"╔{line}╗")
    print(f"║{' FIRST-RUN WALLET — SAVE THIS NOW ':^{width}}║")
    print(f"╠{line}╣")
    print(f"║{' Public BTAI Address':<{width}}║")
    print(f"║ {address:<{width - 1}}║")
    print(f"║{'':<{width}}║")
    print(f"║{' 12-Word Secret Recovery Phrase':<{width}}║")
    for row in rows:
        print(f"║ {row:<{width - 1}}║")
    print(f"║{'':<{width}}║")
    for warning_line in warning.splitlines():
        print(f"║ {warning_line:<{width - 1}}║")
    print(f"╚{line}╝")
    print()


def confirm_recovery_phrase_saved() -> None:
    prompt = "Type START once you have safely written down your 12-word recovery phrase: "
    if not sys.stdin.isatty():
        raise RuntimeError(
            "first-run wallet setup needs an interactive terminal so you can confirm START"
        )
    while True:
        try:
            answer = input(prompt)
        except EOFError as exc:
            raise RuntimeError("wallet confirmation was cancelled") from exc
        if answer == WALLET_CONFIRMATION:
            return
        print("Please type START exactly, in capital letters, after you have written the 12 words down.")


def onboard_wallet(path: Optional[Path] = None) -> str:
    wallet_path = path or wallet_env_path()
    saved = load_saved_wallet(wallet_path)
    if saved:
        address = _api.load_keypair(saved).ss58_address
        print(f"Using saved wallet {address}")
        print("The recovery phrase stays in .wallet.env and is not shown again.")
        return saved

    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise RuntimeError(
            "no local wallet found. Run ./start-miner.sh in a terminal to create one, "
            "or pass a development account such as ./start-miner.sh --dev //Alice"
        )

    mnemonic, keypair = generate_wallet()
    display_new_wallet(keypair.ss58_address, mnemonic)
    confirm_recovery_phrase_saved()
    write_wallet_env(wallet_path, mnemonic, keypair.ss58_address)
    print(f"Wallet saved to {wallet_path} with private permissions (chmod 600).")
    print(f"Public BTAI Address: {keypair.ss58_address}")
    return mnemonic


def resolve_suri(explicit: Optional[str] = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    env_suri = os.environ.get("BITAI_SURI", "").strip()
    if env_suri:
        return env_suri
    saved = load_saved_wallet()
    if saved:
        return saved
    return onboard_wallet()


def ensure_wallet_cli() -> int:
    try:
        suri = onboard_wallet()
        address = _api.load_keypair(suri).ss58_address
    except Exception as exc:  # noqa: BLE001
        print(f"Wallet setup failed: {exc}", file=sys.stderr)
        return 1
    print(f"Wallet ready: {address}")
    return 0


def ensure_account_open(chain: ChainClient, keypair: Keypair) -> None:
    if chain.account_is_open(keypair.ss58_address):
        return
    LOG.info("opening Fair Launch account with 0 BTAI for %s", keypair.ss58_address)
    chain.submit_unsigned("open_miner_account", {"who": keypair.ss58_address})


def validator_info(chain: ChainClient, address: str) -> Optional[dict[str, Any]]:
    info = chain.query("Validators", [address])
    return info if isinstance(info, dict) else None


SESSION_KEY_SETUP_LOGGED: set[str] = set()


def validator_has_session_keys(chain: ChainClient, address: str) -> bool:
    try:
        keys = _api.unwrap(
            chain.run(lambda substrate: substrate.query("Session", "NextKeys", [address]))
        )
    except Exception:
        return False
    return bool(keys)


def log_session_key_setup(address: str) -> None:
    if address in SESSION_KEY_SETUP_LOGGED:
        return
    SESSION_KEY_SETUP_LOGGED.add(address)
    LOG.warning(
        "validator %s is registered for proof checks, but it has no Aura/GRANDPA session keys yet",
        address,
    )
    LOG.warning(
        "to enter permissionless block production, run the local node with --validator and "
        "--rpc-methods unsafe, then call author_rotateKeys and submit session.setKeys"
    )
    LOG.warning(
        'curl -H "Content-Type: application/json" '
        '-d \'{"id":1,"jsonrpc":"2.0","method":"author_rotateKeys","params":[]}\' '
        "http://127.0.0.1:9944"
    )
    LOG.warning(
        "submit session.setKeys in Polkadot.js Apps with the returned Aura (Sr25519) and "
        "GRANDPA (Ed25519) public keys plus the ownership proof; keys apply after the "
        "session delay, then pallet_session rotates the set every 50 blocks"
    )


def ensure_validator_session_keys(chain: ChainClient, keypair: Keypair) -> None:
    if validator_has_session_keys(chain, keypair.ss58_address):
        return
    log_session_key_setup(keypair.ss58_address)
