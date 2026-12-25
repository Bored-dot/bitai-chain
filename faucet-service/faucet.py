#!/usr/bin/env python3
"""bitAI dual-purpose Starter Faucet.

Serves GPU miners and AI developers from a local HTTP API on 127.0.0.1:8787.
The signing secret is loaded from FAUCET_SURI / .faucet.env and is never hardcoded.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import sqlite3
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_DOWN
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Optional, Protocol, TypeVar

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from substrateinterface import Keypair, SubstrateInterface
from substrateinterface.utils.ss58 import ss58_decode, ss58_encode
from websocket import WebSocketException

LOG = logging.getLogger("bitai-faucet")

SS58_FORMAT = 42
DECIMALS = 12
UNIT = 10**DECIMALS
DEFAULT_RPC = "ws://127.0.0.1:9944"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8787
DEFAULT_MINER_DRIP = Decimal("1.5")
DEFAULT_DEV_DRIP = Decimal("15.0")
DEFAULT_MAX_EXISTING = Decimal("20.0")
DEFAULT_DAILY_CAP = Decimal("100.0")
DEFAULT_MINER_PAUSE_AT = 100
DEFAULT_CHALLENGE_TTL_S = 300
IP_COOLDOWN_S = 24 * 60 * 60
STATUS_CACHE_TTL_S = 10.0
FEE_RESERVE_PLANCK = UNIT // 10  # keep 0.1 BTAI for fees
T = TypeVar("T")
RPC_RECONNECT_ERRORS = (BrokenPipeError, ConnectionResetError, OSError, WebSocketException)
DATA_DIR = Path.home() / ".local" / "share" / "bitai-faucet"
DEFAULT_DB_PATH = DATA_DIR / "claims.db"
SERVICE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = SERVICE_ROOT.parent

ALLOWED_ORIGINS = [
    "https://bored-dot.github.io",
    "https://bitaichain.org",
    "https://www.bitaichain.org",
    "https://faucet.bitaichain.org",
    "http://localhost",
    "http://127.0.0.1",
    "http://localhost:8080",
    "http://127.0.0.1:8080",
    "http://localhost:5500",
    "http://127.0.0.1:5500",
]


class FaucetError(Exception):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class ChainClient(Protocol):
    @property
    def address(self) -> str: ...

    def free_balance_planck(self, address: str) -> int: ...

    def active_miners_count(self) -> int: ...

    def transfer(self, dest: str, amount_planck: int) -> str: ...


def utc_now() -> float:
    return time.time()


def btai_to_planck(amount: Decimal) -> int:
    quantized = (amount * Decimal(UNIT)).quantize(Decimal("1"), rounding=ROUND_DOWN)
    return int(quantized)


def planck_to_btai(amount: int) -> Decimal:
    return (Decimal(int(amount)) / Decimal(UNIT)).quantize(Decimal("0.000000000001"))


def format_btai(amount: Decimal | int | float | str) -> str:
    value = Decimal(str(amount))
    return f"{value:.2f}"


def parse_decimal(value: Any, default: Decimal) -> Decimal:
    if value is None or str(value).strip() == "":
        return default
    try:
        parsed = Decimal(str(value).strip())
    except (InvalidOperation, ValueError) as exc:
        raise FaucetError(f"Invalid decimal value: {value}") from exc
    if parsed < 0:
        raise FaucetError("Decimal values must be non-negative")
    return parsed


def load_env_files() -> None:
    for path in (
        SERVICE_ROOT / ".faucet.env",
        REPO_ROOT / ".faucet.env",
        Path.cwd() / ".faucet.env",
    ):
        if path.is_file():
            load_dotenv(path, override=False)


def looks_like_mnemonic(wallet: str) -> bool:
    words = wallet.split()
    return len(words) in {12, 15, 18, 21, 24} and all(word.isalpha() for word in words)


def load_keypair(suri: str) -> Keypair:
    wallet = (suri or "").strip()
    if not wallet:
        raise FaucetError("FAUCET_SURI is not set", 500)
    if looks_like_mnemonic(wallet):
        return Keypair.create_from_mnemonic(wallet, ss58_format=SS58_FORMAT)
    if wallet.startswith("//") or " " in wallet:
        return Keypair.create_from_uri(wallet, ss58_format=SS58_FORMAT)
    if wallet.startswith("0x") and len(wallet) == 66:
        return Keypair.create_from_seed(wallet, ss58_format=SS58_FORMAT)
    try:
        return Keypair.create_from_uri(wallet, ss58_format=SS58_FORMAT)
    except Exception as exc:  # noqa: BLE001
        raise FaucetError(
            "FAUCET_SURI must be a URI, mnemonic, or 0x seed; an SS58 address cannot sign",
            500,
        ) from exc


def validate_ss58_address(address: str) -> str:
    candidate = (address or "").strip()
    if not candidate:
        raise FaucetError("Wallet address is required")
    if not candidate.startswith("5"):
        raise FaucetError("Wallet address must be a bitAI SS58 address starting with 5")
    try:
        public_key = ss58_decode(candidate, valid_ss58_format=SS58_FORMAT)
        encoded = ss58_encode(public_key, ss58_format=SS58_FORMAT)
    except Exception as exc:  # noqa: BLE001
        raise FaucetError("Invalid SS58 address for prefix 42") from exc
    if encoded != candidate:
        raise FaucetError("Invalid SS58 address for prefix 42")
    return candidate


def cors_origins() -> list[str]:
    extra = os.environ.get("FAUCET_CORS_ORIGINS", "")
    origins = list(ALLOWED_ORIGINS)
    for item in extra.split(","):
        origin = item.strip()
        if origin and origin not in origins:
            origins.append(origin)
    return origins


def ensure_data_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass


def load_or_create_hmac_secret(data_dir: Path) -> bytes:
    configured = os.environ.get("FAUCET_HMAC_SECRET", "").strip()
    if configured:
        return configured.encode("utf-8")
    ensure_data_dir(data_dir)
    secret_path = data_dir / "hmac.secret"
    if secret_path.is_file():
        secret = secret_path.read_bytes().strip()
        if secret:
            return secret
    secret = secrets.token_hex(32).encode("utf-8")
    secret_path.write_bytes(secret)
    try:
        os.chmod(secret_path, 0o600)
    except OSError:
        pass
    return secret


def client_ip(request: Request) -> str:
    cf_ip = (request.headers.get("CF-Connecting-IP") or "").strip()
    if cf_ip:
        return cf_ip.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def _b64encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64decode(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


@dataclass
class FaucetConfig:
    rpc_url: str = DEFAULT_RPC
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    miner_drip_btai: Decimal = DEFAULT_MINER_DRIP
    developer_drip_btai: Decimal = DEFAULT_DEV_DRIP
    max_existing_btai: Decimal = DEFAULT_MAX_EXISTING
    daily_cap_btai: Decimal = DEFAULT_DAILY_CAP
    miner_pause_at: int = DEFAULT_MINER_PAUSE_AT
    challenge_ttl_s: int = DEFAULT_CHALLENGE_TTL_S
    db_path: Path = DEFAULT_DB_PATH
    hmac_secret: bytes = b""
    suri: str = ""

    @classmethod
    def from_env(cls, *, require_suri: bool = True) -> "FaucetConfig":
        load_env_files()
        data_dir = Path(os.environ.get("FAUCET_DATA_DIR", str(DATA_DIR)))
        db_path = Path(os.environ.get("FAUCET_DB_PATH", str(data_dir / "claims.db")))
        suri = os.environ.get("FAUCET_SURI", "").strip()
        if require_suri and not suri:
            raise FaucetError("FAUCET_SURI is missing. Put it in faucet-service/.faucet.env", 500)
        return cls(
            rpc_url=os.environ.get("FAUCET_URL", DEFAULT_RPC).strip() or DEFAULT_RPC,
            host=os.environ.get("FAUCET_HOST", DEFAULT_HOST).strip() or DEFAULT_HOST,
            port=int(os.environ.get("FAUCET_PORT", DEFAULT_PORT)),
            miner_drip_btai=parse_decimal(os.environ.get("FAUCET_MINER_DRIP_BTAI"), DEFAULT_MINER_DRIP),
            developer_drip_btai=parse_decimal(os.environ.get("FAUCET_DEV_DRIP_BTAI"), DEFAULT_DEV_DRIP),
            max_existing_btai=parse_decimal(os.environ.get("FAUCET_MAX_EXISTING_BTAI"), DEFAULT_MAX_EXISTING),
            daily_cap_btai=parse_decimal(os.environ.get("FAUCET_DAILY_CAP_BTAI"), DEFAULT_DAILY_CAP),
            miner_pause_at=int(os.environ.get("FAUCET_MINER_PAUSE_AT", DEFAULT_MINER_PAUSE_AT)),
            challenge_ttl_s=int(os.environ.get("FAUCET_CHALLENGE_TTL_S", DEFAULT_CHALLENGE_TTL_S)),
            db_path=db_path,
            hmac_secret=load_or_create_hmac_secret(data_dir),
            suri=suri,
        )

    def drip_for(self, tier: str) -> Decimal:
        if tier == "miner":
            return self.miner_drip_btai
        if tier == "developer":
            return self.developer_drip_btai
        raise FaucetError('tier must be "miner" or "developer"')


class ClaimStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        ensure_data_dir(self.db_path.parent)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS claims (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    wallet TEXT NOT NULL UNIQUE,
                    ip TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    amount_planck TEXT NOT NULL,
                    block_hash TEXT,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_claims_ip_time ON claims(ip, created_at);
                CREATE INDEX IF NOT EXISTS idx_claims_time ON claims(created_at);
                CREATE TABLE IF NOT EXISTS used_challenges (
                    challenge_id TEXT PRIMARY KEY,
                    used_at REAL NOT NULL
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def wallet_claimed(self, wallet: str) -> bool:
        with self._lock:
            row = self._conn.execute("SELECT 1 FROM claims WHERE wallet = ?", (wallet,)).fetchone()
            return row is not None

    def last_ip_claim_at(self, ip: str) -> Optional[float]:
        with self._lock:
            row = self._conn.execute(
                "SELECT created_at FROM claims WHERE ip = ? ORDER BY created_at DESC LIMIT 1",
                (ip,),
            ).fetchone()
            return float(row["created_at"]) if row else None

    def spent_planck_since(self, since: float) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(CAST(amount_planck AS INTEGER)), 0) AS total FROM claims WHERE created_at >= ?",
                (since,),
            ).fetchone()
            return int(row["total"] if row else 0)

    def total_claims(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS n FROM claims").fetchone()
            return int(row["n"] if row else 0)

    def challenge_used(self, challenge_id: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM used_challenges WHERE challenge_id = ?",
                (challenge_id,),
            ).fetchone()
            return row is not None

    def mark_challenge_used(self, challenge_id: str, used_at: float) -> None:
        with self._lock:
            try:
                self._conn.execute(
                    "INSERT INTO used_challenges (challenge_id, used_at) VALUES (?, ?)",
                    (challenge_id, used_at),
                )
                self._conn.commit()
            except sqlite3.IntegrityError as exc:
                raise FaucetError("This math challenge was already used") from exc

    def record_claim(
        self,
        *,
        wallet: str,
        ip: str,
        tier: str,
        amount_planck: int,
        block_hash: str,
        created_at: float,
    ) -> None:
        with self._lock:
            try:
                self._conn.execute(
                    """
                    INSERT INTO claims (wallet, ip, tier, amount_planck, block_hash, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (wallet, ip, tier, str(amount_planck), block_hash, created_at),
                )
                self._conn.commit()
            except sqlite3.IntegrityError as exc:
                raise FaucetError("This wallet has already claimed from the faucet") from exc


class SubstrateChain:
    def __init__(self, rpc_url: str, keypair: Keypair) -> None:
        self.rpc_url = rpc_url
        self.ws_url = rpc_url
        self.keypair = keypair
        self._lock = threading.Lock()
        self._substrate: Optional[SubstrateInterface] = None

    @property
    def address(self) -> str:
        return self.keypair.ss58_address

    def _close_stale_socket(self) -> None:
        substrate = self._substrate
        self._substrate = None
        if substrate is None:
            return
        close = getattr(substrate, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

    def _connect(self) -> SubstrateInterface:
        substrate = SubstrateInterface(url=self.ws_url, ss58_format=SS58_FORMAT)
        try:
            substrate.init_runtime()
        except Exception:
            close = getattr(substrate, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
            raise
        self._substrate = substrate
        return substrate

    def _api(self) -> SubstrateInterface:
        if self._substrate is None:
            return self._connect()
        return self._substrate

    def _call_rpc(self, fn: Callable[[SubstrateInterface], T]) -> T:
        with self._lock:
            try:
                return fn(self._api())
            except RPC_RECONNECT_ERRORS as exc:
                LOG.warning("Substrate RPC connection failed (%s); reconnecting to %s", exc, self.ws_url)
                self._close_stale_socket()
                return fn(self._connect())

    def _query(self, module: str, storage: str, params: Optional[list[Any]] = None) -> Any:
        def run(substrate: SubstrateInterface) -> Any:
            result = substrate.query(module, storage, params or [])
            return result.value if hasattr(result, "value") else result

        return self._call_rpc(run)

    def free_balance_planck(self, address: str) -> int:
        info = self._query("System", "Account", [address]) or {}
        data = info.get("data") if isinstance(info, dict) else {}
        if not isinstance(data, dict):
            data = {}
        free = data.get("free", 0)
        return int(free or 0)

    def active_miners_count(self) -> int:
        for storage in ("ActiveMiners", "MinerCount"):
            try:
                value = self._query("BitaiPouw", storage)
                if value is not None:
                    return int(value)
            except RPC_RECONNECT_ERRORS:
                raise
            except Exception:
                continue
        return 0

    def transfer(self, dest: str, amount_planck: int) -> str:
        def run(substrate: SubstrateInterface) -> str:
            call = substrate.compose_call(
                call_module="Balances",
                call_function="transfer_keep_alive",
                call_params={"dest": dest, "value": int(amount_planck)},
            )
            extrinsic = substrate.create_signed_extrinsic(call=call, keypair=self.keypair)
            receipt = substrate.submit_extrinsic(extrinsic, wait_for_inclusion=True)
            if not receipt.is_success:
                raise FaucetError(receipt.error_message or "Faucet transfer failed", 502)
            block_hash = receipt.block_hash or ""
            if not block_hash:
                raise FaucetError("Transfer submitted but no block hash was returned", 502)
            return str(block_hash)

        return self._call_rpc(run)


class ChallengeService:
    def __init__(self, secret: bytes, ttl_s: int, clock: Callable[[], float] = utc_now) -> None:
        if not secret:
            raise FaucetError("HMAC secret is required", 500)
        self.secret = secret
        self.ttl_s = ttl_s
        self.clock = clock

    def issue(self) -> dict[str, Any]:
        left = secrets.randbelow(12) + 3
        right = secrets.randbelow(12) + 2
        op = secrets.choice(("+", "-"))
        if op == "-" and right > left:
            left, right = right, left
        answer = left + right if op == "+" else left - right
        challenge_id = secrets.token_hex(16)
        expires_at = int(self.clock()) + self.ttl_s
        payload = {"id": challenge_id, "a": left, "b": right, "op": op, "exp": expires_at}
        payload_b64 = _b64encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
        signature = self._sign(payload_b64, answer)
        return {
            "challenge_id": challenge_id,
            "question": f"What is {left} {op} {right}?",
            "token": f"{payload_b64}.{signature}",
            "expires_at": expires_at,
        }

    def _sign(self, payload_b64: str, answer: int) -> str:
        message = f"{payload_b64}.{int(answer)}".encode("utf-8")
        return hmac.new(self.secret, message, hashlib.sha256).hexdigest()

    def verify(self, token: str, answer: Any) -> dict[str, Any]:
        try:
            payload_b64, signature = str(token or "").rsplit(".", 1)
            payload = json.loads(_b64decode(payload_b64).decode("utf-8"))
            submitted = int(str(answer).strip())
        except Exception as exc:  # noqa: BLE001
            raise FaucetError("Invalid math challenge token or answer") from exc
        expected = self._sign(payload_b64, submitted)
        if not hmac.compare_digest(expected, signature):
            raise FaucetError("Math challenge verification failed")
        if int(payload.get("exp") or 0) < int(self.clock()):
            raise FaucetError("Math challenge expired. Request a new one.")
        if not payload.get("id"):
            raise FaucetError("Invalid math challenge token")
        return payload


class FaucetService:
    def __init__(
        self,
        config: FaucetConfig,
        chain: ChainClient,
        store: ClaimStore,
        clock: Callable[[], float] = utc_now,
    ) -> None:
        self.config = config
        self.chain = chain
        self.store = store
        self.clock = clock
        self.challenges = ChallengeService(config.hmac_secret, config.challenge_ttl_s, clock)
        self._claim_lock = threading.Lock()
        self._status_cache_lock = threading.Lock()
        self._cached_balance_planck: Optional[int] = None
        self._cached_active_miners: Optional[int] = None
        self._status_cache_at = 0.0

    def _status_chain_readings(self) -> tuple[int, int]:
        now = self.clock()
        with self._status_cache_lock:
            if (
                self._cached_balance_planck is not None
                and self._cached_active_miners is not None
                and now - self._status_cache_at < STATUS_CACHE_TTL_S
            ):
                return self._cached_balance_planck, self._cached_active_miners
        balance_planck = self.chain.free_balance_planck(self.chain.address)
        active_miners = self.chain.active_miners_count()
        with self._status_cache_lock:
            self._cached_balance_planck = balance_planck
            self._cached_active_miners = active_miners
            self._status_cache_at = now
        return balance_planck, active_miners

    def status(self) -> dict[str, Any]:
        balance_planck, active_miners = self._status_chain_readings()
        return {
            "faucet_address": self.chain.address,
            "balance_btai": float(planck_to_btai(balance_planck)),
            "balance_display": format_btai(planck_to_btai(balance_planck)),
            "miner_drip_btai": float(self.config.miner_drip_btai),
            "developer_drip_btai": float(self.config.developer_drip_btai),
            "active_miners": active_miners,
            "active_miners_cap": self.config.miner_pause_at,
            "active_miners_display": f"{active_miners} / {self.config.miner_pause_at}",
            "miner_claims_paused": active_miners >= self.config.miner_pause_at,
            "total_claims": self.store.total_claims(),
            "max_existing_btai": float(self.config.max_existing_btai),
            "daily_cap_btai": float(self.config.daily_cap_btai),
        }

    def issue_challenge(self) -> dict[str, Any]:
        return self.challenges.issue()

    def claim(self, *, address: str, tier: str, challenge_token: str, answer: Any, ip: str) -> dict[str, Any]:
        wallet = validate_ss58_address(address)
        tier_name = (tier or "").strip().lower()
        drip = self.config.drip_for(tier_name)
        drip_planck = btai_to_planck(drip)
        now = self.clock()

        payload = self.challenges.verify(challenge_token, answer)
        self.store.mark_challenge_used(str(payload["id"]), now)

        with self._claim_lock:
            if self.store.wallet_claimed(wallet):
                raise FaucetError("This wallet has already claimed from the faucet")

            last_ip = self.store.last_ip_claim_at(ip)
            if last_ip is not None and now - last_ip < IP_COOLDOWN_S:
                raise FaucetError("This IP address already claimed in the last 24 hours")

            existing = self.chain.free_balance_planck(wallet)
            if existing >= btai_to_planck(self.config.max_existing_btai):
                raise FaucetError(
                    f"Wallet already holds at least {format_btai(self.config.max_existing_btai)} BTAI"
                )

            if tier_name == "miner":
                active_miners = self.chain.active_miners_count()
                if active_miners >= self.config.miner_pause_at:
                    raise FaucetError(
                        f"Miner faucet is paused while active miners are {active_miners} / {self.config.miner_pause_at}"
                    )

            day_start = datetime.fromtimestamp(now, tz=timezone.utc).replace(
                hour=0, minute=0, second=0, microsecond=0
            ).timestamp()
            spent = self.store.spent_planck_since(day_start)
            if spent + drip_planck > btai_to_planck(self.config.daily_cap_btai):
                raise FaucetError("Daily faucet cap has been reached")

            faucet_balance = self.chain.free_balance_planck(self.chain.address)
            if faucet_balance < drip_planck + FEE_RESERVE_PLANCK:
                raise FaucetError("Faucet wallet does not have enough remaining BTAI", 503)

            block_hash = self.chain.transfer(wallet, drip_planck)
            self.store.record_claim(
                wallet=wallet,
                ip=ip,
                tier=tier_name,
                amount_planck=drip_planck,
                block_hash=block_hash,
                created_at=now,
            )

        return {
            "ok": True,
            "tier": tier_name,
            "address": wallet,
            "amount_btai": float(drip),
            "block_hash": block_hash,
            "faucet_address": self.chain.address,
        }


class ClaimRequest(BaseModel):
    address: str = Field(..., min_length=1)
    tier: str = Field(..., min_length=1)
    challenge_token: str = Field(..., min_length=1)
    answer: str | int


def create_app(service: Optional[FaucetService] = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if service is not None:
            app.state.service = service
        elif getattr(app.state, "service", None) is None:
            config = FaucetConfig.from_env(require_suri=True)
            keypair = load_keypair(config.suri)
            chain = SubstrateChain(config.rpc_url, keypair)
            store = ClaimStore(config.db_path)
            app.state.service = FaucetService(config, chain, store)
            LOG.info("Faucet ready for %s on %s", chain.address, config.rpc_url)
        yield

    app = FastAPI(title="bitAI Starter Faucet", version="1.0.0", lifespan=lifespan)
    if service is not None:
        app.state.service = service
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins(),
        allow_origin_regex=r"https://.*\.github\.io|https://([a-z0-9-]+\.)*bitaichain\.org",
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    def get_service() -> FaucetService:
        current = getattr(app.state, "service", None)
        if current is None:
            raise HTTPException(status_code=503, detail="Faucet service is not ready")
        return current

    @app.get("/status")
    def status() -> dict[str, Any]:
        try:
            return get_service().status()
        except HTTPException:
            raise
        except FaucetError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
        except Exception as exc:  # noqa: BLE001
            LOG.exception("status failed")
            raise HTTPException(status_code=502, detail=f"Unable to read faucet status: {exc}") from exc

    @app.get("/challenge")
    def challenge() -> dict[str, Any]:
        return get_service().issue_challenge()

    @app.post("/claim")
    def claim(body: ClaimRequest, request: Request) -> dict[str, Any]:
        try:
            return get_service().claim(
                address=body.address,
                tier=body.tier,
                challenge_token=body.challenge_token,
                answer=body.answer,
                ip=client_ip(request),
            )
        except HTTPException:
            raise
        except FaucetError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
        except Exception as exc:  # noqa: BLE001
            LOG.exception("claim failed")
            raise HTTPException(status_code=502, detail=f"Claim failed: {exc}") from exc

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()


def main() -> None:
    logging.basicConfig(level=os.environ.get("FAUCET_LOG_LEVEL", "INFO"))
    config = FaucetConfig.from_env(require_suri=True)
    import uvicorn

    uvicorn.run(
        "faucet:app",
        host=config.host,
        port=config.port,
        reload=False,
        factory=False,
    )


if __name__ == "__main__":
    main()
