"""Unit tests for the dual-purpose bitAI Starter Faucet."""

from __future__ import annotations

import hashlib
import hmac
import threading
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from substrateinterface import Keypair

from faucet import (
    DEFAULT_FOUNDER_ADDRESS,
    UNIT,
    ClaimStore,
    FaucetConfig,
    FaucetError,
    FaucetService,
    SubstrateChain,
    canonical_news_payload,
    client_ip,
    create_app,
    founder_address,
    load_hmac_secret,
    validate_ss58_address,
)


def addr(uri: str) -> str:
    return Keypair.create_from_uri(uri, ss58_format=42).ss58_address


ALICE = addr("//Alice")
BOB = addr("//Bob")
CHARLIE = addr("//Charlie")
DAVE = addr("//Dave")
EVE = addr("//Eve")
FAUCET = addr("//Ferdie")


class FakeChain:
    def __init__(self) -> None:
        self._address = FAUCET
        self.balances: dict[str, int] = {FAUCET: 400 * UNIT}
        self.active_miners = 4
        self.transfers: list[tuple[str, int, str]] = []
        self.nonce = 0
        self.fail_miners = False

    @property
    def address(self) -> str:
        return self._address

    def free_balance_planck(self, address: str) -> int:
        return int(self.balances.get(address, 0))

    def account_nonce(self, address: str) -> int:
        return int(self.nonce)

    def active_miners_count(self) -> int:
        if self.fail_miners:
            raise FaucetError("Unable to read active miner count from the node", 503)
        return int(self.active_miners)

    def transfer(self, dest: str, amount_planck: int) -> str:
        if self.balances.get(self._address, 0) < amount_planck:
            raise FaucetError("insufficient faucet balance", 503)
        self.balances[self._address] -= amount_planck
        self.balances[dest] = self.balances.get(dest, 0) + amount_planck
        self.nonce += 1
        block_hash = "0x" + hashlib.sha256(f"{dest}:{amount_planck}:{len(self.transfers)}".encode()).hexdigest()
        self.transfers.append((dest, amount_planck, block_hash))
        return block_hash


class Clock:
    def __init__(self, now: float = 1_800_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def chain() -> FakeChain:
    return FakeChain()


@pytest.fixture
def config(tmp_path: Path) -> FaucetConfig:
    return FaucetConfig(
        miner_drip_btai=Decimal("1.5"),
        developer_drip_btai=Decimal("15.0"),
        max_existing_btai=Decimal("20.0"),
        daily_cap_btai=Decimal("100.0"),
        miner_pause_at=100,
        challenge_ttl_s=300,
        db_path=tmp_path / "claims.db",
        hmac_secret=b"test-hmac-secret-not-for-production",
        suri="//Ferdie",
    )


@pytest.fixture
def service(config: FaucetConfig, chain: FakeChain, clock: Clock) -> FaucetService:
    store = ClaimStore(config.db_path)
    return FaucetService(config, chain, store, clock)


@pytest.fixture
def client(service: FaucetService) -> TestClient:
    return TestClient(create_app(service))


def solve_challenge(service: FaucetService) -> tuple[dict, int]:
    challenge = service.issue_challenge()
    question = challenge["question"]
    # "What is A + B?" / "What is A - B?"
    parts = question.replace("What is ", "").replace("?", "").split()
    left, op, right = int(parts[0]), parts[1], int(parts[2])
    answer = left + right if op == "+" else left - right
    return challenge, answer


def claim(service: FaucetService, address: str, tier: str, ip: str = "203.0.113.10") -> dict:
    challenge, answer = solve_challenge(service)
    return service.claim(
        address=address,
        tier=tier,
        challenge_token=challenge["token"],
        answer=answer,
        ip=ip,
    )


def test_hmac_secret_loaded_from_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("faucet.load_env_files", lambda: None)
    monkeypatch.setenv("FAUCET_HMAC_SECRET", "env-hmac-secret-value")
    monkeypatch.setenv("FAUCET_SURI", "//Ferdie")
    monkeypatch.setenv("FAUCET_DATA_DIR", str(tmp_path))
    secret = load_hmac_secret()
    assert secret == b"env-hmac-secret-value"
    config = FaucetConfig.from_env(require_suri=True)
    assert config.hmac_secret == b"env-hmac-secret-value"
    assert not (tmp_path / "hmac.secret").exists()
    assert list(tmp_path.glob("**/hmac.secret")) == []


def test_hmac_secret_derived_in_memory_without_writing_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("faucet.load_env_files", lambda: None)
    monkeypatch.delenv("FAUCET_HMAC_SECRET", raising=False)
    monkeypatch.setenv("FAUCET_SURI", "//Ferdie")
    monkeypatch.setenv("FAUCET_DATA_DIR", str(tmp_path))
    first = load_hmac_secret()
    second = load_hmac_secret()
    assert first == second
    assert len(first) == 32
    config = FaucetConfig.from_env(require_suri=True)
    assert config.hmac_secret == first
    assert not (tmp_path / "hmac.secret").exists()
    source = Path(__file__).resolve().parent / "faucet.py"
    text = source.read_text(encoding="utf-8")
    assert "hmac.secret" not in text
    assert "write_bytes" not in text


def test_ss58_prefix_42_validation() -> None:
    assert validate_ss58_address(ALICE) == ALICE
    with pytest.raises(FaucetError):
        validate_ss58_address("not-an-address")
    with pytest.raises(FaucetError):
        validate_ss58_address("1" + ALICE[1:])


def test_miner_tier_drip(service: FaucetService, chain: FakeChain) -> None:
    result = claim(service, ALICE, "miner")
    assert result["ok"] is True
    assert result["tier"] == "miner"
    assert result["amount_btai"] == 1.5
    assert result["block_hash"].startswith("0x")
    assert chain.transfers[0][1] == int(Decimal("1.5") * UNIT)


def test_developer_tier_drip(service: FaucetService, chain: FakeChain) -> None:
    result = claim(service, BOB, "developer")
    assert result["ok"] is True
    assert result["tier"] == "developer"
    assert result["amount_btai"] == 15.0
    assert chain.transfers[0][1] == 15 * UNIT


def test_duplicate_wallet_blocked_across_tiers(service: FaucetService) -> None:
    claim(service, ALICE, "miner", ip="203.0.113.10")
    with pytest.raises(FaucetError, match="already claimed"):
        claim(service, ALICE, "developer", ip="203.0.113.11")


def test_ip_cooldown_24h(service: FaucetService, clock: Clock) -> None:
    claim(service, ALICE, "miner", ip="198.51.100.20")
    with pytest.raises(FaucetError, match="24 hours"):
        claim(service, BOB, "developer", ip="198.51.100.20")
    clock.now += 24 * 60 * 60 + 1
    result = claim(service, BOB, "developer", ip="198.51.100.20")
    assert result["ok"] is True


def test_already_funded_wallet_rejected(service: FaucetService, chain: FakeChain) -> None:
    chain.balances[CHARLIE] = 20 * UNIT
    with pytest.raises(FaucetError, match="already holds"):
        claim(service, CHARLIE, "miner")
    chain.balances[DAVE] = 20 * UNIT - 1
    result = claim(service, DAVE, "miner", ip="203.0.113.40")
    assert result["ok"] is True


def test_daily_cap_enforced(service: FaucetService, config: FaucetConfig) -> None:
    config.daily_cap_btai = Decimal("16.0")
    claim(service, ALICE, "developer", ip="203.0.113.1")
    with pytest.raises(FaucetError, match="Daily faucet cap"):
        claim(service, BOB, "miner", ip="203.0.113.2")


def test_miner_claims_pause_at_100_active_miners(service: FaucetService, chain: FakeChain) -> None:
    chain.active_miners = 100
    with pytest.raises(FaucetError, match="paused"):
        claim(service, ALICE, "miner")
    result = claim(service, BOB, "developer", ip="203.0.113.77")
    assert result["ok"] is True


def test_math_challenge_hmac_verification(service: FaucetService) -> None:
    challenge, answer = solve_challenge(service)
    payload = service.challenges.verify(challenge["token"], answer)
    assert payload["id"] == challenge["challenge_id"]

    with pytest.raises(FaucetError, match="verification failed"):
        service.challenges.verify(challenge["token"], answer + 1)

    tampered = challenge["token"][:-2] + ("0" if challenge["token"][-1] != "0" else "1")
    with pytest.raises(FaucetError):
        service.challenges.verify(tampered, answer)

    forged_secret = hmac.new(b"wrong-secret", b"payload", hashlib.sha256).hexdigest()
    forged = challenge["token"].rsplit(".", 1)[0] + "." + forged_secret
    with pytest.raises(FaucetError, match="verification failed"):
        service.challenges.verify(forged, answer)


def test_http_status_challenge_and_claim(client: TestClient, service: FaucetService) -> None:
    status = client.get("/status")
    assert status.status_code == 200
    body = status.json()
    assert body["faucet_address"] == FAUCET
    assert body["miner_drip_btai"] == 1.5
    assert body["developer_drip_btai"] == 15.0
    assert body["active_miners_display"] == "4 / 100"
    assert "balance_btai" in body

    challenge = client.get("/challenge")
    assert challenge.status_code == 200
    token = challenge.json()["token"]
    question = challenge.json()["question"]
    parts = question.replace("What is ", "").replace("?", "").split()
    left, op, right = int(parts[0]), parts[1], int(parts[2])
    answer = left + right if op == "+" else left - right

    claim_resp = client.post(
        "/claim",
        json={"address": EVE, "tier": "miner", "challenge_token": token, "answer": answer},
        headers={"CF-Connecting-IP": "192.0.2.55"},
    )
    assert claim_resp.status_code == 200
    assert claim_resp.json()["block_hash"].startswith("0x")

    replay = client.post(
        "/claim",
        json={"address": CHARLIE, "tier": "developer", "challenge_token": token, "answer": answer},
        headers={"CF-Connecting-IP": "192.0.2.56"},
    )
    assert replay.status_code == 400
    assert service.store.total_claims() == 1


def test_status_caches_balance_and_miners_for_10_seconds(
    service: FaucetService, chain: FakeChain, clock: Clock
) -> None:
    reads = {"balance": 0, "miners": 0}
    original_balance = chain.free_balance_planck
    original_miners = chain.active_miners_count

    def counted_balance(address: str) -> int:
        reads["balance"] += 1
        return original_balance(address)

    def counted_miners() -> int:
        reads["miners"] += 1
        return original_miners()

    chain.free_balance_planck = counted_balance  # type: ignore[method-assign]
    chain.active_miners_count = counted_miners  # type: ignore[method-assign]

    first = service.status()
    second = service.status()
    assert first["balance_btai"] == second["balance_btai"] == 400.0
    assert reads == {"balance": 1, "miners": 1}

    clock.now += 10.1
    chain.balances[FAUCET] = 350 * UNIT
    chain.active_miners = 9
    third = service.status()
    assert third["balance_btai"] == 350.0
    assert third["active_miners"] == 9
    assert reads == {"balance": 2, "miners": 2}


def test_substrate_reconnects_after_broken_pipe(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"query": 0}

    class FakeResult:
        def __init__(self, value: Any) -> None:
            self.value = value

    class FakeSubstrate:
        instances: list["FakeSubstrate"] = []

        def __init__(self, url: str, ss58_format: int = 42) -> None:
            self.url = url
            self.ss58_format = ss58_format
            self.closed = False
            FakeSubstrate.instances.append(self)

        def init_runtime(self) -> None:
            return None

        def query(self, module: str, storage: str, params: list[Any]) -> FakeResult:
            calls["query"] += 1
            if calls["query"] == 1:
                raise BrokenPipeError("stale websocket")
            return FakeResult({"data": {"free": 123}})

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr("faucet.SubstrateInterface", FakeSubstrate)
    keypair = Keypair.create_from_uri("//Ferdie", ss58_format=42)
    chain = SubstrateChain("ws://127.0.0.1:9944", keypair)

    assert chain.free_balance_planck(FAUCET) == 123
    assert calls["query"] == 2
    assert len(FakeSubstrate.instances) == 2
    assert FakeSubstrate.instances[0].closed is True
    assert FakeSubstrate.instances[1].url == "ws://127.0.0.1:9944"


def test_http_cors_allows_github_pages_and_bitaichain(client: TestClient) -> None:
    for origin in ("https://bored-dot.github.io", "https://bitaichain.org"):
        response = client.options(
            "/status",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "GET",
            },
        )
        assert response.status_code in {200, 204}
        assert response.headers.get("access-control-allow-origin") == origin


class _FakeClient:
    def __init__(self, host: str) -> None:
        self.host = host


class _FakeRequest:
    def __init__(self, host: str, headers: dict[str, str] | None = None) -> None:
        self.client = _FakeClient(host)
        self.headers = headers or {}


def test_cf_connecting_ip_trusted_only_from_loopback() -> None:
    spoofed = _FakeRequest("203.0.113.9", {"CF-Connecting-IP": "198.51.100.1"})
    assert client_ip(spoofed) == "203.0.113.9"  # type: ignore[arg-type]
    tunneled = _FakeRequest("127.0.0.1", {"CF-Connecting-IP": "198.51.100.1"})
    assert client_ip(tunneled) == "198.51.100.1"  # type: ignore[arg-type]
    ipv6 = _FakeRequest("::1", {"CF-Connecting-IP": "198.51.100.2"})
    assert client_ip(ipv6) == "198.51.100.2"  # type: ignore[arg-type]


def test_pending_claim_recorded_before_transfer(service: FaucetService, chain: FakeChain) -> None:
    seen: dict[str, bool] = {"pending": False}
    original = chain.transfer

    def wrapped(dest: str, amount_planck: int) -> str:
        seen["pending"] = service.store.wallet_claimed(dest)
        pending = service.store.pending_claims()
        assert pending and pending[0]["wallet"] == dest
        return original(dest, amount_planck)

    chain.transfer = wrapped  # type: ignore[method-assign]
    result = claim(service, ALICE, "miner")
    assert result["ok"] is True
    assert seen["pending"] is True
    assert service.store.pending_claims() == []
    assert service.store.wallet_claimed(ALICE) is True


def test_uncertain_transfer_does_not_double_pay(service: FaucetService, chain: FakeChain) -> None:
    original = chain.transfer

    def land_then_fail(dest: str, amount_planck: int) -> str:
        original(dest, amount_planck)
        raise ConnectionError("websocket dropped after inclusion")

    chain.transfer = land_then_fail  # type: ignore[method-assign]
    result = claim(service, ALICE, "miner")
    assert result["ok"] is True
    assert result["block_hash"] == "reconciled"
    assert len(chain.transfers) == 1
    with pytest.raises(FaucetError, match="already claimed"):
        claim(service, ALICE, "miner", ip="203.0.113.11")
    assert len(chain.transfers) == 1


def test_challenge_consumed_only_after_successful_transfer(
    service: FaucetService, chain: FakeChain
) -> None:
    challenge, answer = solve_challenge(service)
    original = chain.transfer

    def fail_transfer(dest: str, amount_planck: int) -> str:
        raise ConnectionError("temporary RPC failure")

    chain.transfer = fail_transfer  # type: ignore[method-assign]
    with pytest.raises(ConnectionError, match="temporary RPC failure"):
        service.claim(
            address=ALICE,
            tier="miner",
            challenge_token=challenge["token"],
            answer=answer,
            ip="203.0.113.90",
        )
    assert service.store.challenge_used(challenge["challenge_id"]) is False
    assert service.store.wallet_claimed(ALICE) is False

    chain.transfer = original  # type: ignore[method-assign]
    result = service.claim(
        address=ALICE,
        tier="miner",
        challenge_token=challenge["token"],
        answer=answer,
        ip="203.0.113.90",
    )
    assert result["ok"] is True
    assert service.store.challenge_used(challenge["challenge_id"]) is True


def test_sqlite_begin_immediate_serializes_concurrent_pending_claims(tmp_path: Path) -> None:
    db_path = tmp_path / "claims.db"
    store_a = ClaimStore(db_path)
    store_b = ClaimStore(db_path)
    source = Path(__file__).resolve().parent / "faucet.py"
    assert "BEGIN IMMEDIATE" in source.read_text(encoding="utf-8")

    barrier = threading.Barrier(2)
    outcomes: list[str] = []
    lock = threading.Lock()

    def reserve(store: ClaimStore, wallet: str) -> None:
        barrier.wait()
        try:
            store.reserve_pending_claim(
                wallet=wallet,
                ip="198.51.100.77",
                tier="miner",
                amount_planck=1,
                created_at=1_800_000_000.0,
                dest_balance_before=0,
                nonce_before=0,
                daily_cap_planck=100,
            )
            with lock:
                outcomes.append("ok")
        except FaucetError as exc:
            with lock:
                outcomes.append(exc.message)

    threads = [
        threading.Thread(target=reserve, args=(store_a, ALICE)),
        threading.Thread(target=reserve, args=(store_b, BOB)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
        assert thread.is_alive() is False

    assert outcomes.count("ok") == 1
    assert any("24 hours" in item for item in outcomes)
    store_a.close()
    store_b.close()


def test_active_miners_unreadable_returns_503(client: TestClient, chain: FakeChain) -> None:
    chain.fail_miners = True
    status = client.get("/status")
    assert status.status_code == 503
    challenge = client.get("/challenge")
    token = challenge.json()["token"]
    question = challenge.json()["question"]
    parts = question.replace("What is ", "").replace("?", "").split()
    left, op, right = int(parts[0]), parts[1], int(parts[2])
    answer = left + right if op == "+" else left - right
    claim_resp = client.post(
        "/claim",
        json={"address": EVE, "tier": "miner", "challenge_token": token, "answer": answer},
    )
    assert claim_resp.status_code == 503


def _news_signature(keypair: Keypair, payload: dict) -> str:
    message = canonical_news_payload(
        action=payload["action"],
        title=payload.get("title", ""),
        category=payload.get("category", ""),
        body=payload.get("body", ""),
        timestamp=int(payload["timestamp"]),
        nonce=payload["nonce"],
        post_id=payload.get("id"),
    )
    return "0x" + keypair.sign(message).hex()


def _publish_body(
    *,
    address: str,
    keypair: Keypair,
    timestamp: int,
    nonce: str,
    title: str = "Mainnet is live",
    category: str = "Live",
    body: str = "The Raspberry Pi 5 Mainnet node is producing blocks.",
) -> dict:
    payload = {
        "action": "publish",
        "title": title,
        "category": category,
        "body": body,
        "timestamp": timestamp,
        "nonce": nonce,
    }
    return {
        "address": address,
        "signature": _news_signature(keypair, payload),
        **payload,
    }


def test_default_founder_address_is_hardcoded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FOUNDER_ADDRESS", raising=False)
    assert DEFAULT_FOUNDER_ADDRESS == "5HW4bZgvQk5ZVBbyF5iXJgyiQoNqdLcQfL1HmeHu9LorE12p"
    assert founder_address() == DEFAULT_FOUNDER_ADDRESS


def test_public_get_news_returns_latest_posts(
    client: TestClient, service: FaucetService, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FOUNDER_ADDRESS", ALICE)
    founder = Keypair.create_from_uri("//Alice", ss58_format=42)
    empty = client.get("/news")
    assert empty.status_code == 200
    assert empty.json() == {"posts": []}

    first = client.post(
        "/news",
        json=_publish_body(
            address=ALICE,
            keypair=founder,
            timestamp=int(clock.now),
            nonce="nonce-1",
            title="First",
        ),
    )
    assert first.status_code == 200
    clock.now += 1
    second = client.post(
        "/news",
        json=_publish_body(
            address=ALICE,
            keypair=founder,
            timestamp=int(clock.now),
            nonce="nonce-2",
            title="Second",
            category="Update",
        ),
    )
    assert second.status_code == 200

    listed = client.get("/news", headers={"Origin": "https://bitaichain.org"})
    assert listed.status_code == 200
    assert listed.headers.get("access-control-allow-origin") == "https://bitaichain.org"
    posts = listed.json()["posts"]
    assert [post["title"] for post in posts] == ["Second", "First"]
    assert posts[0]["category"] == "Update"
    assert "created_at" in posts[0]
    assert service.store.list_news_posts()[0]["title"] == "Second"


def test_founder_signature_can_publish_and_delete_news(
    client: TestClient, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FOUNDER_ADDRESS", ALICE)
    founder = Keypair.create_from_uri("//Alice", ss58_format=42)
    published = client.post(
        "/news",
        json=_publish_body(
            address=ALICE,
            keypair=founder,
            timestamp=int(clock.now),
            nonce="publish-ok",
        ),
    )
    assert published.status_code == 200
    post_id = published.json()["post"]["id"]

    delete_payload = {
        "action": "delete",
        "title": "",
        "category": "",
        "body": "",
        "timestamp": int(clock.now),
        "nonce": "delete-ok",
        "id": post_id,
    }
    deleted = client.request(
        "DELETE",
        f"/news/{post_id}",
        json={
            "address": ALICE,
            "signature": _news_signature(founder, delete_payload),
            "action": "delete",
            "title": "",
            "category": "",
            "body": "",
            "timestamp": int(clock.now),
            "nonce": "delete-ok",
        },
    )
    assert deleted.status_code == 200
    assert client.get("/news").json()["posts"] == []


def test_non_founder_news_publish_is_rejected(
    client: TestClient, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FOUNDER_ADDRESS", ALICE)
    bob = Keypair.create_from_uri("//Bob", ss58_format=42)
    response = client.post(
        "/news",
        json=_publish_body(
            address=BOB,
            keypair=bob,
            timestamp=int(clock.now),
            nonce="bob-nonce",
        ),
    )
    assert response.status_code == 403
    assert client.get("/news").json()["posts"] == []


def test_tampered_news_payload_and_replayed_nonce_are_rejected(
    client: TestClient, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FOUNDER_ADDRESS", ALICE)
    founder = Keypair.create_from_uri("//Alice", ss58_format=42)
    body = _publish_body(
        address=ALICE,
        keypair=founder,
        timestamp=int(clock.now),
        nonce="replay-nonce",
        title="Original title",
    )
    tampered = dict(body)
    tampered["title"] = "Tampered title"
    tampered_resp = client.post("/news", json=tampered)
    assert tampered_resp.status_code == 403

    accepted = client.post("/news", json=body)
    assert accepted.status_code == 200

    replay = client.post("/news", json=body)
    assert replay.status_code == 403
    assert len(client.get("/news").json()["posts"]) == 1

    stale = _publish_body(
        address=ALICE,
        keypair=founder,
        timestamp=int(clock.now) - 301,
        nonce="stale-nonce",
        title="Too old",
    )
    stale_resp = client.post("/news", json=stale)
    assert stale_resp.status_code == 403
