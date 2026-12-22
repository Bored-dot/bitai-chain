"""Zero-config IPFS helpers and on-chain balance parsing."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import miner  # noqa: E402


REAL_CIDV1 = "bafybeigdyrzt5sfp7udm7hu76uh7y26nf3efuylqabf3oclgtqy55fbzdi"
REAL_OUTPUT_CID = "bafybeiam7yspz6upel37nj6fqehmnmtrvjlwgndzrs66lrioh3scx62uie"
CONTENT_HASH_CID = "bafy" + ("ab" * 28)


def test_content_hash_cid_is_not_downloadable() -> None:
    digest_cid = miner.model_cid_from_file  # keep import surface honest
    assert digest_cid is not None
    assert miner.is_content_hash_cid(CONTENT_HASH_CID)
    assert not miner.is_real_ipfs_cid(CONTENT_HASH_CID)
    assert not miner.is_downloadable_ipfs_cid(CONTENT_HASH_CID)


def test_real_ipfs_cids_are_recognized() -> None:
    assert miner.is_real_ipfs_cid(REAL_OUTPUT_CID)
    assert miner.is_downloadable_ipfs_cid(REAL_OUTPUT_CID)
    assert miner.is_real_ipfs_cid("QmYwAPJzv5CZsnA625s3Xf2nemtYgPpHdWEz79ojWnPbdG")
    assert miner.is_downloadable_ipfs_cid("QmYwAPJzv5CZsnA625s3Xf2nemtYgPpHdWEz79ojWnPbdG")


def test_fallback_placeholder_cids_are_not_downloadable_outputs() -> None:
    assert miner.is_real_ipfs_cid(REAL_CIDV1)
    assert miner.is_placeholder_cid(REAL_CIDV1)
    assert not miner.is_downloadable_ipfs_cid(REAL_CIDV1)
    assert not miner.is_downloadable_ipfs_cid("QmTestLocalDevPlaceholder")


def test_parse_account_balance_free_plus_reserved() -> None:
    parsed = miner.parse_account_balance(
        {
            "nonce": 3,
            "providers": 1,
            "data": {
                "free": 12_340_000_000_000,
                "reserved": 1_000_000_000_000,
                "frozen": 2_000_000_000_000,
            },
        }
    )
    assert parsed["free"] == 12_340_000_000_000
    assert parsed["reserved"] == 1_000_000_000_000
    assert parsed["frozen"] == 2_000_000_000_000
    assert parsed["total"] == 13_340_000_000_000
    assert miner.format_btai(parsed["total"]) == "13.34 BTAI"


def test_parse_account_balance_legacy_frozen_fields() -> None:
    parsed = miner.parse_account_balance(
        {
            "data": {
                "free": "0xe8d4a51000",
                    "reserved": 0,
                    "misc_frozen": 5,
                    "fee_frozen": 7,
                }
            }
        )
    assert parsed["free"] == 1_000_000_000_000
    assert parsed["frozen"] == 12
    assert parsed["total"] == 1_000_000_000_000


def test_kubo_platform_and_bootstrap_paths() -> None:
    platform_id = miner.kubo_platform_id()
    assert platform_id is None or platform_id in miner.KUBO_SHA256
    assert miner.bundled_ipfs_bin().name == "ipfs"
    assert miner.bundled_ipfs_bin().parent.name == "bin"
    urls = miner._kubo_download_urls(platform_id or "linux-amd64")
    assert "github.com/ipfs/kubo/releases/download/" in urls[0]
    assert urls[1].startswith("https://dist.ipfs.tech/kubo/")


def test_pytest_does_not_auto_start_ipfs() -> None:
    assert miner.ipfs_auto_bootstrap_enabled() is False


def test_dashboard_balance_matches_wallet_total() -> None:
    dashboard = miner.MinerDashboard.__new__(miner.MinerDashboard)
    dashboard.lock = __import__("threading").Lock()
    dashboard.balance_planck = None
    dashboard.balance_free_planck = None
    dashboard.balance_reserved_planck = None
    dashboard.set_balance(free_planck=5_000_000_000_000, reserved_planck=250_000_000_000)
    assert dashboard.balance_planck == 5_250_000_000_000
    assert miner.format_btai(dashboard.balance_planck) == "5.25 BTAI"
