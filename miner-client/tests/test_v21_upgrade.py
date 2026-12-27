"""v2.1 client: exact 64-element sketches, canary checks, staged bonds."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import miner  # noqa: E402


def test_exact_gradient_sketch_is_always_64_elements() -> None:
    padded = miner.exact_gradient_sketch([1, 2, 3])
    trimmed = miner.exact_gradient_sketch(list(range(80)))
    empty = miner.exact_gradient_sketch([])
    assert len(padded) == miner.MAX_GRADIENT_LEN
    assert len(trimmed) == miner.MAX_GRADIENT_LEN
    assert len(empty) == miner.MAX_GRADIENT_LEN
    assert padded[:3] == [1, 2, 3]
    assert trimmed == list(range(64))


def test_cosine_rejects_short_or_mismatched_vectors() -> None:
    honest = miner.exact_gradient_sketch([1, 2, 3, 4])
    assert miner.cosine_similarity_ppm([1], [1]) == 0
    assert miner.cosine_similarity_ppm(honest, [1, 2, 3, 4]) == 0
    assert miner.cosine_similarity_ppm(honest, honest) == miner.SIMILARITY_SCALE


def test_canary_requires_full_64_element_comparison() -> None:
    canary = list(range(64))
    honest = list(range(64, 128))
    four_lane = canary[:4]
    assert miner.cosine_similarity_ppm(honest, canary) < miner.SIMILARITY_THRESHOLD_PPM
    assert miner.cosine_similarity_ppm(four_lane, canary[:4]) == 0
    assert miner.cosine_similarity_ppm(canary, canary) == miner.SIMILARITY_SCALE


def test_staged_miner_bond_curve_matches_v21_pallet() -> None:
    assert miner.required_miner_bond_btai(0) == 1
    assert miner.required_miner_bond_btai(99) == 1
    assert miner.required_miner_bond_btai(100) == 100
    assert miner.required_miner_bond_btai(2_047) == 100
    assert miner.required_miner_bond_btai(2_048) == 1_000


def test_unregister_validator_cli_flag_still_present() -> None:
    args = miner.parse_args(["--unregister-validator"])
    assert args.unregister_validator is True
