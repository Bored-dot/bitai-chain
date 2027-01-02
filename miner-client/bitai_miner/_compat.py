"""Resolve miner.py monkeypatches from split modules at call time."""

from __future__ import annotations

import sys
from typing import Any

_MODULES = (
    "constants",
    "scale",
    "hardware",
    "ui",
    "ipfs",
    "training",
    "chain",
    "wallet",
    "producer",
    "rounds",
)


class _Api:
    def __getattr__(self, name: str) -> Any:
        miner = sys.modules.get("miner")
        if miner is not None and hasattr(miner, name):
            return getattr(miner, name)
        pkg = sys.modules.get("bitai_miner")
        if pkg is not None and hasattr(pkg, name):
            return getattr(pkg, name)
        for modname in _MODULES:
            mod = sys.modules.get(f"bitai_miner.{modname}")
            if mod is not None and hasattr(mod, name):
                return getattr(mod, name)
        raise AttributeError(name)


api = _Api()
