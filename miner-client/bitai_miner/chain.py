"""Substrate RPC client for pallet-bitai-pouw storage and extrinsics."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Optional

from substrateinterface import Keypair, SubstrateInterface
from substrateinterface.exceptions import SubstrateRequestException

from bitai_miner.constants import *  # noqa: F403
from bitai_miner.hardware import is_priority_too_low_error, is_transport_error, parse_account_balance
from bitai_miner.scale import as_bytes32, decode_cid, enum_name, unwrap
from bitai_miner.ui import ui_accepted
from bitai_miner._compat import api as _api

LOG = logging.getLogger("bitai-miner")

def resolve_pallet_name(substrate: SubstrateInterface) -> str:
    names = []
    try:
        names = [item.get("name") for item in substrate.get_metadata_modules()]
    except Exception:
        names = []
    for candidate in (PALLET, "BitaiPouw", "Pouw", "BitAIPouw"):
        if candidate in names:
            return candidate
    for name in names:
        if name and "pouw" in name.lower():
            return name
    raise RuntimeError(
        "node is missing pallet-bitai-pouw in metadata. Available pallets: "
        + ", ".join(str(n) for n in names)
        + ". Rebuild and start the current node."
    )


class ChainClient:
    def __init__(self, url: str) -> None:
        self.url = url
        self.substrate: Optional[SubstrateInterface] = None
        self.pallet = PALLET
        self._submit_lock = threading.RLock()

    def connect(self, timeout_s: float = 60.0, *, quiet: bool = False) -> SubstrateInterface:
        deadline = time.time() + timeout_s
        last_error: Optional[Exception] = None
        if _api.DASHBOARD is not None and not quiet:
            _api.DASHBOARD.set_rpc("CONNECTING")
            _api.DASHBOARD.set_status("Connecting to node")
        while time.time() < deadline:
            try:
                substrate = SubstrateInterface(url=self.url, ss58_format=SS58_FORMAT)
                substrate.init_runtime()
                self.substrate = substrate
                self.pallet = resolve_pallet_name(substrate)
                if _api.DASHBOARD is not None:
                    _api.DASHBOARD.set_rpc("ONLINE")
                if not quiet:
                    LOG.info("connected to %s, pallet %s", self.url, self.pallet)
                return substrate
            except Exception as exc:  # noqa: BLE001 - reconnect until the node is up
                last_error = exc
                if _api.DASHBOARD is not None and not quiet:
                    _api.DASHBOARD.set_rpc("OFFLINE")
                if not quiet:
                    LOG.warning("waiting for node at %s (%s)", self.url, exc)
                time.sleep(2)
        if _api.DASHBOARD is not None and not quiet:
            _api.DASHBOARD.set_rpc("OFFLINE")
        raise RuntimeError(f"cannot connect to {self.url}: {last_error}")

    @property
    def api(self) -> SubstrateInterface:
        if self.substrate is None:
            return self.connect()
        return self.substrate

    def close(self) -> None:
        substrate = self.substrate
        self.substrate = None
        if substrate is None:
            return
        close = getattr(substrate, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

    def reconnect(self, timeout_s: float = 30.0) -> SubstrateInterface:
        LOG.warning("reconnecting miner RPC to %s", self.url)
        self.close()
        return self.connect(timeout_s=timeout_s, quiet=True)

    def run(self, fn: Callable[[SubstrateInterface], Any], *, retry: bool = True) -> Any:
        try:
            return fn(self.api)
        except Exception as exc:  # noqa: BLE001
            if not retry or not is_transport_error(exc):
                raise
            LOG.warning("RPC transport failed (%s); reconnecting once", exc)
            self.reconnect()
            return fn(self.api)

    def query(self, storage: str, params: Optional[list[Any]] = None) -> Any:
        def _query(substrate: SubstrateInterface) -> Any:
            return _api.unwrap(substrate.query(self.pallet, storage, params or []))

        return self.run(_query)

    def query_map(self, storage: str, params: Optional[list[Any]] = None) -> Any:
        def _query_map(substrate: SubstrateInterface) -> Any:
            return substrate.query_map(self.pallet, storage, params or [])

        return self.run(_query_map)

    def block_number(self) -> int:
        def _header(substrate: SubstrateInterface) -> int:
            header = substrate.get_block_header()
            number = header["header"]["number"]
            if isinstance(number, str):
                return int(number, 16) if number.startswith("0x") else int(number)
            return int(number)

        return self.run(_header)

    def wait_for_block_after(self, block: int, timeout_s: float = 90.0) -> int:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            now = self.block_number()
            if now > block:
                return now
            time.sleep(1)
        raise TimeoutError(f"block after #{block} did not arrive")

    def account_is_open(self, address: str) -> bool:
        try:
            info = _api.unwrap(
                self.run(lambda substrate: substrate.query("System", "Account", [address]))
            )
        except Exception:
            return False
        if not isinstance(info, dict):
            return False
        providers = int(info.get("providers") or 0)
        sufficients = int(info.get("sufficients") or 0)
        return providers > 0 or sufficients > 0

    def account_balance(self, address: str) -> dict[str, int]:
        info = _api.unwrap(
            self.run(lambda substrate: substrate.query("System", "Account", [address]))
        )
        return parse_account_balance(info)

    def submit_unsigned(self, call_function: str, params: dict[str, Any]) -> Any:
        def _submit(substrate: SubstrateInterface) -> Any:
            call = substrate.compose_call(
                call_module=self.pallet,
                call_function=call_function,
                call_params=params,
            )
            extrinsic = substrate.create_unsigned_extrinsic(call=call)
            receipt = substrate.submit_extrinsic(extrinsic, wait_for_inclusion=True)
            if receipt.is_success:
                LOG.info("%s included in block %s", call_function, receipt.block_hash)
                return receipt
            raise RuntimeError(f"{call_function} failed: {receipt.error_message}")

        with self._submit_lock:
            return self.run(_submit)

    def _pending_nonce(self, address: str) -> Optional[int]:
        try:
            value = self.rpc_result("system_accountNextIndex", [address])
            return int(value or 0)
        except Exception as exc:  # noqa: BLE001
            if DEBUG_MODE:
                LOG.debug("pending nonce unavailable for %s: %s", address, exc)
            return None

    def _create_signed_extrinsic(
        self,
        substrate: SubstrateInterface,
        call: Any,
        keypair: Keypair,
        nonce: Optional[int],
    ) -> Any:
        if nonce is None:
            return substrate.create_signed_extrinsic(call=call, keypair=keypair)
        try:
            return substrate.create_signed_extrinsic(call=call, keypair=keypair, nonce=nonce)
        except TypeError:
            return substrate.create_signed_extrinsic(call=call, keypair=keypair)

    def submit(self, keypair: Keypair, call_function: str, params: dict[str, Any]) -> Any:
        last_error: Optional[Exception] = None
        variants = [params]
        if "tier" in params and isinstance(params["tier"], str):
            alt = dict(params)
            alt["tier"] = {params["tier"]: None}
            variants.append(alt)
        with self._submit_lock:
            for variant in variants:
                retried_priority = False
                while True:
                    try:
                        def _submit(substrate: SubstrateInterface, call_params: dict[str, Any] = variant) -> Any:
                            call = substrate.compose_call(
                                call_module=self.pallet,
                                call_function=call_function,
                                call_params=call_params,
                            )
                            nonce = self._pending_nonce(keypair.ss58_address)
                            extrinsic = self._create_signed_extrinsic(substrate, call, keypair, nonce)
                            return substrate.submit_extrinsic(extrinsic, wait_for_inclusion=True)

                        receipt = self.run(_submit)
                        if receipt.is_success:
                            if call_function in {"reveal_proof", "verify_proof"}:
                                ui_accepted("%s included in block %s", call_function, receipt.block_hash)
                            else:
                                LOG.info("%s included in block %s", call_function, receipt.block_hash)
                            return receipt
                        last_error = RuntimeError(f"{call_function} failed: {receipt.error_message}")
                        if (not retried_priority) and is_priority_too_low_error(receipt.error_message):
                            retried_priority = True
                            LOG.warning(
                                "%s rejected (%s); refreshing pending nonce and retrying once",
                                call_function,
                                receipt.error_message,
                            )
                            time.sleep(PRIORITY_RETRY_BACKOFF_S)
                            continue
                        break
                    except (SubstrateRequestException, ValueError, TypeError, RuntimeError) as exc:
                        last_error = exc
                        if (not retried_priority) and is_priority_too_low_error(exc):
                            retried_priority = True
                            LOG.warning(
                                "%s rejected (%s); refreshing pending nonce and retrying once",
                                call_function,
                                exc,
                            )
                            time.sleep(PRIORITY_RETRY_BACKOFF_S)
                            continue
                        break
        raise RuntimeError(str(last_error))

    def rpc_result(self, method: str, params: Optional[list[Any]] = None) -> Any:
        def _rpc(substrate: SubstrateInterface) -> Any:
            response = substrate.rpc_request(method, params or [])
            if isinstance(response, dict) and "error" in response and response.get("result") is None:
                raise RuntimeError(f"{method} failed: {response['error']}")
            if isinstance(response, dict) and "result" in response:
                return _api.unwrap(response["result"])
            return _api.unwrap(response)

        return self.run(_rpc)

    def max_miner_slots(self) -> int:
        for constant in ("MaxActiveMiners", "MaxMinerSlots"):
            try:
                value = _api.unwrap(
                    self.run(lambda substrate, name=constant: substrate.get_constant(self.pallet, name))
                )
                slots = int(value or 0)
                if slots > 0:
                    return slots
            except Exception:
                continue
        return DEFAULT_MINER_SLOTS

    def count_round_commits(self, round_index: int) -> Optional[int]:
        try:
            mapped = self.query_map("Commits", [round_index])
        except Exception:
            return None
        count = 0
        try:
            for _key, _value in mapped:
                count += 1
        except Exception:
            return None
        return count

    def network_snapshot(self) -> dict[str, Any]:
        health = {}
        try:
            health = self.rpc_result("system_health") or {}
        except Exception:
            health = {}
        if not isinstance(health, dict):
            health = {}

        peer_count: Optional[int] = None
        if "peers" in health:
            try:
                peer_count = int(health.get("peers") or 0)
            except (TypeError, ValueError):
                peer_count = None
        if peer_count is None:
            try:
                peers = self.rpc_result("system_peers") or []
                if isinstance(peers, list):
                    peer_count = len(peers)
            except Exception:
                peer_count = None

        syncing = bool(health.get("isSyncing"))
        current_round = int(self.query("CurrentRound") or 0)
        difficulty = int(self.query("Difficulty") or 0)
        block = self.block_number()
        active_miners = None
        for storage in ("ActiveMiners", "MinerCount"):
            try:
                active_miners = int(self.query(storage) or 0)
                break
            except Exception:
                continue
        if active_miners is None:
            active_miners = self.count_round_commits(current_round)
        return {
            "rpc_status": "ONLINE",
            "sync_status": "Syncing" if syncing else "Synced",
            "peer_count": peer_count,
            "active_miners": active_miners,
            "miner_slots": self.max_miner_slots(),
            "round": current_round,
            "block": block,
            "difficulty": difficulty,
        }

    def round_state(self) -> dict[str, Any]:
        current_round = int(self.query("CurrentRound") or 0)
        task_id = int(self.query("CurrentTaskId") or 0)
        task = self.query("Tasks", [task_id]) or {}
        miner_tier_required = enum_name(task.get("tier", "Tier1")) if isinstance(task, dict) else "Tier1"
        return {
            "block": self.block_number(),
            "round": current_round,
            "round_start": int(self.query("RoundStartBlock") or 0),
            "seed": as_bytes32(self.query("RoundSeed")),
            "difficulty": int(self.query("Difficulty") or 1000),
            "task_id": task_id,
            "fallback": bool(self.query("FallbackActive")),
            "bond_required": bool(self.query("BondRequired")),
            "task": task if isinstance(task, dict) else {},
            "task_tier": miner_tier_required,
            "model_cid": decode_cid(task.get("model_cid")) if isinstance(task, dict) else "",
            "data_cid": decode_cid(task.get("data_cid")) if isinstance(task, dict) else "",
        }

    def miner_info(self, address: str) -> Optional[dict[str, Any]]:
        # commit_proof reads BitaiPouw.Miners (MinerInfo). OpenedMinerAccounts is not registration.
        info = _api.unwrap(
            self.run(lambda substrate: substrate.query(self.pallet, MINERS_STORAGE, [address]))
        )
        return info if isinstance(info, dict) else None

    def remaining_blocks(self, block: int) -> int:
        return BLOCKS_PER_ROUND - (block % BLOCKS_PER_ROUND)
