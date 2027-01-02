"""Miner registration, Commit-Reveal rounds, and proof validation."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import signal
import threading
import time
from pathlib import Path
from typing import Any, Optional

from substrateinterface import Keypair, SubstrateInterface
from substrateinterface.exceptions import SubstrateRequestException

from bitai_miner.chain import ChainClient
from bitai_miner.constants import *  # noqa: F403
from bitai_miner.constants import _VALIDATOR_UNREGISTER_DONE
from bitai_miner.hardware import *  # noqa: F403
from bitai_miner.hardware import (
    ValidatorJailedError,
    is_priority_too_low_error,
    is_validator_jailed_error,
    round_too_late_to_start,
)
from bitai_miner.ipfs import *  # noqa: F403
from bitai_miner.producer import *  # noqa: F403
from bitai_miner.scale import *  # noqa: F403
from bitai_miner.training import *  # noqa: F403
from bitai_miner.ui import *  # noqa: F403
from bitai_miner.ui import ui_accepted
from bitai_miner.wallet import *  # noqa: F403
from bitai_miner.wallet import ensure_account_open, validator_info
from bitai_miner._compat import api as _api

LOG = logging.getLogger("bitai-miner")

def miner_record_present(info: Optional[dict[str, Any]]) -> bool:
    """True only when Miners holds an active MinerInfo record.

    `commit_proof` returns NotMiner when the record is missing or `active` is false.
    """
    if not isinstance(info, dict) or not info:
        return False
    if not all(key in info for key in ("tier", "bonded", "active")):
        return False
    return bool(info.get("active"))


def miner_record_inactive(info: Optional[dict[str, Any]]) -> bool:
    """True when Miners still holds a stale record with active == False."""
    if not isinstance(info, dict) or not info:
        return False
    if not all(key in info for key in ("tier", "bonded", "active")):
        return False
    return info.get("active") is False


def extrinsic_error_message(receipt: Any = None, exc: Optional[BaseException] = None) -> str:
    if receipt is not None:
        message = getattr(receipt, "error_message", None)
        if message:
            return str(message)
    if exc is not None:
        return str(exc)
    return "unknown error"


def account_balance_is_zero(chain: ChainClient, address: str) -> bool:
    try:
        balance = chain.account_balance(address)
    except Exception:
        return False
    free = int(balance.get("free") or 0)
    total = int(balance.get("total") or 0)
    return free == 0 and total == 0


def required_miner_bond_planck(active_miners: int) -> int:
    """Return the staged MinerBond in planck for the current active miner count."""
    count = max(0, int(active_miners))
    if count < MINER_BOND_TIER_MID_MINERS:
        return 1 * UNIT
    if count < MINER_BOND_TIER_HIGH_MINERS:
        return 100 * UNIT
    return 1_000 * UNIT


def required_miner_bond_btai(active_miners: int) -> int:
    return required_miner_bond_planck(active_miners) // UNIT


def active_miner_count(chain: ChainClient) -> int:
    try:
        return int(chain.query("MinerCount") or 0)
    except Exception:
        return 0


def log_register_miner_failure(chain: ChainClient, address: str, error_message: str) -> None:
    LOG.error("register_miner failed: %s", error_message)
    lowered = error_message.lower()
    if any(
        token in error_message or token.lower() in lowered
        for token in ("Inability to pay some fees", "BadOrigin", "Module")
    ):
        LOG.error("register_miner extrinsic error: %s", error_message)
    if any(token in error_message for token in ("InsufficientBond", "InsufficientBalance")):
        active = active_miner_count(chain)
        bond_btai = required_miner_bond_btai(active)
        LOG.error(
            "register_miner requires the current staged MinerBond of %s BTAI "
            "(%s active miners; tiers 1 / 100 / 1,000 BTAI)",
            bond_btai,
            active,
        )
    if account_balance_is_zero(chain, address):
        LOG.error("%s", ZERO_BALANCE_REGISTER_HINT)


def log_register_miner_receipt(receipt: Any) -> None:
    """Always surface the exact register_miner inclusion result in logs / TUI Events."""
    success = getattr(receipt, "is_success", None)
    error_message = getattr(receipt, "error_message", None)
    block_hash = getattr(receipt, "block_hash", None)
    LOG.info(
        "register_miner receipt is_success=%s error_message=%s block_hash=%s",
        success,
        error_message,
        block_hash,
    )


def submit_register_miner(chain: ChainClient, keypair: Keypair, tier: str) -> Any:
    """Submit register_miner and wait until the extrinsic is included in a block."""
    variants: list[dict[str, Any]] = [{"tier": tier}, {"tier": {tier: None}}]
    last_error: Optional[BaseException] = None
    last_message = "unknown error"
    address = keypair.ss58_address
    for index, params in enumerate(variants):
        try:
            def _register(substrate: SubstrateInterface, call_params: dict[str, Any] = params) -> Any:
                call = substrate.compose_call(
                    call_module=chain.pallet,
                    call_function="register_miner",
                    call_params=call_params,
                )
                nonce = chain._pending_nonce(keypair.ss58_address)
                extrinsic = chain._create_signed_extrinsic(substrate, call, keypair, nonce)
                return substrate.submit_extrinsic(extrinsic, wait_for_inclusion=True)

            retried_priority = False
            while True:
                try:
                    with chain._submit_lock:
                        receipt = chain.run(_register)
                    break
                except (SubstrateRequestException, ValueError, TypeError, RuntimeError) as retry_exc:
                    if (not retried_priority) and is_priority_too_low_error(retry_exc):
                        retried_priority = True
                        LOG.warning(
                            "register_miner rejected (%s); refreshing pending nonce and retrying once",
                            retry_exc,
                        )
                        time.sleep(PRIORITY_RETRY_BACKOFF_S)
                        continue
                    raise
        except (SubstrateRequestException, ValueError, TypeError) as exc:
            last_error = exc
            last_message = extrinsic_error_message(exc=exc)
            LOG.error(
                "register_miner receipt is_success=False error_message=%s",
                last_message,
            )
            encoding_error = isinstance(exc, (ValueError, TypeError))
            if encoding_error and index + 1 < len(variants):
                continue
            log_register_miner_failure(chain, address, last_message)
            raise RuntimeError(f"register_miner failed: {last_message}") from exc

        if receipt is None:
            last_message = "register_miner returned no receipt"
            LOG.error("register_miner receipt is_success=False error_message=%s", last_message)
            log_register_miner_failure(chain, address, last_message)
            raise RuntimeError(last_message)

        log_register_miner_receipt(receipt)
        if receipt.is_success:
            LOG.info("register_miner included in block %s", receipt.block_hash)
            return receipt

        last_message = extrinsic_error_message(receipt=receipt)
        log_register_miner_failure(chain, address, last_message)
        info = chain.miner_info(address)
        if miner_record_present(info):
            LOG.info("register_miner already present in Miners for %s", address)
            return receipt
        if miner_record_inactive(info) or "AlreadyMiner" in last_message:
            LOG.warning(
                "register_miner failed with %s for %s; stale inactive Miners record will be cleared",
                last_message,
                address,
            )
        raise RuntimeError(f"register_miner failed: {last_message}")

    log_register_miner_failure(chain, address, last_message)
    raise RuntimeError(f"register_miner failed: {last_message}") from last_error


def wait_for_miner_registration(
    chain: ChainClient,
    address: str,
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        info = chain.miner_info(address)
        if miner_record_present(info):
            return info  # type: ignore[return-value]
        time.sleep(1)
    raise TimeoutError(f"register_miner for {address} was not included on chain")


def is_not_miner_error(exc: BaseException) -> bool:
    return "NotMiner" in str(exc)


def not_miner_backoff_seconds(attempt: int) -> float:
    step = max(0, int(attempt))
    delay = NOT_MINER_BACKOFF_BASE_S * (2 ** min(step, 4))
    return min(NOT_MINER_BACKOFF_MAX_S, delay)


def _storage_flag(value: Any) -> bool:
    if isinstance(value, dict):
        if "jailed" in value:
            return bool(value.get("jailed"))
        if "slashed" in value:
            return bool(value.get("slashed"))
        return bool(value)
    return bool(value)


def validator_is_jailed(chain: ChainClient, address: str) -> bool:
    try:
        value = chain.query("JailedValidators", [address])
    except Exception as exc:  # noqa: BLE001
        if is_validator_jailed_error(exc):
            return True
        if DEBUG_MODE:
            LOG.debug("cannot read JailedValidators for %s: %s", address, exc)
        return False
    return _storage_flag(value)


def validator_is_slashed(chain: ChainClient, address: str) -> bool:
    try:
        value = chain.query("SlashedValidators", [address])
    except Exception as exc:  # noqa: BLE001
        if "ValidatorSlashed" in str(exc):
            return True
        if DEBUG_MODE:
            LOG.debug("cannot read SlashedValidators for %s: %s", address, exc)
        return False
    return _storage_flag(value)


def validator_cannot_resume(chain: ChainClient, address: str) -> bool:
    """True only for a current on-chain jail or slash, never for past downtime."""
    return validator_is_jailed(chain, address) or validator_is_slashed(chain, address)


def log_jailed_validator_guidance(role: str) -> None:
    if role == "both":
        LOG.error(
            "account is jailed for validation; downgrading --role both to miner-only so GPU mining continues uninterrupted"
        )
        LOG.error("%s", VALIDATOR_JAIL_GUIDANCE)
        return
    LOG.error("%s", VALIDATOR_JAIL_GUIDANCE)


def apply_startup_jail_policy(chain: ChainClient, keypair: Keypair, role: str) -> str:
    if role not in ("validator", "both"):
        return role
    address = keypair.ss58_address
    if not validator_cannot_resume(chain, address):
        info = validator_info(chain, address)
        if info is not None:
            LOG.info(
                "validator %s is eligible to resume validation after downtime or a v2.2.2 jail clear",
                address,
            )
        return role
    log_jailed_validator_guidance(role)
    if role == "both":
        return "miner"
    raise ValidatorJailedError(VALIDATOR_JAIL_GUIDANCE)


def ensure_registered_validator(chain: ChainClient, keypair: Keypair, bond_required: bool) -> None:
    ensure_account_open(chain, keypair)
    if validator_cannot_resume(chain, keypair.ss58_address):
        raise ValidatorJailedError(VALIDATOR_JAIL_GUIDANCE)
    info = validator_info(chain, keypair.ss58_address)
    if info is None:
        LOG.info("registering validator")
        try:
            chain.submit(keypair, "register_validator", {})
        except Exception as exc:  # noqa: BLE001
            if is_validator_jailed_error(exc):
                raise ValidatorJailedError(VALIDATOR_JAIL_GUIDANCE) from exc
            raise
        info = validator_info(chain, keypair.ss58_address)
    elif info.get("active") is False:
        LOG.info(
            "validator %s is registered but inactive after downtime; resuming validation on this round",
            keypair.ss58_address,
        )
    else:
        LOG.info("validator %s already registered; resuming validation", keypair.ss58_address)
    if bond_required and info is not None:
        bonded = info.get("bonded", 0)
        if int(bonded or 0) == 0:
            LOG.info("validator bond is required after bootstrap")
    ensure_validator_session_keys(chain, keypair)


def submit_unregister_miner(chain: ChainClient, keypair: Keypair) -> Any:
    """Submit unregister_miner and wait until the extrinsic is included."""
    address = keypair.ss58_address
    LOG.info("submitting unregister_miner for %s", address)
    try:
        receipt = chain.submit(keypair, "unregister_miner", {})
    except Exception as exc:  # noqa: BLE001
        message = extrinsic_error_message(exc=exc)
        LOG.error(
            "unregister_miner receipt is_success=False error_message=%s",
            message,
        )
        raise RuntimeError(f"unregister_miner failed: {message}") from exc
    LOG.info(
        "unregister_miner receipt is_success=True error_message=%s",
        getattr(receipt, "error_message", None),
    )
    return receipt


def clear_inactive_miner_and_reregister(
    chain: ChainClient,
    keypair: Keypair,
    tier: str,
) -> dict[str, Any]:
    """Drop a stale inactive Miners record, then register again."""
    address = keypair.ss58_address
    LOG.warning(
        "Miners record for %s has active=False; submitting unregister_miner then register_miner(%s)",
        address,
        tier,
    )
    submit_unregister_miner(chain, keypair)
    info = chain.miner_info(address)
    if miner_record_present(info) or miner_record_inactive(info):
        raise RuntimeError(f"unregister_miner for {address} did not clear the Miners record")
    submit_register_miner(chain, keypair, tier)
    info = wait_for_miner_registration(chain, address)
    if not miner_record_present(info):
        raise RuntimeError(f"register_miner for {address} was not included on chain")
    return info


def reregister_miner(chain: ChainClient, keypair: Keypair, tier: str, bond_required: bool) -> None:
    """Force unregister_miner -> register_miner, then post the bond if required."""
    ensure_account_open(chain, keypair)
    address = keypair.ss58_address
    info = chain.miner_info(address)
    if miner_record_present(info) or miner_record_inactive(info):
        submit_unregister_miner(chain, keypair)
    submit_register_miner(chain, keypair, tier)
    info = wait_for_miner_registration(chain, address)
    if not miner_record_present(info):
        raise RuntimeError(f"register_miner for {address} was not included on chain")
    if bond_required:
        bonded = info.get("bonded", 0) if isinstance(info, dict) else 0
        if int(bonded or 0) == 0:
            LOG.info("submitting mandatory MinerBond")
            chain.submit(keypair, "post_miner_bond", {})


def ensure_registered_miner(chain: ChainClient, keypair: Keypair, tier: str, bond_required: bool) -> None:
    ensure_account_open(chain, keypair)
    address = keypair.ss58_address
    info = chain.miner_info(address)
    if miner_record_inactive(info):
        info = clear_inactive_miner_and_reregister(chain, keypair, tier)
    elif not miner_record_present(info):
        active = active_miner_count(chain)
        LOG.info(
            "registering miner as %s; staged MinerBond %s BTAI (%s active miners)",
            tier,
            required_miner_bond_btai(active),
            active,
        )
        try:
            submit_register_miner(chain, keypair, tier)
        except RuntimeError as exc:
            latest = chain.miner_info(address)
            if "AlreadyMiner" in str(exc) and miner_record_inactive(latest):
                info = clear_inactive_miner_and_reregister(chain, keypair, tier)
            else:
                raise
        else:
            info = wait_for_miner_registration(chain, address)
        if not miner_record_present(info):
            raise RuntimeError(f"register_miner for {address} was not included on chain")
    if bond_required and miner_record_present(info):
        bonded = info.get("bonded", 0) if isinstance(info, dict) else 0
        if int(bonded or 0) == 0:
            LOG.info("submitting mandatory MinerBond")
            chain.submit(keypair, "post_miner_bond", {})


def ensure_registered_roles(
    chain: ChainClient,
    keypair: Keypair,
    role: str,
    tier: str,
    bond_required: bool,
) -> None:
    if role in ("miner", "both"):
        ensure_registered_miner(chain, keypair, tier, bond_required)
    if role == "both":
        if not miner_record_present(chain.miner_info(keypair.ss58_address)):
            raise RuntimeError("register_miner is not included yet; refusing validator-only registration")
        LOG.info("register_miner included; registering validator for --role both")
    if role in ("validator", "both"):
        ensure_registered_validator(chain, keypair, bond_required)


# Keep the historical helper names used by existing tests and call sites.
ensure_registered = ensure_registered_miner
ensure_validator_registered = ensure_registered_validator


def already_committed(chain: ChainClient, round_index: int, address: str) -> bool:
    return chain.query("Commits", [round_index, address]) is not None


def already_revealed(chain: ChainClient, round_index: int, address: str) -> bool:
    return chain.query("Reveals", [round_index, address]) is not None


def reveal_is_verified(chain: ChainClient, round_index: int, address: str) -> bool:
    record = chain.query("Reveals", [round_index, address])
    if not isinstance(record, dict):
        return False
    return bool(record.get("verified"))


def count_active_validators(chain: ChainClient) -> Optional[int]:
    try:
        mapped = chain.query_map("Validators")
    except Exception as exc:  # noqa: BLE001
        if DEBUG_MODE:
            LOG.debug("cannot count validators: %s", exc)
        return None
    count = 0
    try:
        for _key, value in mapped:
            info = _api.unwrap(value)
            if isinstance(info, dict):
                if info.get("active", True):
                    count += 1
            elif info:
                count += 1
    except Exception as exc:  # noqa: BLE001
        if DEBUG_MODE:
            LOG.debug("cannot iterate validators: %s", exc)
        return None
    return count


def multiple_validators_active(chain: ChainClient) -> bool:
    count = count_active_validators(chain)
    if count is None:
        return True
    return count > 1


def proof_verify_jitter_seconds(validator: str, miner: str, round_index: int) -> float:
    """Spread verify_proof submissions when several validators are racing."""
    seed = f"{validator}|{round_index}|{miner}|{secrets.token_hex(4)}"
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    frac = int.from_bytes(digest[:8], "big") / float((1 << 64) - 1)
    delay = VERIFY_JITTER_MIN_S + frac * (VERIFY_JITTER_MAX_S - VERIFY_JITTER_MIN_S)
    return min(VERIFY_JITTER_MAX_S, max(VERIFY_JITTER_MIN_S, delay))


def maybe_mark_accepted(chain: ChainClient, keypair: Keypair, round_index: int, role: str) -> None:
    if _api.DASHBOARD is None:
        return
    try:
        if reveal_is_verified(chain, round_index, keypair.ss58_address):
            already = round_index in _api.DASHBOARD._accepted_seen
            _api.DASHBOARD.note_accepted(round_index, role)
            if not already:
                ui_accepted("round %s proof verified", round_index)
    except Exception as exc:  # noqa: BLE001
        if DEBUG_MODE:
            LOG.warning("cannot read verification status: %s", exc)


def mine_one_round(
    chain: ChainClient,
    keypair: Keypair,
    profile: HardwareProfile,
    state: dict[str, Any],
) -> None:
    remaining = chain.remaining_blocks(state["block"])
    if _api.INTENSITY is not None:
        _api.INTENSITY.begin_round_work(remaining)
        _api.INTENSITY.set_remaining_blocks(remaining)
    if _api.DASHBOARD is not None:
        _api.DASHBOARD.set_chain(state["round"], state["block"], state.get("difficulty"))
    round_start = int(state.get("round_start") or 0)
    if remaining < 4 or round_too_late_to_start(int(state["block"]), round_start):
        LOG.info(
            "too few blocks left in the round (%s, block %s, start %s), waiting for the next one",
            remaining,
            state["block"],
            round_start,
        )
        if _api.DASHBOARD is not None:
            _api.DASHBOARD.set_status("Waiting for next round")
        if _api.INTENSITY is not None:
            _api.INTENSITY.end_round_work()
        return
    if TIER_ORDER.get(profile.tier, 1) < TIER_ORDER.get(state["task_tier"], 1):
        LOG.warning(
            "hardware %s is below task requirement %s, skipping mining",
            profile.tier,
            state["task_tier"],
        )
        if _api.INTENSITY is not None:
            _api.INTENSITY.end_round_work()
        return
    if _api.already_revealed(chain, state["round"], keypair.ss58_address):
        LOG.info("round %s is already revealed for this account", state["round"])
        maybe_mark_accepted(chain, keypair, state["round"], "miner")
        if _api.INTENSITY is not None:
            _api.INTENSITY.mark_proof_submitted()
        return

    iterations = max(int(state["difficulty"]), 1)
    artifact_dir = _api.ARTIFACT_ROOT / f"round_{state['round']}"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    LOG.info(
        "round %s  task %s  difficulty %s  fallback=%s",
        state["round"],
        state["task_id"],
        iterations,
        state["fallback"],
    )
    if DEBUG_MODE:
        LOG.info("cid=%s/%s seed=%s", state["model_cid"], state["data_cid"], hex_of(state["seed"]))

    proof_path = artifact_dir / "proof.json"
    saved = None
    if proof_path.exists():
        try:
            saved = json.loads(proof_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            saved = None
    committed = _api.already_committed(chain, state["round"], keypair.ss58_address)
    saved_ok = bool(saved) and saved_proof_matches_chain(saved, state, keypair)
    if committed and not saved_ok:
        LOG.error("commit exists, but local proof.json is missing or does not match this round seed")
        if _api.INTENSITY is not None:
            _api.INTENSITY.end_round_work()
        return
    if saved_ok:
        merkle = as_bytes32(saved["merkle_root"])
        loss_before = int(saved["loss_before"])
        loss_after = int(saved["loss_after"])
        gradient = [int(x) for x in saved["gradient"]]
        iterations_done = int(saved["iterations"])
        nonce = int(saved["nonce"])
        commitment = as_bytes32(saved["commitment"])
        model_path = Path(saved.get("model") or (artifact_dir / "model.safetensors"))
        _api.assert_safe_model_path(model_path, must_exist=True)
        model_cid = str(saved.get("model_cid") or model_cid_from_file(model_path))
        LOG.info("using saved proof from %s", proof_path)
    else:
        if saved:
            LOG.warning(
                "ignoring stale proof.json for round %s; retraining for the current seed",
                state["round"],
            )
        try:
            result = _api.train_round(
                profile,
                state["seed"],
                iterations,
                state["task_tier"],
                artifact_dir,
                model_cid=str(state.get("model_cid") or ""),
                data_cid=str(state.get("data_cid") or ""),
                fallback=bool(state.get("fallback")),
            )
        except RuntimeError as exc:
            LOG.warning("skipping round %s: %s", state["round"], exc)
            _api.release_host_and_device_memory()
            if _api.INTENSITY is not None:
                _api.INTENSITY.end_round_work()
            return
        except Exception as exc:  # noqa: BLE001
            LOG.warning("skipping round %s after unexpected training error: %s", state["round"], exc)
            _api.release_host_and_device_memory()
            if _api.INTENSITY is not None:
                _api.INTENSITY.end_round_work()
            return
        if result.loss_after >= result.loss_before:
            LOG.warning(
                "round %s loss did not improve (%s -> %s); skipping proof submission",
                state["round"],
                result.loss_before,
                result.loss_after,
            )
            if _api.INTENSITY is not None:
                _api.INTENSITY.end_round_work()
            return
        merkle = result.merkle
        loss_before = result.loss_before
        loss_after = result.loss_after
        gradient = result.gradient
        iterations_done = result.iterations
        nonce = secrets.randbits(64)
        try:
            output_path = prepare_round_publish_path(
                result.model_path,
                artifact_dir,
                round_index=int(state["round"]),
                account=keypair.ss58_address,
            )
        except Exception as exc:  # noqa: BLE001
            LOG.warning("skipping round %s: cannot prepare trained output (%s)", state["round"], exc)
            if _api.INTENSITY is not None:
                _api.INTENSITY.end_round_work()
            return
        try:
            model_cid = _api.publish_model_cid(output_path)
        except Exception as exc:  # noqa: BLE001
            LOG.warning("IPFS upload failed for round %s (%s); using content-hash CID", state["round"], exc)
            try:
                model_cid = model_cid_from_file(output_path)
            except Exception as hash_exc:  # noqa: BLE001
                LOG.warning("skipping round %s: cannot hash trained output (%s)", state["round"], hash_exc)
                if _api.INTENSITY is not None:
                    _api.INTENSITY.end_round_work()
                return
        _api.prune_round_outputs()
        commitment = proof_commitment(
            bytes(keypair.public_key),
            state["round"],
            merkle,
            loss_before,
            loss_after,
            gradient,
            iterations_done,
            nonce,
            model_cid.encode("utf-8"),
            state["seed"],
        )
        proof_path.write_text(
            json.dumps(
                {
                    "round": state["round"],
                    "merkle_root": hex_of(merkle),
                    "loss_before": loss_before,
                    "loss_after": loss_after,
                    "gradient": gradient,
                    "iterations": iterations_done,
                    "nonce": nonce,
                    "commitment": hex_of(commitment),
                    "model": str(result.model_path),
                    "output_path": str(output_path),
                    "model_cid": model_cid,
                    "seed": hex_of(state["seed"]),
                    "account": keypair.ss58_address,
                    "task_id": state["task_id"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    latest = chain.round_state()
    if latest["round"] != state["round"]:
        LOG.warning("round changed during training, aborting commit")
        if _api.INTENSITY is not None:
            _api.INTENSITY.end_round_work()
        return

    if _api.DASHBOARD is not None:
        _api.DASHBOARD.set_status("Submitting commit")
    if not _api.already_committed(chain, state["round"], keypair.ss58_address):
        try:
            chain.submit(keypair, "commit_proof", {"commitment": hex_of(commitment)})
        except Exception as exc:  # noqa: BLE001
            if _api.already_committed(chain, state["round"], keypair.ss58_address):
                LOG.info("commit_proof landed despite transport error: %s", exc)
            elif not is_not_miner_error(exc):
                raise
            else:
                LOG.warning("commit_proof failed: NotMiner; registering miner and retrying once")
                ensure_registered_miner(chain, keypair, profile.tier, bool(state.get("bond_required")))
                chain.submit(keypair, "commit_proof", {"commitment": hex_of(commitment)})
    commit_record = chain.query("Commits", [state["round"], keypair.ss58_address]) or {}
    commit_block = int(commit_record.get("block", chain.block_number()))
    LOG.info("commit_proof included in block %s", commit_block)

    if _api.DASHBOARD is not None:
        _api.DASHBOARD.set_status("Waiting to reveal")
    reveal_block = chain.wait_for_block_after(commit_block)
    if reveal_block <= commit_block:
        reveal_block = chain.wait_for_block_after(commit_block)
    latest = chain.round_state()
    if latest["round"] != state["round"]:
        LOG.warning("round closed before reveal_proof")
        if _api.INTENSITY is not None:
            _api.INTENSITY.end_round_work()
        return
    if _api.already_revealed(chain, state["round"], keypair.ss58_address):
        maybe_mark_accepted(chain, keypair, state["round"], "miner")
        if _api.INTENSITY is not None:
            _api.INTENSITY.mark_proof_submitted()
        return

    if _api.DASHBOARD is not None:
        _api.DASHBOARD.set_status("Submitting reveal")
    chain.submit(
        keypair,
        "reveal_proof",
        {
            "merkle_root": hex_of(merkle),
            "loss_before": loss_before,
            "loss_after": loss_after,
            "gradient": bounded_vec_param(gradient),
            "iterations": iterations_done,
            "nonce": nonce,
            "model_cid": bounded_vec_param(list(model_cid.encode("utf-8"))),
        },
    )
    ui_accepted(
        "reveal_proof accepted in block %s  loss %s -> %s",
        reveal_block,
        loss_before,
        loss_after,
    )
    if DEBUG_MODE:
        LOG.info("merkle=%s", hex_of(merkle))
    if _api.DASHBOARD is not None:
        _api.DASHBOARD.note_accepted(int(state["round"]), "miner")
        _api.DASHBOARD.set_status("Proof submitted")
    if _api.INTENSITY is not None:
        _api.INTENSITY.mark_proof_submitted()
    maybe_mark_accepted(chain, keypair, state["round"], "miner")


def iter_reveals(chain: ChainClient, round_index: int) -> list[tuple[str, dict[str, Any]]]:
    found: list[tuple[str, dict[str, Any]]] = []
    try:
        mapped = chain.query_map("Reveals", [round_index])
    except Exception as exc:  # noqa: BLE001
        LOG.warning("cannot read Reveals: %s", exc)
        return found
    for key, value in mapped:
        miner = _api.unwrap(key)
        record = _api.unwrap(value)
        if isinstance(miner, (list, tuple)):
            miner = miner[0] if miner else ""
        if isinstance(record, dict):
            found.append((str(miner), record))
    return found


def verify_canary_if_needed(
    chain: ChainClient,
    keypair: Keypair,
    state: dict[str, Any],
    gradient: list[int],
) -> None:
    canary = chain.query("Canary")
    if not canary:
        return
    voted = chain.query("CanaryVotes", [state["round"], keypair.ss58_address])
    if voted:
        return
    # Honest validators attest an independent recomputed gradient; copying the canary is slashed.
    canary_gradient = flatten_gradient((canary or {}).get("gradient"))
    local_gradient = exact_gradient_sketch(gradient)
    canary_similarity = (
        cosine_similarity_ppm(local_gradient, canary_gradient) if canary_gradient else 0
    )
    if canary_similarity >= SIMILARITY_THRESHOLD_PPM:
        LOG.warning(
            "local gradient matches the canary (%s ppm); refusing verify_canary to avoid a slash",
            canary_similarity,
        )
        return
    LOG.info(
        "canary round %s loss %s -> %s, submitting independent gradient sketch",
        state["round"],
        int((canary or {}).get("loss_before") or 0),
        int((canary or {}).get("loss_after") or 0),
    )
    try:
        chain.submit(
            keypair,
            "verify_canary",
            {"gradient": bounded_vec_param(exact_gradient_sketch(gradient))},
        )
    except Exception as exc:  # noqa: BLE001
        if is_validator_jailed_error(exc):
            raise ValidatorJailedError(VALIDATOR_JAIL_GUIDANCE) from exc
        LOG.warning("verify_canary failed: %s", exc)


def validate_round(
    chain: ChainClient,
    keypair: Keypair,
    profile: HardwareProfile,
    state: dict[str, Any],
) -> None:
    if _api.DASHBOARD is not None:
        _api.DASHBOARD.set_status("Validating")
        _api.DASHBOARD.set_chain(state["round"], state["block"], state.get("difficulty"))
    if _api.INTENSITY is not None:
        _api.INTENSITY.begin_round_work(chain.remaining_blocks(state["block"]))
    reveals = _api.iter_reveals(chain, state["round"])
    local: Optional[TrainResult] = None
    attempted: set[tuple[int, str]] = getattr(validate_round, "_attempted", set())
    validate_round._attempted = attempted  # type: ignore[attr-defined]

    def ensure_local() -> Optional[TrainResult]:
        nonlocal local
        if local is not None:
            return local
        artifact_dir = _api.ARTIFACT_ROOT / f"validate_round_{state['round']}"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        try:
            local = _api.train_round(
                profile,
                state["seed"],
                max(int(state["difficulty"]), 1),
                state["task_tier"],
                artifact_dir,
                model_cid=str(state.get("model_cid") or ""),
                data_cid=str(state.get("data_cid") or ""),
                fallback=bool(state.get("fallback")),
            )
        except RuntimeError as exc:
            LOG.warning("validator cannot train this round: %s", exc)
            return None
        return local

    try:
        trained = ensure_local()
        if trained is not None:
            verify_canary_if_needed(chain, keypair, state, trained.gradient)
        if not reveals:
            return
        apply_jitter = multiple_validators_active(chain)
        round_index = int(state["round"])
        for miner, record in reveals:
            if record.get("verified"):
                continue
            key = (round_index, str(miner))
            if key in attempted:
                continue
            LOG.info("validator checking proof from miner %s", miner)
            trained_local = ensure_local()
            if trained_local is None:
                return
            reported = flatten_gradient(record.get("gradient"))
            similarity = cosine_similarity_ppm(trained_local.gradient, reported)
            loss_before = int(record.get("loss_before") or 0)
            loss_after = int(record.get("loss_after") or 0)
            if loss_after >= loss_before:
                similarity = 0
            LOG.info("cosine similarity = %s ppm (threshold %s)", similarity, SIMILARITY_THRESHOLD_PPM)
            if similarity < SIMILARITY_THRESHOLD_PPM or loss_after >= loss_before:
                LOG.warning(
                    "skipping verify_proof for %s: similarity=%s ppm loss %s -> %s",
                    miner,
                    similarity,
                    loss_before,
                    loss_after,
                )
                attempted.add(key)
                continue
            if apply_jitter:
                delay = _api.proof_verify_jitter_seconds(keypair.ss58_address, str(miner), round_index)
                LOG.debug("verify jitter %.3fs before checking miner %s", delay, miner)
                time.sleep(delay)
            if reveal_is_verified(chain, round_index, str(miner)):
                LOG.info("proof for %s already verified by another validator", miner)
                attempted.add(key)
                continue
            try:
                chain.submit(
                    keypair,
                    "verify_proof",
                    {"miner": miner, "gradient": bounded_vec_param(trained_local.gradient)},
                )
                attempted.add(key)
                ui_accepted("validator accepted proof from %s  similarity=%s ppm", miner, similarity)
                if _api.DASHBOARD is not None:
                    _api.DASHBOARD.note_accepted(round_index, "validator")
            except Exception as exc:  # noqa: BLE001
                if is_validator_jailed_error(exc):
                    raise ValidatorJailedError(VALIDATOR_JAIL_GUIDANCE) from exc
                if reveal_is_verified(chain, round_index, str(miner)):
                    LOG.info("proof for %s already verified by another validator", miner)
                    attempted.add(key)
                else:
                    LOG.warning("verify_proof failed for %s: %s", miner, exc)
    finally:
        if _api.INTENSITY is not None:
            _api.INTENSITY.end_round_work()

def refresh_dashboard_balance(chain: ChainClient, address: str) -> None:
    if _api.DASHBOARD is None or not address:
        return
    try:
        balance = chain.account_balance(address)
        _api.DASHBOARD.set_balance(
            free_planck=int(balance["free"]),
            reserved_planck=int(balance["reserved"]),
            total_planck=int(balance["total"]),
        )
    except Exception as exc:  # noqa: BLE001
        if DEBUG_MODE:
            LOG.debug("balance query failed: %s", exc)


class NetworkPoller:
    """Keep Network Status live while training occupies the main thread."""

    def __init__(
        self,
        url: str,
        dashboard: MinerDashboard,
        interval_s: float = 2.0,
        address: str = "",
    ) -> None:
        self.url = url
        self.dashboard = dashboard
        self.interval_s = interval_s
        self.address = address
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._chain = ChainClient(url)

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="bitai-network-poller", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        substrate = self._chain.substrate
        if substrate is not None:
            try:
                substrate.close()
            except Exception:
                pass
            self._chain.substrate = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                if self._chain.substrate is None:
                    self.dashboard.set_rpc("CONNECTING")
                    self._chain.connect(timeout_s=4.0, quiet=True)
                snap = self._chain.network_snapshot()
                self.dashboard.set_network(
                    rpc_status=str(snap["rpc_status"]),
                    sync_status=str(snap["sync_status"]),
                    peer_count=snap["peer_count"],
                    active_miners=snap["active_miners"],
                    miner_slots=int(snap["miner_slots"]),
                    round_index=int(snap["round"]),
                    block_number=int(snap["block"]),
                    difficulty=int(snap["difficulty"]),
                )
                if self.address:
                    try:
                        balance = self._chain.account_balance(self.address)
                        self.dashboard.set_balance(
                            free_planck=int(balance["free"]),
                            reserved_planck=int(balance["reserved"]),
                            total_planck=int(balance["total"]),
                        )
                    except Exception as exc:  # noqa: BLE001
                        if DEBUG_MODE:
                            LOG.debug("balance poll failed: %s", exc)
            except Exception as exc:  # noqa: BLE001
                self.dashboard.set_rpc("OFFLINE")
                if DEBUG_MODE:
                    LOG.debug("network poll failed: %s", exc)
                substrate = self._chain.substrate
                if substrate is not None:
                    try:
                        substrate.close()
                    except Exception:
                        pass
                    self._chain.substrate = None
            self._stop.wait(self.interval_s)


def install_shutdown_signals() -> None:
    def _handle_stop(signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    for signum in (getattr(signal, "SIGINT", None), getattr(signal, "SIGTERM", None), getattr(signal, "SIGBREAK", None)):
        if signum is None:
            continue
        try:
            signal.signal(signum, _handle_stop)
        except Exception:
            pass


def graceful_unregister_validator(
    chain: Optional[ChainClient],
    keypair: Optional[Keypair],
    role: str,
    *,
    timeout_s: float = SHUTDOWN_UNREGISTER_TIMEOUT_S,
) -> bool:
    """Best-effort unregister_validator bounded by timeout_s so shutdown never hangs."""
    if chain is None or keypair is None:
        return False
    if role not in ("validator", "both"):
        return False
    if _VALIDATOR_UNREGISTER_DONE.is_set():
        return True

    outcome: dict[str, Any] = {"ok": False, "skipped": False, "error": None}

    def _worker() -> None:
        try:
            info = validator_info(chain, keypair.ss58_address)
            if info is None:
                outcome["skipped"] = True
                outcome["ok"] = True
                return
            LOG.info("shutdown: submitting unregister_validator for %s", keypair.ss58_address)
            chain.submit(keypair, "unregister_validator", {})
            LOG.info("shutdown: unregister_validator included; validator will not be marked offline")
            outcome["ok"] = True
        except Exception as exc:  # noqa: BLE001
            outcome["error"] = exc

    worker = threading.Thread(target=_worker, name="bitai-unregister-validator", daemon=True)
    worker.start()
    worker.join(timeout=max(0.1, float(timeout_s)))
    if worker.is_alive():
        LOG.warning(
            "unregister_validator timed out after %.0fs; exiting without waiting for RPC",
            timeout_s,
        )
        _VALIDATOR_UNREGISTER_DONE.set()
        return False
    if outcome["ok"]:
        _VALIDATOR_UNREGISTER_DONE.set()
        if outcome["skipped"]:
            LOG.info("shutdown: no Validators record to unregister")
        return True
    LOG.warning("shutdown: unregister_validator failed: %s", outcome["error"])
    _VALIDATOR_UNREGISTER_DONE.set()
    return False


def poll_accepted_rounds(chain: ChainClient, keypair: Keypair, current_round: int, role: str) -> None:
    if _api.DASHBOARD is None or role == "validator":
        return
    start = max(0, int(current_round) - 8)
    for round_index in range(start, int(current_round) + 1):
        maybe_mark_accepted(chain, keypair, round_index, "miner" if role == "miner" else "both")
