#!/usr/bin/env python3
"""bitAI miner and validator CLI.

Connects to the public mainnet RPC by default, or to a local bitAI node when
--url is set, trains for the active PoUW round, and submits Commit-Reveal proofs.
"""

from __future__ import annotations

import argparse
import atexit
import gc
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import requests
import torch
from substrateinterface import Keypair, KeypairType, SubstrateInterface
from substrateinterface.exceptions import SubstrateRequestException

# Re-export the public miner surface so existing tests and launchers keep working.
from bitai_miner import chain as _chain
from bitai_miner import constants as _constants
from bitai_miner import hardware as _hardware
from bitai_miner import ipfs as _ipfs
from bitai_miner import producer as _producer
from bitai_miner import rounds as _rounds
from bitai_miner import scale as _scale
from bitai_miner import training as _training
from bitai_miner import ui as _ui
from bitai_miner import wallet as _wallet

_REEXPORT_MODULES = (
    _constants,
    _scale,
    _hardware,
    _ui,
    _ipfs,
    _training,
    _chain,
    _wallet,
    _producer,
    _rounds,
)
for _mod in _REEXPORT_MODULES:
    for _name, _value in vars(_mod).items():
        if _name.startswith("__"):
            continue
        globals()[_name] = _value

# Consensus invariant: mixed precision stays disabled for bit-identical sketches.
# use_amp = False
# Shutdown handlers in the runtime loop cover SIGINT / SIGTERM / SIGBREAK.

LOG = logging.getLogger("bitai-miner")
DASHBOARD: Optional["MinerDashboard"] = None
INTENSITY: Optional["IntensityController"] = None
DEBUG_MODE = False


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    reject_suri_cli_flag(argv)
    parser = argparse.ArgumentParser(description="bitAI miner / validator client")
    parser.add_argument(
        "--url",
        "--rpc",
        dest="url",
        default=os.environ.get("BITAI_URL", DEFAULT_URL),
        help="WebSocket RPC endpoint. Defaults to the public mainnet RPC; use ws://127.0.0.1:9944 for a local node",
    )
    parser.add_argument(
        "--role",
        choices=("miner", "validator", "both"),
        default="both",
        help="miner, validator, or both (default: both)",
    )
    parser.add_argument("--max-rounds", type=int, default=0, help="0 = run indefinitely")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--debug", action="store_true", help="Show raw stack traces and extra diagnostics")
    parser.add_argument("--no-dashboard", action="store_true", help="Disable the live Rich dashboard")
    parser.add_argument(
        "--intensity",
        choices=INTENSITY_MODES,
        default=(os.environ.get("BITAI_INTENSITY") or "auto").strip().lower() or "auto",
        help="GPU intensity: light, medium, high, or auto (default: auto). Does not change training math.",
    )
    parser.add_argument(
        "--ensure-wallet",
        action="store_true",
        help="Create or load miner-client/.wallet.env, then exit",
    )
    parser.add_argument(
        "--ensure-ipfs",
        action="store_true",
        help="Install and start a local Kubo IPFS daemon if needed, then exit",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Local development mode: skip public IPFS gateways; baseline rounds use a cached bert-tiny checkpoint and skip the round when it is unavailable",
    )
    parser.add_argument(
        "--unregister-validator",
        action="store_true",
        help="Submit unregister_validator, wait for inclusion, recover the stored ValidatorBond, then exit",
    )
    parser.add_argument(
        "--re-register",
        action="store_true",
        help="Submit unregister_miner then register_miner, wait for inclusion, and exit",
    )
    parser.add_argument(
        "--register-block-producer",
        action="store_true",
        help="Wait for local sync, install session keys, and submit register_block_producer",
    )
    parser.add_argument(
        "--unregister-block-producer",
        action="store_true",
        help="Submit unregister_block_producer, wait for inclusion, then exit",
    )
    parser.add_argument(
        "--withdraw-block-producer-bond",
        action="store_true",
        help="Submit withdraw_block_producer_bond after the two-session cooldown, then exit",
    )
    parser.add_argument(
        "--rotate-keys",
        action="store_true",
        help="Call author_rotateKeys on http://127.0.0.1:9944 after local sync, then exit",
    )
    return parser.parse_args(argv)


def configure_logging(debug: bool, log_level: str) -> None:
    level = logging.DEBUG if debug else getattr(logging, log_level.upper(), logging.INFO)
    LOG.handlers.clear()
    LOG.setLevel(level)
    LOG.propagate = False
    logging.getLogger("substrateinterface").setLevel(logging.DEBUG if debug else logging.WARNING)
    if debug:
        logging.basicConfig(
            level=logging.DEBUG,
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
            force=True,
        )
        LOG.propagate = True
        return
    handler = DashboardLogHandler()
    handler.setLevel(level)
    LOG.addHandler(handler)

def main(argv: Optional[list[str]] = None) -> int:
    global DASHBOARD, DEBUG_MODE, INTENSITY
    args = parse_args(argv)
    if args.ensure_wallet:
        return ensure_wallet_cli()
    apply_wallet_env_overrides()
    if args.ensure_ipfs:
        configure_logging(bool(args.debug), args.log_level)
        if args.dev:
            os.environ["BITAI_DEV"] = "1"
        ready = ensure_local_ipfs_daemon()
        if ready:
            LOG.info("IPFS publishing is ready at %s", ipfs_api_url())
            return 0
        LOG.warning("IPFS daemon is not ready; trained models may fall back to content-hash CIDs")
        return 1
    if args.dev:
        os.environ["BITAI_DEV"] = "1"
    DEBUG_MODE = bool(args.debug or args.log_level.upper() == "DEBUG" or os.environ.get("BITAI_DEBUG") == "1")

    try:
        suri = resolve_suri(None)
        keypair = load_keypair(suri)
    except Exception as exc:  # noqa: BLE001
        configure_logging(DEBUG_MODE, "DEBUG" if DEBUG_MODE else args.log_level)
        if DEBUG_MODE:
            LOG.exception("startup failed: %s", exc)
        else:
            LOG.error("startup failed: %s", exc)
        return 1

    configure_logging(DEBUG_MODE, "DEBUG" if DEBUG_MODE else args.log_level)

    if args.unregister_validator:
        chain = ChainClient(args.url)
        try:
            chain.connect()
            LOG.info("submitting unregister_validator for %s", keypair.ss58_address)
            chain.submit(keypair, "unregister_validator", {})
            LOG.info("unregister_validator included; stored ValidatorBond recovered")
            return 0
        except Exception as exc:  # noqa: BLE001
            LOG.error("unregister_validator failed: %s", exc)
            return 1

    if args.rotate_keys:
        chain = ChainClient(args.url)
        try:
            chain.connect()
            rotate_keys_cli(chain)
            return 0
        except Exception as exc:  # noqa: BLE001
            LOG.error("rotate-keys failed: %s", exc)
            return 1

    if args.unregister_block_producer:
        chain = ChainClient(args.url)
        try:
            chain.connect()
            unregister_block_producer_cli(chain, keypair)
            return 0
        except Exception as exc:  # noqa: BLE001
            LOG.error("unregister_block_producer failed: %s", exc)
            return 1

    if args.withdraw_block_producer_bond:
        chain = ChainClient(args.url)
        try:
            chain.connect()
            withdraw_block_producer_bond_cli(chain, keypair)
            return 0
        except Exception as exc:  # noqa: BLE001
            LOG.error("withdraw_block_producer_bond failed: %s", exc)
            return 1

    if args.re_register:
        chain = ChainClient(args.url)
        try:
            chain.connect()
            profile = detect_hardware()
            boot_state = chain.round_state()
            LOG.info("re-registering miner %s as %s", keypair.ss58_address, profile.tier)
            reregister_miner(
                chain,
                keypair,
                profile.tier,
                bool(boot_state.get("bond_required")),
            )
            LOG.info("re-register complete; miner is active in Miners")
            return 0
        except Exception as exc:  # noqa: BLE001
            LOG.error("re-register failed: %s", exc)
            return 1

    install_shutdown_signals()
    _VALIDATOR_UNREGISTER_DONE.clear()

    profile = detect_hardware()
    gpu = GpuMonitor(profile)
    dashboard = MinerDashboard(profile, gpu)
    if args.no_dashboard:
        dashboard.enabled = False
    DASHBOARD = dashboard
    intensity = IntensityController(mode=args.intensity, gpu=gpu)
    hotkeys = IntensityHotkeys(intensity)
    INTENSITY = intensity
    intensity.start()
    hotkeys.start()
    atexit.register(hotkeys.stop)
    atexit.register(intensity.stop)

    poller: Optional[NetworkPoller] = None
    dashboard.set_identity(keypair.ss58_address, args.role, args.url)
    dashboard.start()
    if dashboard.enabled:
        poller = NetworkPoller(args.url, dashboard, address=keypair.ss58_address)
        poller.start()
    if ipfs_auto_bootstrap_enabled():
        if ensure_local_ipfs_daemon():
            LOG.info("IPFS publishing ready at %s", ipfs_api_url())
        else:
            LOG.warning("local IPFS daemon is not ready; Pinata remains available when PINATA_JWT is set")
    LOG.info("device %s  backend %s  %s", profile.device_name, profile.backend, tier_label(profile.tier))
    if DEBUG_MODE:
        LOG.info(
            "micro_batch=%s accum=%s mixed_precision=%s",
            profile.micro_batch,
            profile.accum_steps,
            profile.mixed_precision,
        )
        for note in profile.notes:
            LOG.info("hardware: %s", note)
    LOG.info("account %s  role=%s", keypair.ss58_address, dashboard.role)
    LOG.info("GPU intensity %s", intensity.dashboard_label())

    chain = ChainClient(args.url)
    role = args.role
    try:
        chain.connect()
        ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)

        try:
            boot_state = chain.round_state()
            role = apply_startup_jail_policy(chain, keypair, role)
            if role != args.role:
                dashboard.set_identity(keypair.ss58_address, role, args.url)
            if role == "both":
                LOG.info("startup --role both: register miner first, then validator")
            ensure_registered_roles(
                chain,
                keypair,
                role,
                profile.tier,
                bool(boot_state["bond_required"]),
            )
        except ValidatorJailedError:
            log_jailed_validator_guidance(args.role)
            if args.role == "validator":
                return 0
            role = "miner"
            dashboard.set_identity(keypair.ss58_address, role, args.url)
        except Exception as exc:  # noqa: BLE001
            if is_validator_jailed_error(exc):
                log_jailed_validator_guidance(args.role)
                if args.role == "validator":
                    return 0
                role = "miner"
                dashboard.set_identity(keypair.ss58_address, role, args.url)
            else:
                LOG.error("startup registration incomplete: %s", exc)
                LOG.error(
                    "register_miner receipt is_success=False error_message=%s",
                    exc,
                )

        if args.register_block_producer:
            try:
                register_block_producer_cli(chain, keypair)
            except Exception as exc:  # noqa: BLE001
                LOG.error("register_block_producer failed: %s", exc)
                return 1

        completed_rounds = 0
        last_seen_round = -1
        acted_round = -1
        not_miner_attempts = 0
        while True:
            try:
                state = chain.round_state()
                dashboard.set_rpc("ONLINE")
                dashboard.set_chain(state["round"], state["block"], state["difficulty"])
                refresh_dashboard_balance(chain, keypair.ss58_address)
                try:
                    snap = chain.network_snapshot()
                    dashboard.set_network(
                        rpc_status="ONLINE",
                        sync_status=str(snap["sync_status"]),
                        peer_count=snap["peer_count"],
                        active_miners=snap["active_miners"],
                        miner_slots=int(snap["miner_slots"]),
                        round_index=int(snap["round"]),
                        block_number=int(snap["block"]),
                        difficulty=int(snap["difficulty"]),
                    )
                except Exception as exc:  # noqa: BLE001
                    if DEBUG_MODE:
                        LOG.debug("network snapshot failed: %s", exc)
                if state["round"] != last_seen_round:
                    LOG.info(
                        "active round %s  block %s  difficulty %s",
                        state["round"],
                        state["block"],
                        state["difficulty"],
                    )
                    last_seen_round = state["round"]
                    poll_accepted_rounds(chain, keypair, state["round"], role)

                if role == "both":
                    dashboard.set_status("Mining")
                    ensure_registered_miner(chain, keypair, profile.tier, state["bond_required"])
                    if not miner_record_present(chain.miner_info(keypair.ss58_address)):
                        raise RuntimeError(
                            "register_miner is not included yet; refusing validator-only registration"
                        )
                    try:
                        ensure_registered_validator(chain, keypair, state["bond_required"])
                    except ValidatorJailedError:
                        log_jailed_validator_guidance("both")
                        role = "miner"
                        dashboard.set_identity(keypair.ss58_address, role, args.url)
                    if not already_revealed(chain, state["round"], keypair.ss58_address):
                        mine_one_round(chain, keypair, profile, state)
                    else:
                        maybe_mark_accepted(chain, keypair, state["round"], "miner")
                    if role == "both":
                        try:
                            validate_round(chain, keypair, profile, chain.round_state())
                        except ValidatorJailedError:
                            log_jailed_validator_guidance("both")
                            role = "miner"
                            dashboard.set_identity(keypair.ss58_address, role, args.url)
                elif role == "miner":
                    dashboard.set_status("Mining")
                    ensure_registered_miner(chain, keypair, profile.tier, state["bond_required"])
                    if not already_revealed(chain, state["round"], keypair.ss58_address):
                        mine_one_round(chain, keypair, profile, state)
                    else:
                        maybe_mark_accepted(chain, keypair, state["round"], "miner")
                elif role == "validator":
                    try:
                        ensure_registered_validator(chain, keypair, state["bond_required"])
                        validate_round(chain, keypair, profile, chain.round_state())
                    except ValidatorJailedError:
                        log_jailed_validator_guidance("validator")
                        return 0

                if state["round"] != acted_round:
                    acted_round = state["round"]
                    completed_rounds += 1
                    if args.max_rounds and completed_rounds >= args.max_rounds:
                        LOG.info("reached --max-rounds=%s", args.max_rounds)
                        return 0

                not_miner_attempts = 0
                dashboard.set_status("Idle")
                time.sleep(6)
            except KeyboardInterrupt:
                LOG.info("miner stopped")
                return 0
            except ValidatorJailedError:
                log_jailed_validator_guidance(role)
                if role == "validator" or args.role == "validator":
                    return 0
                role = "miner"
                dashboard.set_identity(keypair.ss58_address, role, args.url)
                continue
            except Exception as exc:  # noqa: BLE001
                dashboard.set_rpc("OFFLINE")
                dashboard.set_status("Error")
                if is_not_miner_error(exc):
                    delay = not_miner_backoff_seconds(not_miner_attempts)
                    not_miner_attempts += 1
                    LOG.warning(
                        "NotMiner from chain; backing off %.0fs instead of retrying immediately (%s)",
                        delay,
                        exc,
                    )
                    time.sleep(delay)
                    continue
                if DEBUG_MODE:
                    LOG.exception("error in loop: %s", exc)
                else:
                    LOG.warning("error in loop: %s", exc)
                time.sleep(4)
                if is_transport_error(exc):
                    try:
                        chain.reconnect(timeout_s=30)
                    except Exception as reconnect_exc:  # noqa: BLE001
                        LOG.warning("RPC reconnect failed: %s", reconnect_exc)
    except KeyboardInterrupt:
        LOG.info("miner stopped")
        return 0
    except Exception as exc:  # noqa: BLE001
        if DEBUG_MODE:
            LOG.exception("startup failed: %s", exc)
        else:
            LOG.error("startup failed: %s", exc)
        return 1
    finally:
        try:
            graceful_unregister_validator(chain, keypair, args.role)
        except Exception as exc:  # noqa: BLE001
            LOG.warning("shutdown unregister_validator failed: %s", exc)
        if poller is not None:
            poller.stop()
        try:
            hotkeys.stop()
        except Exception:
            pass
        try:
            intensity.stop()
        except Exception:
            pass
        dashboard.stop()
        gpu.close()
        DASHBOARD = None
        INTENSITY = None


if __name__ == "__main__":
    sys.exit(main())
