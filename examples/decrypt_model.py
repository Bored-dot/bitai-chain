#!/usr/bin/env python3
"""Decrypt a submitter-only bitAI trained model (`BITAIENC` + X25519 SealedBox)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
MINER_CLIENT = ROOT / "miner-client"
if str(MINER_CLIENT) not in sys.path:
    sys.path.insert(0, str(MINER_CLIENT))

import miner  # noqa: E402


def load_encrypted_payload(*, cid: str = "", file: str = "") -> bytes:
    if bool(cid) == bool(file):
        raise ValueError("provide exactly one of --cid or --file")
    if file:
        path = Path(file)
        if not path.is_file():
            raise FileNotFoundError(f"encrypted model not found: {path}")
        return path.read_bytes()
    return miner.fetch_ipfs_bytes(cid, allow_encrypted=True)


def decrypt_to_file(payload: bytes, private_hex: str, out_path: Path) -> Path:
    if not miner.is_encrypted_model_bytes(payload):
        raise ValueError("encrypted model is missing the BITAIENC header")
    plaintext = miner.decrypt_safetensors_for_submitter(payload, private_hex)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    miner.atomic_write_bytes(out_path, plaintext)
    tensors = load_file(str(out_path), device="cpu")
    if not tensors:
        raise RuntimeError("decrypted file loaded with safetensors but contained no tensors")
    miner.assert_parsed_safetensors_bytes(plaintext, name=out_path.name)
    return out_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Decrypt a BITAIENC trained model")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cid", default="", help="IPFS CID of the encrypted artifact")
    source.add_argument("--file", default="", help="Local .bitai.enc artifact path")
    parser.add_argument("--key", required=True, help="Submitter X25519 private key as 64 hex characters")
    parser.add_argument(
        "--out",
        default="decrypted-model.safetensors",
        help="Output .safetensors path (default: decrypted-model.safetensors)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = load_encrypted_payload(cid=str(args.cid or ""), file=str(args.file or ""))
    out_path = decrypt_to_file(payload, str(args.key), Path(args.out))
    print(f"decrypted model written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
