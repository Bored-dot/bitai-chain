#!/usr/bin/env python3
"""Prepare a bitAI training job from local `.safetensors` or `.parquet` files.

Public jobs copy the model and dataset unchanged. Private jobs (`--private`)
generate a submitter X25519 keypair, save it locally, and embed
`bitai_encrypt_to` in the model `__metadata__` without changing tensor weights.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MINER_CLIENT = ROOT / "miner-client"
if str(MINER_CLIENT) not in sys.path:
    sys.path.insert(0, str(MINER_CLIENT))

import miner  # noqa: E402


def _copy_safetensors(src: Path, dest: Path) -> None:
    miner.assert_safe_model_path(src, must_exist=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    miner.atomic_write_bytes(dest, src.read_bytes())
    miner.assert_safe_model_path(dest, must_exist=True)


def _copy_dataset(src: Path, out_dir: Path) -> Path:
    source = Path(src)
    suffix = source.suffix.lower()
    if suffix == ".parquet":
        miner.assert_safe_dataset_path(source, must_exist=True)
        payload = source.read_bytes()
        miner.assert_safe_dataset_bytes(payload, name=source.name)
        dest = Path(out_dir) / "data.parquet"
        dest.parent.mkdir(parents=True, exist_ok=True)
        miner.atomic_write_bytes(dest, payload)
        miner.assert_safe_dataset_path(dest, must_exist=True)
        return dest
    dest = Path(out_dir) / "data.safetensors"
    _copy_safetensors(source, dest)
    miner.assert_safe_dataset_path(dest, must_exist=True)
    return dest


def prepare_job(
    *,
    model: Path,
    data: Path,
    out_dir: Path,
    private: bool = False,
    pubkey: str = "",
    key_out: Path | None = None,
) -> dict[str, str]:
    """Write a clean job directory and optionally enable submitter-only encryption."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dest = out_dir / "model.safetensors"
    data_dest = _copy_dataset(Path(data), out_dir)

    result = {
        "model": str(model_dest),
        "data": str(data_dest),
        "private": "1" if private else "0",
        "public_key": "",
        "private_key_path": "",
    }

    if not private:
        _copy_safetensors(Path(model), model_dest)
        return result

    miner.assert_safe_model_path(Path(model), must_exist=True)
    if pubkey:
        public_hex = miner.normalize_x25519_key_hex(pubkey)
        if public_hex is None:
            raise ValueError("--pubkey must be a 64-character hex X25519 public key")
        private_hex = ""
        key_path = None
    else:
        private_hex, public_hex = miner.generate_submitter_x25519_keypair()
        key_path = Path(key_out) if key_out is not None else (out_dir / "submitter_x25519.key")
        key_path.parent.mkdir(parents=True, exist_ok=True)
        key_path.write_text(private_hex + "\n", encoding="utf-8")
        try:
            key_path.chmod(0o600)
        except OSError:
            pass
        pub_path = key_path.with_suffix(".pub")
        pub_path.write_text(public_hex + "\n", encoding="utf-8")
        result["private_key_path"] = str(key_path)

    rewritten = miner.inject_bitai_encrypt_to(Path(model).read_bytes(), public_hex)
    miner.atomic_write_bytes(model_dest, rewritten)
    miner.assert_safe_model_path(model_dest, must_exist=True)
    loaded = miner.read_bitai_encrypt_to(model_dest.read_bytes())
    if loaded != public_hex:
        raise RuntimeError("failed to embed bitai_encrypt_to in model.safetensors metadata")
    result["public_key"] = public_hex
    meta_path = out_dir / "job.json"
    meta_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare a bitAI model + dataset job")
    parser.add_argument("--model", required=True, help="Input model .safetensors path")
    parser.add_argument(
        "--data",
        required=True,
        help="Input dataset .safetensors or .parquet path",
    )
    parser.add_argument("--out-dir", default=".", help="Directory for prepared job files")
    parser.add_argument(
        "--private",
        action="store_true",
        help="Generate a submitter X25519 keypair and embed bitai_encrypt_to",
    )
    parser.add_argument(
        "--pubkey",
        default="",
        help="Reuse an existing 64-char hex X25519 public key instead of generating one",
    )
    parser.add_argument(
        "--key-out",
        default="",
        help="Where to write the generated X25519 private key (default: <out-dir>/submitter_x25519.key)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.pubkey and not args.private:
        raise SystemExit("--pubkey requires --private")
    result = prepare_job(
        model=Path(args.model),
        data=Path(args.data),
        out_dir=Path(args.out_dir),
        private=bool(args.private),
        pubkey=str(args.pubkey or ""),
        key_out=Path(args.key_out) if args.key_out else None,
    )
    print(f"prepared model: {result['model']}")
    print(f"prepared dataset: {result['data']}")
    if result["private"] == "1":
        print(f"submitter X25519 public key: {result['public_key']}")
        if result["private_key_path"]:
            print(f"submitter X25519 private key saved to: {result['private_key_path']}")
            print("Keep the private key offline. Miners encrypt trained outputs to the public key.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
