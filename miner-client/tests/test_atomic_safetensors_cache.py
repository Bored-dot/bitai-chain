"""Concurrent atomic cache writes must not SIGBUS mmap readers of .safetensors."""

from __future__ import annotations

import mmap
import multiprocessing as mp
import os
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import miner  # noqa: E402

CACHE_CID = "bafyAtomicCacheConcurrentWrite01"
ROUNDS = 40


def _payload(seed: int) -> bytes:
    generator = torch.Generator().manual_seed(seed)
    tensors = {
        "weight": torch.randn(32, 16, generator=generator),
        "bias": torch.randn(16, generator=generator),
    }
    path = Path(os.environ.get("TMPDIR", "/tmp")) / f"bitai-atomic-{os.getpid()}-{seed}.safetensors"
    save_file({key: value.contiguous() for key, value in tensors.items()}, str(path))
    data = path.read_bytes()
    try:
        path.unlink()
    except OSError:
        pass
    return data


def _writer_worker(cache_dir: str, cid: str, payload: bytes, rounds: int) -> None:
    os.environ["BITAI_IPFS_CACHE"] = cache_dir
    for _ in range(rounds):
        miner.write_ipfs_cache(cid, payload)


def _reader_worker(cache_dir: str, cid: str, allowed: tuple[bytes, ...], rounds: int) -> None:
    os.environ["BITAI_IPFS_CACHE"] = cache_dir
    path = Path(cache_dir) / f"{cid}.safetensors"
    allowed_set = set(allowed)
    for _ in range(rounds):
        cached = miner.read_ipfs_cache(cid)
        if cached is not None and cached not in allowed_set:
            raise AssertionError("cache read returned a truncated or mixed payload")
        if not path.is_file():
            continue
        with path.open("rb") as handle:
            mapping = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                snapshot = mapping[:]
            finally:
                mapping.close()
        if snapshot not in allowed_set:
            raise AssertionError("mmap reader observed a partial .safetensors rewrite")
        miner.assert_parsed_safetensors_bytes(snapshot, name=f"mmap:{cid}")


def test_atomic_temp_path_includes_pid(tmp_path: Path) -> None:
    dest = tmp_path / "model.safetensors"
    tmp = miner.atomic_temp_path(dest)
    assert tmp.name == f"{dest.name}.{os.getpid()}.tmp"
    assert tmp.parent == dest.parent


def test_write_ipfs_cache_uses_pid_temp_and_os_replace(
    tmp_path: Path, monkeypatch
) -> None:
    cache_dir = tmp_path / "ipfs-cache"
    cache_dir.mkdir()
    monkeypatch.setenv("BITAI_IPFS_CACHE", str(cache_dir))
    payload = _payload(3)
    seen: list[tuple[str, str]] = []
    real_replace = os.replace

    def tracking_replace(src: os.PathLike[str] | str, dst: os.PathLike[str] | str) -> None:
        seen.append((str(src), str(dst)))
        real_replace(src, dst)

    monkeypatch.setattr(miner.os, "replace", tracking_replace)
    miner.write_ipfs_cache(CACHE_CID, payload)

    dest = cache_dir / f"{CACHE_CID}.safetensors"
    assert dest.read_bytes() == payload
    assert seen
    src, replaced = seen[-1]
    assert src.endswith(f"{dest.name}.{os.getpid()}.tmp")
    assert Path(replaced) == dest
    leftovers = list(cache_dir.glob("*.tmp"))
    assert leftovers == []


def test_concurrent_atomic_cache_writes_and_mmap_reads(tmp_path: Path) -> None:
    cache_dir = tmp_path / "ipfs-cache"
    cache_dir.mkdir()
    payload_a = _payload(11)
    payload_b = _payload(29)
    miner_cache = str(cache_dir)
    os.environ["BITAI_IPFS_CACHE"] = miner_cache
    miner.write_ipfs_cache(CACHE_CID, payload_a)

    ctx = mp.get_context("spawn")
    workers = [
        ctx.Process(target=_writer_worker, args=(miner_cache, CACHE_CID, payload_a, ROUNDS)),
        ctx.Process(target=_writer_worker, args=(miner_cache, CACHE_CID, payload_b, ROUNDS)),
        ctx.Process(
            target=_reader_worker,
            args=(miner_cache, CACHE_CID, (payload_a, payload_b), ROUNDS * 2),
        ),
        ctx.Process(
            target=_reader_worker,
            args=(miner_cache, CACHE_CID, (payload_a, payload_b), ROUNDS * 2),
        ),
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=30)
        assert worker.exitcode == 0

    final = miner.read_ipfs_cache(CACHE_CID)
    assert final in {payload_a, payload_b}
    dest = cache_dir / f"{CACHE_CID}.safetensors"
    miner.assert_parsed_safetensors_bytes(dest.read_bytes(), name="final-cache")
    leftovers = [path for path in cache_dir.iterdir() if path.name.endswith(".tmp")]
    assert leftovers == []
