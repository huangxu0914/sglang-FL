"""
FlagCX multi-GPU integration test for sglang.

Verifies that FlagCXCommunicator correctly performs collective operations
(all_reduce, all_gather, reduce_scatter, broadcast, send/recv) using the
real FlagCX library on multi-GPU hardware (tested on H100).

Requirements:
  - FLAGCX_PATH env var pointing to a valid FlagCX installation directory
    (must contain build/lib/libflagcx.so and plugin/interservice/flagcx_wrapper.py)
  - >= 2 CUDA GPUs
  - SGLANG_USE_FLAGCX is not set to "0"

Run via pytest (spawns worker subprocesses internally):
    pytest test/registered/test_flagcx_communicator.py -v -s

Run via torchrun (one process per rank, prints per-rank output):
    torchrun --nproc_per_node=2 test/registered/test_flagcx_communicator.py
"""

import os
import sys
import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.distributed.device_communicators.flagcx import is_flagcx_available

# Number of GPUs / ranks to use for all tests.
NUM_GPUS = 2


# ---------------------------------------------------------------------------
# Per-process setup / teardown helpers
# ---------------------------------------------------------------------------

def _setup(rank: int, world_size: int, store_path: str):
    """Initialize a gloo process group and set the CUDA device.

    We use gloo (not NCCL) because FlagCXCommunicator requires a non-NCCL
    group for its internal unique_id broadcast — exactly as parallel_state.py
    does when it passes self.cpu_group.

    Returns: (device, cpu_group)
    """
    store = dist.FileStore(store_path, world_size)
    dist.init_process_group(
        backend="gloo",
        store=store,
        rank=rank,
        world_size=world_size,
    )
    device = torch.device(f"cuda:{rank % torch.cuda.device_count()}")
    torch.cuda.set_device(device)
    cpu_group = dist.new_group(ranks=list(range(world_size)), backend="gloo")
    return device, cpu_group


def _make_comm(rank: int, world_size: int, store_path: str):
    """Set up the process group and construct a FlagCXCommunicator."""
    device, cpu_group = _setup(rank, world_size, store_path)
    from sglang.srt.distributed.device_communicators.flagcx_communicator import (
        FlagCXCommunicator,
    )
    comm = FlagCXCommunicator(group=cpu_group, device=device)
    return comm, device


def _teardown():
    dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Worker functions — each runs inside a spawned subprocess
# ---------------------------------------------------------------------------

def _w_init(rank: int, world_size: int, store_path: str):
    """Verify that the communicator initialises and is not disabled."""
    comm, device = _make_comm(rank, world_size, store_path)
    assert not comm.disabled, (
        f"[rank {rank}] FlagCXCommunicator.disabled is True — "
        "check FLAGCX_PATH and libflagcx.so"
    )
    print(f"[rank {rank}/{world_size}] init OK  device={device}", flush=True)
    _teardown()


def _w_all_reduce(rank: int, world_size: int, store_path: str):
    """Each rank contributes (rank+1); result must equal sum(1..world_size)."""
    comm, device = _make_comm(rank, world_size, store_path)
    inp = torch.full((4096,), float(rank + 1), dtype=torch.float32, device=device)
    out = comm.all_reduce(inp.clone())
    torch.cuda.synchronize(device)
    expected = float(sum(range(1, world_size + 1)))
    assert torch.allclose(out, torch.full_like(out, expected)), (
        f"[rank {rank}] all_reduce: got {out[0].item():.4f}, expected {expected:.4f}"
    )
    print(f"[rank {rank}/{world_size}] all_reduce OK  "
          f"got={out[0].item():.1f} expected={expected:.1f}", flush=True)
    _teardown()


def _w_all_gather(rank: int, world_size: int, store_path: str):
    """Each rank contributes a chunk of (rank,); gathered result must be [0,0,...,1,1,...,...]."""
    comm, device = _make_comm(rank, world_size, store_path)
    chunk = torch.full((64,), float(rank), dtype=torch.float32, device=device)
    out = comm.all_gather(chunk, dim=0)
    torch.cuda.synchronize(device)
    expected = torch.cat(
        [torch.full((64,), float(r)) for r in range(world_size)]
    ).to(device)
    assert out.shape == expected.shape, (
        f"[rank {rank}] all_gather shape: {out.shape} != {expected.shape}"
    )
    assert torch.allclose(out, expected), (
        f"[rank {rank}] all_gather value mismatch"
    )
    print(f"[rank {rank}/{world_size}] all_gather OK  out.shape={out.shape}", flush=True)
    _teardown()


def _w_reduce_scatter(rank: int, world_size: int, store_path: str):
    """Input is all-ones; after reduce-sum each element == world_size, scattered to 1/world_size slices."""
    comm, device = _make_comm(rank, world_size, store_path)
    inp = torch.ones(world_size * 64, dtype=torch.float32, device=device)
    out = comm.reduce_scatter(inp, dim=0)
    torch.cuda.synchronize(device)
    assert out.shape == torch.Size([64]), (
        f"[rank {rank}] reduce_scatter shape: {out.shape}"
    )
    expected = float(world_size)
    assert torch.allclose(out, torch.full_like(out, expected)), (
        f"[rank {rank}] reduce_scatter: got {out[0].item():.4f}, expected {expected:.4f}"
    )
    print(f"[rank {rank}/{world_size}] reduce_scatter OK  "
          f"got={out[0].item():.1f} expected={expected:.1f}", flush=True)
    _teardown()


def _w_broadcast(rank: int, world_size: int, store_path: str):
    """Rank 0 sends 99.0; all ranks must receive 99.0."""
    comm, device = _make_comm(rank, world_size, store_path)
    tensor = (
        torch.full((256,), 99.0, dtype=torch.float32, device=device)
        if rank == 0
        else torch.zeros(256, dtype=torch.float32, device=device)
    )
    out = comm.broadcast(tensor, src=0)
    torch.cuda.synchronize(device)
    assert torch.allclose(out, torch.full_like(out, 99.0)), (
        f"[rank {rank}] broadcast: got {out[0].item():.4f}, expected 99.0"
    )
    print(f"[rank {rank}/{world_size}] broadcast OK  out[0]={out[0].item():.1f}", flush=True)
    _teardown()


def _w_send_recv(rank: int, world_size: int, store_path: str):
    """Rank 0 sends a tensor of 7.0 to rank 1; rank 1 must receive exactly 7.0."""
    comm, device = _make_comm(rank, world_size, store_path)
    if rank == 0:
        t = torch.full((128,), 7.0, dtype=torch.float32, device=device)
        comm.send(t, dst=1)
        print(f"[rank 0/{world_size}] send OK", flush=True)
    else:
        t = comm.recv(
            size=torch.Size([128]),
            dtype=torch.float32,
            src=0,
            device=device,
        )
        torch.cuda.synchronize(device)
        assert torch.allclose(t, torch.full_like(t, 7.0)), (
            f"[rank {rank}] recv: got {t[0].item():.4f}, expected 7.0"
        )
        print(f"[rank {rank}/{world_size}] recv OK  t[0]={t[0].item():.1f}", flush=True)
    _teardown()


# ---------------------------------------------------------------------------
# Runner — spawns worker processes and propagates exceptions
# ---------------------------------------------------------------------------

def _run(worker_fn, nprocs: int = NUM_GPUS):
    """Run worker_fn in nprocs subprocesses.  Any assertion in a worker is re-raised here."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store_path = os.path.join(tmpdir, "flagcx_dist_store")
        mp.spawn(
            worker_fn,
            args=(nprocs, store_path),
            nprocs=nprocs,
            join=True,
        )


# ---------------------------------------------------------------------------
# pytest test class
# ---------------------------------------------------------------------------

_SKIP_NO_FLAGCX = unittest.skipUnless(
    is_flagcx_available(),
    "FLAGCX_PATH not set or build/lib/libflagcx.so not found — set FLAGCX_PATH",
)
_SKIP_NO_GPU = unittest.skipUnless(
    torch.cuda.device_count() >= NUM_GPUS,
    f"Need >= {NUM_GPUS} CUDA GPUs (found {torch.cuda.device_count()})",
)


@_SKIP_NO_FLAGCX
@_SKIP_NO_GPU
class TestFlagCXCommunicatorIntegration(unittest.TestCase):
    """Multi-GPU functional tests for FlagCXCommunicator using the real FlagCX library."""

    def test_01_communicator_init(self):
        """FlagCXCommunicator initialises successfully and disabled=False."""
        _run(_w_init)

    def test_02_all_reduce(self):
        """all_reduce: element-wise sum is correct across all ranks."""
        _run(_w_all_reduce)

    def test_03_all_gather(self):
        """all_gather: per-rank tensors are concatenated in rank order."""
        _run(_w_all_gather)

    def test_04_reduce_scatter(self):
        """reduce_scatter: input is summed then evenly scattered across ranks."""
        _run(_w_reduce_scatter)

    def test_05_broadcast(self):
        """broadcast: rank-0 data is correctly received by all other ranks."""
        _run(_w_broadcast)

    def test_06_send_recv(self):
        """send/recv: rank 0 → rank 1 point-to-point transfer is correct."""
        _run(_w_send_recv)


# ---------------------------------------------------------------------------
# torchrun entry point
# ---------------------------------------------------------------------------
# torchrun --nproc_per_node=2 test/registered/test_flagcx_communicator.py

if __name__ == "__main__":
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    print(f"[rank {rank}/{world_size}] FLAGCX available: {is_flagcx_available()}")
    if not is_flagcx_available():
        print("Set FLAGCX_PATH to the FlagCX install root.", file=sys.stderr)
        sys.exit(1)

    dist.init_process_group(backend="gloo")
    device = torch.device(f"cuda:{rank % torch.cuda.device_count()}")
    torch.cuda.set_device(device)
    cpu_group = dist.new_group(ranks=list(range(world_size)), backend="gloo")

    from sglang.srt.distributed.device_communicators.flagcx_communicator import (
        FlagCXCommunicator,
    )

    comm = FlagCXCommunicator(group=cpu_group, device=device)
    print(f"[rank {rank}/{world_size}] comm.disabled={comm.disabled}  device={device}")

    if not comm.disabled:
        results = {}

        # all_reduce
        inp = torch.full((4096,), float(rank + 1), dtype=torch.float32, device=device)
        out = comm.all_reduce(inp.clone())
        torch.cuda.synchronize()
        expected = float(sum(range(1, world_size + 1)))
        ok = torch.allclose(out, torch.full_like(out, expected))
        results["all_reduce"] = "PASSED" if ok else f"FAILED (got {out[0].item():.4f})"

        # broadcast
        tensor = (
            torch.full((256,), 99.0, dtype=torch.float32, device=device)
            if rank == 0
            else torch.zeros(256, dtype=torch.float32, device=device)
        )
        out_bc = comm.broadcast(tensor, src=0)
        torch.cuda.synchronize()
        ok_bc = torch.allclose(out_bc, torch.full_like(out_bc, 99.0))
        results["broadcast"] = "PASSED" if ok_bc else f"FAILED (got {out_bc[0].item():.4f})"

        for name, status in results.items():
            print(f"[rank {rank}] {name}: {status}")

    dist.destroy_process_group()
