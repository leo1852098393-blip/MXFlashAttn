"""Driver for the bulk shared-memory copy probe #6 (copy path cost).

usage:
    python run_bsm_probe6.py [grid] [iters] [warps]

Compares three ways of getting a 4 KiB KV tile from global memory into shared
memory:

    0 bsm, row major source     four 256 byte requests per instruction
    1 bsm, block major source   sixteen 128 byte requests per instruction
    2 load to register + store  the v4 staging path

The reported bandwidth is the total bytes that moved divided by the wall
clock of the kernel.
"""
import importlib.util
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.join(HERE, "mxbsmprobe.so")

spec = importlib.util.spec_from_file_location("mxbsmprobe", SO)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)

GRID = int(sys.argv[1]) if len(sys.argv) > 1 else 64
ITERS = int(sys.argv[2]) if len(sys.argv) > 2 else 64
WARPS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
TILE_BYTES = 4096

NAMES = {0: "bsm row-major src", 1: "bsm block-major src", 2: "load+store (v4 path)"}

elems = GRID * WARPS * ITERS * TILE_BYTES // 2
g = torch.ones(elems, dtype=torch.float16, device="cuda")
out = torch.zeros(64, dtype=torch.int64, device="cuda")
stream = torch.cuda.current_stream().cuda_stream

total_bytes = GRID * WARPS * ITERS * TILE_BYTES
print("grid=%d warps=%d iters=%d  bytes=%.1f MiB" % (GRID, WARPS, ITERS, total_bytes / 2**20))
print("%-22s %10s %12s %12s" % ("path", "ms", "GB/s", "vs v4"))
base = None
for pattern in (0, 1, 2):
    best = None
    for _ in range(3):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        probe.copybench(g.data_ptr(), out.data_ptr(), pattern, WARPS, ITERS, GRID, stream)
        stop.record()
        torch.cuda.synchronize()
        ms = start.elapsed_time(stop)
        best = ms if best is None else min(best, ms)
    gbs = total_bytes / (best * 1e-3) / 1e9
    if base is None:
        base = gbs
    print("%-22s %10.3f %12.1f %11.2fx" % (NAMES[pattern], best, gbs, gbs / base))
