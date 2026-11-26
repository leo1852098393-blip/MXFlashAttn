"""Driver for the bulk shared-memory copy probe #2 (destination patterns).

usage:
    python run_bsm_probe2.py [grid]

The kernel copies a distinct 16 byte chunk into shared memory with the bulk
copy and then reads the chunk back.  A lane that reads back the wrong bytes
means the bulk copy did not deliver what it was asked to deliver.

Patterns:
    0 CONTIG   lane L writes byte 16 * L          (probe #1's pattern)
    1 ROWPAD   lane L writes row L/16, column L%16  (the v6 pattern)
    2 ALIGNED  the same with a 128-byte aligned row stride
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
PATTERNS = {0: "CONTIG", 1: "ROWPAD", 2: "ALIGNED"}

print("grid=%d" % GRID)
print("%-8s %-6s %-10s %-10s %s" % ("pattern", "warps", "bad_lanes", "total", "verdict"))
for pattern in (0, 1, 2):
    for warps in (1, 2, 3):
        g = torch.arange(GRID * warps * 64 * 4, dtype=torch.int32, device="cuda")
        g.copy_(torch.arange(g.numel(), dtype=torch.int32, device="cuda"))
        out = torch.zeros(64 * warps, dtype=torch.int32, device="cuda")
        stream = torch.cuda.current_stream().cuda_stream
        probe.pattern(g.data_ptr(), out.data_ptr(), pattern, warps, GRID, stream)
        torch.cuda.synchronize()
        bad = int(out.sum())
        total = out.numel()
        print("%-8s %-6d %-10d %-10d %s"
              % (PATTERNS[pattern], warps, bad, total,
                 "OK" if bad == 0 else "WRONG DATA"))

# ---- the mixed predicate -------------------------------------------------
g = torch.arange(64 * 4, dtype=torch.int32, device="cuda")
g.copy_(torch.arange(g.numel(), dtype=torch.int32, device="cuda"))
out = torch.zeros(256, dtype=torch.int32, device="cuda")
stream = torch.cuda.current_stream().cuda_stream
probe.mixed(g.data_ptr(), out.data_ptr(), 64, stream)
torch.cuda.synchronize()
host = out.cpu().tolist()
src = g.cpu().tolist()
true_ok = 0
false_zero = 0
false_untouched = 0
false_other = 0
for lane in range(64):
    got = host[lane * 4:lane * 4 + 4]
    exp = src[lane * 4:lane * 4 + 4]
    if lane < 32:
        true_ok += 1 if got == exp else 0
    elif got == [0, 0, 0, 0]:
        false_zero += 1
    elif got == [0xDEADBEEF] * 4:
        false_untouched += 1
    else:
        false_other += 1
print("\nmixed predicate (lanes 0..31 true, 32..63 false)")
print("  true lanes with correct data : %d / 32" % true_ok)
print("  false lanes zeroed            : %d / 32" % false_zero)
print("  false lanes untouched         : %d / 32" % false_untouched)
print("  false lanes with other data   : %d / 32" % false_other)
