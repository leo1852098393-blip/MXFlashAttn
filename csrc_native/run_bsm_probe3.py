"""Driver for the bulk shared-memory copy probe #3 (where does the data land?).

usage:
    python run_bsm_probe3.py [grid]

Every lane copies a distinct 16 byte pattern into shared memory with the bulk
copy and the whole shared buffer is dumped back.  The driver reports, for
every lane, the byte offset (relative to the destination of lane 0) where its
pattern was actually found.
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

GRID = int(sys.argv[1]) if len(sys.argv) > 1 else 8
DUMP_BYTES = 4096

g = torch.arange(GRID * 64 * 4, dtype=torch.int32, device="cuda")
g.copy_(torch.arange(g.numel(), dtype=torch.int32, device="cuda"))
dump = torch.zeros(DUMP_BYTES // 4, dtype=torch.int32, device="cuda")
stream = torch.cuda.current_stream().cuda_stream
probe.landing(g.data_ptr(), dump.data_ptr(), GRID, stream)
torch.cuda.synchronize()

host = dump.cpu().tolist()
# the destination of lane 0 is byte 0, so the offsets below are relative to it
base = 0
print("lane  expected_offset  found_offset  delta")
for lane in range(64):
    pat = g[lane * 4:lane * 4 + 4].cpu().tolist()
    found = -1
    for w in range(len(host) - 3):
        if host[w:w + 4] == pat:
            found = w * 4
            break
    expect = (lane // 16) * 288 + (lane % 16) * 16
    print("%-5d %-16d %-13d %d" % (lane, expect, found, found - expect if found >= 0 else -999))
