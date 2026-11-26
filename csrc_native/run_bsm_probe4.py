"""Driver for the bulk shared-memory copy probe #4 (continuity across copies).

usage:
    python run_bsm_probe4.py [grid]

For every mode and every number of copy instructions, the driver reports the
byte offset at which the pattern of (instruction j, lane L) was found.  The
pattern of instruction j starts at a distinct value, so the instruction index
is recoverable from the pattern itself.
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
DUMP_BYTES = 8192


def run(g, mode):
    src = torch.arange(GRID * 64 * 4, dtype=torch.int32, device="cuda")
    src.copy_(torch.arange(src.numel(), dtype=torch.int32, device="cuda"))
    dump = torch.zeros(DUMP_BYTES // 4, dtype=torch.int32, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    probe.multi(src.data_ptr(), dump.data_ptr(), g, mode, GRID, stream)
    torch.cuda.synchronize()
    host = dump.cpu().tolist()
    # index the dump once: word position -> (instruction, lane)
    index = {}
    for w in range(len(host) - 3):
        key = tuple(host[w:w + 4])
        if key not in index:
            index[key] = w * 4
    out = {}
    for j in range(g):
        for lane in range(64):
            pat = tuple(src[j * 64 * 4 + lane * 4: j * 64 * 4 + lane * 4 + 4].cpu().tolist())
            out[(j, lane)] = index.get(pat, -1)
    return out


for mode in (0, 1):
    print("\n=== mode %d (%s) ===" % (mode, "same base" if mode == 0 else "base + j*1024"))
    for g in (1, 2, 4):
        res = run(g, mode)
        lanes = {}
        for (j, lane), off in res.items():
            lanes.setdefault(j, []).append(off)
        print("  G=%d" % g)
        for j in range(g):
            offs = lanes[j]
            contiguous = all(offs[l] == offs[0] + 16 * l for l in range(len(offs)))
            print("    instruction %d: first=%d last=%d contiguous=%s  %s"
                  % (j, offs[0], offs[-1], contiguous,
                     " ".join(str(o) for o in offs[:8])))
