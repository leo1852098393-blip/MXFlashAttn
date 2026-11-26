"""Measure the semantics of the MACA bulk shared-memory copy primitive.

Three questions, all answered by measurement instead of by reading the ISA
documentation:

  A. what does a copy with a false predicate leave in shared memory?
  B. what does __builtin_mxc_arrive_gvmcnt(N) wait for?
  C. does a masked copy still consume a counter slot?

The answers decide the pipeline structure of a cp.async decode kernel:
"at most N outstanding" supports a fixed-depth counted pipeline, "everything
in flight" does not, and a predicate that leaves garbage behind would force
every masked key row to be written explicitly.
"""
import importlib.util
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.join(HERE, "mxbsmprobe.so")

spec = importlib.util.spec_from_file_location("mxbsmprobe", SO)
ext = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ext)

DEV = "cuda"
STREAM = torch.cuda.current_stream().cuda_stream
SENTINEL = 0x5A5A5A5A
G = 32
STRIDE_WORDS = 1 << 20  # 4 MB between two consecutive copies -> no L2 reuse
THREADS = 64


def timed(fn, iters=10, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / iters


print("=" * 78)
print("A. effect of the copy predicate")
print("=" * 78)
src = torch.arange(1, THREADS * 4 + 1, dtype=torch.int32, device=DEV).contiguous()
out = torch.full((2 * THREADS * 4,), SENTINEL, dtype=torch.int32, device=DEV)
ext.predfill(src.data_ptr(), out.data_ptr(), 1, STREAM)
torch.cuda.synchronize()
res = out.cpu().numpy()
true_part = res[: THREADS * 4]
false_part = res[THREADS * 4 :]
print("  pred=true  : %d/%d slots hold the source word"
      % (int((true_part == src.cpu().numpy()).sum()), true_part.size))
uniq_false = sorted(set(int(v) for v in false_part))
print("  pred=false : %d/%d slots still the sentinel, distinct values: %s"
      % (int((false_part == SENTINEL).sum()), false_part.size,
         uniq_false[:6] if len(uniq_false) <= 6 else "%d distinct" % len(uniq_false)))
if (false_part == 0).all():
    print("  -> a false predicate ZEROES the destination")
elif (false_part == SENTINEL).all():
    print("  -> a false predicate LEAVES the destination untouched")
else:
    print("  -> a false predicate leaves UNDEFINED content")

print()
print("=" * 78)
print("B. meaning of __builtin_mxc_arrive_gvmcnt(N)")
print("=" * 78)
total_words = G * STRIDE_WORDS + THREADS * 4
buf = torch.arange(1, total_words + 1, dtype=torch.int32, device=DEV).contiguous()
want = np.arange(THREADS) * 4 + 1
res = torch.zeros(G * THREADS, dtype=torch.int32, device=DEV)
tm = torch.zeros(3, dtype=torch.int64, device=DEV)


def scan(fn, waitn):
    ms = timed(lambda: fn(buf.data_ptr(), res.data_ptr(), tm.data_ptr(), waitn, 1, STREAM))
    vals = res.cpu().numpy().astype(np.int64)
    per = []
    for j in range(G):
        exp = j * STRIDE_WORDS + want
        per.append(int((vals[j * THREADS : (j + 1) * THREADS] == exp).sum()))
    landed = sum(1 for v in per if v == THREADS)
    clocks = tm.cpu().numpy().tolist()
    return landed, per, ms, clocks


for masked in (False, True):
    tag = "masked (every second copy predicated off)" if masked else "all copies predicated on"
    fn = ext.waitscan_masked if masked else ext.waitscan
    print("-" * 78)
    print("  %s" % tag)
    print("     N   kernel_ms  issue_clk  wait_clk  read_clk  landed_slots")
    for waitn in list(range(0, G + 1)) + [-1]:
        landed, per, ms, clocks = scan(fn, waitn)
        note = "  <- control: no wait" if waitn == -1 else ""
        print("    %3d  %8.3f  %9d  %8d  %8d  %2d/%d%s"
              % (waitn, ms, clocks[0], clocks[1], clocks[2], landed, G, note))
        if masked and waitn >= 0:
            real = sum(1 for j in range(G) if j % 2 == 0 and per[j] == THREADS)
            print("             real (unmasked) slots landed: %2d/%d" % (real, G // 2))
