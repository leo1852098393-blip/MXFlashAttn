"""Decode the v6 debug output: which tile, and which K fragment?

The instrumented kernel writes, for every lane, the four halves of the K
fragment of the first tile and the tile index it read them from.  The host
recomputes the expected fragment from the K tensor and the block table.
"""
import importlib.util
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SO = sys.argv[1] if len(sys.argv) > 1 else "mxmmadecv6_v6_dbg.so"
D = int(sys.argv[2]) if len(sys.argv) > 2 else 128
GQ = int(sys.argv[3]) if len(sys.argv) > 3 else 1
SEQLEN = int(sys.argv[4]) if len(sys.argv) > 4 else 64
BATCH = int(sys.argv[5]) if len(sys.argv) > 5 else 1
PAGE = 16
KT = 16

spec = importlib.util.spec_from_file_location(
    os.path.basename(SO)[:-3], os.path.join(HERE, SO))
mma = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mma)

torch.manual_seed(1234)
hkv = 1
hq = hkv * GQ
scale = D ** -0.5
q = torch.randn(BATCH, 1, hq, D, device="cuda", dtype=torch.float16) * 0.25
page_count = BATCH * math.ceil(SEQLEN / PAGE)
k = torch.randn(page_count, PAGE, hkv, D, device="cuda", dtype=torch.float16) * 0.25
v = torch.randn_like(k)
bt = torch.randperm(page_count, device="cuda", dtype=torch.int32).reshape(BATCH, -1)
sl = torch.full((BATCH,), SEQLEN, device="cuda", dtype=torch.int32)
output = torch.zeros(BATCH, hq, D, device="cuda", dtype=torch.float16)
o_scratch = torch.zeros(1, BATCH, hkv, GQ, D, device="cuda", dtype=torch.float32)
lse_scratch = torch.zeros(1, BATCH, hkv, GQ, 4, device="cuda", dtype=torch.float32)
stream = torch.cuda.current_stream().cuda_stream

mma.decode(
    q.data_ptr(), k.data_ptr(), v.data_ptr(), output.data_ptr(),
    BATCH, SEQLEN, hq, hkv, D, GQ, scale, 5,
    bt.data_ptr(), sl.data_ptr(), PAGE, bt.stride(0),
    0, 1, o_scratch.data_ptr(), lse_scratch.data_ptr(), stream,
)
torch.cuda.synchronize()

out = output.cpu()
kt = k.cpu()
vt = v.cpu()
btc = bt.cpu()


def which_tile(frag, phys_pages, ntiles, slot):
    """Which logical tile does this fragment come from?"""
    hits = []
    for t in range(ntiles):
        phys = int(phys_pages[t])
        cand = kt[phys, slot, 0, 0:4]
        if bool(torch.equal(frag, cand)):
            hits.append(t)
    return hits


print("so=%s D=%d GQ=%d S=%d B=%d" % (SO, D, GQ, SEQLEN, BATCH))
print("  block table:", btc.tolist())
ntiles = math.ceil(SEQLEN / PAGE)
for b in range(BATCH):
    for cq in range(min(GQ, 16)):
        frag = out[b, cq, 0:4]
        tile = int(out[b, cq, 4])
        if tile == 65535:
            print("  b=%d cq=%d: no tile (warp had no work)" % (b, cq))
            continue
        phys = int(btc[b, tile])
        slot = cq
        expect = kt[phys, slot, 0, 0:4]
        vfrag = out[b, cq, 5:9]
        vexpect = vt[phys, slot, 0, 0:4]
        vsame = bool(torch.equal(vfrag, vexpect))
        same = bool(torch.equal(frag, expect))
        print("  b=%d cq=%d: reported_tile=%d physical_page=%d  K %s  V %s"
              % (b, cq, tile, phys,
                 "MATCH" if same else "MISMATCH",
                 "MATCH" if vsame else "MISMATCH"))
        if not same:
            print("      K got=%s" % frag.tolist())
            print("      K matches tiles: %s (logical tile -> physical page %s)"
                  % (which_tile(frag, btc[b], ntiles, slot),
                     [int(x) for x in btc[b][:ntiles]]))
        if not vsame:
            print("      V got=%s" % vfrag.tolist())
            print("      V matches tiles: %s"
                  % which_tile(vfrag, btc[b], ntiles, slot))
