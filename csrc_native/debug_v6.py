"""Debug driver for the v6 kernel: where does the NaN appear?

Runs the v6 kernel and the vendor kernel on a small case and prints the
output layout, so the position of the first non-finite value says whether the
fault is in the prologue, in the steady state, or only in the last tile.
"""
import importlib.util
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SO = sys.argv[1] if len(sys.argv) > 1 else "mxmmadecv6.so"
NWARP = int(sys.argv[2]) if len(sys.argv) > 2 else 3
D = int(sys.argv[3]) if len(sys.argv) > 3 else 128
GQ = int(sys.argv[4]) if len(sys.argv) > 4 else 1
SEQLEN = int(sys.argv[5]) if len(sys.argv) > 5 else 64
BATCH = int(sys.argv[6]) if len(sys.argv) > 6 else 1
SPLITS = int(sys.argv[7]) if len(sys.argv) > 7 else 1
PAGE = 16

spec = importlib.util.spec_from_file_location(
    os.path.basename(SO)[:-3], os.path.join(HERE, SO))
mma = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mma)

from vllm_metax.v1.attention.backends.fa_utils import flash_attn_with_kvcache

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
output = torch.empty(BATCH, hq, D, device="cuda", dtype=torch.float16)
o_scratch = torch.zeros(SPLITS, BATCH, hkv, GQ, D, device="cuda", dtype=torch.float32)
lse_scratch = torch.zeros(SPLITS, BATCH, hkv, GQ, 4, device="cuda", dtype=torch.float32)
stream = torch.cuda.current_stream().cuda_stream

mma.decode(
    q.data_ptr(), k.data_ptr(), v.data_ptr(), output.data_ptr(),
    BATCH, SEQLEN, hq, hkv, D, GQ, scale, 5,
    bt.data_ptr(), sl.data_ptr(), PAGE, bt.stride(0),
    0, SPLITS, o_scratch.data_ptr(), lse_scratch.data_ptr(), stream,
)
if SPLITS > 1:
    mma.combine(o_scratch.data_ptr(), lse_scratch.data_ptr(), output.data_ptr(),
                BATCH, hkv, GQ, D, SPLITS, stream)
torch.cuda.synchronize()

ref = flash_attn_with_kvcache(q=q, k_cache=k, v_cache=v, block_table=bt,
                               cache_seqlens=sl, softmax_scale=scale, causal=True)
if ref.ndim == 4 and ref.shape[1] == 1:
    ref = ref.squeeze(1)
torch.cuda.synchronize()

got = output.float()
ref = ref.float()
print("so=%s nwarp=%d D=%d GQ=%d S=%d B=%d splits=%d" % (SO, NWARP, D, GQ, SEQLEN, BATCH, SPLITS))
print("  got shape", tuple(got.shape), "ref shape", tuple(ref.shape))
nan_mask = ~torch.isfinite(got)
print("  non-finite elements: %d / %d" % (int(nan_mask.sum()), got.numel()))
if nan_mask.any():
    idx = nan_mask.nonzero()
    print("  first non-finite at", idx[0].tolist(), "last at", idx[-1].tolist())
    rows = torch.unique(idx[:, 0])
    cols = torch.unique(idx[:, 1])
    print("  distinct rows (batch):", rows.tolist()[:8], " distinct heads:", cols.tolist()[:8])
diff = (got - ref).abs()
print("  max abs err (finite only): %.6g" % float(diff[torch.isfinite(diff)].max()))
print("  got[0,0,:8] =", [round(float(x), 5) for x in got[0, 0, :8]])
print("  ref[0,0,:8] =", [round(float(x), 5) for x in ref[0, 0, :8]])
