"""Focused correctness matrix for the v6 kernel.

One process per shared object, many shapes per process: the v6 regression has
to compare eight builds, and importing torch and the vendor kernel once per
shape dominated the runtime.

usage:
    python debug_v6_matrix.py <so> <nwarp> [D GQ SEQ BATCH SPLITS ...]
"""
import importlib.util
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SO = sys.argv[1]
NWARP = int(sys.argv[2])
args = [int(x) for x in sys.argv[3:]]
if len(args) % 5:
    raise SystemExit(__doc__)

spec = importlib.util.spec_from_file_location(
    os.path.basename(SO)[:-3], os.path.join(HERE, SO))
mma = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mma)

from vllm_metax.v1.attention.backends.fa_utils import flash_attn_with_kvcache

PAGE = 16
# D GQ SEQ BATCH SPLITS
SHAPES = [
    (128, 1, 16, 1, 1),
    (128, 1, 64, 1, 1),
    (128, 1, 256, 1, 1),
    (128, 1, 1024, 2, 1),
    (128, 4, 512, 2, 1),
    (128, 8, 2048, 4, 4),
    (64, 1, 16, 1, 1),
    (64, 1, 64, 1, 1),
    (64, 1, 1024, 2, 1),
    (64, 4, 512, 2, 1),
    (64, 8, 2048, 4, 4),
]
if args:
    SHAPES = [tuple(args[i:i + 5]) for i in range(0, len(args), 5)]

print("### %s nwarp=%d" % (SO, NWARP))
print("%-4s %-3s %-6s %-3s %-3s %-10s %-12s %s"
      % ("D", "GQ", "SEQ", "B", "SP", "nonfinite", "max_abs_err", "verdict"))
npass = 0
for (D, GQ, SEQ, BATCH, SPLITS) in SHAPES:
    torch.manual_seed(1234)
    hkv = 1
    hq = hkv * GQ
    scale = D ** -0.5
    q = torch.randn(BATCH, 1, hq, D, device="cuda", dtype=torch.float16) * 0.25
    page_count = BATCH * math.ceil(SEQ / PAGE)
    k = torch.randn(page_count, PAGE, hkv, D, device="cuda", dtype=torch.float16) * 0.25
    v = torch.randn_like(k)
    bt = torch.randperm(page_count, device="cuda", dtype=torch.int32).reshape(BATCH, -1)
    sl = torch.full((BATCH,), SEQ, device="cuda", dtype=torch.int32)
    output = torch.empty(BATCH, hq, D, device="cuda", dtype=torch.float16)
    o_scratch = torch.zeros(SPLITS, BATCH, hkv, GQ, D, device="cuda", dtype=torch.float32)
    lse_scratch = torch.zeros(SPLITS, BATCH, hkv, GQ, 4, device="cuda", dtype=torch.float32)
    stream = torch.cuda.current_stream().cuda_stream

    mma.decode(
        q.data_ptr(), k.data_ptr(), v.data_ptr(), output.data_ptr(),
        BATCH, SEQ, hq, hkv, D, GQ, scale, 5,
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
    nf = int((~torch.isfinite(got)).sum())
    diff = (got - ref).abs()
    err = float(diff[torch.isfinite(diff)].max()) if torch.isfinite(diff).any() else float("inf")
    ok = (nf == 0) and (err < 1e-3)
    npass += 1 if ok else 0
    print("%-4d %-3d %-6d %-3d %-3d %-10d %-12.6g %s"
          % (D, GQ, SEQ, BATCH, SPLITS, nf, err, "PASS" if ok else "FAIL"))
print("### %s nwarp=%d : %d/%d PASS" % (SO, NWARP, npass, len(SHAPES)))
