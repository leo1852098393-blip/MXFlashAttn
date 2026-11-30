"""The numbers of the decode must not depend on the shape of the block table.

The service hands the decode a block table whose rows are as long as the pool
allows, and only the first pages of a row belong to the request that owns it.
The operator bench hands it rows that are exactly as long as the sequence
needs.  The bounded decode reads the page id of a tile exactly when the tile
has a key inside the sequence, so the two geometries have to produce the same
numbers:  the pages of the request are the first pages of its row in both.

This script runs the same decode twice on the same tensors, once with the
tight rows of the bench and once with the wide rows of the service, and
compares the outputs.  The tight run is the reference:  its rows hold exactly
the pages of the request.

usage:
    python probe_page_bound_numerics.py
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import traceback

import torch

NATIVE = os.environ.get("MXFA_NATIVE_DIR", "/root/mxfa_ceiling_20261126/repo/csrc_native")


def load_extension(so_name: str):
    spec = importlib.util.spec_from_file_location(
        so_name[:-3] if so_name.endswith(".so") else so_name,
        os.path.join(NATIVE, so_name))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    so = os.environ.get("MXFA_SO", "mxmmadecv20_swz.so")
    batch = int(os.environ.get("MXFA_BATCH", "8"))
    splits = int(os.environ.get("MXFA_SPLITS", "48"))
    hkv = 8
    gqa = 4
    d = 128
    hq = hkv * gqa
    page_size = 16
    num_pages = int(os.environ.get("MXFA_PAGES", "4096"))
    wide_stride = int(os.environ.get("MXFA_BT_STRIDE", "1024"))
    seq_len = int(os.environ.get("MXFA_SEQ", "8192"))
    ragged = os.environ.get("MXFA_RAGGED", "1") == "1"

    if ragged:
        lens = [seq_len - (batch - 1 - i) * 37 for i in range(batch)]
    else:
        lens = [seq_len] * batch
    need = max(1, math.ceil(max(lens) / page_size))

    torch.manual_seed(20261130)
    q = torch.randn(batch, 1, hq, d, device="cuda", dtype=torch.float16) * 0.25
    k = torch.randn(num_pages, page_size, hkv, d, device="cuda", dtype=torch.float16) * 0.25
    v = torch.randn_like(k)
    sl = torch.tensor(lens, device="cuda", dtype=torch.int32)

    # the pages of every request: the same in both geometries
    pages = torch.stack([
        torch.randperm(num_pages, device="cuda", dtype=torch.int32)[:need]
        for _ in range(batch)
    ])

    module = load_extension(so)
    scale = d ** -0.5
    stream = torch.cuda.current_stream().cuda_stream
    S = num_pages * page_size

    def run(bt: torch.Tensor):
        output = torch.zeros(batch, hq, d, device="cuda", dtype=torch.float16)
        scratch = (
            torch.zeros(splits, batch, hkv, gqa, d, device="cuda", dtype=torch.float32),
            torch.zeros(splits, batch, hkv, gqa, 4, device="cuda", dtype=torch.float32),
        )
        torch.cuda.synchronize()
        module.decode(
            q.data_ptr(), k.data_ptr(), v.data_ptr(), output.data_ptr(),
            batch, S, hq, hkv, d, gqa, scale, 5,
            bt.data_ptr(), sl.data_ptr(), page_size, bt.stride(0),
            0, splits, scratch[0].data_ptr(), scratch[1].data_ptr(), stream)
        if splits > 1:
            module.combine(
                scratch[0].data_ptr(), scratch[1].data_ptr(), output.data_ptr(),
                batch, hkv, gqa, d, splits, stream)
        torch.cuda.synchronize()
        return output

    # the geometry of the bench: the rows are exactly as long as the sequence
    tight = pages[:, :need].contiguous()
    # the geometry of the service: the rows are as long as the pool allows and
    # the slots that the request does not use hold the page ids of the requests
    # that used the row before
    wide = torch.zeros(batch, wide_stride, device="cuda", dtype=torch.int32)
    wide[:, :need] = pages
    wide[:, need:] = 0x7FFFFFF0

    out_tight = run(tight)
    out_wide = run(wide)

    diff = (out_tight.float() - out_wide.float()).abs()
    finite = bool(torch.isfinite(out_wide).all().item())
    result = {
        "so": so,
        "batch": batch,
        "splits": splits,
        "lens": lens,
        "tight_stride": int(tight.stride(0)),
        "wide_stride": int(wide.stride(0)),
        "max_abs_diff": float(diff.max().item()),
        "all_finite": finite,
        "identical": bool(torch.equal(out_tight, out_wide)),
    }
    print("PROBE_NUMERICS " + json.dumps(result))
    ok = result["identical"] and finite
    print("VERDICT " + ("ok" if ok else "MISMATCH"))
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        print("PROBE_NUMERICS " + json.dumps({"status": "failed"}))
        print("VERDICT CRASHED")
        sys.exit(2)
