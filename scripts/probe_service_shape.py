"""Reproduce the batch above one fault at the operator level.

The end to end run of the concurrency axis crashed at a batch of eight with an
illegal memory access in the decode kernel, while the same shapes at the
operator level do not crash.  The difference between the two harnesses is the
shape of the arguments, not the shape of the tensors: the operator bench
builds a block table whose rows are exactly as long as the sequence needs and
whose page ids are all inside a pool that holds nothing else, while the
service hands the kernel a block table whose rows are as long as the pool
allows and whose unused slots hold whatever the previous requests left there.

This script calls the decode kernel directly with the arguments the service
gives it, and bisects the arguments.  Every variant runs in its own process,
because one illegal access poisons the context of the process it happened in.

Usage:
    python probe_service_shape.py --variant 1
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import traceback

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
NATIVE = os.environ.get("MXFA_NATIVE_DIR", "/root/mxfa_ceiling_20261126/repo/csrc_native")


def load_extension(so_name: str):
    spec = importlib.util.spec_from_file_location(
        so_name[:-3] if so_name.endswith(".so") else so_name,
        os.path.join(NATIVE, so_name))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(variant: int):
    """The arguments of one variant."""
    so = os.environ.get("MXFA_SO", "mxmmadecv19_swz.so")
    batch = int(os.environ.get("MXFA_BATCH", "8"))
    splits = int(os.environ.get("MXFA_SPLITS", "48"))
    hkv = 8
    gqa = 4
    d = 128
    hq = hkv * gqa
    page_size = 16
    # the pool of the service: many pages, and the rows of the block table are
    # as long as the pool allows, not as long as the sequence needs
    num_pages = int(os.environ.get("MXFA_PAGES", "4096"))
    # the stride of a row of the block table, the way the service passes it
    bt_stride = int(os.environ.get("MXFA_BT_STRIDE", "1024"))
    seq_len = int(os.environ.get("MXFA_SEQ", "8192"))

    # how the sequence lengths look: uniform, or ragged like a real batch
    if variant == 4 or os.environ.get("MXFA_RAGGED") == "1":
        lens = [seq_len - (batch - 1 - i) * 37 for i in range(batch)]
    else:
        lens = [seq_len] * batch

    # how the unused slots of the rows look: zeros, or the page ids of the
    # requests that used the row before
    sentinel_mode = os.environ.get("MXFA_SENTINEL", "stale")
    need = max(1, math.ceil(max(lens) / page_size))

    torch.manual_seed(20261130)
    q = (torch.randn(batch, 1, hq, d, device="cuda", dtype=torch.float16) * 0.25)
    k = torch.randn(num_pages, page_size, hkv, d, device="cuda", dtype=torch.float16) * 0.25
    v = torch.randn_like(k)

    bt = torch.zeros(batch, bt_stride, device="cuda", dtype=torch.int32)
    for b in range(batch):
        pages = torch.randperm(num_pages, device="cuda", dtype=torch.int32)[:need]
        bt[b, :need] = pages
        if sentinel_mode == "stale":
            # a page id that no pool holds: this is what a slot of a row that
            # was never written can hold
            bt[b, need:] = 0x7FFFFFF0
        elif sentinel_mode == "valid_stale":
            # a page id of the pool that belongs to nothing: legal address,
            # wrong content
            bt[b, need:] = num_pages - 1
    sl = torch.tensor(lens, device="cuda", dtype=torch.int32)

    output = torch.zeros(batch, hq, d, device="cuda", dtype=torch.float16)
    scratch = (
        torch.zeros(splits, batch, hkv, gqa, d, device="cuda", dtype=torch.float32),
        torch.zeros(splits, batch, hkv, gqa, 4, device="cuda", dtype=torch.float32),
    )
    return {
        "so": so, "batch": batch, "splits": splits, "hkv": hkv, "gqa": gqa, "d": d,
        "hq": hq, "page_size": page_size, "num_pages": num_pages,
        "bt_stride": bt_stride, "lens": lens, "need": need,
        "sentinel_mode": sentinel_mode,
        "q": q, "k": k, "v": v, "bt": bt, "sl": sl, "output": output,
        "scratch": scratch,
    }


def run(variant: int) -> int:
    a = build(variant)
    module = load_extension(a["so"])
    scale = a["d"] ** -0.5
    stream = torch.cuda.current_stream().cuda_stream

    # the service passes the size of the whole pool as the size of a sequence
    S = a["num_pages"] * a["page_size"]

    torch.cuda.synchronize()
    module.decode(
        a["q"].data_ptr(), a["k"].data_ptr(), a["v"].data_ptr(),
        a["output"].data_ptr(), a["batch"], S,
        a["hq"], a["hkv"], a["d"], a["gqa"], scale, 5,
        a["bt"].data_ptr(), a["sl"].data_ptr(),
        a["page_size"], a["bt"].stride(0),
        0, a["splits"], a["scratch"][0].data_ptr(), a["scratch"][1].data_ptr(), stream)
    if a["splits"] > 1:
        module.combine(
            a["scratch"][0].data_ptr(), a["scratch"][1].data_ptr(),
            a["output"].data_ptr(), a["batch"], a["hkv"], a["gqa"], a["d"],
            a["splits"], stream)
    torch.cuda.synchronize()

    out = {"variant": variant, "status": "ok", "args": {
        k: a[k] for k in ("so", "batch", "splits", "bt_stride", "need", "lens",
                          "sentinel_mode", "num_pages")}}
    print("PROBE_RESULT " + json.dumps(out))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", type=int, default=1)
    args = parser.parse_args()
    try:
        return run(args.variant)
    except Exception:
        traceback.print_exc()
        print("PROBE_RESULT " + json.dumps(
            {"variant": args.variant, "status": "failed"}))
        return 1


if __name__ == "__main__":
    sys.exit(main())
