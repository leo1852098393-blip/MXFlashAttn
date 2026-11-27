#!/usr/bin/env python3
"""Time the split merge where it actually runs: inside the decode iteration.

The merge kernel measured on its own in a tight loop reads the partials with a
warm L2, because the previous iteration just wrote them.  Inside the decode
the same kernel reads them cold.  The two numbers differ by a factor, and
this script measures both in one process with one set of tensors:

  * ``decode_ms``  - the decode kernel alone,
  * ``merge_ms``   - the merge kernel right after it, with the L2 in the state
                     the decode left it in,
  * ``total_ms``   - both, timed as one span.

The events sit inside the same iteration, so the merge is timed exactly where
it runs in production.

    python bench_merge_insitu.py --output merge_insitu.json \
        --so mxmmadecv9_w1npfe.so --splits 1 2 4 8 12 16
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
import time
from pathlib import Path

import torch


def load_extension(path: Path):
    # the module name has to be the stem of the file: the extension exports
    # PyInit_<TORCH_EXTENSION_NAME>, which the build set to the file stem
    spec = importlib.util.spec_from_file_location(path.stem, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--so", required=True)
    parser.add_argument("--splits", type=int, nargs="+", default=[1, 2, 4, 8, 12, 16])
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seqlen", type=int, default=8192)
    parser.add_argument("--gq", type=int, default=8)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("expected one available C500")

    batch, seqlen, gq = args.batch, args.seqlen, args.gq
    hkv, d, ps = args.kv_heads, args.head_dim, args.page_size
    hq = hkv * gq
    scale = d ** -0.5
    stream = torch.cuda.current_stream().cuda_stream
    kv_bytes = 2 * batch * seqlen * hkv * d * 2

    torch.manual_seed(args.seed)
    q = torch.randn(batch, 1, hq, d, device="cuda", dtype=torch.float16) * 0.25
    page_count = batch * math.ceil(seqlen / ps)
    k = torch.randn(page_count, ps, hkv, d, device="cuda", dtype=torch.float16) * 0.25
    v = torch.randn_like(k)
    bt = torch.randperm(page_count, device="cuda", dtype=torch.int32).reshape(batch, -1)
    sl = torch.full((batch,), seqlen, device="cuda", dtype=torch.int32)
    output = torch.empty(batch, hq, d, device="cuda", dtype=torch.float16)

    module = load_extension(Path(args.so))

    payload = {
        "schema_version": 1,
        "kind": "c500_merge_in_situ",
        "device": torch.cuda.get_device_name(0),
        "so": args.so,
        "settings": {k: (str(v) if isinstance(v, Path) else v)
                     for k, v in vars(args).items()},
        "kv_bytes": kv_bytes,
        "arms": {},
    }

    for ns in args.splits:
        o_scratch = torch.zeros(ns, batch, hkv, gq, d,
                                device="cuda", dtype=torch.float32)
        lse_scratch = torch.zeros(ns, batch, hkv, gq, 4,
                                  device="cuda", dtype=torch.float32)

        def decode():
            module.decode(
                q.data_ptr(), k.data_ptr(), v.data_ptr(), output.data_ptr(),
                batch, page_count * ps, hq, hkv, d, gq, scale, 5,
                bt.data_ptr(), sl.data_ptr(), ps, bt.stride(0),
                0, ns, o_scratch.data_ptr(), lse_scratch.data_ptr(), stream)

        def merge():
            module.combine(
                o_scratch.data_ptr(), lse_scratch.data_ptr(), output.data_ptr(),
                batch, hkv, gq, d, ns, stream)

        for _ in range(args.warmup):
            decode()
            if ns > 1:
                merge()
        torch.cuda.synchronize()

        decode_ms, merge_ms, total_ms = [], [], []
        for _ in range(args.rounds):
            for _ in range(args.iterations):
                start = torch.cuda.Event(enable_timing=True)
                mid = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                decode()
                mid.record()
                if ns > 1:
                    merge()
                end.record()
                end.synchronize()
                decode_ms.append(start.elapsed_time(mid))
                merge_ms.append(mid.elapsed_time(end))
                total_ms.append(start.elapsed_time(end))

        dec = statistics.median(decode_ms)
        mrg = statistics.median(merge_ms)
        tot = statistics.median(total_ms)
        payload["arms"][f"s{ns}"] = {
            "decode_ms": dec,
            "merge_ms": mrg,
            "total_ms": tot,
            "decode_gbps": kv_bytes / (dec * 1e-3) / 1e9,
            "merge_share_of_total_pct": (mrg / tot * 100.0) if tot else 0.0,
            "merge_bytes": ns * batch * hkv * gq * d * 4,
            "merge_gbps": (ns * batch * hkv * gq * d * 4 / (mrg * 1e-3) / 1e9)
            if mrg > 0 else None,
            "decode_samples_ms": decode_ms,
            "merge_samples_ms": merge_ms,
        }
        arm = payload["arms"][f"s{ns}"]
        print(f"  s{ns:<3d} decode {dec:8.4f} ms ({arm['decode_gbps']:7.1f} GB/s)  "
              f"merge {mrg:7.4f} ms ({arm['merge_share_of_total_pct']:5.2f} % of "
              f"the arm, {arm['merge_gbps'] or 0:6.1f} GB/s)", flush=True)
        del o_scratch, lse_scratch
        gc_collect()

    payload["status"] = "complete"
    payload["finished_unix"] = time.time()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("MERGE_IN_SITU_DONE", flush=True)


def gc_collect():
    import gc
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
