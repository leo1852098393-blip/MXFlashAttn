#!/usr/bin/env python3
"""Measure the cost of a second kernel launch in the same stream.

The dispatch sweep puts the split merge in its own kernel, and the gap between
the decode and the merge is charged to the merge.  That gap is not the merge's
arithmetic - at split 4 the merge moves 8.4 MiB, which is a few microseconds
of bandwidth.  This script separates the two parts by timing three arms with
the same method as the interleaved harness (many iterations inside one pair
of events, so the event overhead is paid once):

  decode          - the decode kernel alone,
  decode + touch  - the decode kernel plus a trivial elementwise kernel,
  decode + merge  - the decode kernel plus the split merge.

The difference between the first two is what a second launch costs before any
work is done, and the difference between the first and the third is what the
merge really adds.

    python bench_launch_gap.py --output launch_gap.json \
        --so mxmmadecv9_w1npfe.so --splits 4 8 12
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
    spec = importlib.util.spec_from_file_location(path.stem, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--so", required=True)
    parser.add_argument("--splits", type=int, nargs="+", default=[4, 8, 12])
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
    touch = torch.zeros(batch, hq, d, device="cuda", dtype=torch.float16)

    module = load_extension(Path(args.so))

    payload = {
        "schema_version": 1,
        "kind": "c500_launch_gap",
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

        def touch_kernel():
            touch.mul_(1.0)

        arms = {"decode": decode,
                "decode_touch": lambda: (decode(), touch_kernel()),
                "decode_merge": lambda: (decode(), merge())}

        samples = {name: [] for name in arms}
        for name, fn in arms.items():
            for _ in range(args.warmup):
                fn()
        torch.cuda.synchronize()

        order = list(arms)
        for _ in range(args.rounds):
            for name in order:
                fn = arms[name]
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(args.iterations):
                    fn()
                end.record()
                end.synchronize()
                samples[name].append(start.elapsed_time(end) / args.iterations)

        med = {name: statistics.median(values) for name, values in samples.items()}
        payload["arms"][f"s{ns}"] = {
            "decode_ms": med["decode"],
            "decode_touch_ms": med["decode_touch"],
            "decode_merge_ms": med["decode_merge"],
            "launch_gap_ms": med["decode_touch"] - med["decode"],
            "merge_total_ms": med["decode_merge"] - med["decode"],
            "merge_work_ms": (med["decode_merge"] - med["decode"]
                              - (med["decode_touch"] - med["decode"])),
            "decode_gbps": kv_bytes / (med["decode"] * 1e-3) / 1e9,
            "samples_ms": samples,
        }
        arm = payload["arms"][f"s{ns}"]
        print(f"  s{ns:<3d} decode {arm['decode_ms']:8.4f} ms | "
              f"launch gap {arm['launch_gap_ms'] * 1e3:7.1f} us | "
              f"merge total {arm['merge_total_ms'] * 1e3:7.1f} us | "
              f"merge work {arm['merge_work_ms'] * 1e3:7.1f} us", flush=True)
        del o_scratch, lse_scratch
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    payload["status"] = "complete"
    payload["finished_unix"] = time.time()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("LAUNCH_GAP_DONE", flush=True)


if __name__ == "__main__":
    main()
