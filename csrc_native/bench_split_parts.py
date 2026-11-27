"""Time the decode kernel and the split-combine kernel separately.

The ceiling A/B arm times `decode` and `combine` as one unit, so every
bandwidth number in that harness is really "decode + combine".  The staged-path
probe measures the decode side alone, and the two do not agree - which means
the combine step is either invisible or dominant.  This script separates the
two so the split between them is a measured number and not an inference.

The probe is a diagnostic: operator level, not end to end.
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
from local_paths import NATIVE_DIR


def load_extension(so_name: str):
    path = NATIVE_DIR / so_name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load native extension: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--so", default="mxmmadecv9_w1.so")
    parser.add_argument("--label", default="w1")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seqlen", type=int, default=8192)
    parser.add_argument("--gq", type=int, default=8)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--splits", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected one available C500")

    lib = load_extension(args.so)
    batch, seqlen = args.batch, args.seqlen
    hkv, d, ps = args.kv_heads, args.head_dim, args.page_size
    gq = args.gq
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

    payload = {
        "schema_version": 1,
        "kind": "c500_split_parts",
        "device": torch.cuda.get_device_name(0),
        "settings": {k: (str(v) if isinstance(v, Path) else v)
                     for k, v in vars(args).items()},
        "byte_convention": "2 * B * S * HKV * HD * 2 (K and V, fp16)",
        "kv_bytes": kv_bytes,
        "arms": {},
        "status": "running",
    }

    def timed(fn, rounds, iterations, warmup):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        samples = []
        for _ in range(rounds):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iterations):
                fn()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) / iterations)
        return statistics.median(samples)

    for ns in args.splits:
        o_scratch = torch.zeros(ns, batch, hkv, gq, d, device="cuda", dtype=torch.float32)
        lse_scratch = torch.zeros(ns, batch, hkv, gq, 4, device="cuda", dtype=torch.float32)

        def decode():
            lib.decode(
                q.data_ptr(), k.data_ptr(), v.data_ptr(), output.data_ptr(),
                batch, page_count * ps, hq, hkv, d, gq, scale, 5,
                bt.data_ptr(), sl.data_ptr(), ps, bt.stride(0),
                0, ns, o_scratch.data_ptr(), lse_scratch.data_ptr(), stream,
            )

        def combine():
            lib.combine(
                o_scratch.data_ptr(), lse_scratch.data_ptr(), output.data_ptr(),
                batch, hkv, gq, d, ns, stream,
            )

        def both():
            decode()
            combine()

        t_dec = timed(decode, args.rounds, args.iterations, args.warmup)
        t_com = timed(combine, args.rounds, args.iterations, args.warmup)
        t_both = timed(both, args.rounds, args.iterations, args.warmup)
        name = f"{args.label}@s{ns}"
        payload["arms"][name] = {
            "decode_ms": t_dec,
            "combine_ms": t_com,
            "decode_plus_combine_ms": t_both,
            "decode_gbps": kv_bytes / (t_dec * 1e-3) / 1e9,
            "combined_gbps": kv_bytes / (t_both * 1e-3) / 1e9,
            "combine_share": t_com / t_both if t_both else None,
        }
        print(f"  {name:16s} decode {t_dec:8.4f} ms ({payload['arms'][name]['decode_gbps']:7.1f} GB/s)"
              f"  combine {t_com:8.4f} ms  both {t_both:8.4f} ms"
              f"  ({payload['arms'][name]['combined_gbps']:7.1f} GB/s)"
              f"  combine share {payload['arms'][name]['combine_share'] * 100:5.1f}%",
              flush=True)

    payload["status"] = "complete"
    payload["finished_unix"] = time.time()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("SPLIT_PARTS_DONE", flush=True)


if __name__ == "__main__":
    main()
