"""Peak achievable HBM bandwidth on this C500 (calibration for the ceiling).

Three kernels:
  * read  : torch.sum over a 2 GiB fp16 tensor   -> bytes = N * 2
  * copy  : t.clone()                             -> bytes = 2 * N * 2
  * triad : torch.add(a, b, out=c)                -> bytes = 3 * N * 2

The tensor is far larger than the 8 MiB L2, so every pass streams from HBM.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch


def timeit(fn, warmup=5, iters=20, rounds=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / iters)
    return statistics.median(samples), min(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bytes", type=int, default=2 * 1024 ** 3)
    parser.add_argument("--rounds", type=int, default=10)
    args = parser.parse_args()

    props = torch.cuda.get_device_properties(0)
    n = args.bytes // 2
    a = torch.randn(n, device="cuda", dtype=torch.float16)
    b = torch.randn(n, device="cuda", dtype=torch.float16)
    c = torch.empty(n, device="cuda", dtype=torch.float16)

    out = {
        "device": torch.cuda.get_device_name(0),
        "tensor_bytes": args.bytes,
        "props": {
            "multi_processor_count": props.multi_processor_count,
            "max_threads_per_multi_processor": getattr(
                props, "max_threads_per_multi_processor", None),
            "regs_per_multiprocessor": getattr(props, "regs_per_multiprocessor", None),
            "shared_memory_per_multiprocessor": getattr(
                props, "shared_memory_per_multiprocessor", None),
        },
        "kernels": {},
    }

    med, best = timeit(lambda: torch.sum(a), rounds=args.rounds)
    out["kernels"]["read_sum"] = {
        "median_ms": med, "min_ms": best,
        "bytes": args.bytes, "gbps": args.bytes / (med * 1e-3) / 1e9,
    }
    print(f"read_sum   {med:8.3f} ms  {out['kernels']['read_sum']['gbps']:8.1f} GB/s", flush=True)

    med, best = timeit(lambda: c.copy_(a), rounds=args.rounds)
    out["kernels"]["copy"] = {
        "median_ms": med, "min_ms": best,
        "bytes": 2 * args.bytes, "gbps": 2 * args.bytes / (med * 1e-3) / 1e9,
    }
    print(f"copy       {med:8.3f} ms  {out['kernels']['copy']['gbps']:8.1f} GB/s", flush=True)

    med, best = timeit(lambda: torch.add(a, b, out=c), rounds=args.rounds)
    out["kernels"]["triad"] = {
        "median_ms": med, "min_ms": best,
        "bytes": 3 * args.bytes, "gbps": 3 * args.bytes / (med * 1e-3) / 1e9,
    }
    print(f"triad      {med:8.3f} ms  {out['kernels']['triad']['gbps']:8.1f} GB/s", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("PEAK_DONE", flush=True)


if __name__ == "__main__":
    main()
