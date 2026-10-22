"""Bounded C500 kernel-only crossover scan for paged decode.

The benchmark allocates one workload at a time and compares the vendor
KV-cache attention call against M1 direct and split-KV paths. It records
correctness and event timings; it does not include vLLM/model overhead.
"""
from __future__ import annotations

import argparse
import gc
import importlib.metadata
import importlib.util
import json
import math
import os
import statistics
import time
from pathlib import Path

import torch
from vllm_metax.v1.attention.backends.fa_utils import flash_attn_with_kvcache
from local_paths import NATIVE_DIR


def _load_extension():
    path = NATIVE_DIR / "mxmmain.so"
    spec = importlib.util.spec_from_file_location("mxmmain", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load native M1 extension: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _measure(fn, *, warmup: int, iterations: int, rounds: int) -> dict:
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
    return {
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "rounds_ms": samples,
    }


def _case(extension, *, batch, seqlen, head_dim, q_heads, kv_heads, page_size,
          dtype, nparts, warmup, iterations, rounds):
    torch.manual_seed(20261022 + batch * 17 + seqlen)
    pages_per_seq = math.ceil(seqlen / page_size)
    page_count = batch * pages_per_seq
    q = torch.randn(batch, 1, q_heads, head_dim, device="cuda", dtype=dtype) * 0.25
    k = torch.randn(page_count, page_size, kv_heads, head_dim,
                    device="cuda", dtype=dtype) * 0.25
    v = torch.randn_like(k)
    block_table = torch.randperm(page_count, device="cuda", dtype=torch.int32)
    block_table = block_table.reshape(batch, pages_per_seq)
    seq_lens = torch.full((batch,), seqlen, device="cuda", dtype=torch.int32)
    scale = head_dim ** -0.5
    stream = torch.cuda.current_stream().cuda_stream

    def vendor():
        return flash_attn_with_kvcache(
            q=q, k_cache=k, v_cache=v, block_table=block_table,
            cache_seqlens=seq_lens, softmax_scale=scale, causal=True,
        )

    reference = vendor()
    measurements = {"vendor": _measure(
        vendor, warmup=warmup, iterations=iterations, rounds=rounds
    )}
    direct = lambda: extension.paged_decode(
        q, k, v, block_table, seq_lens, scale,
        pages_per_seq * page_size, stream, 0,
    )
    direct_out = direct()
    direct_error = (direct_out.float() - reference.float()).abs()
    measurements["m1_direct"] = _measure(
        direct, warmup=warmup, iterations=iterations, rounds=rounds
    )
    rows_block = 32 if q_heads // kv_heads == 8 else 16
    split_results = {}
    for np_value in nparts:
        chunk_len = math.ceil(seqlen / np_value / rows_block) * rows_block
        run = lambda np_value=np_value, chunk_len=chunk_len: extension.paged_decode_split(
            q, k, v, block_table, seq_lens, scale, stream, np_value, chunk_len,
        )
        output = run()
        error = (output.float() - reference.float()).abs()
        timing = _measure(
            run, warmup=warmup, iterations=iterations, rounds=rounds
        )
        split_results[str(np_value)] = {
            **timing,
            "chunk_len": chunk_len,
            "max_abs_error": error.max().item(),
            "mean_abs_error": error.mean().item(),
            "all_finite": bool(torch.isfinite(output).all().item()),
            "speedup_vs_vendor": (
                measurements["vendor"]["median_ms"] / timing["median_ms"]
            ),
        }

    result = {
        "batch": batch,
        "seqlen": seqlen,
        "head_dim": head_dim,
        "q_heads": q_heads,
        "kv_heads": kv_heads,
        "gqa": q_heads // kv_heads,
        "dtype": str(dtype),
        "page_size": page_size,
        "cache_gib": (2 * page_count * page_size * kv_heads * head_dim
                      * torch.empty((), dtype=dtype).element_size()) / 2**30,
        "vendor": measurements["vendor"],
        "m1_direct": {
            **measurements["m1_direct"],
            "max_abs_error": direct_error.max().item(),
            "mean_abs_error": direct_error.mean().item(),
            "all_finite": bool(torch.isfinite(direct_out).all().item()),
            "speedup_vs_vendor": (
                measurements["vendor"]["median_ms"]
                / measurements["m1_direct"]["median_ms"]
            ),
        },
        "m1_split": split_results,
    }
    del q, k, v, block_table, seq_lens, reference, direct_out
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--seqlens", type=int, nargs="+",
                        default=[512, 2048, 8192, 16384])
    parser.add_argument("--nparts", type=int, nargs="+", default=[1, 4, 16, 64])
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--max-seconds", type=int, default=900)
    args = parser.parse_args()
    if min(*args.batches, *args.seqlens, *args.nparts, args.iterations,
           args.rounds, args.max_seconds) <= 0:
        parser.error("all workload and timing values must be positive")
    if any(n > 64 or n & (n - 1) for n in args.nparts):
        parser.error("nparts must be powers of two <= 64")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one available C500 device")
    extension = _load_extension()
    started = time.monotonic()
    payload = {
        "schema_version": 1,
        "kind": "c500_decode_crossover",
        "started_unix": time.time(),
        "torch": torch.__version__,
        "vllm": importlib.metadata.version("vllm"),
        "device": torch.cuda.get_device_name(0),
        "memory_total_bytes": torch.cuda.get_device_properties(0).total_memory,
        "measurement": "kernel_event_time_excludes_vllm_and_model_load",
        "settings": vars(args) | {"output": str(args.output)},
        "cases": [],
        "status": "running",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for batch in args.batches:
        for seqlen in args.seqlens:
            if time.monotonic() - started > args.max_seconds:
                payload["status"] = "time_budget_reached"
                args.output.write_text(json.dumps(payload, indent=2) + "\n",
                                       encoding="utf-8")
                return 2
            print(f"CASE B={batch} S={seqlen}", flush=True)
            case = _case(
                extension, batch=batch, seqlen=seqlen, head_dim=128,
                q_heads=16, kv_heads=4, page_size=16, dtype=torch.float16,
                nparts=args.nparts, warmup=args.warmup,
                iterations=args.iterations, rounds=args.rounds,
            )
            payload["cases"].append(case)
            payload["elapsed_seconds"] = time.monotonic() - started
            tmp = args.output.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            tmp.replace(args.output)
            best = min(case["m1_split"].items(), key=lambda item: item[1]["median_ms"])
            print(
                f"  vendor={case['vendor']['median_ms']:.6f}ms "
                f"direct={case['m1_direct']['median_ms']:.6f}ms "
                f"best_split=np{best[0]}:{best[1]['median_ms']:.6f}ms "
                f"speedup={best[1]['speedup_vs_vendor']:.3f}x "
                f"maxerr={best[1]['max_abs_error']:.3g}",
                flush=True,
            )
    payload["status"] = "complete"
    payload["elapsed_seconds"] = time.monotonic() - started
    payload["finished_unix"] = time.time()
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"SWEEP_DONE cases={len(payload['cases'])} output={args.output}", flush=True)


if __name__ == "__main__":
    main()
