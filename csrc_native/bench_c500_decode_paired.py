"""Paired, randomized C500 vendor/M1 timing for short-context crossover cases."""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import random
import statistics
import time
from pathlib import Path

import torch
from vllm_metax.v1.attention.backends.fa_utils import flash_attn_with_kvcache
from local_paths import NATIVE_DIR


def load_extension():
    path = NATIVE_DIR / "mxmmain.so"
    spec = importlib.util.spec_from_file_location("mxmmain", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load native extension: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--seqlens", type=int, nargs="+", default=[128, 256, 512])
    parser.add_argument("--nparts", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--max-seconds", type=int, default=300)
    parser.add_argument("--q-heads", type=int, default=16,
                        help="query heads; GQA ratio = q_heads / kv_heads")
    parser.add_argument("--kv-heads", type=int, default=4,
                        help="key/value heads; GQA ratio = q_heads / kv_heads")
    args = parser.parse_args()
    if min(*args.batches, *args.seqlens, *args.nparts, args.iterations,
           args.rounds, args.max_seconds) <= 0:
        parser.error("all counts must be positive")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected one available C500")

    extension = load_extension()
    payload = {
        "schema_version": 1,
        "kind": "c500_paired_decode_timing",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "measurement": "randomized_interleaved_cuda_event_rounds",
        "settings": vars(args) | {"output": str(args.output)},
        "cases": [],
        "status": "running",
        "started_unix": time.time(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    randomizer = random.Random(20261022)
    for batch in args.batches:
        for seqlen in args.seqlens:
            if time.monotonic() - started > args.max_seconds:
                payload["status"] = "time_budget_reached"
                break
            page_size, head_dim = 16, 128
            q_heads, kv_heads = args.q_heads, args.kv_heads
            page_count = batch * math.ceil(seqlen / page_size)
            torch.manual_seed(20261022 + 13 * batch + seqlen)
            q = torch.randn(batch, 1, q_heads, head_dim, device="cuda",
                            dtype=torch.float16) * 0.25
            k = torch.randn(page_count, page_size, kv_heads, head_dim,
                            device="cuda", dtype=torch.float16) * 0.25
            v = torch.randn_like(k)
            bt = torch.randperm(page_count, device="cuda", dtype=torch.int32)
            bt = bt.reshape(batch, -1)
            sl = torch.full((batch,), seqlen, device="cuda", dtype=torch.int32)
            scale = head_dim ** -0.5
            stream = torch.cuda.current_stream().cuda_stream

            def vendor():
                return flash_attn_with_kvcache(
                    q=q, k_cache=k, v_cache=v, block_table=bt,
                    cache_seqlens=sl, softmax_scale=scale, causal=True,
                )

            reference = vendor()
            arms = {"vendor": vendor}
            for np_value in args.nparts:
                chunk = math.ceil(seqlen / np_value / 16) * 16
                arms[f"m1_np{np_value}"] = (
                    lambda np_value=np_value, chunk=chunk:
                    extension.paged_decode_split(
                        q, k, v, bt, sl, scale, stream, np_value, chunk
                    )
                )

            quality = {}
            for name, run in arms.items():
                output = run()
                error = (output.float() - reference.float()).abs()
                quality[name] = {
                    "max_abs_error": error.max().item(),
                    "mean_abs_error": error.mean().item(),
                    "all_finite": bool(torch.isfinite(output).all().item()),
                }
                for _ in range(args.warmup):
                    run()
            torch.cuda.synchronize()
            samples = {name: [] for name in arms}
            for _ in range(args.rounds):
                names = list(arms)
                randomizer.shuffle(names)
                for name in names:
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(args.iterations):
                        arms[name]()
                    end.record()
                    end.synchronize()
                    samples[name].append(start.elapsed_time(end) / args.iterations)

            medians = {name: statistics.median(values)
                       for name, values in samples.items()}
            case = {
                "batch": batch,
                "seqlen": seqlen,
                "gqa": q_heads // kv_heads,
                "dtype": "float16",
                "physical_page_mapping": "random_permutation",
                "quality": quality,
                "arms": {
                    name: {
                        "median_ms": medians[name],
                        "min_ms": min(values),
                        "max_ms": max(values),
                        "rounds_ms": values,
                        "speedup_vs_vendor": medians["vendor"] / medians[name],
                    }
                    for name, values in samples.items()
                },
            }
            payload["cases"].append(case)
            payload["elapsed_seconds"] = time.monotonic() - started
            tmp = args.output.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            tmp.replace(args.output)
            best = max((key, value["speedup_vs_vendor"])
                       for key, value in case["arms"].items()
                       if key != "vendor")
            print(
                f"CASE B={batch} S={seqlen} vendor={medians['vendor']:.6f}ms "
                f"best={best[0]} {best[1]:.3f}x",
                flush=True,
            )
        if payload["status"] == "time_budget_reached":
            break
    if payload["status"] == "running":
        payload["status"] = "complete"
    payload["elapsed_seconds"] = time.monotonic() - started
    payload["finished_unix"] = time.time()
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"PAIRED_DONE status={payload['status']} cases={len(payload['cases'])}",
          flush=True)


if __name__ == "__main__":
    main()
