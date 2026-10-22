"""A/B-test runtime-loop and compile-time-unrolled split-KV combine on C500."""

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
from torch.profiler import ProfilerActivity, profile

from local_paths import NATIVE_DIR


def load_extension():
    path = NATIVE_DIR / "mxmmain.so"
    spec = importlib.util.spec_from_file_location("mxmmain", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load native extension: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_payload(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def profile_kernels(run, calls: int) -> dict:
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        for _ in range(calls):
            run()
        torch.cuda.synchronize()
    events = [
        event for event in trace.events()
        if "paged_decode_v3<" in event.name
        or "split_combine(" in event.name
        or "split_combine_unrolled<" in event.name
    ]
    totals: dict[str, list[float]] = {"split": [], "combine": []}
    for event in events:
        if "paged_decode_v3<" in event.name:
            totals["split"].append(float(event.device_time_total))
        else:
            totals["combine"].append(float(event.device_time_total))
    if any(len(samples) != calls for samples in totals.values()):
        raise RuntimeError(
            f"unexpected profiler events: calls={calls}, "
            f"split={len(totals['split'])}, combine={len(totals['combine'])}, "
            f"names={[event.name for event in events]}"
        )
    return {
        name: {
            "median_us": statistics.median(samples),
            "samples_us": samples,
        }
        for name, samples in totals.items()
    }


def benchmark_arm(run, warmup: int, rounds: int, iterations: int) -> list[float]:
    for _ in range(warmup):
        run()
    torch.cuda.synchronize()
    samples = []
    for _ in range(rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            run()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / iterations)
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 16])
    parser.add_argument("--seqlens", type=int, nargs="+", default=[128, 512, 2048, 8192])
    parser.add_argument("--nparts", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--max-seconds", type=int, default=240)
    args = parser.parse_args()
    counts = [*args.batches, *args.seqlens, *args.nparts, args.warmup,
              args.rounds, args.iterations, args.max_seconds]
    if min(counts) <= 0:
        parser.error("all sizes and repetition counts must be positive")
    if any(n & (n - 1) or n > 64 for n in args.nparts):
        parser.error("nparts must be powers of two <= 64")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one visible C500")
    if "C500" not in torch.cuda.get_device_name(0):
        raise RuntimeError(f"expected C500, got {torch.cuda.get_device_name(0)}")

    extension = load_extension()
    payload = {
        "schema_version": 1,
        "kind": "c500_unrolled_combine_ab",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "measurement": "randomized_interleaved_cuda_event_rounds",
        "settings": vars(args) | {"output": str(args.output)},
        "fixed_shape": {
            "q_heads": 16,
            "gqa": 8,
            "head_dim": 128,
            "page_size": 16,
            "dtype": "float16",
            "unified_max_mode": 2,
        },
        "cases": [],
        "status": "running",
        "started_unix": time.time(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    rng = random.Random(20261024)

    for batch in args.batches:
        for seqlen in args.seqlens:
            if time.monotonic() - started >= args.max_seconds:
                payload["status"] = "time_budget_reached"
                break
            page_size, q_heads, gqa, head_dim = 16, 16, 8, 128
            kv_heads = q_heads // gqa
            pages_per_sequence = math.ceil(seqlen / page_size)
            page_count = batch * pages_per_sequence
            torch.manual_seed(20261024 + batch * 101 + seqlen)
            q = torch.randn(batch, 1, q_heads, head_dim, device="cuda",
                            dtype=torch.float16) * 0.25
            k = torch.randn(page_count, page_size, kv_heads, head_dim,
                            device="cuda", dtype=torch.float16) * 0.25
            v = torch.randn_like(k)
            block_table = torch.randperm(page_count, device="cuda", dtype=torch.int32)
            block_table = block_table.reshape(batch, pages_per_sequence)
            seq_lens = torch.full((batch,), seqlen, device="cuda", dtype=torch.int32)
            stream = torch.cuda.current_stream().cuda_stream

            for nparts in [n for n in args.nparts if n <= pages_per_sequence]:
                if time.monotonic() - started >= args.max_seconds:
                    payload["status"] = "time_budget_reached"
                    break
                chunk_len = math.ceil(seqlen / nparts / page_size) * page_size
                baseline = lambda: extension.paged_decode_split(
                    q, k, v, block_table, seq_lens, head_dim ** -0.5,
                    stream, nparts, chunk_len,
                )
                unrolled = lambda: extension.paged_decode_split_unrolled(
                    q, k, v, block_table, seq_lens, head_dim ** -0.5,
                    stream, nparts, chunk_len,
                )
                expected = baseline()
                actual = unrolled()
                torch.cuda.synchronize()
                error = (actual.float() - expected.float()).abs()
                max_error = float(error.max().item())
                if not torch.isfinite(actual).all().item() or max_error > 2e-2:
                    raise RuntimeError(
                        f"correctness failure B={batch} S={seqlen} NP={nparts}: "
                        f"max_abs_error={max_error}"
                    )

                if seqlen <= 512:
                    profiling = {
                        "baseline": profile_kernels(baseline, 7),
                        "unrolled": profile_kernels(unrolled, 7),
                    }
                else:
                    profiling = None

                arms = {"baseline": baseline, "unrolled": unrolled}
                samples = {name: [] for name in arms}
                for _ in range(args.rounds):
                    names = list(arms)
                    rng.shuffle(names)
                    for name in names:
                        samples[name].extend(
                            benchmark_arm(
                                arms[name], warmup=0, rounds=1,
                                iterations=args.iterations,
                            )
                        )
                medians = {
                    name: statistics.median(values) for name, values in samples.items()
                }
                case = {
                    "batch": batch,
                    "seqlen": seqlen,
                    "nparts": nparts,
                    "chunk_len": chunk_len,
                    "max_abs_error_vs_baseline": max_error,
                    "baseline": {
                        "median_us": medians["baseline"],
                        "samples_us": samples["baseline"],
                    },
                    "unrolled": {
                        "median_us": medians["unrolled"],
                        "samples_us": samples["unrolled"],
                    },
                    "speedup_unrolled_vs_baseline": medians["baseline"] / medians["unrolled"],
                    "profiled_kernel_us": profiling,
                }
                payload["cases"].append(case)
                payload["elapsed_seconds"] = time.monotonic() - started
                write_payload(args.output, payload)
                print(
                    f"CASE B={batch} S={seqlen} NP={nparts} "
                    f"base={medians['baseline']:.3f}us "
                    f"unrolled={medians['unrolled']:.3f}us "
                    f"gain={case['speedup_unrolled_vs_baseline']:.3f}x "
                    f"err={max_error:.3g}",
                    flush=True,
                )

            if payload["status"] == "time_budget_reached":
                break
            del q, k, v, block_table, seq_lens
            gc.collect()
            torch.cuda.empty_cache()
        if payload["status"] == "time_budget_reached":
            break

    if payload["status"] == "running":
        payload["status"] = "complete"
    payload["elapsed_seconds"] = time.monotonic() - started
    payload["finished_unix"] = time.time()
    write_payload(args.output, payload)
    torch.cuda.synchronize()
    print(
        f"DONE status={payload['status']} cases={len(payload['cases'])} "
        f"elapsed={payload['elapsed_seconds']:.1f}s output={args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
