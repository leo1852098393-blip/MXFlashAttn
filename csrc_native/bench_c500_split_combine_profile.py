"""Profile split-KV decode and its combine kernel on one MetaX C500."""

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


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def write_payload(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def profile_case(extension, q, k, v, block_table, seq_lens, *, nparts, chunk_len,
                 profile_calls, warmup, event_rounds, event_iterations):
    stream = torch.cuda.current_stream().cuda_stream

    def run():
        return extension.paged_decode_split(
            q, k, v, block_table, seq_lens, q.shape[-1] ** -0.5,
            stream, nparts, chunk_len,
        )

    for _ in range(warmup):
        output = run()
    torch.cuda.synchronize()
    if not bool(torch.isfinite(output).all().item()):
        raise RuntimeError(f"non-finite output for NP={nparts}")

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        for _ in range(profile_calls):
            run()
        torch.cuda.synchronize()

    kernel_events = [
        event for event in trace.events()
        if "paged_decode_v3<" in event.name or "split_combine(" in event.name
    ]
    split_us = [
        float(event.device_time_total)
        for event in kernel_events if "paged_decode_v3<" in event.name
    ]
    combine_us = [
        float(event.device_time_total)
        for event in kernel_events if "split_combine(" in event.name
    ]
    if len(split_us) != profile_calls or len(combine_us) != profile_calls:
        names = [event.name for event in kernel_events]
        raise RuntimeError(
            f"expected {profile_calls} split and combine events, got "
            f"{len(split_us)} and {len(combine_us)}; events={names}"
        )

    call_us = []
    for _ in range(event_rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(event_iterations):
            run()
        end.record()
        end.synchronize()
        call_us.append(start.elapsed_time(end) * 1000 / event_iterations)

    split_median = statistics.median(split_us)
    combine_median = statistics.median(combine_us)
    return {
        "nparts": nparts,
        "chunk_len": chunk_len,
        "profile_calls": profile_calls,
        "split_kernel_us": {
            "median": split_median,
            "p95": percentile(split_us, 0.95),
            "samples": split_us,
        },
        "combine_kernel_us": {
            "median": combine_median,
            "p95": percentile(combine_us, 0.95),
            "samples": combine_us,
        },
        "kernel_sum_us": {
            "median": statistics.median(
                [split + combine for split, combine in zip(split_us, combine_us, strict=True)]
            ),
        },
        "combine_fraction_of_kernel_sum": combine_median / (split_median + combine_median),
        "two_kernel_cuda_event_us": {
            "median": statistics.median(call_us),
            "p95": percentile(call_us, 0.95),
            "samples": call_us,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 16])
    parser.add_argument("--seqlens", type=int, nargs="+", default=[128, 512, 2048, 8192])
    parser.add_argument("--nparts", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--profile-calls", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--event-rounds", type=int, default=7)
    parser.add_argument("--event-iterations", type=int, default=20)
    parser.add_argument("--max-seconds", type=int, default=240)
    args = parser.parse_args()
    counts = [*args.batches, *args.seqlens, *args.nparts, args.profile_calls,
              args.warmup, args.event_rounds, args.event_iterations, args.max_seconds]
    if min(counts) <= 0:
        parser.error("all sizes and repetition counts must be positive")
    if any(n & (n - 1) for n in args.nparts):
        parser.error("nparts must be powers of two")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one visible C500")
    if "C500" not in torch.cuda.get_device_name(0):
        raise RuntimeError(f"expected C500, got {torch.cuda.get_device_name(0)}")

    extension = load_extension()
    payload = {
        "schema_version": 1,
        "kind": "c500_split_combine_kernel_profile",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "measurement": (
            "torch.profiler device kernel durations plus CUDA-event timing "
            "around the combined split+combine call"
        ),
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
    rng = random.Random(20261023)
    for batch in args.batches:
        for seqlen in args.seqlens:
            if time.monotonic() - started >= args.max_seconds:
                payload["status"] = "time_budget_reached"
                break
            page_size, q_heads, gqa, head_dim = 16, 16, 8, 128
            kv_heads = q_heads // gqa
            pages_per_sequence = math.ceil(seqlen / page_size)
            page_count = batch * pages_per_sequence
            torch.manual_seed(20261023 + batch * 101 + seqlen)
            q = torch.randn(batch, 1, q_heads, head_dim, device="cuda",
                            dtype=torch.float16) * 0.25
            k = torch.randn(page_count, page_size, kv_heads, head_dim,
                            device="cuda", dtype=torch.float16) * 0.25
            v = torch.randn_like(k)
            block_table = torch.randperm(page_count, device="cuda", dtype=torch.int32)
            block_table = block_table.reshape(batch, pages_per_sequence)
            seq_lens = torch.full((batch,), seqlen, device="cuda", dtype=torch.int32)

            np_values = [n for n in args.nparts if n <= pages_per_sequence]
            rng.shuffle(np_values)
            for nparts in np_values:
                if time.monotonic() - started >= args.max_seconds:
                    payload["status"] = "time_budget_reached"
                    break
                chunk_len = math.ceil(seqlen / nparts / page_size) * page_size
                result = profile_case(
                    extension, q, k, v, block_table, seq_lens,
                    nparts=nparts, chunk_len=chunk_len,
                    profile_calls=args.profile_calls, warmup=args.warmup,
                    event_rounds=args.event_rounds,
                    event_iterations=args.event_iterations,
                )
                result.update({"batch": batch, "seqlen": seqlen})
                payload["cases"].append(result)
                payload["elapsed_seconds"] = time.monotonic() - started
                write_payload(args.output, payload)
                print(
                    f"CASE B={batch} S={seqlen} NP={nparts} "
                    f"split={result['split_kernel_us']['median']:.3f}us "
                    f"combine={result['combine_kernel_us']['median']:.3f}us "
                    f"combine_fraction={result['combine_fraction_of_kernel_sum']:.1%} "
                    f"two_kernel={result['two_kernel_cuda_event_us']['median']:.3f}us",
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
