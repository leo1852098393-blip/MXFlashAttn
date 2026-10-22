"""Compare C500 split-decode softmax modes on identical inputs."""
from __future__ import annotations

import argparse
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


def load_extension():
    path = NATIVE_DIR / "mxmmain.so"
    spec = importlib.util.spec_from_file_location("mxmmain", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load native extension: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def measure(fn, warmup: int, iterations: int, rounds: int) -> dict:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) / iterations)
    return {
        "median_ms": statistics.median(values),
        "rounds_ms": values,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--seqlens", type=int, nargs="+", default=[128, 512, 2048, 8192])
    parser.add_argument("--dtypes", nargs="+", choices=["fp16", "bf16"],
                        default=["fp16", "bf16"])
    parser.add_argument("--q-scales", type=float, nargs="+", default=[0.25, 16.0, 128.0])
    parser.add_argument("--nparts", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--max-seconds", type=int, default=360)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected one available C500")
    extension = load_extension()
    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16}
    payload = {
        "schema_version": 1,
        "kind": "c500_split_softmax_mode_ablation",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "settings": vars(args) | {"output": str(args.output)},
        "cases": [],
        "status": "running",
        "started_unix": time.time(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    for dtype_name in args.dtypes:
        dtype = dtype_map[dtype_name]
        for batch in args.batches:
            for seqlen in args.seqlens:
                for q_scale in args.q_scales:
                    if time.monotonic() - started >= args.max_seconds:
                        payload["status"] = "time_budget_reached"
                        break
                    page_size, head_dim, q_heads, kv_heads = 16, 128, 16, 4
                    pages_per_seq = math.ceil(seqlen / page_size)
                    page_count = batch * pages_per_seq
                    seed = 20261022 + batch * 1009 + seqlen * 3 + int(q_scale * 10)
                    torch.manual_seed(seed)
                    q = torch.randn(batch, 1, q_heads, head_dim,
                                    device="cuda", dtype=dtype) * q_scale
                    k = torch.randn(page_count, page_size, kv_heads, head_dim,
                                    device="cuda", dtype=dtype) * 0.25
                    v = torch.randn_like(k)
                    bt = torch.randperm(page_count, device="cuda", dtype=torch.int32)
                    bt = bt.reshape(batch, pages_per_seq)
                    sl = torch.full((batch,), seqlen, device="cuda", dtype=torch.int32)
                    scale = head_dim ** -0.5
                    stream = torch.cuda.current_stream().cuda_stream
                    reference = flash_attn_with_kvcache(
                        q=q, k_cache=k, v_cache=v, block_table=bt,
                        cache_seqlens=sl, softmax_scale=scale, causal=True,
                    )
                    rows_block = 32 if q_heads // kv_heads == 8 else 16
                    chunk = math.ceil(seqlen / args.nparts / rows_block) * rows_block
                    arms = {}
                    for mode in (0, 1, 2):
                        def run(mode=mode):
                            os.environ["MXFA_M1_UM"] = str(mode)
                            return extension.paged_decode_split(
                                q, k, v, bt, sl, scale, stream, args.nparts, chunk,
                            )
                        arms[str(mode)] = run
                    measurements, quality = {}, {}
                    for mode, run in arms.items():
                        output = run()
                        diff = (output.float() - reference.float()).abs()
                        finite = bool(torch.isfinite(output).all().item())
                        quality[mode] = {
                            "finite": finite,
                            "max_abs_error": diff.max().item(),
                            "mean_abs_error": diff.mean().item(),
                        }
                        measurements[mode] = measure(
                            run, args.warmup, args.iterations, args.rounds,
                        )
                    case = {
                        "batch": batch,
                        "seqlen": seqlen,
                        "gqa": q_heads // kv_heads,
                        "head_dim": head_dim,
                        "dtype": dtype_name,
                        "q_scale": q_scale,
                        "nparts": args.nparts,
                        "chunk_len": chunk,
                        "quality": quality,
                        "timing": measurements,
                    }
                    payload["cases"].append(case)
                    payload["elapsed_seconds"] = time.monotonic() - started
                    tmp = args.output.with_suffix(".tmp")
                    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                    tmp.replace(args.output)
                    print(
                        f"CASE dtype={dtype_name} B={batch} S={seqlen} "
                        f"qscale={q_scale:g} err="
                        f"{max(x['max_abs_error'] for x in quality.values()):.4g} "
                        f"ms=" + ",".join(
                            f"UM{mode}:{measurements[mode]['median_ms']:.6f}"
                            for mode in ("0", "1", "2")
                        ),
                        flush=True,
                    )
                if payload["status"] == "time_budget_reached":
                    break
            if payload["status"] == "time_budget_reached":
                break
        if payload["status"] == "time_budget_reached":
            break
    if payload["status"] == "running":
        payload["status"] = "complete"
    payload["elapsed_seconds"] = time.monotonic() - started
    payload["finished_unix"] = time.time()
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"SOFTMAX_MODES_DONE status={payload['status']} cases={len(payload['cases'])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
