"""Vendor-geometry A/B on the C500: vendor vs legacy M1 vs vendor-geometry M1.

Every arm runs on the same paged-KV workload (random physical page mapping) and
the same shape grid, so the reported GB/s are directly comparable with the
ceiling tables (bytes = 2 * B * S * HKV * HD * sizeof(fp16) for K+V).

Usage:
    python bench_c500_vgeom.py --output out.json \
        --shapes 64:8192:8:128 64:8192:8:64 16:4096:8:128
"""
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


def load_extension(so_name="mxmmain.so"):
    path = NATIVE_DIR / so_name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load native extension: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_shape(text):
    parts = text.split(":")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("shape must be B:S:GQ:HD")
    b, s, gq, hd = (int(p) for p in parts)
    return b, s, gq, hd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shapes", type=parse_shape, nargs="+", required=True)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--splits", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--so", default="mxmmain.so")
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected one available C500")

    extension = load_extension(args.so)
    payload = {
        "schema_version": 1,
        "kind": "c500_vendor_geometry_ab",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "settings": vars(args) | {"output": str(args.output)},
        "cases": [],
        "status": "running",
        "started_unix": time.time(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    randomizer = random.Random(args.seed)
    started = time.monotonic()

    for batch, seqlen, gq, head_dim in args.shapes:
        page_size = args.page_size
        kv_heads = args.kv_heads
        q_heads = kv_heads * gq
        page_count = batch * math.ceil(seqlen / page_size)
        torch.manual_seed(args.seed + 13 * batch + seqlen)
        q = torch.randn(batch, 1, q_heads, head_dim, device="cuda", dtype=torch.float16) * 0.25
        k = torch.randn(page_count, page_size, kv_heads, head_dim,
                        device="cuda", dtype=torch.float16) * 0.25
        v = torch.randn_like(k)
        bt = torch.randperm(page_count, device="cuda", dtype=torch.int32).reshape(batch, -1)
        sl = torch.full((batch,), seqlen, device="cuda", dtype=torch.int32)
        scale = head_dim ** -0.5
        stream = torch.cuda.current_stream().cuda_stream
        kv_bytes = 2 * batch * seqlen * kv_heads * head_dim * 2

        def run_vendor():
            return flash_attn_with_kvcache(
                q=q, k_cache=k, v_cache=v, block_table=bt,
                cache_seqlens=sl, softmax_scale=scale, causal=True,
            )

        arms = {"vendor": run_vendor}
        # legacy M1 geometry (512 threads/CTA for GQ=8) and the new 256-thread one
        for mode in (3, 7, 9, 11, 20, 21, 22, 30, 31, 32, 40, 41, 42, 43):
            arms[f"m1_mode{mode}"] = (
                lambda mode=mode: extension.paged_decode(
                    q, k, v, bt, sl, scale, seqlen, stream, mode)
            )
        for np_value in args.splits:
            if np_value == 1:
                continue
            chunk = math.ceil(seqlen / np_value / 16) * 16
            arms[f"m1_split{np_value}"] = (
                lambda np_value=np_value, chunk=chunk: extension.paged_decode_split(
                    q, k, v, bt, sl, scale, stream, np_value, chunk)
            )
            arms[f"m1v_split{np_value}"] = (
                lambda np_value=np_value, chunk=chunk: extension.paged_decode_split_vgeom(
                    q, k, v, bt, sl, scale, stream, np_value, chunk)
            )

        outputs = {}
        quality = {}
        for name, fn in arms.items():
            try:
                out = fn()
                torch.cuda.synchronize()
            except Exception as exc:  # unsupported configuration
                quality[name] = {"error": f"{type(exc).__name__}: {exc}"}
                continue
            outputs[name] = out.float().clone()
        reference = outputs["vendor"]
        quality["vendor"] = {"reference": True}
        for name, got in outputs.items():
            if name == "vendor":
                continue
            quality[name] = {
                "max_abs_err_vs_vendor": (got - reference).abs().max().item(),
                "all_finite": bool(torch.isfinite(got).all().item()),
            }
        for name, info in quality.items():
            if "error" in info:
                print(f"ARM FAILED {name}: {info['error']}", flush=True)
        del outputs

        for name in list(arms):
            if name not in quality or "error" in quality[name]:
                arms.pop(name)
                continue
            for _ in range(args.warmup):
                arms[name]()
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

        medians = {name: statistics.median(v) for name, v in samples.items()}
        vendor_ms = medians["vendor"]
        case = {
            "batch": batch,
            "seqlen": seqlen,
            "gqa": gq,
            "head_dim": head_dim,
            "kv_heads": kv_heads,
            "page_size": page_size,
            "kv_bytes": kv_bytes,
            "quality": quality,
            "arms": {
                name: {
                    "median_ms": medians[name],
                    "min_ms": min(v),
                    "gbps": kv_bytes / (medians[name] * 1e-3) / 1e9,
                    "vs_vendor_time": medians[name] / vendor_ms,
                    "speedup_vs_vendor": vendor_ms / medians[name],
                    "rounds_ms": v,
                }
                for name, v in samples.items()
            },
        }
        payload["cases"].append(case)
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(args.output)

        best = max((n, a["gbps"]) for n, a in case["arms"].items() if n != "vendor")
        print(
            f"CASE B={batch} S={seqlen} GQ={gq} HD={head_dim} | "
            f"vendor {case['arms']['vendor']['gbps']:.1f} GB/s | "
            f"best {best[0]} {best[1]:.1f} GB/s "
            f"({best[1] / case['arms']['vendor']['gbps']:.3f}x vendor)",
            flush=True,
        )
        for name, arm in case["arms"].items():
            err = quality.get(name, {}).get("max_abs_err_vs_vendor")
            err_txt = "n/a" if err is None else f"{err:.3g}"
            print(f"    {name:16s} {arm['median_ms']:9.4f} ms  {arm['gbps']:8.1f} GB/s  err={err_txt}",
                  flush=True)
        del q, k, v, bt, sl
        gc.collect()
        torch.cuda.empty_cache()

    payload["status"] = "complete"
    payload["elapsed_seconds"] = time.monotonic() - started
    payload["finished_unix"] = time.time()
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("VGEOM_DONE", flush=True)


if __name__ == "__main__":
    main()
