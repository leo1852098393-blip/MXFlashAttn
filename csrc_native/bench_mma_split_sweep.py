"""Interleaved split-count sweep for the C500 MMA decode prototype."""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import statistics
import time
from pathlib import Path

import torch

from local_paths import NATIVE_DIR


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_extension(so_name):
    module_name = so_name[:-3] if so_name.endswith(".so") else so_name
    spec = importlib.util.spec_from_file_location(
        module_name, os.path.join(str(NATIVE_DIR), so_name)
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--seqlens", type=int, nargs="+", default=[128, 512, 2048, 4096, 8192])
    parser.add_argument("--gq", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--splits", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--warmup-rounds", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--seed", type=int, default=20261024)
    parser.add_argument("--mma-so", default="mxmmadec_w2.so")
    parser.add_argument("--mma-nwarp", type=int, default=2)
    parser.add_argument("--source-commit", default="unknown")
    parser.add_argument("--experiment-manifest-sha256", default=None)
    args = parser.parse_args()

    if any(split < 1 for split in args.splits):
        parser.error("--splits values must be positive")
    if args.warmup_rounds < 0:
        parser.error("--warmup-rounds must be non-negative")
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.mma_nwarp < 1:
        parser.error("--mma-nwarp must be positive")

    benchmark_path = Path(__file__).resolve()
    mma_path = (NATIVE_DIR / args.mma_so).resolve()
    mma = load_extension(args.mma_so)
    from vllm_metax.v1.attention.backends.fa_utils import flash_attn_with_kvcache

    d = args.head_dim
    stream = torch.cuda.current_stream().cuda_stream
    rng = random.Random(args.seed)
    payload = {
        "schema_version": 2,
        "kind": "mma_split_sweep_interleaved",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "source": {
            "commit": args.source_commit,
            "benchmark_path": str(benchmark_path),
            "benchmark_sha256": sha256_file(benchmark_path),
            "mma_so_path": str(mma_path),
            "mma_so_sha256": sha256_file(mma_path),
        },
        "experiment_manifest_sha256": args.experiment_manifest_sha256,
        "settings": {
            "batches": args.batches,
            "seqlens": args.seqlens,
            "gq": args.gq,
            "splits": args.splits,
            "kv_heads": args.kv_heads,
            "head_dim": d,
            "page_size": args.page_size,
            "warmup_rounds": args.warmup_rounds,
            "rounds": args.rounds,
            "seed": args.seed,
            "mma_so": args.mma_so,
            "mma_nwarp": args.mma_nwarp,
        },
        "cases": [],
        "status": "running",
        "started_at_unix": time.time(),
    }

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def normalize_output(value):
        value = value.float()
        if value.ndim == 4 and value.shape[1] == 1:
            value = value.squeeze(1)
        return value

    save()
    for gq in args.gq:
        hkv = args.kv_heads
        hq = hkv * gq
        scale = d**-0.5
        for batch in args.batches:
            for seqlen in args.seqlens:
                torch.manual_seed(args.seed + batch * 100003 + seqlen * 97 + gq)
                q = torch.randn(batch, 1, hq, d, device="cuda", dtype=torch.float16) * 0.25
                page_count = batch * math.ceil(seqlen / args.page_size)
                k = torch.randn(
                    page_count, args.page_size, hkv, d,
                    device="cuda", dtype=torch.float16,
                ) * 0.25
                v = torch.randn_like(k)
                bt = torch.randperm(page_count, device="cuda", dtype=torch.int32)
                bt = bt.reshape(batch, -1)
                sl = torch.full((batch,), seqlen, device="cuda", dtype=torch.int32)
                output = torch.empty(batch, hq, d, device="cuda", dtype=torch.float16)
                mma_buffers = {}

                for split_count in args.splits:
                    mma_buffers[split_count] = (
                        torch.zeros(
                            split_count, batch, hkv, gq, d,
                            device="cuda", dtype=torch.float32,
                        ),
                        torch.zeros(
                            split_count, batch, hkv, gq, 4,
                            device="cuda", dtype=torch.float32,
                        ),
                    )

                def run_mma(split_count):
                    o_scratch, lse_scratch = mma_buffers[split_count]
                    mma.decode(
                        q.data_ptr(), k.data_ptr(), v.data_ptr(), output.data_ptr(),
                        batch, page_count * args.page_size, hq, hkv, d, gq, scale, 5,
                        bt.data_ptr(), sl.data_ptr(), args.page_size, bt.stride(0),
                        0, split_count, o_scratch.data_ptr(), lse_scratch.data_ptr(),
                        stream,
                    )
                    if split_count > 1:
                        mma.combine(
                            o_scratch.data_ptr(), lse_scratch.data_ptr(),
                            output.data_ptr(), batch, hkv, gq, d, split_count, stream,
                        )
                    return output

                def run_vendor():
                    return flash_attn_with_kvcache(
                        q=q, k_cache=k, v_cache=v, block_table=bt,
                        cache_seqlens=sl, softmax_scale=scale, causal=True,
                    )

                functions = {
                    f"mma_s{split_count}": (
                        lambda split_count=split_count: run_mma(split_count)
                    )
                    for split_count in args.splits
                }
                functions["vendor"] = run_vendor

                outputs = {}
                for name, fn in functions.items():
                    outputs[name] = normalize_output(fn()).clone()
                torch.cuda.synchronize()

                reference = outputs["vendor"]
                quality = {}
                for name, got in outputs.items():
                    quality[name] = {
                        "max_abs_err_vs_vendor": (got - reference).abs().max().item(),
                        "all_finite": bool(torch.isfinite(got).all().item()),
                    }

                samples = {name: [] for name in functions}
                for _ in range(args.warmup_rounds):
                    order = list(functions)
                    rng.shuffle(order)
                    for name in order:
                        functions[name]()
                torch.cuda.synchronize()

                for _ in range(args.rounds):
                    order = list(functions)
                    rng.shuffle(order)
                    for name in order:
                        start = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        start.record()
                        functions[name]()
                        end.record()
                        torch.cuda.synchronize()
                        samples[name].append(start.elapsed_time(end))

                vendor_ms = statistics.median(samples["vendor"])
                split_results = []
                for split_count in args.splits:
                    name = f"mma_s{split_count}"
                    mma_ms = statistics.median(samples[name])
                    split_results.append({
                        "splits": split_count,
                        "mma_ms": mma_ms,
                        "vendor_ms": vendor_ms,
                        "mma_over_vendor": mma_ms / vendor_ms,
                        "quality": quality[name],
                        "sample_count": len(samples[name]),
                    })

                case = {
                    "gq": gq,
                    "batch": batch,
                    "seqlen": seqlen,
                    "kv_heads": hkv,
                    "q_heads": hq,
                    "head_dim": d,
                    "page_size": args.page_size,
                    "quality": quality,
                    "timing_samples_ms": {
                        name: list(values) for name, values in samples.items()
                    },
                    "variants": split_results,
                }
                payload["cases"].append(case)
                best = min(split_results, key=lambda item: item["mma_over_vendor"])
                print(
                    "CASE "
                    f"GQ={gq} B={batch} S={seqlen} "
                    f"best_split={best['splits']} "
                    f"mma={best['mma_ms']:.6f}ms "
                    f"vendor={vendor_ms:.6f}ms "
                    f"ratio={best['mma_over_vendor']:.4f} "
                    f"max_abs_err={best['quality']['max_abs_err_vs_vendor']:.6g}",
                    flush=True,
                )
                save()

    payload["status"] = "ok"
    payload["finished_at_unix"] = time.time()
    save()
    print("WROTE", args.output, flush=True)


if __name__ == "__main__":
    main()
