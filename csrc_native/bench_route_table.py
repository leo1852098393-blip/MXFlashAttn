"""Rebuild the routing table with the faithful instrument.

The routing table of section 4.6 of the ceiling document was built from
`bench_mma_split_sweep.py`, which times the operator with a host side event
window.  That window contains the launch latency of the first kernel, and the
launch latency is different for every arm: our arm is two pybind calls with
twenty parameters, the vendor's arm is one Python call.  The bias was larger
than the effect the table was supposed to measure.

This script measures the same sweep the way a worker runs it:

  * the operator is captured into a CUDA graph and replayed, so the measurement
    contains no host side launch latency at all;
  * the L2 is flushed before every timed call, so the KV cache is cold, which
    is what a decode step sees between two attention calls;
  * the pages of the KV cache are scattered, which is what a real pool hands
    out, and which is what costs the tensor core backend four percentage
    points;
  * every arm carries its own split count and its own warp count, so the
    routing table can choose both.

The output has the same schema as `bench_mma_split_sweep.py`, so
`scripts/build_graph_profile.py` consumes it unchanged.

Usage:
    python bench_route_table.py --output route.json \
        --so w1=mxmmadecv16_v7b1.so --so w2=mxmmadecv16_v7b2.so \
        --batches 1 2 4 8 16 32 64 --gq 4 8 --seqlens 128 512 2048 4096 \
        8192 16384 32768 --splits 8 16 32 64
"""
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

from local_paths import NATIVE_DIR


def load_extension(so_name: str):
    """Load a native module whose file name is its module name."""
    spec = importlib.util.spec_from_file_location(
        so_name[:-3] if so_name.endswith(".so") else so_name,
        os.path.join(str(NATIVE_DIR), so_name))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--so", action="append", default=[],
                        help="label=file.so; the label is the warp count of the "
                             "build, repeatable")
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    parser.add_argument("--seqlens", type=int, nargs="+",
                        default=[128, 512, 2048, 4096, 8192, 16384, 32768])
    parser.add_argument("--gq", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--splits", type=int, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--head-dims", type=int, nargs="+", default=[128])
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--flush-mb", type=int, default=512)
    parser.add_argument("--pages", choices=("sequential", "scatter"), default="scatter")
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--source-commit", default="unknown")
    parser.add_argument("--experiment-manifest-sha256", default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected one available C500")

    from vllm_metax.v1.attention.backends.fa_utils import flash_attn_with_kvcache

    flush_buffer = None
    if args.flush_mb > 0:
        flush_buffer = torch.empty(
            (args.flush_mb * 1024 * 1024) // 4, dtype=torch.float32, device="cuda")
        flush_buffer.zero_()
        torch.cuda.synchronize()

    def flush():
        """Evict the KV cache from the L2 without leaving dirty lines."""
        with torch.no_grad():
            flush_buffer.sum()
        torch.cuda.synchronize()

    def timed(fn):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        stop.record()
        torch.cuda.synchronize()
        return float(start.elapsed_time(stop))

    def capture(fn):
        """Capture one call of the operator into a CUDA graph and replay it."""
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        torch.cuda.synchronize()
        return graph

    modules = []
    for spec in args.so:
        label, _, so_name = spec.partition("=")
        modules.append((label, so_name, load_extension(so_name)))

    payload = {
        "schema_version": 3,
        "kind": "mma_split_sweep_interleaved",
        "instrument": "graph replay, L2 flushed, pages " + args.pages,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "source": {
            "commit": args.source_commit,
            "benchmark_path": str(Path(__file__).resolve()),
            "mma_so": {label: so for label, so, _ in modules},
        },
        "experiment_manifest_sha256": args.experiment_manifest_sha256,
        "settings": {
            "batches": args.batches,
            "seqlens": args.seqlens,
            "gq": args.gq,
            "splits": args.splits,
            "head_dims": args.head_dims,
            "kv_heads": args.kv_heads,
            "page_size": args.page_size,
            "rounds": args.rounds,
            "warmup": args.warmup,
            "flush_mb": args.flush_mb,
            "pages": args.pages,
            "seed": args.seed,
            "mode": "graph",
        },
        "cases": [],
        "status": "running",
        "started_at_unix": time.time(),
    }

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    save()
    for head_dim in args.head_dims:
        for gq in args.gq:
            hkv = args.kv_heads
            hq = hkv * gq
            d = head_dim
            scale = d ** -0.5
            for batch in args.batches:
                for seqlen in args.seqlens:
                    torch.manual_seed(args.seed + batch * 100003 + seqlen * 97 + gq + d)
                    q = torch.randn(batch, 1, hq, d, device="cuda", dtype=torch.float16) * 0.25
                    page_count = batch * math.ceil(seqlen / args.page_size)
                    k = torch.randn(page_count, args.page_size, hkv, d,
                                    device="cuda", dtype=torch.float16) * 0.25
                    v = torch.randn_like(k)
                    if args.pages == "sequential":
                        bt = torch.arange(page_count, device="cuda",
                                          dtype=torch.int32).reshape(batch, -1)
                    else:
                        bt = torch.randperm(page_count, device="cuda",
                                            dtype=torch.int32).reshape(batch, -1)
                    sl = torch.full((batch,), seqlen, device="cuda", dtype=torch.int32)
                    output = torch.zeros(batch, hq, d, device="cuda", dtype=torch.float16)

                    arms = {}

                    def make_vendor():
                        def run():
                            return flash_attn_with_kvcache(
                                q=q, k_cache=k, v_cache=v, block_table=bt,
                                cache_seqlens=sl, softmax_scale=scale, causal=True)
                        return run

                    arms["vendor"] = make_vendor()

                    for split_count in args.splits:
                        scratch = (
                            torch.zeros(split_count, batch, hkv, gq, d,
                                        device="cuda", dtype=torch.float32),
                            torch.zeros(split_count, batch, hkv, gq, 4,
                                        device="cuda", dtype=torch.float32),
                        )
                        for label, _so, module in modules:
                            def make_mma(module=module, split_count=split_count,
                                         scratch=scratch):
                                def run():
                                    stream = torch.cuda.current_stream().cuda_stream
                                    module.decode(
                                        q.data_ptr(), k.data_ptr(), v.data_ptr(),
                                        output.data_ptr(), batch, page_count * args.page_size,
                                        hq, hkv, d, gq, scale, 5,
                                        bt.data_ptr(), sl.data_ptr(), args.page_size,
                                        bt.stride(0), 0, split_count,
                                        scratch[0].data_ptr(), scratch[1].data_ptr(), stream)
                                    if split_count > 1:
                                        module.combine(
                                            scratch[0].data_ptr(), scratch[1].data_ptr(),
                                            output.data_ptr(), batch, hkv, gq, d,
                                            split_count, stream)
                                    return output
                                return run
                            arms["mma_s%d_%s" % (split_count, label)] = make_mma()

                    # the quality of every arm against the vendor
                    reference = None
                    quality = {}
                    for name, fn in arms.items():
                        got = fn().float()
                        if got.dim() == 4 and got.shape[1] == 1:
                            got = got.squeeze(1)
                        torch.cuda.synchronize()
                        if reference is None:
                            reference = got.clone()
                            quality[name] = {"max_abs_err_vs_vendor": 0.0,
                                             "all_finite": bool(torch.isfinite(got).all().item())}
                        else:
                            quality[name] = {
                                "max_abs_err_vs_vendor": float((got - reference).abs().max().item()),
                                "all_finite": bool(torch.isfinite(got).all().item()),
                            }

                    samples = {name: [] for name in arms}
                    runners = {}
                    for name, fn in arms.items():
                        graph = capture(fn)
                        runners[name] = (lambda graph=graph: graph.replay())
                    for name, runner in runners.items():
                        for _ in range(args.warmup):
                            runner()
                    torch.cuda.synchronize()
                    for _ in range(args.rounds):
                        for name, runner in runners.items():
                            flush()
                            samples[name].append(timed(runner))

                    case = {
                        "gq": gq,
                        "batch": batch,
                        "seqlen": seqlen,
                        "kv_heads": hkv,
                        "q_heads": hq,
                        "head_dim": d,
                        "page_size": args.page_size,
                        "quality": quality,
                        "timing_samples_ms": samples,
                    }
                    payload["cases"].append(case)
                    vendor_ms = statistics.median(samples["vendor"])
                    best = min(
                        ((n, statistics.median(v)) for n, v in samples.items() if n != "vendor"),
                        key=lambda item: item[1])
                    print("CASE gq=%d b=%d s=%d d=%d best=%s %.4fms vendor %.4fms %+.2f%%"
                          % (gq, batch, seqlen, d, best[0], best[1], vendor_ms,
                             100.0 * (best[1] - vendor_ms) / vendor_ms), flush=True)
                    save()
                    del runners
                    torch.cuda.synchronize()

    payload["status"] = "ok"
    payload["finished_at_unix"] = time.time()
    save()
    print("WROTE", args.output, flush=True)


if __name__ == "__main__":
    main()
