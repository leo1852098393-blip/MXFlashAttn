"""The production shape, measured in the regime a worker runs in.

The operator level benchmarks of this project repeat the operator on the
same tensors, so the KV cache stays in the L2 and the numbers describe a
cache resident read.  A decode step in a real worker streams the model
weights between two attention calls, so the KV cache is cold.  This bench
measures both regimes on the production shape of the serving record:

    batch 1, 4 query heads per KV head, 8 KV heads, head dim 128,
    page size 16, 8192 keys, one request.

Every arm reads the same scattered paged cache through the same block table,
and every arm is timed with CUDA events.  The flushed regime evicts the KV
cache from the L2 before every timed call, which is what a decode step does.

Usage:
    python bench_prod_ab.py --output out.json \
        --so champ=mxmmadecv9_w1npfe.so --so dbl=mxmmadecv16_dbl.so \
        --splits 32 --batch 1 --seqlen 8192 --gq 4 --kv-heads 8 \
        --head-dim 128 --page-size 16 --rounds 21 --flush-mb 512
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import statistics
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
                        help="label=file.so[:splits]; repeatable")
    parser.add_argument("--strip-merge", action="append", default=[],
                        help="labels whose arm runs the decode without the split "
                             "merge, which is how the price of the merge is measured")
    parser.add_argument("--strip-decode", action="append", default=[],
                        help="labels whose arm runs only the split merge, which is "
                             "how the cost of the merge kernel alone is measured")
    parser.add_argument("--splits", type=int, default=32)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seqlen", type=int, default=8192)
    parser.add_argument("--gq", type=int, default=4)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=21)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--flush-mb", type=int, default=512,
                        help="L2 eviction before every flushed call; 0 disables it")
    parser.add_argument("--vendor-splits", type=int, default=0)
    parser.add_argument("--pages", choices=("sequential", "scatter"), default="sequential",
                        help="sequential: every sequence gets a contiguous run of pages, "
                             "which is what a real pool hands out; scatter: a random "
                             "page per sequence, which is the pessimistic case")
    parser.add_argument("--mode", choices=("graph", "eager"), default="graph",
                        help="graph: capture the operator and replay it, which is the "
                             "condition a worker runs in and carries no launch overhead; "
                             "eager: launch it from the host, which adds the launch "
                             "latency to the measurement")
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected one available C500")

    batch, seqlen, gq = args.batch, args.seqlen, args.gq
    hkv, d, ps = args.kv_heads, args.head_dim, args.page_size
    hq = hkv * gq
    splits = max(1, args.splits)
    scale = d ** -0.5
    stream = torch.cuda.current_stream().cuda_stream
    # K and V, fp16, for every key of every sequence.
    kv_bytes = 2 * batch * seqlen * hkv * d * 2

    torch.manual_seed(args.seed)
    q = torch.randn(batch, 1, hq, d, device="cuda", dtype=torch.float16) * 0.25
    page_count = batch * math.ceil(seqlen / ps)
    k = torch.randn(page_count, ps, hkv, d, device="cuda", dtype=torch.float16) * 0.25
    v = torch.randn_like(k)
    # The block table.  A real pool hands out consecutive blocks to one
    # sequence, so the sequential mode is the production shape; the scattered
    # mode is the pessimistic one.
    if args.pages == "sequential":
        bt = torch.arange(page_count, device="cuda", dtype=torch.int32).reshape(batch, -1)
    else:
        bt = torch.randperm(page_count, device="cuda", dtype=torch.int32).reshape(batch, -1)
    sl = torch.full((batch,), seqlen, device="cuda", dtype=torch.int32)
    output = torch.zeros(batch, hq, d, device="cuda", dtype=torch.float16)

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
        """Capture one call of the operator into a CUDA graph.

        A worker runs the decode inside a captured graph, so the operator is
        launched by the graph and not by the host.  Measuring the eager launch
        adds the host side launch latency to the window, and that latency is
        different for every arm, so it can invert the comparison.
        """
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

    arms: dict[str, object] = {}

    def make_vendor():
        def run():
            return flash_attn_with_kvcache(
                q=q, k_cache=k, v_cache=v, block_table=bt,
                cache_seqlens=sl, softmax_scale=scale, causal=True,
                num_splits=args.vendor_splits)
        return run

    arms["vendor"] = make_vendor()

    scratch_o = torch.zeros(splits, batch, hkv, gq, d, device="cuda", dtype=torch.float32)
    scratch_lse = torch.zeros(splits, batch, hkv, gq, 4, device="cuda", dtype=torch.float32)
    scratch_pool = {}
    for spec in args.so:
        label, _, rest = spec.partition("=")
        so_name, _, arm_splits = rest.partition(":")
        arm_splits = int(arm_splits) if arm_splits else splits
        if arm_splits not in scratch_pool:
            scratch_pool[arm_splits] = (
                torch.zeros(arm_splits, batch, hkv, gq, d, device="cuda", dtype=torch.float32),
                torch.zeros(arm_splits, batch, hkv, gq, 4, device="cuda", dtype=torch.float32),
            )
        arm_o, arm_lse = scratch_pool[arm_splits]
        module = load_extension(so_name)
        strip_merge = label in args.strip_merge
        strip_decode = label in args.strip_decode

        def make_mma(module=module, arm_splits=arm_splits, arm_o=arm_o,
                     arm_lse=arm_lse, strip_merge=strip_merge,
                     strip_decode=strip_decode):
            def run():
                # The stream has to be read at call time: a graph capture
                # switches the current stream, and a launch on the stream that
                # was current before the capture is not captured at all.
                stream = torch.cuda.current_stream().cuda_stream
                if not strip_decode:
                    module.decode(
                        q.data_ptr(), k.data_ptr(), v.data_ptr(), output.data_ptr(),
                        batch, page_count * ps, hq, hkv, d, gq, scale, 5,
                        bt.data_ptr(), sl.data_ptr(), ps, bt.stride(0),
                        0, arm_splits, arm_o.data_ptr(), arm_lse.data_ptr(), stream)
                if arm_splits > 1 and (not strip_merge or strip_decode):
                    module.combine(
                        arm_o.data_ptr(), arm_lse.data_ptr(),
                        output.data_ptr(), batch, hkv, gq, d, arm_splits, stream)
                return output
            return run

        arms[label] = make_mma()

    # The reference, and the quality of every arm against it.
    reference = None
    quality: dict[str, dict] = {}
    for name, fn in arms.items():
        got = fn()
        torch.cuda.synchronize()
        got = got.float()
        if got.dim() == 4 and got.shape[1] == 1:
            got = got.squeeze(1)
        if reference is None:
            reference = got
            quality[name] = {"max_abs_err_vs_vendor": 0.0}
        else:
            quality[name] = {
                "max_abs_err_vs_vendor": float((got - reference).abs().max().item()),
                "all_finite": bool(torch.isfinite(got).all().item()),
            }

    payload = {
        "kind": "c500_production_shape_ab",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "settings": {k: (str(v) if isinstance(v, Path) else v)
                     for k, v in vars(args).items()},
        "byte_convention": "2 * B * S * HKV * HD * 2 (K and V, fp16)",
        "kv_bytes": kv_bytes,
        "arms": {},
        "quality": quality,
    }

    for name, fn in arms.items():
        if args.mode == "graph":
            graph = capture(fn)
            runner = lambda graph=graph: graph.replay()
        else:
            runner = fn
        for _ in range(args.warmup):
            runner()
        torch.cuda.synchronize()
        warm = [timed(runner) for _ in range(args.rounds)]
        flushed = []
        if flush_buffer is not None:
            for _ in range(args.rounds):
                flush()
                flushed.append(timed(runner))
        entry = {
            "warm_median_ms": statistics.median(warm),
            "warm_min_ms": min(warm),
            "warm_gbps": kv_bytes / (min(warm) * 1e-3) / 1e9,
            "warm_samples_ms": warm,
        }
        if flushed:
            entry["flushed_median_ms"] = statistics.median(flushed)
            entry["flushed_min_ms"] = min(flushed)
            entry["flushed_gbps"] = kv_bytes / (min(flushed) * 1e-3) / 1e9
            entry["flushed_samples_ms"] = flushed
        payload["arms"][name] = entry

    vendor = payload["arms"]["vendor"]
    for name, entry in payload["arms"].items():
        if name == "vendor":
            continue
        entry["vs_vendor_warm_pct"] = 100.0 * (
            entry["warm_median_ms"] - vendor["warm_median_ms"]) / vendor["warm_median_ms"]
        if "flushed_median_ms" in entry:
            entry["vs_vendor_flushed_pct"] = 100.0 * (
                entry["flushed_median_ms"] - vendor["flushed_median_ms"]
            ) / vendor["flushed_median_ms"]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for name, entry in payload["arms"].items():
        line = (f"  {name:14s} warm {entry['warm_median_ms']:8.4f} ms "
                f"({entry['warm_gbps']:7.1f} GB/s)")
        if "flushed_median_ms" in entry:
            line += (f" | flushed {entry['flushed_median_ms']:8.4f} ms "
                     f"({entry['flushed_gbps']:7.1f} GB/s)")
        if "vs_vendor_flushed_pct" in entry:
            line += (f" | vs vendor {entry['vs_vendor_flushed_pct']:+6.2f}%")
        err = quality.get(name, {}).get("max_abs_err_vs_vendor")
        line += f"  err={err if err is None else format(err, '.3g')}"
        print(line, flush=True)


if __name__ == "__main__":
    main()
