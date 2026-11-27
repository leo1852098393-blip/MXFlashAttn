"""Head-to-head split curve: the vendor's FA2 paged decode vs our v4 MMA decode.

The vendor (MetaX `flash_attn`) exposes `num_splits`, so its CTA-count strategy
can be observed directly instead of inferred from a different kernel family.
Every arm runs on the same paged-KV workload, and the reported GB/s use the
ceiling-table byte convention (bytes = 2 * B * S * HKV * HD * sizeof(fp16)).

Usage:
    python bench_split_headtohead.py --output out.json \
        --mma-so mxmmadecv4_base.so --mma-nwarp 3 \
        --batch 64 --seqlen 8192 --gq 8 --kv-heads 8 --head-dim 128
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


def load_extension(so_name):
    path = NATIVE_DIR / so_name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load native extension: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mma-so", default="mxmmadecv4_base.so")
    parser.add_argument("--mma-nwarp", type=int, default=3)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seqlen", type=int, default=8192)
    parser.add_argument("--gq", type=int, default=8)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--vendor-splits", type=int, nargs="+",
                        default=[0, 1, 2, 4, 8, 16, 32, 64])
    parser.add_argument("--mma-splits", type=int, nargs="+",
                        default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected one available C500")

    mma = load_extension(args.mma_so)
    batch, seqlen, gq = args.batch, args.seqlen, args.gq
    hkv, d, ps = args.kv_heads, args.head_dim, args.page_size
    hq = hkv * gq
    scale = d ** -0.5
    stream = torch.cuda.current_stream().cuda_stream
    kv_bytes = 2 * batch * seqlen * hkv * d * 2

    torch.manual_seed(args.seed)
    q = torch.randn(batch, 1, hq, d, device="cuda", dtype=torch.float16) * 0.25
    page_count = batch * math.ceil(seqlen / ps)
    k = torch.randn(page_count, ps, hkv, d, device="cuda", dtype=torch.float16) * 0.25
    v = torch.randn_like(k)
    bt = torch.randperm(page_count, device="cuda", dtype=torch.int32).reshape(batch, -1)
    sl = torch.full((batch,), seqlen, device="cuda", dtype=torch.int32)
    output = torch.empty(batch, hq, d, device="cuda", dtype=torch.float16)

    payload = {
        "schema_version": 1,
        "kind": "c500_split_headtohead",
        "device": torch.cuda.get_device_name(0),
        "settings": vars(args) | {"output": str(args.output)},
        "occupancy": {},
        "arms": {},
        "status": "running",
    }

    # occupancy ground truth for our kernel
    for nwarp in (1, 2, 3, 4, 6, 8):
        try:
            nb, threads, smem, err = mma.occupancy_probe(nwarp, 5)
            payload["occupancy"][f"nwarp{nwarp}"] = {
                "blocks_per_peu": nb, "threads": threads, "smem": smem, "err": err,
                "warps_per_peu": (nb * threads // 64) if nb > 0 else None,
            }
        except Exception as exc:
            payload["occupancy"][f"nwarp{nwarp}"] = {"error": f"{type(exc).__name__}: {exc}"}

    arms = {}
    for ns in args.vendor_splits:
        def run_vendor(ns=ns):
            out = flash_attn_with_kvcache(
                q=q, k_cache=k, v_cache=v, block_table=bt,
                cache_seqlens=sl, softmax_scale=scale, causal=True, num_splits=ns,
            ).float()
            if out.ndim == 4 and out.shape[1] == 1:
                out = out.squeeze(1)
            return out.clone()

        arms[f"vendor_split{ns}"] = run_vendor
    for ns in args.mma_splits:
        o_scratch = torch.zeros(ns, batch, hkv, gq, d, device="cuda", dtype=torch.float32)
        lse_scratch = torch.zeros(ns, batch, hkv, gq, 4, device="cuda", dtype=torch.float32)

        def run_mma(ns=ns, o_scratch=o_scratch, lse_scratch=lse_scratch):
            mma.decode(
                q.data_ptr(), k.data_ptr(), v.data_ptr(), output.data_ptr(),
                batch, page_count * ps, hq, hkv, d, gq, scale, 5,
                bt.data_ptr(), sl.data_ptr(), ps, bt.stride(0),
                0, ns, o_scratch.data_ptr(), lse_scratch.data_ptr(), stream,
            )
            if ns > 1:
                mma.combine(
                    o_scratch.data_ptr(), lse_scratch.data_ptr(), output.data_ptr(),
                    batch, hkv, gq, d, ns, stream,
                )
            return output.float().clone()

        arms[f"mma_split{ns}"] = run_mma

    quality = {}
    outputs = {}
    for name, fn in arms.items():
        try:
            out = fn()
            torch.cuda.synchronize()
        except Exception as exc:
            quality[name] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        outputs[name] = out
    reference = outputs.get("vendor_split0")
    for name, got in outputs.items():
        if reference is None:
            break
        quality[name] = {
            "max_abs_err_vs_vendor0": (got - reference).abs().max().item(),
            "all_finite": bool(torch.isfinite(got).all().item()),
        }
    del outputs

    for name in list(arms):
        if "error" in quality.get(name, {}):
            arms.pop(name)
            continue
        for _ in range(args.warmup):
            arms[name]()
    torch.cuda.synchronize()

    rng = random.Random(args.seed)
    samples = {name: [] for name in arms}
    for _ in range(args.rounds):
        names = list(arms)
        rng.shuffle(names)
        for name in names:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(args.iterations):
                arms[name]()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) / args.iterations)

    for name, vals in samples.items():
        med = statistics.median(vals)
        payload["arms"][name] = {
            "median_ms": med,
            "min_ms": min(vals),
            "gbps": kv_bytes / (med * 1e-3) / 1e9,
            "rounds_ms": vals,
            "quality": quality.get(name, {}),
        }
        err = quality.get(name, {}).get("max_abs_err_vs_vendor0")
        err_txt = "n/a" if err is None else f"{err:.3g}"
        print(f"  {name:16s} {med:9.4f} ms  {payload['arms'][name]['gbps']:8.1f} GB/s"
              f"  err={err_txt}", flush=True)

    print("OCCUPANCY:", json.dumps(payload["occupancy"], indent=1), flush=True)
    payload["status"] = "complete"
    payload["finished_unix"] = time.time()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    del q, k, v, bt, sl, output
    gc.collect()
    torch.cuda.empty_cache()
    print("HEADTOHEAD_DONE", flush=True)


if __name__ == "__main__":
    main()
