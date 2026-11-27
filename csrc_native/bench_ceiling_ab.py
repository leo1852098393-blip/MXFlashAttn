"""A/B ceiling harness: several native decode builds and the vendor, one process.

`bench_split_headtohead.py` compares exactly one native build against the
vendor.  The ceiling work needs more than that: the interesting question is
which *part* of the kernel owns the time budget, so several builds of the
same shape have to be timed against each other in the same process, with the
same tensors, on the same stream.

Every arm is timed with CUDA events and the arms are visited in a randomized
order in every round, so a drifting clock or a warm L2 cannot favour one
build.  The byte convention is the ceiling-table one:
`bytes = 2 * B * S * HKV * HD * sizeof(fp16)` (K and V).

Arms whose build is a diagnostic (the strip build has no softmax and no MMA)
are marked with `--strip-labels`: their output is not a valid attention
result, so no error is reported for them and the combine step is skipped.

Usage:
    python bench_ceiling_ab.py --output out.json \
        --so base=mxmmadecv4_w3.so --so strip=mxmmadecv4_w3strip.so \
        --strip-labels strip \
        --splits 1 2 3 4 6 8 --vendor-splits 0 8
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


def resolve(so_name: str) -> Path:
    candidate = Path(so_name)
    if candidate.exists():
        return candidate
    candidate = NATIVE_DIR / so_name
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"cannot find extension: {so_name}")


def load_extension(so_name: str):
    path = resolve(so_name)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load native extension: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--so", action="append", default=[], metavar="LABEL=SO",
                        help="native build to compare; repeatable")
    parser.add_argument("--strip-labels", nargs="*", default=[],
                        help="labels whose build is a diagnostic, not a valid decode")
    parser.add_argument("--no-copy-labels", nargs="*", default=[],
                        help="labels timed without the output copy: the arm runs "
                             "the operator and nothing else, so the number is the "
                             "operator latency and not the operator plus the "
                             "harness's own float conversion and clone")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seqlen", type=int, default=8192)
    parser.add_argument("--gq", type=int, default=8)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--splits", type=int, nargs="+", default=[1, 2, 3, 4, 6, 8])
    parser.add_argument("--vendor-splits", type=int, nargs="+", default=[0, 8])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected one available C500")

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

    builds = []
    for spec in args.so:
        label, _, so_name = spec.partition("=")
        builds.append((label, so_name, load_extension(so_name)))
    if not builds:
        raise SystemExit("at least one --so is required")

    payload = {
        "schema_version": 1,
        "kind": "c500_ceiling_ab",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "settings": {k: (str(v) if isinstance(v, Path) else v)
                     for k, v in vars(args).items()},
        "byte_convention": "2 * B * S * HKV * HD * 2 (K and V, fp16)",
        "kv_bytes": kv_bytes,
        "occupancy": {},
        "arms": {},
        "status": "running",
    }

    for label, so_name, module in builds:
        occ = {}
        for nwarp in (1, 2, 3, 4, 6, 8):
            try:
                nb, threads, smem, err = module.occupancy_probe(nwarp, 5)
                occ[f"nwarp{nwarp}"] = {
                    "blocks_per_peu": nb, "threads": threads, "smem": smem, "err": err,
                    "warps_per_peu": (nb * threads // 64) if nb > 0 else None,
                }
            except Exception as exc:  # pragma: no cover - diagnostic path
                occ[f"nwarp{nwarp}"] = {"error": f"{type(exc).__name__}: {exc}"}
        payload["occupancy"][label] = occ

    scratch = {}

    def scratch_for(ns: int):
        if ns not in scratch:
            scratch[ns] = (
                torch.zeros(ns, batch, hkv, gq, d, device="cuda", dtype=torch.float32),
                torch.zeros(ns, batch, hkv, gq, 4, device="cuda", dtype=torch.float32),
            )
        return scratch[ns]

    arms = {}

    def make_vendor(ns: int, label: str = "vendor"):
        def run():
            out = flash_attn_with_kvcache(
                q=q, k_cache=k, v_cache=v, block_table=bt,
                cache_seqlens=sl, softmax_scale=scale, causal=True, num_splits=ns,
            ).float()
            if out.ndim == 4 and out.shape[1] == 1:
                out = out.squeeze(1)
            if label in args.no_copy_labels:
                return None
            return out.clone()
        return run

    def make_mma(module, label: str, ns: int):
        diagnostic = label in args.strip_labels
        o_scratch, lse_scratch = scratch_for(ns)

        def run():
            module.decode(
                q.data_ptr(), k.data_ptr(), v.data_ptr(), output.data_ptr(),
                batch, page_count * ps, hq, hkv, d, gq, scale, 5,
                bt.data_ptr(), sl.data_ptr(), ps, bt.stride(0),
                0, ns, o_scratch.data_ptr(), lse_scratch.data_ptr(), stream,
            )
            if ns > 1 and not diagnostic:
                module.combine(
                    o_scratch.data_ptr(), lse_scratch.data_ptr(), output.data_ptr(),
                    batch, hkv, gq, d, ns, stream,
                )
            if diagnostic or label in args.no_copy_labels:
                return None
            return output.float().clone()
        return run

    for ns in args.vendor_splits:
        arms[f"vendor@s{ns}"] = make_vendor(ns)
        arms[f"vendorop@s{ns}"] = make_vendor(ns, "vendorop")
    for label, so_name, module in builds:
        for ns in args.splits:
            arms[f"{label}@s{ns}"] = make_mma(module, label, ns)
            arms[f"{label}op@s{ns}"] = make_mma(module, f"{label}op", ns)

    quality = {}
    outputs = {}
    for name, fn in arms.items():
        try:
            out = fn()
            torch.cuda.synchronize()
        except Exception as exc:
            quality[name] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        if out is not None:
            outputs[name] = out
    reference = outputs.get("vendor@s0")
    for name in arms:
        if "error" in quality.get(name, {}):
            continue
        got = outputs.get(name)
        if got is None:
            quality[name] = {"diagnostic": True}
        elif reference is None:
            quality[name] = {"reference_missing": True}
        else:
            quality[name] = {
                "max_abs_err_vs_vendor0": (got - reference).abs().max().item(),
                "all_finite": bool(torch.isfinite(got).all().item()),
            }
    del outputs
    gc.collect()
    torch.cuda.empty_cache()

    for _ in range(args.warmup):
        for fn in arms.values():
            fn()
    torch.cuda.synchronize()

    rng = random.Random(args.seed)
    samples = {name: [] for name in arms}
    for _ in range(args.rounds):
        names = list(arms)
        rng.shuffle(names)
        for name in names:
            fn = arms[name]
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(args.iterations):
                fn()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) / args.iterations)

    best = {}
    for name, vals in samples.items():
        med = statistics.median(vals)
        payload["arms"][name] = {
            "median_ms": med,
            "min_ms": min(vals),
            "gbps": kv_bytes / (med * 1e-3) / 1e9,
            "rounds_ms": vals,
            "quality": quality.get(name, {}),
        }
        label = name.split("@")[0]
        if label not in best or med < payload["arms"][best[label]]["median_ms"]:
            best[label] = name
        err = quality.get(name, {}).get("max_abs_err_vs_vendor0")
        err_txt = "n/a" if err is None else f"{err:.3g}"
        print(f"  {name:22s} {med:9.4f} ms  {payload['arms'][name]['gbps']:8.1f} GB/s"
              f"  err={err_txt}", flush=True)

    payload["best_per_label"] = {
        label: {"arm": name, "gbps": payload["arms"][name]["gbps"],
                "median_ms": payload["arms"][name]["median_ms"]}
        for label, name in best.items()
    }
    print("BEST:", json.dumps(payload["best_per_label"], indent=1), flush=True)
    payload["status"] = "complete"
    payload["finished_unix"] = time.time()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    del q, k, v, bt, sl, output, scratch
    gc.collect()
    torch.cuda.empty_cache()
    print("CEILING_AB_DONE", flush=True)


if __name__ == "__main__":
    main()
