"""Sweep the bandwidth ceiling of the paged-KV access pattern.

The probe reads the KV cache with exactly the addressing the decode kernel
uses - paged layout, block table, 16-byte staging loads, the same lane to
element mapping - and does nothing else.  The only knob is the number of key
tiles whose loads are in flight at the same time (`--depth`).

This separates two very different diagnoses:

* a flat depth curve means the access pattern itself is the limit and the
  arithmetic side is the only remaining lever;
* a steeply rising curve means the software pipeline is too shallow, and the
  fix is more bytes in flight (a deeper pipeline, or a copy engine that does
  not consume the register file).

The probe is a diagnostic: it computes no attention result and its numbers are
operator level, not end to end.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
import time
from pathlib import Path

import torch
from local_paths import NATIVE_DIR


def load_extension(so_name: str):
    path = NATIVE_DIR / so_name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load native extension: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--so", default="mxloadprobe.so")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seqlen", type=int, default=8192)
    parser.add_argument("--gq", type=int, default=8)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--nwarps", type=int, nargs="+", default=[3])
    parser.add_argument("--splits", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--smem", type=int, nargs="+", default=[0],
                        help="dynamic shared memory reserved per CTA, in bytes")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected one available C500")

    lib = load_extension(args.so)
    batch, seqlen = args.batch, args.seqlen
    hkv, d, ps = args.kv_heads, args.head_dim, args.page_size
    stream = torch.cuda.current_stream().cuda_stream
    kv_bytes = 2 * batch * seqlen * hkv * d * 2

    torch.manual_seed(args.seed)
    page_count = batch * math.ceil(seqlen / ps)
    k = torch.randn(page_count, ps, hkv, d, device="cuda", dtype=torch.float16) * 0.25
    v = torch.randn_like(k)
    bt = torch.randperm(page_count, device="cuda", dtype=torch.int32).reshape(batch, -1)
    sl = torch.full((batch,), seqlen, device="cuda", dtype=torch.int32)
    sink = torch.zeros(64 * 1024 * 1024, device="cuda", dtype=torch.int32)

    payload = {
        "schema_version": 1,
        "kind": "c500_load_pipeline_probe",
        "device": torch.cuda.get_device_name(0),
        "settings": {k: (str(v) if isinstance(v, Path) else v)
                     for k, v in vars(args).items()},
        "byte_convention": "2 * B * S * HKV * HD * 2 (K and V, fp16)",
        "kv_bytes": kv_bytes,
        "arms": {},
        "status": "running",
    }

    arms = {}
    for ns in args.splits:
        for nw in args.nwarps:
            for depth in args.depths:
                for smem in args.smem:
                    name = f"split{ns}_nwarp{nw}_depth{depth}_smem{smem}"

                    def run(ns=ns, nw=nw, depth=depth, smem=smem):
                        lib.run(k.data_ptr(), v.data_ptr(), bt.data_ptr(), sl.data_ptr(),
                                sink.data_ptr(), batch, seqlen, hkv, ps, bt.stride(0),
                                ns, depth, nw, smem, stream)

                    arms[name] = run

    for _ in range(args.warmup):
        for fn in arms.values():
            fn()
    torch.cuda.synchronize()

    samples = {name: [] for name in arms}
    for _ in range(args.rounds):
        for name, fn in arms.items():
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(args.iterations):
                fn()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) / args.iterations)

    for name, vals in samples.items():
        med = statistics.median(vals)
        payload["arms"][name] = {
            "median_ms": med,
            "min_ms": min(vals),
            "gbps": kv_bytes / (med * 1e-3) / 1e9,
        }
        print(f"  {name:28s} {med:9.4f} ms  {payload['arms'][name]['gbps']:8.1f} GB/s",
              flush=True)

    payload["status"] = "complete"
    payload["finished_unix"] = time.time()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("PROBE_DONE", flush=True)


if __name__ == "__main__":
    main()
