"""Strict same-process A/B benchmark for MMA decode combine variants.

The two shared objects are loaded through their C ABI rather than as Python
extension modules.  This allows both builds to live in one process and use the
same inputs, allocator state, stream, and randomized measurement order.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import random
import statistics
import time
from pathlib import Path

import torch


class MmaLibrary:
    """Small ctypes wrapper around the exported MMA C ABI."""

    def __init__(self, path: Path):
        self.path = path
        self.lib = ctypes.CDLL(str(path), mode=ctypes.RTLD_LOCAL)
        self.lib.mma_decode_dispatch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self.lib.mma_decode_dispatch.restype = None
        self.lib.mma_combine_run.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.lib.mma_combine_run.restype = None

    @staticmethod
    def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
        return ctypes.c_void_p(tensor.data_ptr())

    def run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        output: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        o_scratch: torch.Tensor,
        lse_scratch: torch.Tensor,
        *,
        gq: int,
        scale: float,
        page_size: int,
        num_splits: int,
        stream: int,
        seqlen: int | None = None,
    ) -> torch.Tensor:
        batch = q.shape[0]
        q_heads = q.shape[2]
        head_dim = q.shape[3]
        kv_heads = k.shape[2]
        if seqlen is None:
            seqlen = int(seq_lens.max().item())
        self.lib.mma_decode_dispatch(
            self._ptr(q),
            self._ptr(k),
            self._ptr(v),
            self._ptr(output),
            batch,
            seqlen,
            q_heads,
            kv_heads,
            head_dim,
            gq,
            ctypes.c_float(scale),
            5,
            self._ptr(block_table),
            self._ptr(seq_lens),
            page_size,
            block_table.stride(0),
            0,
            num_splits,
            self._ptr(o_scratch),
            self._ptr(lse_scratch),
            ctypes.c_void_p(stream),
        )
        if num_splits > 1:
            self.lib.mma_combine_run(
                self._ptr(o_scratch),
                self._ptr(lse_scratch),
                self._ptr(output),
                batch,
                kv_heads,
                gq,
                head_dim,
                num_splits,
                ctypes.c_void_p(stream),
            )
        return output


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def write_payload(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--static-so", type=Path, required=True)
    parser.add_argument("--generic-so", type=Path, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 16])
    parser.add_argument("--seqlens", type=int, nargs="+", default=[128, 512, 2048, 4096])
    parser.add_argument("--gq", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--splits", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261024)
    parser.add_argument("--max-seconds", type=int, default=900)
    args = parser.parse_args()

    values = [
        *args.batches,
        *args.seqlens,
        *args.gq,
        *args.splits,
        args.kv_heads,
        args.head_dim,
        args.page_size,
        args.warmup,
        args.rounds,
        args.iterations,
        args.max_seconds,
    ]
    if min(values) <= 0:
        parser.error("all dimensions and repetition counts must be positive")
    if any(split & (split - 1) for split in args.splits):
        parser.error("--splits must contain powers of two")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one visible C500")
    if "C500" not in torch.cuda.get_device_name(0):
        raise RuntimeError(f"expected C500, got {torch.cuda.get_device_name(0)}")

    static = MmaLibrary(args.static_so)
    generic = MmaLibrary(args.generic_so)
    stream = torch.cuda.current_stream().cuda_stream
    rng = random.Random(args.seed)
    payload = {
        "schema_version": 1,
        "kind": "mma_combine_ab_same_process",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "measurement": (
            "same-process randomized interleaved CUDA-event timing; "
            "ctypes C ABI for two shared objects"
        ),
        "settings": {
            key: value
            for key, value in vars(args).items()
            if key not in {"output", "static_so", "generic_so"}
        }
        | {
            "output": str(args.output),
            "static_so": str(args.static_so),
            "generic_so": str(args.generic_so),
        },
        "cases": [],
        "status": "running",
        "started_unix": time.time(),
    }
    write_payload(args.output, payload)
    started = time.monotonic()

    for gq in args.gq:
        hkv = args.kv_heads
        hq = hkv * gq
        scale = args.head_dim**-0.5
        for batch in args.batches:
            for seqlen in args.seqlens:
                if time.monotonic() - started >= args.max_seconds:
                    payload["status"] = "time_budget_reached"
                    break
                pages_per_sequence = math.ceil(seqlen / args.page_size)
                page_count = batch * pages_per_sequence
                torch.manual_seed(args.seed + batch * 100003 + seqlen * 97 + gq)
                q = torch.randn(
                    batch,
                    1,
                    hq,
                    args.head_dim,
                    device="cuda",
                    dtype=torch.float16,
                ) * 0.25
                k = torch.randn(
                    page_count,
                    args.page_size,
                    hkv,
                    args.head_dim,
                    device="cuda",
                    dtype=torch.float16,
                ) * 0.25
                v = torch.randn_like(k)
                block_table = torch.randperm(
                    page_count, device="cuda", dtype=torch.int32
                ).reshape(batch, pages_per_sequence)
                seq_lens = torch.full(
                    (batch,), seqlen, device="cuda", dtype=torch.int32
                )
                outputs = {
                    "static": torch.empty(
                        batch, hq, args.head_dim, device="cuda", dtype=torch.float16
                    ),
                    "generic": torch.empty(
                        batch, hq, args.head_dim, device="cuda", dtype=torch.float16
                    ),
                }
                cases_for_shape = [
                    split for split in args.splits if split <= pages_per_sequence
                ]
                for num_splits in cases_for_shape:
                    static_scratch = (
                        torch.zeros(
                            num_splits,
                            batch,
                            hkv,
                            gq,
                            args.head_dim,
                            device="cuda",
                            dtype=torch.float32,
                        ),
                        torch.zeros(
                            num_splits,
                            batch,
                            hkv,
                            gq,
                            4,
                            device="cuda",
                            dtype=torch.float32,
                        ),
                    )
                    generic_scratch = (
                        torch.zeros_like(static_scratch[0]),
                        torch.zeros_like(static_scratch[1]),
                    )

                    def run_static() -> torch.Tensor:
                        return static.run(
                            q,
                            k,
                            v,
                            outputs["static"],
                            block_table,
                            seq_lens,
                            static_scratch[0],
                            static_scratch[1],
                            gq=gq,
                            scale=scale,
                            page_size=args.page_size,
                            num_splits=num_splits,
                            stream=stream,
                        )

                    def run_generic() -> torch.Tensor:
                        return generic.run(
                            q,
                            k,
                            v,
                            outputs["generic"],
                            block_table,
                            seq_lens,
                            generic_scratch[0],
                            generic_scratch[1],
                            gq=gq,
                            scale=scale,
                            page_size=args.page_size,
                            num_splits=num_splits,
                            stream=stream,
                        )

                    for _ in range(args.warmup):
                        run_static()
                        run_generic()
                    torch.cuda.synchronize()

                    run_static()
                    run_generic()
                    torch.cuda.synchronize()
                    diff = (outputs["static"].float() - outputs["generic"].float()).abs()
                    max_abs_error = float(diff.max().item())
                    mean_abs_error = float(diff.mean().item())
                    finite = {
                        name: bool(torch.isfinite(output).all().item())
                        for name, output in outputs.items()
                    }
                    if not all(finite.values()):
                        raise RuntimeError(
                            f"non-finite output GQ={gq} B={batch} "
                            f"S={seqlen} splits={num_splits}"
                        )

                    samples = {"static": [], "generic": []}
                    for _ in range(args.rounds):
                        order = ["static", "generic"]
                        rng.shuffle(order)
                        for name in order:
                            start = torch.cuda.Event(enable_timing=True)
                            end = torch.cuda.Event(enable_timing=True)
                            start.record()
                            for _ in range(args.iterations):
                                (run_static if name == "static" else run_generic)()
                            end.record()
                            end.synchronize()
                            samples[name].append(
                                start.elapsed_time(end) * 1000.0 / args.iterations
                            )
                    medians = {
                        name: statistics.median(values)
                        for name, values in samples.items()
                    }
                    case = {
                        "gq": gq,
                        "batch": batch,
                        "seqlen": seqlen,
                        "kv_heads": hkv,
                        "q_heads": hq,
                        "head_dim": args.head_dim,
                        "page_size": args.page_size,
                        "splits": num_splits,
                        "finite": finite,
                        "max_abs_error_static_vs_generic": max_abs_error,
                        "mean_abs_error_static_vs_generic": mean_abs_error,
                        "static": {
                            "median_us": medians["static"],
                            "p95_us": percentile(samples["static"], 0.95),
                            "samples_us": samples["static"],
                        },
                        "generic": {
                            "median_us": medians["generic"],
                            "p95_us": percentile(samples["generic"], 0.95),
                            "samples_us": samples["generic"],
                        },
                        "speedup_static_vs_generic": (
                            medians["generic"] / medians["static"]
                        ),
                    }
                    payload["cases"].append(case)
                    payload["elapsed_seconds"] = time.monotonic() - started
                    write_payload(args.output, payload)
                    print(
                        f"CASE GQ={gq} B={batch} S={seqlen} NP={num_splits} "
                        f"static={medians['static']:.3f}us "
                        f"generic={medians['generic']:.3f}us "
                        f"gain={case['speedup_static_vs_generic']:.3f}x "
                        f"err={max_abs_error:.3g}",
                        flush=True,
                    )

                del q, k, v, block_table, seq_lens, outputs
                gc.collect()
                torch.cuda.empty_cache()
            if payload["status"] == "time_budget_reached":
                break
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
