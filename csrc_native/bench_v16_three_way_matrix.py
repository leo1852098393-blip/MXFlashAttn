"""Fair C500 matrix for the v1.6 W4 candidate, v1.5 M1, and vendor.

Every shape uses one paged KV cache and one CUDA stream.  W4 split variants,
the v1.5 default M1 launch, and the MetaX vendor path are warmed equally and
timed once per randomized round.  The output retains raw samples, timing order,
binary/source hashes, numerical errors, and failed cases.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

import torch

from bench_mma_combine_ab import MmaLibrary, percentile
from bench_mma_components import (
    _load_candidate_manifest,
    _normalise_vendor,
    _paged_fp32_reference,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from integrations.vllm.m1_config import choose_m1_launch


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_m1(path: Path):
    spec = importlib.util.spec_from_file_location("mxmmain", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load v1.5 M1 extension: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def logical_shape_count(
    batches: list[int],
    seqlens: list[int],
    gq_values: list[int],
) -> int:
    return len(batches) * len(seqlens) * len(gq_values)


def eligible_splits(splits: list[int], seqlen: int, page_size: int) -> list[int]:
    pages = math.ceil(seqlen / page_size)
    return [split for split in splits if split <= pages]


def _time_interleaved(
    arms: dict[str, Callable[[], object]],
    rounds: int,
    rng: random.Random,
) -> tuple[dict[str, list[float]], list[list[str]]]:
    samples = {label: [] for label in arms}
    order_log: list[list[str]] = []
    for _ in range(rounds):
        order = list(arms)
        rng.shuffle(order)
        order_log.append(order)
        for label in order:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            arms[label]()
            end.record()
            end.synchronize()
            samples[label].append(float(start.elapsed_time(end) * 1000.0))
    return samples, order_log


def _write_payload(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _quality(output: torch.Tensor, vendor: torch.Tensor, fp32: torch.Tensor) -> dict:
    normalised = _normalise_vendor(output)
    vendor_error = (normalised.float() - vendor.float()).abs()
    fp32_error = (normalised.float() - fp32.float()).abs()
    return {
        "max_abs_err_vs_vendor": float(vendor_error.max().item()),
        "mean_abs_err_vs_vendor": float(vendor_error.mean().item()),
        "max_abs_err_vs_fp32": float(fp32_error.max().item()),
        "mean_abs_err_vs_fp32": float(fp32_error.mean().item()),
        "all_finite": bool(torch.isfinite(normalised).all().item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mma-so", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--m1-so", type=Path, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    parser.add_argument("--seqlens", type=int, nargs="+", default=[128, 512, 2048, 4096, 8192])
    parser.add_argument("--gq", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--splits", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261101)
    parser.add_argument("--max-seconds", type=int, default=3600)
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
        args.max_seconds,
    ]
    if min(values) <= 0:
        parser.error("all dimensions and repetition counts must be positive")
    if any(split & (split - 1) for split in args.splits):
        parser.error("--splits must contain powers of two")
    if args.head_dim != 128:
        parser.error("the frozen v1.6 matrix requires head_dim=128")
    expected_shapes = logical_shape_count(args.batches, args.seqlens, args.gq)
    if expected_shapes != 70:
        parser.error(f"frozen matrix must contain 70 logical shapes, got {expected_shapes}")
    if os.getenv("MXFA_M1_NP") or os.getenv("MXFA_M1_CHUNK_LEN"):
        raise RuntimeError("M1 launch overrides must be unset for the v1.5 baseline")
    os.environ["MXFA_M1_UM"] = "2"
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one visible C500")
    if "C500" not in torch.cuda.get_device_name(0):
        raise RuntimeError(f"expected C500, got {torch.cuda.get_device_name(0)}")

    mma_path = args.mma_so.expanduser().resolve()
    m1_path = args.m1_so.expanduser().resolve()
    manifest_path = args.candidate_manifest.expanduser().resolve()
    candidate_manifest = _load_candidate_manifest(manifest_path, [mma_path])
    mma = MmaLibrary(mma_path)
    m1 = _load_m1(m1_path)
    from vllm_metax.v1.attention.backends.fa_utils import flash_attn_with_kvcache

    stream = torch.cuda.current_stream().cuda_stream
    rng = random.Random(args.seed)
    payload = {
        "schema_version": 1,
        "kind": "v16_w4_v15_m1_vendor_three_way_matrix",
        "status": "running",
        "development_status": "development validation / not released",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "measurement": (
            "same-input same-stream randomized interleaved single-call CUDA-"
            "event timing for W4 split variants, v1.5 default M1, and vendor"
        ),
        "settings": {
            key: value
            for key, value in vars(args).items()
            if key not in {"output", "mma_so", "candidate_manifest", "m1_so"}
        }
        | {
            "output": str(args.output),
            "mma_so": str(mma_path),
            "candidate_manifest": str(manifest_path),
            "m1_so": str(m1_path),
            "logical_shape_count": expected_shapes,
        },
        "candidate_manifest": candidate_manifest,
        "binaries": {
            "w4": {"path": str(mma_path), "sha256": _sha256_file(mma_path)},
            "m1": {"path": str(m1_path), "sha256": _sha256_file(m1_path)},
        },
        "m1_v15_sources": {
            path: _sha256_file(REPO_ROOT / path)
            for path in (
                "csrc_native/m1_kernel.cpp",
                "csrc_native/m1_binding.cpp",
                "csrc_native/build_m1.sh",
                "integrations/vllm/m1_config.py",
            )
        },
        "benchmark_sha256": _sha256_file(Path(__file__).resolve()),
        "cases": [],
        "failures": [],
        "started_unix": time.time(),
    }
    _write_payload(args.output, payload)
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
                try:
                    pages_per_sequence = math.ceil(seqlen / args.page_size)
                    page_count = batch * pages_per_sequence
                    case_seed = (
                        args.seed
                        + gq * 10000019
                        + batch * 100003
                        + seqlen * 97
                    )
                    torch.manual_seed(case_seed)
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
                        page_count,
                        device="cuda",
                        dtype=torch.int32,
                    ).reshape(batch, pages_per_sequence)
                    seq_lens = torch.full(
                        (batch,),
                        seqlen,
                        device="cuda",
                        dtype=torch.int32,
                    )
                    active_splits = eligible_splits(
                        args.splits,
                        seqlen,
                        args.page_size,
                    )
                    outputs = {
                        split: torch.empty(
                            batch,
                            hq,
                            args.head_dim,
                            device="cuda",
                            dtype=torch.float16,
                        )
                        for split in active_splits
                    }
                    scratch = {
                        split: (
                            torch.zeros(
                                split,
                                batch,
                                hkv,
                                gq,
                                args.head_dim,
                                device="cuda",
                                dtype=torch.float32,
                            ),
                            torch.zeros(
                                split,
                                batch,
                                hkv,
                                gq,
                                4,
                                device="cuda",
                                dtype=torch.float32,
                            ),
                        )
                        for split in active_splits
                    }
                    arms: dict[str, Callable[[], object]] = {}
                    for split in active_splits:
                        output = outputs[split]
                        o_scratch, lse_scratch = scratch[split]

                        def run_w4(
                            split=split,
                            output=output,
                            o_scratch=o_scratch,
                            lse_scratch=lse_scratch,
                        ):
                            mma.lib.mma_decode_dispatch(
                                mma._ptr(q),
                                mma._ptr(k),
                                mma._ptr(v),
                                mma._ptr(output),
                                batch,
                                seqlen,
                                hq,
                                hkv,
                                args.head_dim,
                                gq,
                                scale,
                                5,
                                mma._ptr(block_table),
                                mma._ptr(seq_lens),
                                args.page_size,
                                block_table.stride(0),
                                0,
                                split,
                                mma._ptr(o_scratch),
                                mma._ptr(lse_scratch),
                                stream,
                            )
                            if split > 1:
                                mma.lib.mma_combine_run(
                                    mma._ptr(o_scratch),
                                    mma._ptr(lse_scratch),
                                    mma._ptr(output),
                                    batch,
                                    hkv,
                                    gq,
                                    args.head_dim,
                                    split,
                                    stream,
                                )
                            return output

                        arms[f"w4_split{split}"] = run_w4

                    rows_block = 32 if gq == 8 else 16
                    m1_nparts, m1_chunk_len = choose_m1_launch(
                        batch * hkv,
                        pages_per_sequence * args.page_size,
                        rows_block,
                    )
                    m1_output: list[torch.Tensor | None] = [None]
                    vendor_output_holder: list[torch.Tensor | None] = [None]

                    def run_m1():
                        m1_output[0] = m1.paged_decode_split(
                            q,
                            k,
                            v,
                            block_table,
                            seq_lens,
                            scale,
                            stream,
                            m1_nparts,
                            m1_chunk_len,
                        )
                        return m1_output[0]

                    def run_vendor():
                        vendor_output_holder[0] = flash_attn_with_kvcache(
                            q=q,
                            k_cache=k,
                            v_cache=v,
                            block_table=block_table,
                            cache_seqlens=seq_lens,
                            softmax_scale=scale,
                            causal=True,
                        )
                        return vendor_output_holder[0]

                    arms["m1_v15_default"] = run_m1
                    arms["vendor"] = run_vendor

                    for _ in range(args.warmup):
                        for run in arms.values():
                            run()
                    torch.cuda.synchronize()

                    fp32_reference = _paged_fp32_reference(
                        q,
                        k,
                        v,
                        block_table,
                        seq_lens,
                        scale,
                    )
                    vendor_reference = _normalise_vendor(run_vendor()).clone()
                    torch.cuda.synchronize()
                    quality = {
                        "vendor": _quality(
                            vendor_reference,
                            vendor_reference,
                            fp32_reference,
                        )
                    }
                    for split in active_splits:
                        label = f"w4_split{split}"
                        output = arms[label]()
                        torch.cuda.synchronize()
                        quality[label] = _quality(
                            output,
                            vendor_reference,
                            fp32_reference,
                        )
                    output = run_m1()
                    torch.cuda.synchronize()
                    if output is None:
                        raise RuntimeError("M1 returned no output")
                    quality["m1_v15_default"] = _quality(
                        output,
                        vendor_reference,
                        fp32_reference,
                    )

                    timing_samples, timing_order = _time_interleaved(
                        arms,
                        args.rounds,
                        rng,
                    )
                    timing_us = {
                        label: {
                            "median": float(statistics.median(values)),
                            "p95": float(percentile(values, 0.95)),
                            "min": float(min(values)),
                            "max": float(max(values)),
                        }
                        for label, values in timing_samples.items()
                    }
                    vendor_median = timing_us["vendor"]["median"]
                    case = {
                        "gq": gq,
                        "batch": batch,
                        "seqlen": seqlen,
                        "kv_heads": hkv,
                        "q_heads": hq,
                        "head_dim": args.head_dim,
                        "page_size": args.page_size,
                        "seed": case_seed,
                        "w4_splits": active_splits,
                        "m1_launch": {
                            "nparts": m1_nparts,
                            "chunk_len": m1_chunk_len,
                            "rows_block": rows_block,
                            "policy": "v1.5 choose_m1_launch with no overrides",
                            "um": 2,
                        },
                        "quality": quality,
                        "timing_us": timing_us,
                        "speedup_vs_vendor": {
                            label: vendor_median / values["median"]
                            for label, values in timing_us.items()
                        },
                        "timing_samples_us": timing_samples,
                        "timing_round_order": timing_order,
                    }
                    payload["cases"].append(case)
                    payload["elapsed_seconds"] = time.monotonic() - started
                    _write_payload(args.output, payload)
                    best_w4 = max(
                        active_splits,
                        key=lambda split: case["speedup_vs_vendor"][
                            f"w4_split{split}"
                        ],
                    )
                    print(
                        f"CASE GQ={gq} B={batch} S={seqlen} "
                        f"vendor={vendor_median:.2f}us "
                        f"m1={timing_us['m1_v15_default']['median']:.2f}us "
                        f"w4_best=split{best_w4}/"
                        f"{timing_us[f'w4_split{best_w4}']['median']:.2f}us",
                        flush=True,
                    )
                except Exception as exc:
                    payload["failures"].append(
                        {
                            "gq": gq,
                            "batch": batch,
                            "seqlen": seqlen,
                            "type": type(exc).__name__,
                            "message": str(exc),
                        }
                    )
                    payload["status"] = "failed"
                    payload["elapsed_seconds"] = time.monotonic() - started
                    _write_payload(args.output, payload)
                    raise
                finally:
                    gc.collect()
                    torch.cuda.empty_cache()
            if payload["status"] == "time_budget_reached":
                break
        if payload["status"] == "time_budget_reached":
            break

    if payload["status"] == "running":
        payload["status"] = "ok"
    payload["elapsed_seconds"] = time.monotonic() - started
    payload["finished_unix"] = time.time()
    _write_payload(args.output, payload)
    print(
        f"DONE status={payload['status']} cases={len(payload['cases'])} "
        f"failures={len(payload['failures'])} "
        f"elapsed={payload['elapsed_seconds']:.1f}s output={args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
