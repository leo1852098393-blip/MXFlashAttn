"""Measure the v1.6 MMA candidate against a load/staging-only diagnostic.

The strip build keeps paged K/V addressing, global loads, register transfer,
shared-memory staging, synchronization, and a volatile checksum sink. It skips
QK MMA, softmax, PV MMA, output accumulation, and split combine. Its timing
includes checksum instrumentation, so it is a diagnostic rather than an exact
lower bound, an alternative attention implementation, or an end-to-end result.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

import torch

from bench_mma_combine_ab import MmaLibrary, percentile
from bench_mma_components import _normalise_vendor, _paged_fp32_reference


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_base_manifest(
    path: Path,
    base_path: Path,
    base_sha256: str,
) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("kind") != "mxflashattn_mma_candidate_manifest":
        raise ValueError("unexpected base candidate manifest kind")
    candidate = payload.get("candidate")
    if not isinstance(candidate, dict):
        raise ValueError("base candidate manifest has no candidate object")
    if candidate.get("file") != base_path.name:
        raise ValueError("base candidate filename does not match the manifest")
    if candidate.get("sha256") != base_sha256:
        raise ValueError("base candidate SHA-256 does not match the manifest")
    return {
        "path": str(path),
        "sha256": _sha256_file(path),
        "status": payload.get("status"),
        "publish_allowed": payload.get("publish_allowed"),
        "candidate": candidate,
        "source_files": payload.get("source_files", []),
    }


def sink_element_count(
    splits: int,
    batch: int,
    kv_heads: int,
    nwarp: int,
) -> int:
    """Return the uint32 elements needed by the strip kernel's flat sink."""
    return splits * batch * kv_heads * 64 * nwarp


def nominal_kv_bytes(
    batch: int,
    seqlen: int,
    kv_heads: int,
    head_dim: int,
    element_size: int = 2,
) -> int:
    """Bytes read when every paged K and V element is visited once."""
    return batch * seqlen * kv_heads * head_dim * element_size * 2


def _median(values: list[float]) -> float:
    return float(statistics.median(values))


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-so", type=Path, required=True)
    parser.add_argument("--base-manifest", type=Path)
    parser.add_argument("--strip-so", type=Path, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 16])
    parser.add_argument("--seqlens", type=int, nargs="+", default=[128, 2048])
    parser.add_argument("--gq", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--splits", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--nwarp", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--sink-repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261101)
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
        args.nwarp,
        args.warmup,
        args.rounds,
        args.sink_repeats,
        args.max_seconds,
    ]
    if min(values) <= 0:
        parser.error("all dimensions and repetition counts must be positive")
    if any(split & (split - 1) for split in args.splits):
        parser.error("--splits must contain powers of two")
    if args.head_dim != 128:
        parser.error("the frozen v1.6 diagnostic currently requires head_dim=128")
    if args.nwarp != 4:
        parser.error("the frozen v1.6 diagnostic currently requires nwarp=4")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one visible C500")
    if "C500" not in torch.cuda.get_device_name(0):
        raise RuntimeError(f"expected C500, got {torch.cuda.get_device_name(0)}")

    base_path = args.base_so.expanduser().resolve()
    strip_path = args.strip_so.expanduser().resolve()
    base_sha256 = _sha256_file(base_path)
    base_manifest = None
    if args.base_manifest is not None:
        base_manifest_path = args.base_manifest.expanduser().resolve()
        base_manifest = _load_base_manifest(
            base_manifest_path,
            base_path,
            base_sha256,
        )
    base = MmaLibrary(base_path)
    strip = MmaLibrary(strip_path)
    from vllm_metax.v1.attention.backends.fa_utils import flash_attn_with_kvcache

    stream = torch.cuda.current_stream().cuda_stream
    rng = random.Random(args.seed)
    payload = {
        "schema_version": 1,
        "kind": "mma_strip_compute_same_process",
        "status": "running",
        "development_status": "development validation / not released",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "measurement": (
            "same-process randomized interleaved CUDA-event timing of base "
            "decode, base decode+combine, strip load/staging diagnostic, and "
            "MetaX vendor on one stream"
        ),
        "interpretation": (
            "strip includes checksum instrumentation; it is not a correct "
            "attention output, an exact lower bound, or model-level performance"
        ),
        "settings": {
            key: value
            for key, value in vars(args).items()
            if key not in {"output", "base_so", "base_manifest", "strip_so"}
        }
        | {
            "output": str(args.output),
            "base_so": str(base_path),
            "base_manifest": (
                str(args.base_manifest.expanduser().resolve())
                if args.base_manifest is not None
                else None
            ),
            "strip_so": str(strip_path),
        },
        "binaries": {
            "base": {
                "path": str(base_path),
                "sha256": base_sha256,
            },
            "strip": {
                "path": str(strip_path),
                "sha256": _sha256_file(strip_path),
            },
        },
        "base_candidate_manifest": base_manifest,
        "source_provenance": {
            "diagnostic_kernel_sha256": _sha256_file(
                REPO_ROOT / "csrc_native" / "mma_decode_kernel.cpp"
            ),
            "binding_sha256": _sha256_file(
                REPO_ROOT / "csrc_native" / "mma_decode_binding.cpp"
            ),
            "base_build_sha256": _sha256_file(
                REPO_ROOT / "csrc_native" / "build_mma_v16_candidate.sh"
            ),
            "strip_build_sha256": _sha256_file(
                REPO_ROOT / "csrc_native" / "build_mma_v16_strip_compute.sh"
            ),
            "benchmark_sha256": _sha256_file(Path(__file__).resolve()),
        },
        "cases": [],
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
                pages_per_sequence = math.ceil(seqlen / args.page_size)
                for splits in args.splits:
                    if splits > pages_per_sequence:
                        continue
                    if time.monotonic() - started >= args.max_seconds:
                        payload["status"] = "time_budget_reached"
                        break

                    page_count = batch * pages_per_sequence
                    case_seed = (
                        args.seed
                        + gq * 10000019
                        + batch * 100003
                        + seqlen * 97
                        + splits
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
                    output = torch.empty(
                        batch,
                        hq,
                        args.head_dim,
                        device="cuda",
                        dtype=torch.float16,
                    )
                    strip_output = torch.full_like(output, float("nan"))
                    o_scratch = torch.zeros(
                        splits,
                        batch,
                        hkv,
                        gq,
                        args.head_dim,
                        device="cuda",
                        dtype=torch.float32,
                    )
                    lse_scratch = torch.zeros(
                        splits,
                        batch,
                        hkv,
                        gq,
                        4,
                        device="cuda",
                        dtype=torch.float32,
                    )
                    strip_sink = torch.zeros(
                        sink_element_count(
                            splits,
                            batch,
                            hkv,
                            args.nwarp,
                        ),
                        device="cuda",
                        dtype=torch.int32,
                    )
                    strip_lse = torch.zeros(1, device="cuda", dtype=torch.float32)

                    def base_decode() -> None:
                        base.lib.mma_decode_dispatch(
                            base._ptr(q),
                            base._ptr(k),
                            base._ptr(v),
                            base._ptr(output),
                            batch,
                            seqlen,
                            hq,
                            hkv,
                            args.head_dim,
                            gq,
                            scale,
                            5,
                            base._ptr(block_table),
                            base._ptr(seq_lens),
                            args.page_size,
                            block_table.stride(0),
                            0,
                            splits,
                            base._ptr(o_scratch),
                            base._ptr(lse_scratch),
                            stream,
                        )

                    def base_combine() -> None:
                        if splits <= 1:
                            return
                        base.lib.mma_combine_run(
                            base._ptr(o_scratch),
                            base._ptr(lse_scratch),
                            base._ptr(output),
                            batch,
                            hkv,
                            gq,
                            args.head_dim,
                            splits,
                            stream,
                        )

                    def base_total() -> None:
                        base_decode()
                        base_combine()

                    def strip_decode() -> None:
                        strip.lib.mma_decode_dispatch(
                            strip._ptr(q),
                            strip._ptr(k),
                            strip._ptr(v),
                            strip._ptr(strip_output),
                            batch,
                            seqlen,
                            hq,
                            hkv,
                            args.head_dim,
                            gq,
                            scale,
                            5,
                            strip._ptr(block_table),
                            strip._ptr(seq_lens),
                            args.page_size,
                            block_table.stride(0),
                            0,
                            splits,
                            strip._ptr(strip_sink),
                            strip._ptr(strip_lse),
                            stream,
                        )

                    def vendor():
                        return flash_attn_with_kvcache(
                            q=q,
                            k_cache=k,
                            v_cache=v,
                            block_table=block_table,
                            cache_seqlens=seq_lens,
                            softmax_scale=scale,
                            causal=True,
                        )

                    for _ in range(args.warmup):
                        base_total()
                        strip_decode()
                        vendor()
                    torch.cuda.synchronize()

                    reference = _paged_fp32_reference(
                        q,
                        k,
                        v,
                        block_table,
                        seq_lens,
                        scale,
                    )
                    base_total()
                    vendor_output = _normalise_vendor(vendor()).clone()
                    torch.cuda.synchronize()
                    base_output = _normalise_vendor(output)
                    base_fp32_error = (base_output.float() - reference).abs()
                    base_vendor_error = (
                        base_output.float() - vendor_output.float()
                    ).abs()

                    strip_sink.zero_()
                    strip_decode()
                    torch.cuda.synchronize()
                    sink_reference = strip_sink.clone()
                    sink_exact_matches = 0
                    for _ in range(args.sink_repeats):
                        strip_decode()
                        torch.cuda.synchronize()
                        sink_exact_matches += int(
                            torch.equal(strip_sink, sink_reference)
                        )
                    original_k = k[0, 0, 0, 0].clone()
                    k[0, 0, 0, 0] = original_k + 1.0
                    strip_decode()
                    torch.cuda.synchronize()
                    sink_input_sensitive = not torch.equal(
                        strip_sink,
                        sink_reference,
                    )
                    k[0, 0, 0, 0] = original_k
                    strip_decode()
                    torch.cuda.synchronize()
                    sink_restored = torch.equal(strip_sink, sink_reference)

                    timing_samples, timing_order = _time_interleaved(
                        {
                            "base_decode": base_decode,
                            "base_total": base_total,
                            "strip": strip_decode,
                            "vendor": vendor,
                        },
                        args.rounds,
                        rng,
                    )
                    timing_us = {
                        label: {
                            "median": _median(values),
                            "p95": percentile(values, 0.95),
                        }
                        for label, values in timing_samples.items()
                    }
                    strip_median = timing_us["strip"]["median"]
                    base_decode_median = timing_us["base_decode"]["median"]
                    base_total_median = timing_us["base_total"]["median"]
                    vendor_median = timing_us["vendor"]["median"]
                    traffic_bytes = nominal_kv_bytes(
                        batch,
                        seqlen,
                        hkv,
                        args.head_dim,
                    )
                    case = {
                        "gq": gq,
                        "batch": batch,
                        "seqlen": seqlen,
                        "kv_heads": hkv,
                        "q_heads": hq,
                        "head_dim": args.head_dim,
                        "page_size": args.page_size,
                        "splits": splits,
                        "seed": case_seed,
                        "quality": {
                            "base_max_abs_err_vs_fp32": float(
                                base_fp32_error.max().item()
                            ),
                            "base_mean_abs_err_vs_fp32": float(
                                base_fp32_error.mean().item()
                            ),
                            "base_max_abs_err_vs_vendor": float(
                                base_vendor_error.max().item()
                            ),
                            "base_mean_abs_err_vs_vendor": float(
                                base_vendor_error.mean().item()
                            ),
                            "base_all_finite": bool(
                                torch.isfinite(base_output).all().item()
                            ),
                        },
                        "strip_sink": {
                            "elements": strip_sink.numel(),
                            "nonzero_elements": int(
                                torch.count_nonzero(sink_reference).item()
                            ),
                            "repeat_count": args.sink_repeats,
                            "bitwise_matches": sink_exact_matches,
                            "input_sensitive": sink_input_sensitive,
                            "restored_after_input_restore": sink_restored,
                            "output_untouched": bool(
                                torch.isnan(strip_output).all().item()
                            ),
                        },
                        "timing_us": timing_us,
                        "ratios": {
                            "strip_over_base_decode": (
                                strip_median / base_decode_median
                            ),
                            "strip_over_base_total": (
                                strip_median / base_total_median
                            ),
                            "base_total_over_vendor": (
                                base_total_median / vendor_median
                            ),
                        },
                        "traffic": {
                            "nominal_kv_bytes": traffic_bytes,
                            "strip_effective_gb_s": (
                                traffic_bytes / strip_median / 1000.0
                            ),
                        },
                        "timing_samples_us": timing_samples,
                        "timing_round_order": timing_order,
                    }
                    payload["cases"].append(case)
                    payload["elapsed_seconds"] = time.monotonic() - started
                    _write_payload(args.output, payload)
                    print(
                        f"CASE GQ={gq} B={batch} S={seqlen} NP={splits} "
                        f"base_dec={base_decode_median:.2f}us "
                        f"base_total={base_total_median:.2f}us "
                        f"strip={strip_median:.2f}us "
                        f"vendor={vendor_median:.2f}us "
                        f"strip/base_dec={strip_median / base_decode_median:.3f}",
                        flush=True,
                    )

                    del (
                        q,
                        k,
                        v,
                        block_table,
                        seq_lens,
                        output,
                        strip_output,
                        o_scratch,
                        lse_scratch,
                        strip_sink,
                        strip_lse,
                        reference,
                        vendor_output,
                        sink_reference,
                    )
                    gc.collect()
                    torch.cuda.empty_cache()
                if payload["status"] == "time_budget_reached":
                    break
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
        f"elapsed={payload['elapsed_seconds']:.1f}s output={args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
