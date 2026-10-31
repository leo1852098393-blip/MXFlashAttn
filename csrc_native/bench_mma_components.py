"""Break the MMA split-KV call into decode, combine, and total timings.

This is a research-only benchmark. It intentionally uses the exported C ABI
so the decode and combine device launches can be timed independently without
changing runtime dispatch or profile data.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("MACA_PATH", "/opt/maca")

import torch

from bench_mma_combine_ab import MmaLibrary, percentile


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mxflashattn.mma_metadata import infer_mma_metadata


def _normalise_vendor(value: torch.Tensor) -> torch.Tensor:
    value = value.float()
    if value.ndim == 4 and value.shape[1] == 1:
        value = value.squeeze(1)
    return value


def _paged_fp32_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Build an independent FP32 reference from the paged KV layout."""
    batch, _, q_heads, head_dim = q.shape
    kv_heads = k.shape[2]
    gq = q_heads // kv_heads
    outputs = []
    head_map = torch.arange(q_heads, device=q.device) // gq
    for bid in range(batch):
        length = int(seq_lens[bid].item())
        positions = torch.arange(length, device=q.device)
        pages = block_table[bid, positions // k.shape[1]].long()
        offsets = positions % k.shape[1]
        keys = k[pages, offsets].float()[:, head_map]
        values = v[pages, offsets].float()[:, head_map]
        logits = torch.einsum(
            "hd,shd->hs", q[bid, 0].float(), keys
        ) * scale
        probs = torch.softmax(logits, dim=-1)
        outputs.append(torch.einsum("hs,shd->hd", probs, values))
    return torch.stack(outputs)


def _median(samples: list[float]) -> float:
    return float(statistics.median(samples))


def _median_optional(samples: list[float]) -> float | None:
    return _median(samples) if samples else None


def _percentile_optional(samples: list[float], fraction: float) -> float | None:
    return percentile(samples, fraction) if samples else None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_provenance() -> dict[str, str]:
    source_paths = {
        "kernel_sha256": REPO_ROOT / "csrc_native" / "mma_decode_kernel.cpp",
        "binding_sha256": REPO_ROOT / "csrc_native" / "mma_decode_binding.cpp",
        "build_script_sha256": REPO_ROOT / "csrc_native" / "build_mma_decode.sh",
    }
    return {key: _sha256_file(path) for key, path in source_paths.items()}


def _load_candidate_manifest(
    path: Path,
    library_paths: list[Path],
) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("kind") != "mxflashattn_mma_candidate_manifest":
        raise ValueError("unexpected candidate manifest kind")
    candidate = payload.get("candidate")
    if not isinstance(candidate, dict):
        raise ValueError("candidate manifest has no candidate object")
    matches = [
        library_path
        for library_path in library_paths
        if library_path.name == candidate.get("file")
    ]
    if len(matches) != 1:
        raise ValueError(
            "candidate manifest must identify exactly one input shared object"
        )
    actual_sha256 = _sha256_file(matches[0])
    if candidate.get("sha256") != actual_sha256:
        raise ValueError("candidate shared-object SHA-256 does not match manifest")
    return {
        "path": str(path),
        "sha256": _sha256_file(path),
        "status": payload.get("status"),
        "publish_allowed": payload.get("publish_allowed"),
        "candidate": candidate,
        "source_files": payload.get("source_files", []),
    }


def _run_total(decode, combine, splits: int) -> None:
    """Run the full path without applying split-only fix-up to split=1."""
    decode()
    if splits > 1:
        combine()


def _time_cuda(fn, rounds: int, rng: random.Random) -> list[float]:
    samples: list[float] = []
    for _ in range(rounds):
        # Keep the measurement order mixed when several arms share a shape.
        if rng.random() < 0.5:
            fn()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end) * 1000.0))
    return samples


def _time_cuda_components(
    decode,
    combine,
    splits: int,
    rounds: int,
    rng: random.Random,
) -> dict[str, list[float]]:
    """Time decode, fix-up, and end-to-end on the same stream and same pass.

    For split paths, the three CUDA events are recorded around the two launches
    in one iteration. This makes the total a paired measurement rather than
    comparing medians collected in separate timing loops.
    """
    result = {"decode_us": [], "combine_us": [], "total_us": []}
    for _ in range(rounds):
        if rng.random() < 0.5:
            _run_total(decode, combine, splits)
        start = torch.cuda.Event(enable_timing=True)
        middle = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        decode()
        middle.record()
        if splits > 1:
            combine()
        end.record()
        end.synchronize()
        result["decode_us"].append(float(start.elapsed_time(middle) * 1000.0))
        result["total_us"].append(float(start.elapsed_time(end) * 1000.0))
        if splits > 1:
            result["combine_us"].append(
                float(middle.elapsed_time(end) * 1000.0)
            )
    return result


def _time_cuda_paired_components(
    arms: dict[str, tuple[object, object]],
    vendor,
    splits: int,
    rounds: int,
    rng: random.Random,
) -> tuple[dict[str, dict[str, list[float]]], list[list[str]]]:
    """Interleave independent component, total, and vendor timing arms.

    The component arm uses the middle CUDA event needed to split decode from
    combine.  The total arm is timed separately with only start/end events, so
    its latency is directly comparable with the vendor arm instead of carrying
    an extra event-recording cost.
    """
    samples = {
        label: {
            "decode_us": [],
            "combine_us": [],
            "total_us": [],
        }
        for label in arms
    }
    samples["vendor"] = {"total_us": []}
    order_log: list[list[str]] = []

    for _ in range(rounds):
        order = [
            operation
            for label in arms
            for operation in (f"{label}:components", f"{label}:total")
        ]
        order.append("vendor")
        rng.shuffle(order)
        order_log.append(order)
        for operation in order:
            if operation == "vendor":
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                vendor()
                end.record()
                end.synchronize()
                samples["vendor"]["total_us"].append(
                    float(start.elapsed_time(end) * 1000.0)
                )
                continue

            label, timing_kind = operation.rsplit(":", 1)
            decode, combine = arms[label]
            if timing_kind == "total":
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                _run_total(decode, combine, splits)
                end.record()
                end.synchronize()
                samples[label]["total_us"].append(
                    float(start.elapsed_time(end) * 1000.0)
                )
                continue

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            decode()
            if splits == 1:
                end.record()
                end.synchronize()
                samples[label]["decode_us"].append(
                    float(start.elapsed_time(end) * 1000.0)
                )
            else:
                middle = torch.cuda.Event(enable_timing=True)
                middle.record()
                combine()
                end.record()
                end.synchronize()
                samples[label]["decode_us"].append(
                    float(start.elapsed_time(middle) * 1000.0)
                )
                samples[label]["combine_us"].append(
                    float(middle.elapsed_time(end) * 1000.0)
                )
    return samples, order_log


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sos", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate-manifest", type=Path)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--seqlens", type=int, nargs="+", default=[512, 2048, 4096])
    parser.add_argument("--gq", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--splits", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--correctness-repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261024)
    parser.add_argument("--max-seconds", type=int, default=1800)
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
        args.correctness_repeats,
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

    library_paths = [path.expanduser().resolve() for path in args.sos]
    libraries = {path.stem: MmaLibrary(path) for path in library_paths}
    if len(libraries) != len(args.sos):
        raise ValueError("shared-object stems must be unique")
    candidate_manifest = None
    if args.candidate_manifest is not None:
        candidate_manifest_path = args.candidate_manifest.expanduser().resolve()
        candidate_manifest = _load_candidate_manifest(
            candidate_manifest_path,
            library_paths,
        )
    from vllm_metax.v1.attention.backends.fa_utils import flash_attn_with_kvcache

    stream = torch.cuda.current_stream().cuda_stream
    rng = random.Random(args.seed)
    payload = {
        "schema_version": 1,
        "kind": "mma_split_components_same_process",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "measurement": (
            "same-process randomized interleaving of independent CUDA-event "
            "arms for decode/combine components, decode+combine total, and "
            "MetaX vendor"
        ),
        "settings": {
            key: value
            for key, value in vars(args).items()
            if key not in {"output", "sos", "candidate_manifest"}
        }
        | {
            "output": str(args.output),
            "sos": {
                label: str(path)
                for label, path in zip(libraries, library_paths)
            },
            "candidate_manifest": (
                str(args.candidate_manifest.expanduser().resolve())
                if args.candidate_manifest is not None
                else None
            ),
        },
        "variants": list(libraries),
        "candidate_manifest": candidate_manifest,
        "benchmark_provenance": {
            "benchmark_sha256": _sha256_file(Path(__file__).resolve()),
            "current_tree_sources": _source_provenance(),
            "scope": (
                "current benchmark tree only; frozen candidate source hashes "
                "are bound by candidate_manifest"
            ),
        },
        "variant_metadata": {
            label: infer_mma_metadata(
                path.name,
                nwarp=None,
                variant=None,
            )
            | {"so_sha256": _sha256_file(path)}
            for label, path in zip(libraries, library_paths)
        },
        "cases": [],
        "status": "running",
        "started_unix": time.time(),
    }

    def save() -> None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    save()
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
                    batch, 1, hq, args.head_dim, device="cuda", dtype=torch.float16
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
                    label: torch.empty(
                        batch, hq, args.head_dim, device="cuda", dtype=torch.float16
                    )
                    for label in libraries
                }
                scratch = {
                    split: {
                        label: (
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
                        for label in libraries
                    }
                    for split in args.splits
                    if split <= pages_per_sequence
                }
                for split in scratch:
                    arms = {}
                    for label, library in libraries.items():
                        out = outputs[label]
                        o_scratch, lse_scratch = scratch[split][label]

                        def decode(
                            library=library,
                            out=out,
                            o_scratch=o_scratch,
                            lse_scratch=lse_scratch,
                        ):
                            library.lib.mma_decode_dispatch(
                                library._ptr(q),
                                library._ptr(k),
                                library._ptr(v),
                                library._ptr(out),
                                batch,
                                seqlen,
                                hq,
                                hkv,
                                args.head_dim,
                                gq,
                                scale,
                                5,
                                library._ptr(block_table),
                                library._ptr(seq_lens),
                                args.page_size,
                                block_table.stride(0),
                                0,
                                split,
                                library._ptr(o_scratch),
                                library._ptr(lse_scratch),
                                torch.cuda.current_stream().cuda_stream,
                            )

                        def combine(
                            library=library,
                            out=out,
                            o_scratch=o_scratch,
                            lse_scratch=lse_scratch,
                            split=split,
                        ):
                            # A one-split decode writes the normalized result
                            # directly to ``out`` and does not publish a
                            # partial into scratch.  Calling combine for
                            # split=1 would therefore overwrite a correct
                            # decode result with stale/zero scratch data.
                            if split == 1:
                                return
                            library.lib.mma_combine_run(
                                library._ptr(o_scratch),
                                library._ptr(lse_scratch),
                                library._ptr(out),
                                batch,
                                hkv,
                                gq,
                                args.head_dim,
                                split,
                                torch.cuda.current_stream().cuda_stream,
                            )

                        def total(decode=decode, combine=combine, split=split):
                            _run_total(decode, combine, split)

                        arms[label] = (decode, combine, total)

                    for _ in range(args.warmup):
                        for decode, combine, total in arms.values():
                            total()
                    torch.cuda.synchronize()

                    reference = _paged_fp32_reference(
                        q, k, v, block_table, seq_lens, scale
                    )
                    vendor_output = _normalise_vendor(
                        flash_attn_with_kvcache(
                            q=q,
                            k_cache=k,
                            v_cache=v,
                            block_table=block_table,
                            cache_seqlens=seq_lens,
                            softmax_scale=scale,
                            causal=True,
                        )
                    ).clone()
                    # Refresh all scratch buffers before timing combine-only.
                    for decode, combine, total in arms.values():
                        decode()
                    torch.cuda.synchronize()

                    quality = {}
                    for label, (decode, combine, total) in arms.items():
                        total()
                        torch.cuda.synchronize()
                        got = _normalise_vendor(outputs[label])
                        error = (got - reference).abs()
                        vendor_error = (got - vendor_output).abs()
                        quality[label] = {
                            "max_abs_err_vs_fp32": float(error.max().item()),
                            "mean_abs_err_vs_fp32": float(error.mean().item()),
                            "max_abs_err_vs_vendor": float(vendor_error.max().item()),
                            "mean_abs_err_vs_vendor": float(vendor_error.mean().item()),
                            "all_finite": bool(torch.isfinite(outputs[label]).all()),
                        }
                    vendor_reference_error = (vendor_output - reference).abs()
                    quality["vendor"] = {
                        "max_abs_err_vs_fp32": float(
                            vendor_reference_error.max().item()
                        ),
                        "mean_abs_err_vs_fp32": float(
                            vendor_reference_error.mean().item()
                        ),
                        "max_abs_err_vs_vendor": 0.0,
                        "mean_abs_err_vs_vendor": 0.0,
                        "all_finite": bool(
                            torch.isfinite(vendor_output).all()
                        ),
                    }

                    repeatability = {}
                    for label, (_, _, total) in arms.items():
                        total()
                        torch.cuda.synchronize()
                        baseline = outputs[label].clone()
                        exact_matches = 0
                        max_abs_drift = 0.0
                        all_finite = True
                        for _ in range(args.correctness_repeats):
                            total()
                            torch.cuda.synchronize()
                            current = outputs[label]
                            delta = (current.float() - baseline.float()).abs()
                            max_abs_drift = max(
                                max_abs_drift, float(delta.max().item())
                            )
                            exact_matches += int(torch.equal(current, baseline))
                            all_finite = all_finite and bool(
                                torch.isfinite(current).all().item()
                            )
                        repeatability[label] = {
                            "repeats": args.correctness_repeats,
                            "bitwise_matches": exact_matches,
                            "max_abs_drift": max_abs_drift,
                            "all_finite": all_finite,
                        }

                    vendor_repeat_exact_matches = 0
                    vendor_repeat_max_abs_drift = 0.0
                    vendor_repeat_all_finite = True
                    for _ in range(args.correctness_repeats):
                        current = _normalise_vendor(
                            flash_attn_with_kvcache(
                                q=q,
                                k_cache=k,
                                v_cache=v,
                                block_table=block_table,
                                cache_seqlens=seq_lens,
                                softmax_scale=scale,
                                causal=True,
                            )
                        )
                        torch.cuda.synchronize()
                        delta = (current - vendor_output).abs()
                        vendor_repeat_max_abs_drift = max(
                            vendor_repeat_max_abs_drift,
                            float(delta.max().item()),
                        )
                        vendor_repeat_exact_matches += int(
                            torch.equal(current, vendor_output)
                        )
                        vendor_repeat_all_finite = (
                            vendor_repeat_all_finite
                            and bool(torch.isfinite(current).all().item())
                        )
                    repeatability["vendor"] = {
                        "repeats": args.correctness_repeats,
                        "bitwise_matches": vendor_repeat_exact_matches,
                        "max_abs_drift": vendor_repeat_max_abs_drift,
                        "all_finite": vendor_repeat_all_finite,
                    }

                    samples, timing_round_order = _time_cuda_paired_components(
                        {
                            label: (decode, combine)
                            for label, (decode, combine, _) in arms.items()
                        },
                        lambda: flash_attn_with_kvcache(
                            q=q,
                            k_cache=k,
                            v_cache=v,
                            block_table=block_table,
                            cache_seqlens=seq_lens,
                            softmax_scale=scale,
                            causal=True,
                        ),
                        split,
                        args.rounds,
                        rng,
                    )
                    medians = {
                        label: {
                            key: _median_optional(values)
                            for key, values in timings.items()
                        }
                        for label, timings in samples.items()
                        if label != "vendor"
                    }
                    vendor_samples = samples["vendor"]["total_us"]
                    medians["vendor"] = {"total_us": _median(vendor_samples)}
                    case = {
                        "gq": gq,
                        "batch": batch,
                        "seqlen": seqlen,
                        "kv_heads": hkv,
                        "q_heads": hq,
                        "head_dim": args.head_dim,
                        "page_size": args.page_size,
                        "splits": split,
                        "combine_launched": split > 1,
                        "timing_method": (
                            "randomized_interleaved_independent_component_"
                            "total_vendor_cuda_event_arms_same_stream"
                        ),
                        "quality": quality,
                        "repeatability": repeatability,
                        "timing_us": medians,
                        "p95_us": {
                            label: {
                                key: _percentile_optional(values, 0.95)
                                for key, values in timings.items()
                            }
                            for label, timings in samples.items()
                            if label != "vendor"
                        }
                        | {"vendor": {"total_us": percentile(vendor_samples, 0.95)}},
                        "timing_samples_us": {
                            label: {
                                key: list(values)
                                for key, values in timings.items()
                            }
                            for label, timings in samples.items()
                        }
                        ,
                        "timing_round_order": timing_round_order,
                    }
                    payload["cases"].append(case)
                    payload["elapsed_seconds"] = time.monotonic() - started
                    save()
                    print(
                        f"CASE GQ={gq} B={batch} S={seqlen} NP={split} "
                        + " ".join(
                            f"{label}=dec{values['decode_us']:.2f}/"
                            f"cmb{values['combine_us']:.2f}/"
                            f"tot{values['total_us']:.2f}us"
                            for label, values in medians.items()
                            if label != "vendor" and values["combine_us"] is not None
                        )
                        + " ".join(
                            f"{label}=dec{values['decode_us']:.2f}/"
                            f"tot{values['total_us']:.2f}us"
                            for label, values in medians.items()
                            if label != "vendor" and values["combine_us"] is None
                        )
                        + f" vendor={medians['vendor']['total_us']:.2f}us",
                        flush=True,
                    )

                del q, k, v, block_table, seq_lens, outputs, scratch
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
    save()
    print(
        f"DONE status={payload['status']} cases={len(payload['cases'])} "
        f"elapsed={payload['elapsed_seconds']:.1f}s output={args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
