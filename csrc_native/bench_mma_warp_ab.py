"""Same-process A/B/C benchmark for compiled MMA warp variants.

Each variant reads the same paged Q/K/V tensors and runs on the same stream.
This isolates the compile-time ``NWARP`` choice from allocator state and
cross-process timing noise.  The harness is intentionally research-only:
it does not alter runtime dispatch or publish a profile.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("MACA_PATH", "/opt/maca")

import torch

from bench_mma_combine_ab import MmaLibrary, percentile, write_payload


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mxflashattn.mma_metadata import infer_mma_metadata


def _normalise_vendor(value: torch.Tensor) -> torch.Tensor:
    value = value.float()
    if value.ndim == 4 and value.shape[1] == 1:
        return value.squeeze(1)
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sos", type=Path, nargs="+", required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--seqlens", type=int, nargs="+", default=[128, 512, 2048, 4096])
    parser.add_argument("--gq", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--splits", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261043)
    parser.add_argument("--max-seconds", type=int, default=900)
    args = parser.parse_args()
    args.sos = [path.expanduser().resolve() for path in args.sos]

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
    if len(args.sos) < 2:
        parser.error("at least two MMA shared objects are required")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one visible C500")
    if "C500" not in torch.cuda.get_device_name(0):
        raise RuntimeError(f"expected C500, got {torch.cuda.get_device_name(0)}")

    libraries = {}
    for path in args.sos:
        label = path.stem
        if label in libraries:
            raise ValueError(f"duplicate variant label: {label}")
        libraries[label] = MmaLibrary(path)

    from vllm_metax.v1.attention.backends.fa_utils import flash_attn_with_kvcache

    stream = torch.cuda.current_stream().cuda_stream
    rng = random.Random(args.seed)
    payload = {
        "schema_version": 1,
        "kind": "mma_warp_variant_ab_same_process",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "measurement": (
            "same-process randomized interleaved CUDA-event timing; "
            "ctypes C ABI for multiple compiled NWARP variants and vendor"
        ),
        "settings": {
            key: value
            for key, value in vars(args).items()
            if key not in {"output", "sos"}
        }
        | {
            "output": str(args.output),
            "sos": {label: str(path) for label, path in zip(libraries, args.sos)},
        },
        "variants": list(libraries),
        "variant_metadata": {
            label: infer_mma_metadata(
                path.name,
                nwarp=None,
                variant=None,
            )
            | {"so_sha256": _sha256_file(path)}
            for label, path in zip(libraries, args.sos)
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
                    batch, 1, hq, args.head_dim,
                    device="cuda", dtype=torch.float16,
                ) * 0.25
                k = torch.randn(
                    page_count, args.page_size, hkv, args.head_dim,
                    device="cuda", dtype=torch.float16,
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
                        batch, hq, args.head_dim,
                        device="cuda", dtype=torch.float16,
                    )
                    for label in libraries
                }
                scratch = {}
                for split in args.splits:
                    scratch[split] = {
                        label: (
                            torch.zeros(
                                split, batch, hkv, gq, args.head_dim,
                                device="cuda", dtype=torch.float32,
                            ),
                            torch.zeros(
                                split, batch, hkv, gq, 4,
                                device="cuda", dtype=torch.float32,
                            ),
                        )
                        for label in libraries
                    }

                for split in args.splits:
                    def run_vendor():
                        return flash_attn_with_kvcache(
                            q=q, k_cache=k, v_cache=v,
                            block_table=block_table, cache_seqlens=seq_lens,
                            softmax_scale=scale, causal=True,
                        )

                    functions = {
                        label: (
                            lambda label=label, split=split: libraries[label].run(
                                q, k, v, outputs[label], block_table, seq_lens,
                                scratch[split][label][0], scratch[split][label][1],
                                gq=gq, scale=scale, page_size=args.page_size,
                                num_splits=split, stream=stream, seqlen=seqlen,
                            )
                        )
                        for label in libraries
                    }
                    functions["vendor"] = run_vendor
                    for _ in range(args.warmup):
                        for fn in functions.values():
                            fn()
                    torch.cuda.synchronize()

                    reference = _normalise_vendor(run_vendor()).clone()
                    torch.cuda.synchronize()
                    quality = {}
                    for label, fn in functions.items():
                        if label == "vendor":
                            got = reference
                        else:
                            got = _normalise_vendor(fn())
                        quality[label] = {
                            "max_abs_err_vs_vendor": float(
                                (got - reference).abs().max().item()
                            ),
                            "all_finite": bool(torch.isfinite(got).all().item()),
                        }
                    torch.cuda.synchronize()

                    samples = {label: [] for label in functions}
                    for _ in range(args.rounds):
                        order = list(functions)
                        rng.shuffle(order)
                        for label in order:
                            start = torch.cuda.Event(enable_timing=True)
                            end = torch.cuda.Event(enable_timing=True)
                            start.record()
                            functions[label]()
                            end.record()
                            end.synchronize()
                            samples[label].append(start.elapsed_time(end))
                    medians = {
                        label: statistics.median(values)
                        for label, values in samples.items()
                    }
                    case = {
                        "gq": gq,
                        "batch": batch,
                        "seqlen": seqlen,
                        "kv_heads": hkv,
                        "q_heads": hq,
                        "head_dim": args.head_dim,
                        "page_size": args.page_size,
                        "splits": split,
                        "quality": quality,
                        "variants": {
                            label: {
                                "median_ms": medians[label],
                                "p95_ms": percentile(samples[label], 0.95),
                                "sample_count": len(samples[label]),
                                "timing_samples_ms": list(samples[label]),
                                "ratio_vs_vendor": (
                                    medians[label] / medians["vendor"]
                                ),
                            }
                            for label in functions
                        },
                    }
                    payload["cases"].append(case)
                    payload["elapsed_seconds"] = time.monotonic() - started
                    write_payload(args.output, payload)
                    print(
                        f"CASE GQ={gq} B={batch} S={seqlen} NP={split} "
                        + " ".join(
                            f"{label}={medians[label]:.4f}ms/{medians[label] / medians['vendor']:.3f}x"
                            for label in functions
                        ),
                        flush=True,
                    )

                del q, k, v, block_table, seq_lens, outputs, scratch
                torch.cuda.empty_cache()
            if payload["status"] == "time_budget_reached":
                break
        if payload["status"] == "time_budget_reached":
            break

    if payload["status"] == "running":
        payload["status"] = "ok"
    payload["elapsed_seconds"] = time.monotonic() - started
    payload["finished_unix"] = time.time()
    write_payload(args.output, payload)
    print(
        f"DONE status={payload['status']} cases={len(payload['cases'])} "
        f"elapsed={payload['elapsed_seconds']:.1f}s output={args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
