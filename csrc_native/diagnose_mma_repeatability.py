"""Isolate MMA split-decode and combine repeatability on a C500."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MACA_PATH", "/opt/maca")

import torch

from bench_mma_combine_ab import MmaLibrary


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def drift(reference: torch.Tensor, current: torch.Tensor) -> dict[str, float | bool]:
    delta = (reference.float() - current.float()).abs()
    return {
        "bitwise_equal": bool(torch.equal(reference, current)),
        "max_abs": float(delta.max().item()) if delta.numel() else 0.0,
        "mean_abs": float(delta.mean().item()) if delta.numel() else 0.0,
        "all_finite": bool(torch.isfinite(current).all().item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sos", type=Path, nargs="+", required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--seqlen", type=int, required=True)
    parser.add_argument("--gq", type=int, required=True)
    parser.add_argument("--splits", type=int, required=True)
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261024)
    args = parser.parse_args()

    if min(
        args.batch,
        args.seqlen,
        args.gq,
        args.splits,
        args.kv_heads,
        args.head_dim,
        args.page_size,
        args.repeats,
    ) <= 0:
        parser.error("dimensions and repeat count must be positive")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one visible C500")
    device_name = torch.cuda.get_device_name(0)
    if "C500" not in device_name:
        raise RuntimeError(f"expected C500, got {device_name}")

    libraries = {
        path.stem: MmaLibrary(path.expanduser().resolve()) for path in args.sos
    }
    if len(libraries) != len(args.sos):
        raise ValueError("shared-object stems must be unique")

    torch.manual_seed(args.seed)
    batch, gq = args.batch, args.gq
    hkv, dim, page_size = args.kv_heads, args.head_dim, args.page_size
    hq = hkv * gq
    pages_per_sequence = (args.seqlen + page_size - 1) // page_size
    page_count = batch * pages_per_sequence
    q = torch.randn(
        batch, 1, hq, dim, device="cuda", dtype=torch.float16
    ) * 0.25
    k = torch.randn(
        page_count, page_size, hkv, dim, device="cuda", dtype=torch.float16
    ) * 0.25
    v = torch.randn_like(k)
    block_table = torch.randperm(
        page_count, device="cuda", dtype=torch.int32
    ).reshape(batch, pages_per_sequence)
    seq_lens = torch.full((batch,), args.seqlen, device="cuda", dtype=torch.int32)
    scale = dim**-0.5
    stream = torch.cuda.current_stream().cuda_stream
    sentinel = 123.25

    payload: dict[str, object] = {
        "kind": "mma_repeatability_isolation",
        "device": device_name,
        "torch": torch.__version__,
        "settings": {
            "batch": batch,
            "seqlen": args.seqlen,
            "gq": gq,
            "kv_heads": hkv,
            "head_dim": dim,
            "page_size": page_size,
            "splits": args.splits,
            "repeats": args.repeats,
            "seed": args.seed,
        },
        "variants": {
            name: {
                "path": str(path.expanduser().resolve()),
                "so_sha256": sha256(path.expanduser().resolve()),
            }
            for name, path in zip(libraries, args.sos, strict=True)
        },
        "results": {},
        "started_unix": time.time(),
    }

    for name, library in libraries.items():
        output = torch.full(
            (batch, hq, dim), sentinel, device="cuda", dtype=torch.float16
        )
        o_scratch = torch.full(
            (args.splits, batch, hkv, gq, dim),
            sentinel,
            device="cuda",
            dtype=torch.float32,
        )
        lse_scratch = torch.full(
            (args.splits, batch, hkv, gq, 4),
            sentinel,
            device="cuda",
            dtype=torch.float32,
        )

        def decode() -> None:
            library.lib.mma_decode_dispatch(
                library._ptr(q),
                library._ptr(k),
                library._ptr(v),
                library._ptr(output),
                batch,
                args.seqlen,
                hq,
                hkv,
                dim,
                gq,
                scale,
                5,
                library._ptr(block_table),
                library._ptr(seq_lens),
                page_size,
                block_table.stride(0),
                0,
                args.splits,
                library._ptr(o_scratch),
                library._ptr(lse_scratch),
                stream,
            )

        def combine() -> None:
            library.lib.mma_combine_run(
                library._ptr(o_scratch),
                library._ptr(lse_scratch),
                library._ptr(output),
                batch,
                hkv,
                gq,
                dim,
                args.splits,
                stream,
            )

        decode_records = []
        per_split_records = [
            {"o": [], "lse": []} for _ in range(args.splits)
        ]
        first_o = None
        first_lse = None
        for _ in range(args.repeats):
            output.fill_(sentinel)
            o_scratch.fill_(sentinel)
            lse_scratch.fill_(sentinel)
            decode()
            torch.cuda.synchronize()
            if first_o is None:
                first_o = o_scratch.clone()
                first_lse = lse_scratch.clone()
            decode_records.append(
                {
                    "o_scratch": drift(first_o, o_scratch),
                    "lse_scratch": drift(first_lse, lse_scratch),
                    "decode_output_unchanged": bool(
                        torch.all(output == sentinel).item()
                    ),
                }
            )
            for split in range(args.splits):
                per_split_records[split]["o"].append(
                    drift(first_o[split], o_scratch[split])
                )
                per_split_records[split]["lse"].append(
                    drift(first_lse[split], lse_scratch[split])
                )

        decode_summary = {
            "repeats": args.repeats,
            "o_scratch_bitwise_matches": sum(
                item["o_scratch"]["bitwise_equal"] for item in decode_records
            ),
            "lse_scratch_bitwise_matches": sum(
                item["lse_scratch"]["bitwise_equal"] for item in decode_records
            ),
            "max_o_scratch_drift": max(
                item["o_scratch"]["max_abs"] for item in decode_records
            ),
            "max_lse_scratch_drift": max(
                item["lse_scratch"]["max_abs"] for item in decode_records
            ),
            "decode_output_unchanged_every_time": all(
                item["decode_output_unchanged"] for item in decode_records
            ),
            "per_split": [
                {
                    "split": split,
                    "o_bitwise_matches": sum(
                        item["bitwise_equal"]
                        for item in per_split_records[split]["o"]
                    ),
                    "lse_bitwise_matches": sum(
                        item["bitwise_equal"]
                        for item in per_split_records[split]["lse"]
                    ),
                    "max_o_drift": max(
                        item["max_abs"]
                        for item in per_split_records[split]["o"]
                    ),
                    "max_lse_drift": max(
                        item["max_abs"]
                        for item in per_split_records[split]["lse"]
                    ),
                }
                for split in range(args.splits)
            ],
        }

        fixed_o = first_o.clone()
        fixed_lse = first_lse.clone()
        combine_records = []
        first_combined = None
        for _ in range(args.repeats):
            o_scratch.copy_(fixed_o)
            lse_scratch.copy_(fixed_lse)
            output.fill_(sentinel)
            combine()
            torch.cuda.synchronize()
            if first_combined is None:
                first_combined = output.clone()
            combine_records.append(drift(first_combined, output))

        full_records = []
        first_full = None
        for _ in range(args.repeats):
            o_scratch.fill_(sentinel)
            lse_scratch.fill_(sentinel)
            decode()
            combine()
            torch.cuda.synchronize()
            if first_full is None:
                first_full = output.clone()
            full_records.append(drift(first_full, output))

        payload["results"][name] = {
            "decode_only": decode_summary,
            "combine_fixed_scratch": {
                "repeats": args.repeats,
                "bitwise_matches": sum(
                    item["bitwise_equal"] for item in combine_records
                ),
                "max_abs_drift": max(item["max_abs"] for item in combine_records),
                "all_finite": all(item["all_finite"] for item in combine_records),
            },
            "decode_plus_combine": {
                "repeats": args.repeats,
                "bitwise_matches": sum(
                    item["bitwise_equal"] for item in full_records
                ),
                "max_abs_drift": max(item["max_abs"] for item in full_records),
                "all_finite": all(item["all_finite"] for item in full_records),
            },
        }
        print(
            f"{name}: decode O {decode_summary['o_scratch_bitwise_matches']}/"
            f"{args.repeats}, LSE "
            f"{decode_summary['lse_scratch_bitwise_matches']}/{args.repeats}, "
            f"combine "
            f"{payload['results'][name]['combine_fixed_scratch']['bitwise_matches']}/"
            f"{args.repeats}, full "
            f"{payload['results'][name]['decode_plus_combine']['bitwise_matches']}/"
            f"{args.repeats}",
            flush=True,
        )

    payload["finished_unix"] = time.time()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
