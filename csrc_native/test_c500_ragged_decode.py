"""C500 correctness checks for variable-length, randomly paged decode batches."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import torch
from vllm_metax.v1.attention.backends.fa_utils import flash_attn_with_kvcache
from local_paths import NATIVE_DIR


def load_extension():
    path = NATIVE_DIR / "mxmmain.so"
    spec = importlib.util.spec_from_file_location("mxmmain", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load native extension: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def error_summary(actual, expected, lengths):
    difference = (actual.float() - expected.float()).abs()
    per_request = difference.amax(dim=tuple(range(1, difference.ndim))).tolist()
    return {
        "max_abs_error": max(per_request, default=0.0),
        "mean_abs_error": difference.mean().item(),
        "per_request_max_abs_error": per_request,
        "failed_request_lengths": [
            int(length) for length, error in zip(lengths, per_request) if error >= 2e-2
        ],
    }


def run_case(extension, lengths, page_size, head_dim, output_path):
    batch, q_heads, kv_heads = len(lengths), 16, 4
    max_length = max(lengths)
    pages_per_seq = math.ceil(max_length / page_size)
    physical_pages = batch * pages_per_seq
    torch.manual_seed(20261022 + max_length + batch)
    q = torch.randn(batch, 1, q_heads, head_dim, device="cuda",
                    dtype=torch.float16) * 0.25
    k = torch.randn(physical_pages, page_size, kv_heads, head_dim,
                    device="cuda", dtype=torch.float16) * 0.25
    v = torch.randn_like(k)
    block_table = torch.randperm(physical_pages, device="cuda", dtype=torch.int32)
    block_table = block_table.reshape(batch, pages_per_seq)
    seq_lens = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    scale = head_dim ** -0.5
    stream = torch.cuda.current_stream().cuda_stream
    reference = flash_attn_with_kvcache(
        q=q, k_cache=k, v_cache=v, block_table=block_table,
        cache_seqlens=seq_lens, softmax_scale=scale, causal=True,
    )

    direct = extension.paged_decode(
        q, k, v, block_table, seq_lens, scale,
        pages_per_seq * page_size, stream, 0,
    )
    result = {
        "lengths": lengths,
        "batch": batch,
        "max_length": max_length,
        "page_size": page_size,
        "random_physical_pages": True,
        "direct": {
            **error_summary(direct, reference, lengths),
            "all_finite": bool(torch.isfinite(direct).all().item()),
        },
        "split": {},
    }
    for nparts in (1, 4, 16, 64):
        chunk_len = math.ceil(max_length / nparts / 16) * 16
        output = extension.paged_decode_split(
            q, k, v, block_table, seq_lens, scale, stream, nparts, chunk_len,
        )
        result["split"][str(nparts)] = {
            "chunk_len": chunk_len,
            **error_summary(output, reference, lengths),
            "all_finite": bool(torch.isfinite(output).all().item()),
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    previous = json.loads(output_path.read_text()) if output_path.exists() else {
        "schema_version": 1,
        "kind": "c500_ragged_decode_correctness",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cases": [],
    }
    previous["cases"].append(result)
    output_path.write_text(json.dumps(previous, indent=2) + "\n", encoding="utf-8")
    worst_split = max(item["max_abs_error"] for item in result["split"].values())
    finite = result["direct"]["all_finite"] and all(
        item["all_finite"] for item in result["split"].values()
    )
    direct_error = result["direct"]["max_abs_error"]
    print(
        f"RAGGED lengths={lengths} direct_error={result['direct']['max_abs_error']:.6g} "
        f"direct_failed_lengths={result['direct']['failed_request_lengths']} "
        f"worst_split_error={worst_split:.6g} finite={finite}",
        flush=True,
    )
    if (
        not finite
        or direct_error >= 2e-2
        or result["direct"]["failed_request_lengths"]
        or worst_split >= 2e-2
    ):
        raise AssertionError(f"ragged case failed: {result}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected one available C500")
    extension = load_extension()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite evidence: {args.output}")
    run_case(
        extension,
        [513] * 16,
        16, 128, args.output,
    )
    run_case(
        extension,
        [1, 15, 16, 17, 31, 32, 33, 127, 128, 129, 255, 256, 257, 511, 512, 513],
        16, 128, args.output,
    )
    run_case(extension, [1024, 2047, 4096, 8192], 16, 128, args.output)
    payload = json.loads(args.output.read_text())
    payload["status"] = "complete"
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("RAGGED_TEST_DONE", flush=True)


if __name__ == "__main__":
    main()
