"""Audit the legacy non-split M1 entrypoint against the vendor reference."""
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected one C500")
    ext = load_extension()
    results = []
    for batch in (1, 16):
        for gqa in (2, 4, 8):
            for seqlen in (128, 512, 2048):
                q_heads, kv_heads, head_dim, page_size = gqa * 4, 4, 128, 16
                pages_per_seq = math.ceil(seqlen / page_size)
                page_count = batch * pages_per_seq
                torch.manual_seed(61 + batch * 7 + gqa * 11 + seqlen)
                q = torch.randn(batch, 1, q_heads, head_dim,
                                device="cuda", dtype=torch.float16) * 0.25
                k = torch.randn(page_count, page_size, kv_heads, head_dim,
                                device="cuda", dtype=torch.float16) * 0.25
                v = torch.randn_like(k)
                bt = torch.randperm(page_count, device="cuda", dtype=torch.int32)
                bt = bt.reshape(batch, pages_per_seq)
                sl = torch.full((batch,), seqlen, device="cuda", dtype=torch.int32)
                scale = head_dim ** -0.5
                stream = torch.cuda.current_stream().cuda_stream
                reference = flash_attn_with_kvcache(
                    q=q, k_cache=k, v_cache=v, block_table=bt,
                    cache_seqlens=sl, softmax_scale=scale, causal=True,
                )
                direct_modes = {
                    str(mode): ext.paged_decode(
                        q, k, v, bt, sl, scale,
                        pages_per_seq * page_size, stream, mode,
                    )
                    for mode in (0, 1, 2)
                }
                split = ext.paged_decode_split(
                    q, k, v, bt, sl, scale, stream, 8,
                    math.ceil(seqlen / 8 / 16) * 16,
                )
                split_diff = (split.float() - reference.float()).abs()
                result = {
                    "batch": batch, "gqa": gqa, "seqlen": seqlen,
                    "modes": {},
                    "split_max_abs_error": split_diff.max().item(),
                    "split_finite": bool(torch.isfinite(split).all().item()),
                }
                if not result["split_finite"] or result["split_max_abs_error"] >= 2e-2:
                    raise AssertionError(f"split mode failed correctness: {result}")
                for mode, output in direct_modes.items():
                    difference = (output.float() - reference.float()).abs()
                    result["modes"][mode] = {
                        "max_abs_error": difference.max().item(),
                        "mean_abs_error": difference.mean().item(),
                        "finite": bool(torch.isfinite(output).all().item()),
                    }
                    if (not result["modes"][mode]["finite"]
                            or result["modes"][mode]["max_abs_error"] >= 2e-2):
                        raise AssertionError(f"mode {mode} failed correctness: {result}")
                results.append(result)
                print(
                    f"B={batch} GQA={gqa} S={seqlen} "
                    f"mode0={result['modes']['0']['max_abs_error']:.6g} "
                    f"mode1={result['modes']['1']['max_abs_error']:.6g} "
                    f"mode2={result['modes']['2']['max_abs_error']:.6g} "
                    f"split={result['split_max_abs_error']:.6g}",
                    flush=True,
                )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "kind": "c500_direct_gqa_correctness",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "results": results,
    }, indent=2) + "\n", encoding="utf-8")
    print("DIRECT_GQA_AUDIT_DONE", flush=True)


if __name__ == "__main__":
    main()
