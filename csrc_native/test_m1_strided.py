"""C500-only correctness check for the vLLM 0.28 packed KV cache layout."""

import importlib.util
import json
import os
from pathlib import Path

import torch
from vllm_metax.v1.attention.backends.fa_utils import flash_attn_with_kvcache

from local_paths import NATIVE_DIR


def load_extension():
    path = Path(NATIVE_DIR) / "mxmmain.so"
    spec = importlib.util.spec_from_file_location("mxmmain", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load M1 extension: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    torch.manual_seed(20261022)
    extension = load_extension()
    device = "cuda"
    batch, kv_heads, gqa, head_dim, page_size, pages_per_seq = 2, 2, 4, 128, 16, 4
    q_heads = kv_heads * gqa
    page_count = batch * pages_per_seq
    block_table = torch.randperm(page_count, device=device)[:page_count]
    block_table = block_table.reshape(batch, pages_per_seq).to(torch.int32)
    seq_lens = torch.tensor([37, 53], device=device, dtype=torch.int32)
    nparts, chunk_len = 4, 16
    scale = head_dim**-0.5
    results = []

    for dtype in (torch.float16, torch.bfloat16):
        query = torch.randn(batch, 1, q_heads, head_dim, device=device, dtype=dtype) * 0.5
        key_contiguous = torch.randn(
            page_count, page_size, kv_heads, head_dim, device=device, dtype=dtype
        ) * 0.5
        value_contiguous = torch.randn_like(key_contiguous)
        packed = torch.cat((key_contiguous, value_contiguous), dim=-1).transpose(1, 2).contiguous()
        key_strided, value_strided = packed.transpose(1, 2).split(head_dim, dim=-1)

        reference = flash_attn_with_kvcache(
            q=query,
            k_cache=key_contiguous,
            v_cache=value_contiguous,
            block_table=block_table,
            cache_seqlens=seq_lens,
            softmax_scale=scale,
            causal=True,
        ).float()
        contiguous = extension.paged_decode_split(
            query,
            key_contiguous,
            value_contiguous,
            block_table,
            seq_lens,
            scale,
            torch.cuda.current_stream().cuda_stream,
            nparts,
            chunk_len,
        ).float()
        strided = extension.paged_decode_split_strided(
            query,
            key_strided,
            value_strided,
            block_table,
            seq_lens,
            scale,
            torch.cuda.current_stream().cuda_stream,
            nparts,
            chunk_len,
        ).float()
        torch.cuda.synchronize()

        contiguous_error = (contiguous - reference).abs().max().item()
        strided_error = (strided - reference).abs().max().item()
        parity_error = (strided - contiguous).abs().max().item()
        finite = bool(torch.isfinite(strided).all().item())
        passed = finite and max(contiguous_error, strided_error, parity_error) < 2e-2
        results.append(
            {
                "dtype": str(dtype),
                "strides_k": list(key_strided.stride()),
                "strides_v": list(value_strided.stride()),
                "max_abs_error_contiguous_vs_vendor": contiguous_error,
                "max_abs_error_strided_vs_vendor": strided_error,
                "max_abs_error_strided_vs_contiguous": parity_error,
                "finite": finite,
                "passed": passed,
            }
        )
        print(json.dumps(results[-1], sort_keys=True), flush=True)

    output = Path(os.getenv("MXFA_STRIDED_RESULT", "artifacts/m1_strided_correctness.json"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"cases": results}, indent=2) + "\n", encoding="utf-8")
    if not all(case["passed"] for case in results):
        raise SystemExit("M1_STRIDED_CORRECTNESS_FAILED")
    print(f"M1_STRIDED_CORRECTNESS_PASS output={output}", flush=True)


if __name__ == "__main__":
    main()
