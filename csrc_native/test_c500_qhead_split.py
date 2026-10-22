"""Small C500 correctness probe for the experimental query-head split path."""
from __future__ import annotations

import importlib.util
import json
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


def reference(q, k, v, block_table, seq_lens, scale):
    q_heads, kv_heads, page_size = q.shape[2], k.shape[2], k.shape[1]
    ratio = q_heads // kv_heads
    heads = torch.arange(q_heads, device=q.device) // ratio
    results = []
    for batch, length_tensor in enumerate(seq_lens):
        length = int(length_tensor.item())
        positions = torch.arange(length, device=q.device)
        physical = block_table[batch, positions // page_size].long()
        offsets = positions % page_size
        keys = k[physical, offsets].float()[:, heads]
        values = v[physical, offsets].float()[:, heads]
        logits = torch.einsum("hd,shd->hs", q[batch, 0].float(), keys) * scale
        results.append(torch.einsum("hs,shd->hd", logits.softmax(-1), values))
    return torch.stack(results).unsqueeze(1).to(q.dtype)


def main():
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected one available C500")
    extension = load_extension()
    batch, q_heads, kv_heads, head_dim, page_size = 2, 16, 2, 128, 16
    lengths = [17, 53]
    pages_per_sequence = 4
    page_count = batch * pages_per_sequence
    block_table = torch.randperm(page_count, device="cuda", dtype=torch.int32)
    block_table = block_table.reshape(batch, pages_per_sequence)
    seq_lens = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    scale = head_dim ** -0.5
    stream = torch.cuda.current_stream().cuda_stream
    records = []

    for dtype in (torch.float16, torch.bfloat16):
        torch.manual_seed(20261023)
        q = torch.randn(batch, 1, q_heads, head_dim, device="cuda", dtype=dtype) * 0.25
        k = torch.randn(page_count, page_size, kv_heads, head_dim, device="cuda", dtype=dtype) * 0.25
        v = torch.randn_like(k)
        expected = reference(q, k, v, block_table, seq_lens, scale)
        vendor = flash_attn_with_kvcache(
            q=q, k_cache=k, v_cache=v, block_table=block_table,
            cache_seqlens=seq_lens, softmax_scale=scale, causal=True,
        )
        output = extension.paged_decode_split_qhead(
            q, k, v, block_table, seq_lens, scale, stream, 4, 16
        )
        torch.cuda.synchronize()
        err_fp32 = (output.float() - expected.float()).abs()
        err_vendor = (output.float() - vendor.float()).abs()
        record = {
            "dtype": str(dtype),
            "lengths": lengths,
            "gqa": q_heads // kv_heads,
            "nparts": 4,
            "chunk_len": 16,
            "max_abs_error_vs_fp32": err_fp32.max().item(),
            "max_abs_error_vs_vendor": err_vendor.max().item(),
            "all_finite": bool(torch.isfinite(output).all().item()),
        }
        record["passed"] = (
            record["all_finite"]
            and record["max_abs_error_vs_fp32"] < 2e-2
            and record["max_abs_error_vs_vendor"] < 2e-2
        )
        records.append(record)
        print(json.dumps(record, sort_keys=True), flush=True)
        if not record["passed"]:
            raise AssertionError(f"query-head split correctness failed: {record}")

    print(json.dumps({
        "schema_version": 1,
        "kind": "c500_qhead_split_ragged_correctness",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cases": records,
        "status": "complete",
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
