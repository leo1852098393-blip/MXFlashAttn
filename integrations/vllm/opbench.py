"""In-process operator comparison on the tensors of a real worker.

Why this module exists
----------------------
The operator level benchmark of this project measured the tensor-core decode
kernel 8.4 % faster than the vendor, while the end to end record of the same
kernel inside a real vLLM worker was 1.9 % *slower*.  The gap is about 11 us
per layer and it was unexplained.  Two candidate explanations were open:

* the benchmark compared against ``flash_attn_with_kvcache``, while the MetaX
  backend serves a decode with ``flash_attn_varlen_func`` - two different
  vendor entry points, and not necessarily the same kernel;
* the benchmark used synthetic pages, while the worker reads the real,
  fragmented KV cache pool.

This module settles it inside the worker.  It runs every candidate operator on
the very tensors of the live request, in one process, and writes the timings
as JSON.  It is a diagnostic: it runs once, it never runs while a CUDA graph
is being captured, and it is off unless ``MXFA_OPBENCH`` names an output
file.
"""

from __future__ import annotations

import json
import os
import statistics
from pathlib import Path
from typing import Any, Callable

import torch

# The benchmark runs at most once per process.
_RAN = False


def _single(fn: Callable[[], Any]) -> float:
    """One timed call in milliseconds."""
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    stop.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(stop))


def _make_flusher(megabytes: int, device):
    """A read that evicts the KV cache from the L2.

    The operator benchmark of this project repeated the operator on the same
    tensors, so the KV cache stayed in the L2 and the numbers described a
    cache resident read.  A decode step in a real worker streams the model
    weights between two attention calls, so the KV cache is cold.

    The flush reads a buffer instead of writing it: a write would leave
    dirty lines behind, and the write back of those lines would land inside
    the measured window.  A read leaves clean lines and still evicts.
    """
    if megabytes <= 0:
        return None
    buffer = torch.empty((megabytes * 1024 * 1024) // 4, dtype=torch.float32,
                         device=device)
    buffer.zero_()
    torch.cuda.synchronize()

    def flush():
        with torch.no_grad():
            buffer.sum()
        torch.cuda.synchronize()

    return flush


def _time_arm(fn: Callable[[], Any], iters: int, warmup: int,
              flusher=None) -> dict[str, Any]:
    """Cold first call, then warm statistics, then a flushed regime."""
    first = _single(fn)
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = [_single(fn) for _ in range(iters)]
    record = {
        "cold_ms": first,
        "min_ms": min(samples),
        "median_ms": statistics.median(samples),
        "max_ms": max(samples),
        "samples_ms": samples,
    }
    if flusher is not None:
        flushed = []
        for _ in range(iters):
            # The flush evicts the KV cache from the L2, so the next call
            # reads it from the memory again.
            flusher()
            flushed.append(_single(fn))
        record["flushed_min_ms"] = min(flushed)
        record["flushed_median_ms"] = statistics.median(flushed)
        record["flushed_samples_ms"] = flushed
    return record


def _capture(fn: Callable[[], Any]):
    """Capture one call of the operator into a CUDA graph.

    A worker runs the decode inside a captured graph, so the operator is
    launched by the graph and not by the host.  Measuring the eager launch
    puts the host side launch latency into the measured window, and that
    latency differs per operator - the tensor-core path goes through two
    extension calls and the vendor path through one Python call - so the
    comparison can invert.  The graph replay removes it.
    """
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()
    return graph


def _our_arms(query, key_cache, value_cache, block_table, cache_seqlens,
              softmax_scale, splits, page_size, bt_stride):
    """The tensor-core decode kernel, with and without the split merge."""
    from integrations.vllm.decoder_adapter import _load_mma_extension

    extension = _load_mma_extension()
    if extension is None:
        return {}
    batch, _, q_heads, head_dim = query.shape
    kv_heads = key_cache.shape[2]
    gqa = q_heads // kv_heads if kv_heads else 0
    device = query.device
    out = torch.zeros((batch, q_heads, head_dim), dtype=query.dtype, device=device)
    o_scratch = torch.zeros((splits, batch, kv_heads, gqa, head_dim),
                            dtype=torch.float32, device=device)
    lse_scratch = torch.zeros((splits, batch, kv_heads, gqa, 4),
                              dtype=torch.float32, device=device)
    stream = torch.cuda.current_stream().cuda_stream
    cache_keys = int(key_cache.shape[0]) * int(key_cache.shape[1])

    def decode_only():
        extension.decode(
            query.data_ptr(), key_cache.data_ptr(), value_cache.data_ptr(),
            out.data_ptr(), batch, cache_keys, q_heads, kv_heads, head_dim,
            gqa, float(softmax_scale), 5,
            block_table.data_ptr(), cache_seqlens.data_ptr(),
            page_size, bt_stride, 0, splits,
            o_scratch.data_ptr(), lse_scratch.data_ptr(), stream)

    def decode_and_merge():
        decode_only()
        extension.combine(o_scratch.data_ptr(), lse_scratch.data_ptr(),
                           out.data_ptr(), batch, kv_heads, gqa, head_dim,
                           splits, stream)

    return {"ours_decode": decode_only, "ours_decode_merge": decode_and_merge}


def _vendor_arms(query, key_cache, value_cache, block_table, cache_seqlens,
                 softmax_scale, causal):
    """The two vendor entry points the MetaX backend can use."""
    arms: dict[str, Callable[[], Any]] = {}
    errors: dict[str, str] = {}

    try:
        from flash_attn import flash_attn_with_kvcache

        arms["vendor_kvcache"] = lambda: flash_attn_with_kvcache(
            q=query, k_cache=key_cache, v_cache=value_cache,
            block_table=block_table, cache_seqlens=cache_seqlens,
            softmax_scale=softmax_scale, causal=causal)
    except Exception as exc:
        errors["vendor_kvcache"] = f"{type(exc).__name__}: {exc}"

    # The MetaX backend serves a decode with the varlen entry point and the
    # paged block table; this is the operator the end to end record measures.
    try:
        from flash_attn import flash_attn_varlen_func

        batch = int(query.shape[0])
        device = query.device
        cu_q = torch.arange(batch + 1, dtype=torch.int32, device=device)
        cu_k = torch.cat([
            torch.zeros(1, dtype=torch.int32, device=device),
            cache_seqlens.cumsum(0, dtype=torch.int32),
        ])
        max_k = int(cache_seqlens.max().item())
        packed = query.squeeze(1)
        arms["vendor_varlen"] = lambda: flash_attn_varlen_func(
            q=packed, k=key_cache, v=value_cache,
            cu_seqlens_q=cu_q, max_seqlen_q=1,
            cu_seqlens_k=cu_k, max_seqlen_k=max_k,
            softmax_scale=softmax_scale, causal=True,
            block_table=block_table)
    except Exception as exc:
        errors["vendor_varlen"] = f"{type(exc).__name__}: {exc}"

    return arms, errors


def maybe_run_opbench(query, key_cache, value_cache, block_table,
                      cache_seqlens, *, softmax_scale: float,
                      causal: bool = True, splits: int = 1,
                      iters: int = 10, warmup: int = 3) -> dict[str, Any] | None:
    """Compare the candidate operators on the live tensors.

    Returns the record, or ``None`` when the benchmark is disabled, already
    ran, or the call is not a single token decode.
    """
    global _RAN
    path = os.getenv("MXFA_OPBENCH", "")
    if not path or _RAN:
        return None
    if int(query.shape[1]) != 1:
        return None
    _RAN = True

    page_size = int(key_cache.shape[1])
    bt_stride = int(block_table.stride(0))
    arms, errors = _vendor_arms(query, key_cache, value_cache, block_table,
                                cache_seqlens, softmax_scale, causal)
    arms.update(_our_arms(query, key_cache, value_cache, block_table,
                           cache_seqlens, softmax_scale, splits, page_size,
                           bt_stride))

    seq_lens = cache_seqlens.reshape(-1).tolist()
    q_heads = int(query.shape[2])
    head_dim = int(query.shape[3])
    kv_heads = int(key_cache.shape[2])
    flush_mb = int(os.getenv("MXFA_OPBENCH_FLUSH_MB", "0") or 0)
    flusher = _make_flusher(flush_mb, query.device) if flush_mb else None
    # What the attention has to read: every key and every value of every
    # sequence, in fp16.
    kv_bytes = sum(seq_lens) * kv_heads * head_dim * 2 * 2
    q_bytes = int(query.shape[0]) * q_heads * head_dim * 2
    o_bytes = int(query.shape[0]) * q_heads * head_dim * 2

    record: dict[str, Any] = {
        "query_shape": list(query.shape),
        "key_cache_shape": list(key_cache.shape),
        "key_cache_stride": list(key_cache.stride()),
        "key_cache_contiguous": bool(key_cache.is_contiguous()),
        "block_table_shape": list(block_table.shape),
        "block_table_stride": list(block_table.stride()),
        "cache_seqlens": seq_lens,
        "page_size": page_size,
        "splits": splits,
        "gqa": q_heads // kv_heads if kv_heads else 0,
        "softmax_scale": float(softmax_scale),
        "bytes": {"kv": kv_bytes, "q": q_bytes, "out": o_bytes},
        "flush_mb": flush_mb,
        "arms": {},
        "errors": errors,
    }

    for name, fn in arms.items():
        try:
            runner = fn
            if os.getenv("MXFA_OPBENCH_MODE", "graph") == "graph":
                graph = _capture(fn)
                runner = lambda graph=graph: graph.replay()
            timing = _time_arm(runner, iters, warmup, flusher)
        except Exception as exc:
            record["errors"][name] = f"{type(exc).__name__}: {exc}"
            continue
        total = kv_bytes + q_bytes + o_bytes
        timing["gbs_min"] = total / (timing["min_ms"] * 1e6)
        if "flushed_min_ms" in timing:
            timing["gbs_flushed"] = total / (timing["flushed_min_ms"] * 1e6)
        record["arms"][name] = timing

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record
