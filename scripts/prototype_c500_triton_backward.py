"""C500-only prototype: MetaX forward plus an MXFlashAttn Triton backward."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import statistics
import time
from pathlib import Path
from typing import Callable

import torch
import triton
import triton.language as tl
from flash_attn import flash_attn_func as metax_flash_attn_func


@triton.jit
def _dq_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    do_ptr,
    o_ptr,
    lse_ptr,
    dq_ptr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    GROUP: tl.constexpr,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BD: tl.constexpr,
):
    q_block = tl.program_id(0)
    bh = tl.program_id(1)
    batch = bh // HQ
    q_head = bh % HQ
    kv_head = q_head // GROUP
    q_rows = q_block * BM + tl.arange(0, BM)
    d = tl.arange(0, BD)

    q_offsets = ((batch * SQ + q_rows[:, None]) * HQ + q_head) * D + d[None, :]
    q = tl.load(
        q_ptr + q_offsets, (q_rows[:, None] < SQ) & (d[None, :] < D), 0
    ).to(tl.float32)
    do = tl.load(
        do_ptr + q_offsets, (q_rows[:, None] < SQ) & (d[None, :] < D), 0
    ).to(tl.float32)
    o = tl.load(
        o_ptr + q_offsets, (q_rows[:, None] < SQ) & (d[None, :] < D), 0
    ).to(tl.float32)
    lse = tl.load(lse_ptr + (batch * HQ + q_head) * SQ + q_rows, q_rows < SQ, 0)
    delta = tl.sum(do.to(tl.float32) * o.to(tl.float32), axis=1)
    dq_acc = tl.zeros((BM, BD), dtype=tl.float32)
    q_pos = q_rows + (SK - SQ)

    for k_start in range(0, SK, BN):
        k_rows = k_start + tl.arange(0, BN)
        k_offsets = ((batch * SK + k_rows[:, None]) * HKV + kv_head) * D + d[None, :]
        k = tl.load(
            k_ptr + k_offsets, (k_rows[:, None] < SK) & (d[None, :] < D), 0
        ).to(tl.float32)
        v = tl.load(
            v_ptr + k_offsets, (k_rows[:, None] < SK) & (d[None, :] < D), 0
        ).to(tl.float32)
        scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * SCALE
        valid = (q_rows[:, None] < SQ) & (k_rows[None, :] < SK)
        if CAUSAL:
            valid = valid & (k_rows[None, :] <= q_pos[:, None])
        scores = tl.where(valid, scores, float("-inf"))
        p = tl.exp(scores - lse[:, None])
        p = tl.where(valid, p, 0.0)
        dp = tl.dot(do, tl.trans(v), out_dtype=tl.float32)
        ds = p * (dp - delta[:, None])
        dq_acc += tl.dot(ds, k, out_dtype=tl.float32) * SCALE

    tl.store(dq_ptr + q_offsets, dq_acc, (q_rows[:, None] < SQ) & (d[None, :] < D))


@triton.jit
def _dkdv_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    do_ptr,
    o_ptr,
    lse_ptr,
    dk_ptr,
    dv_ptr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    GROUP: tl.constexpr,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BD: tl.constexpr,
):
    k_block = tl.program_id(0)
    bhkv = tl.program_id(1)
    batch = bhkv // HKV
    kv_head = bhkv % HKV
    k_rows = k_block * BN + tl.arange(0, BN)
    d = tl.arange(0, BD)
    k_offsets = ((batch * SK + k_rows[:, None]) * HKV + kv_head) * D + d[None, :]
    k = tl.load(
        k_ptr + k_offsets, (k_rows[:, None] < SK) & (d[None, :] < D), 0
    )
    v = tl.load(
        v_ptr + k_offsets, (k_rows[:, None] < SK) & (d[None, :] < D), 0
    )
    dk_acc = tl.zeros((BN, BD), dtype=tl.float32)
    dv_acc = tl.zeros((BN, BD), dtype=tl.float32)
    q_rows_base = tl.arange(0, BM)

    for group_index in range(0, GROUP):
        q_head = kv_head * GROUP + group_index
        for q_start in range(0, SQ, BM):
            q_rows = q_start + q_rows_base
            q_offsets = ((batch * SQ + q_rows[:, None]) * HQ + q_head) * D + d[None, :]
            q = tl.load(
                q_ptr + q_offsets, (q_rows[:, None] < SQ) & (d[None, :] < D), 0
            )
            do = tl.load(
                do_ptr + q_offsets, (q_rows[:, None] < SQ) & (d[None, :] < D), 0
            )
            o = tl.load(
                o_ptr + q_offsets, (q_rows[:, None] < SQ) & (d[None, :] < D), 0
            )
            lse = tl.load(lse_ptr + (batch * HQ + q_head) * SQ + q_rows, q_rows < SQ, 0)
            delta = tl.sum(do.to(tl.float32) * o.to(tl.float32), axis=1)
            scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * SCALE
            valid = (q_rows[:, None] < SQ) & (k_rows[None, :] < SK)
            if CAUSAL:
                q_pos = q_rows + (SK - SQ)
                valid = valid & (k_rows[None, :] <= q_pos[:, None])
            scores = tl.where(valid, scores, float("-inf"))
            p = tl.exp(scores - lse[:, None])
            p = tl.where(valid, p, 0.0)
            dp = tl.dot(do, tl.trans(v), out_dtype=tl.float32)
            ds = p * (dp - delta[:, None])
            dk_acc += tl.dot(tl.trans(ds.to(q.dtype)), q, out_dtype=tl.float32) * SCALE
            dv_acc += tl.dot(tl.trans(p.to(do.dtype)), do, out_dtype=tl.float32)

    tl.store(dk_ptr + k_offsets, dk_acc, (k_rows[:, None] < SK) & (d[None, :] < D))
    tl.store(dv_ptr + k_offsets, dv_acc, (k_rows[:, None] < SK) & (d[None, :] < D))


@triton.jit
def _dkdv_partial_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    do_ptr,
    o_ptr,
    lse_ptr,
    partial_dk_ptr,
    partial_dv_ptr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    GROUP: tl.constexpr,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
    QBLOCKS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BD: tl.constexpr,
):
    k_block = tl.program_id(0)
    q_block = tl.program_id(1)
    bhkv = tl.program_id(2)
    batch = bhkv // HKV
    kv_head = bhkv % HKV
    q_rows = q_block * BM + tl.arange(0, BM)
    k_rows = k_block * BN + tl.arange(0, BN)
    d = tl.arange(0, BD)
    k_offsets = ((batch * SK + k_rows[:, None]) * HKV + kv_head) * D + d[None, :]
    k = tl.load(k_ptr + k_offsets, (k_rows[:, None] < SK) & (d[None, :] < D), 0)
    v = tl.load(v_ptr + k_offsets, (k_rows[:, None] < SK) & (d[None, :] < D), 0)
    dk_acc = tl.zeros((BN, BD), dtype=tl.float32)
    dv_acc = tl.zeros((BN, BD), dtype=tl.float32)

    # One program owns a single Q tile and KV tile. GQA heads sharing this KV
    # head are accumulated locally before writing one partial result.
    for group_index in range(0, GROUP):
        q_head = kv_head * GROUP + group_index
        q_offsets = ((batch * SQ + q_rows[:, None]) * HQ + q_head) * D + d[None, :]
        q_mask = (q_rows[:, None] < SQ) & (d[None, :] < D)
        q = tl.load(q_ptr + q_offsets, q_mask, 0)
        do = tl.load(do_ptr + q_offsets, q_mask, 0)
        o = tl.load(o_ptr + q_offsets, q_mask, 0)
        lse = tl.load(
            lse_ptr + (batch * HQ + q_head) * SQ + q_rows,
            q_rows < SQ,
            0,
        )
        delta = tl.sum(do.to(tl.float32) * o.to(tl.float32), axis=1)
        scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * SCALE
        valid = (q_rows[:, None] < SQ) & (k_rows[None, :] < SK)
        if CAUSAL:
            q_pos = q_rows + (SK - SQ)
            valid = valid & (k_rows[None, :] <= q_pos[:, None])
        scores = tl.where(valid, scores, float("-inf"))
        p = tl.exp(scores - lse[:, None])
        p = tl.where(valid, p, 0.0)
        dp = tl.dot(do, tl.trans(v), out_dtype=tl.float32)
        ds = p * (dp - delta[:, None])
        dk_acc += tl.dot(tl.trans(ds.to(q.dtype)), q, out_dtype=tl.float32) * SCALE
        dv_acc += tl.dot(tl.trans(p.to(do.dtype)), do, out_dtype=tl.float32)

    partial_offsets = (
        (bhkv * QBLOCKS + q_block) * SK + k_rows[:, None]
    ) * D + d[None, :]
    output_mask = (k_rows[:, None] < SK) & (d[None, :] < D)
    tl.store(partial_dk_ptr + partial_offsets, dk_acc, output_mask)
    tl.store(partial_dv_ptr + partial_offsets, dv_acc, output_mask)


@triton.jit
def _reduce_dkdv_partials_kernel(
    partial_dk_ptr,
    partial_dv_ptr,
    dk_ptr,
    dv_ptr,
    SK: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    QBLOCKS: tl.constexpr,
    BQ: tl.constexpr,
    BN: tl.constexpr,
    BD: tl.constexpr,
):
    k_block = tl.program_id(0)
    bhkv = tl.program_id(1)
    q_blocks = tl.arange(0, BQ)
    k_rows = k_block * BN + tl.arange(0, BN)
    d = tl.arange(0, BD)
    offsets = (
        (bhkv * QBLOCKS + q_blocks[:, None, None]) * SK
        + k_rows[None, :, None]
    ) * D + d[None, None, :]
    mask = (
        (q_blocks[:, None, None] < QBLOCKS)
        & (k_rows[None, :, None] < SK)
        & (d[None, None, :] < D)
    )
    dk_parts = tl.load(partial_dk_ptr + offsets, mask, 0)
    dv_parts = tl.load(partial_dv_ptr + offsets, mask, 0)
    dk = tl.sum(dk_parts, axis=0)
    dv = tl.sum(dv_parts, axis=0)
    batch = bhkv // HKV
    kv_head = bhkv % HKV
    output_offsets = (
        (batch * SK + k_rows[:, None]) * HKV + kv_head
    ) * D + d[None, :]
    output_mask = (k_rows[:, None] < SK) & (d[None, :] < D)
    tl.store(dk_ptr + output_offsets, dk, output_mask)
    tl.store(dv_ptr + output_offsets, dv, output_mask)


class _MetaXForwardTritonBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, causal: bool, scale: float):
        out, lse, _ = metax_flash_attn_func(
            q, k, v, softmax_scale=scale, causal=causal, return_attn_probs=True
        )
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.causal = causal
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, out, lse = ctx.saved_tensors
        batch, q_len, q_heads, head_dim = q.shape
        kv_len, kv_heads = k.shape[1:3]
        if q_len > kv_len:
            raise NotImplementedError("prototype backward requires q_len <= kv_len")
        group = q_heads // kv_heads
        block_m, block_n = 16, 64
        block_d = triton.next_power_of_2(head_dim)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        common = (q_len, kv_len, q_heads, kv_heads, head_dim, group, ctx.scale, ctx.causal)
        _dq_kernel[(triton.cdiv(q_len, block_m), batch * q_heads)](
            q, k, v, grad_out, out, lse, dq, *common, block_m, block_n, block_d, num_warps=4
        )
        _dkdv_kernel[(triton.cdiv(kv_len, block_n), batch * kv_heads)](
            q,
            k,
            v,
            grad_out,
            out,
            lse,
            dk,
            dv,
            *common,
            block_m,
            block_n,
            block_d,
            num_warps=4,
        )
        return dq, dk, dv, None, None


class _MetaXForwardParallelTritonBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, causal: bool, scale: float):
        out, lse, _ = metax_flash_attn_func(
            q, k, v, softmax_scale=scale, causal=causal, return_attn_probs=True
        )
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.causal = causal
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, out, lse = ctx.saved_tensors
        batch, q_len, q_heads, head_dim = q.shape
        kv_len, kv_heads = k.shape[1:3]
        if q_len > kv_len:
            raise NotImplementedError("prototype backward requires q_len <= kv_len")
        group = q_heads // kv_heads
        dq_block_m, dq_block_n = 16, 64
        dkdv_block_m, dkdv_block_n = 32, 32
        block_d = triton.next_power_of_2(head_dim)
        q_blocks = triton.cdiv(q_len, dkdv_block_m)
        partial_shape = (batch * kv_heads, q_blocks, kv_len, head_dim)
        partial_dk = torch.empty(partial_shape, device=q.device, dtype=torch.float32)
        partial_dv = torch.empty_like(partial_dk)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        common = (q_len, kv_len, q_heads, kv_heads, head_dim, group, ctx.scale, ctx.causal)

        _dq_kernel[(triton.cdiv(q_len, dq_block_m), batch * q_heads)](
            q,
            k,
            v,
            grad_out,
            out,
            lse,
            dq,
            *common,
            dq_block_m,
            dq_block_n,
            block_d,
            num_warps=4,
        )
        _dkdv_partial_kernel[
            (triton.cdiv(kv_len, dkdv_block_n), q_blocks, batch * kv_heads)
        ](
            q,
            k,
            v,
            grad_out,
            out,
            lse,
            partial_dk,
            partial_dv,
            *common,
            q_blocks,
            dkdv_block_m,
            dkdv_block_n,
            block_d,
            num_warps=4,
        )
        _reduce_dkdv_partials_kernel[
            (triton.cdiv(kv_len, dkdv_block_n), batch * kv_heads)
        ](
            partial_dk,
            partial_dv,
            dk,
            dv,
            kv_len,
            kv_heads,
            head_dim,
            q_blocks,
            triton.next_power_of_2(q_blocks),
            dkdv_block_n,
            block_d,
            num_warps=4,
        )
        return dq, dk, dv, None, None


def _make_inputs(batch, seqlen, q_heads, kv_heads, head_dim, dtype, seed):
    torch.manual_seed(seed)
    q = torch.randn(batch, seqlen, q_heads, head_dim, device="cuda", dtype=dtype) * 0.35
    k = torch.randn(batch, seqlen, kv_heads, head_dim, device="cuda", dtype=dtype) * 0.35
    v = torch.randn_like(k)
    grad_out = torch.randn_like(q)
    return q, k, v, grad_out


def _run_and_grads(forward: Callable, inputs, *, causal: bool, scale: float):
    q0, k0, v0, grad_out = inputs
    q, k, v = (item.detach().clone().requires_grad_() for item in (q0, k0, v0))
    out = forward(q, k, v, causal, scale)
    (out * grad_out).sum().backward()
    torch.cuda.synchronize()
    grads = tuple(item.grad.detach().float() for item in (q, k, v))
    return out.detach().float(), grads


def _reference_grads(inputs, *, causal: bool, scale: float):
    q, k, v, grad_out = inputs
    batch, q_len, q_heads, head_dim = q.shape
    kv_len, kv_heads = k.shape[1:3]
    group = q_heads // kv_heads
    qf = q.float().permute(0, 2, 1, 3)
    kf = k.float().permute(0, 2, 1, 3).repeat_interleave(group, dim=1)
    vf = v.float().permute(0, 2, 1, 3).repeat_interleave(group, dim=1)
    go = grad_out.float().permute(0, 2, 1, 3)
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
    if causal:
        q_positions = torch.arange(q_len, device=q.device) + kv_len - q_len
        k_positions = torch.arange(kv_len, device=q.device)
        scores = scores.masked_fill(
            k_positions[None, :] > q_positions[:, None], float("-inf")
        )
    probs = scores.softmax(dim=-1)
    output = torch.matmul(probs, vf).to(q.dtype).float()
    delta = (go * output).sum(dim=-1, keepdim=True)
    dp = torch.matmul(go, vf.transpose(-2, -1))
    ds = probs * (dp - delta)
    dq = torch.matmul(ds, kf) * scale
    dk = torch.matmul(ds.transpose(-2, -1), qf) * scale
    dv = torch.matmul(probs.transpose(-2, -1), go)
    dk = dk.view(batch, kv_heads, group, kv_len, head_dim).sum(dim=2)
    dv = dv.view(batch, kv_heads, group, kv_len, head_dim).sum(dim=2)
    return (
        dq.permute(0, 2, 1, 3).to(q.dtype).float(),
        dk.permute(0, 2, 1, 3).to(k.dtype).float(),
        dv.permute(0, 2, 1, 3).to(v.dtype).float(),
    )


def _measure(
    forward: Callable,
    inputs,
    *,
    causal: bool,
    scale: float,
    warmup: int,
    iterations: int,
    rounds: int,
):
    q0, k0, v0, grad_out = inputs
    q, k, v = (item.detach().clone().requires_grad_() for item in (q0, k0, v0))

    def step():
        q.grad = None
        k.grad = None
        v.grad = None
        out = forward(q, k, v, causal, scale)
        (out * grad_out).sum().backward()

    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    base_bytes = torch.cuda.memory_allocated()
    samples = []
    torch.cuda.reset_peak_memory_stats()
    for _ in range(rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            step()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / iterations)
    peak_bytes = torch.cuda.max_memory_allocated()
    result = {
        "median_ms": statistics.median(samples),
        "rounds_ms": samples,
        "baseline_allocated_bytes": base_bytes,
        "peak_allocated_bytes": peak_bytes,
        "peak_delta_bytes": peak_bytes - base_bytes,
    }
    del q, k, v
    torch.cuda.empty_cache()
    return result


def run_case(args, *, seqlen, head_dim, q_heads, kv_heads, dtype, causal, seed):
    inputs = _make_inputs(1, seqlen, q_heads, kv_heads, head_dim, dtype, seed)
    scale = head_dim**-0.5
    vendor_forward = lambda q, k, v, c, s: metax_flash_attn_func(
        q, k, v, softmax_scale=s, causal=c
    )
    triton_forward = lambda q, k, v, c, s: _MetaXForwardTritonBackward.apply(q, k, v, c, s)
    parallel_forward = lambda q, k, v, c, s: _MetaXForwardParallelTritonBackward.apply(
        q, k, v, c, s
    )

    vendor_out, vendor_grads = _run_and_grads(
        vendor_forward, inputs, causal=causal, scale=scale
    )
    triton_out, triton_grads = _run_and_grads(
        triton_forward, inputs, causal=causal, scale=scale
    )
    parallel_out = None
    parallel_grads = None
    if args.parallel_dkdv:
        parallel_out, parallel_grads = _run_and_grads(
            parallel_forward, inputs, causal=causal, scale=scale
        )
    vendor_errors = [
        (actual - expected).abs()
        for actual, expected in zip(triton_grads, vendor_grads, strict=True)
    ]
    reference_grads = _reference_grads(inputs, causal=causal, scale=scale)
    reference_errors = [
        (actual - expected).abs()
        for actual, expected in zip(triton_grads, reference_grads, strict=True)
    ]
    tolerance = 4e-3 if dtype == torch.float16 else 2.5e-2
    relative_tolerance = 2e-2 if dtype == torch.float16 else 3e-2
    finite = all(torch.isfinite(grad).all().item() for grad in triton_grads)
    nonzero = all(torch.count_nonzero(grad).item() > 0 for grad in triton_grads)
    vendor_max_errors = [float(error.max().item()) for error in vendor_errors]
    reference_max_errors = [float(error.max().item()) for error in reference_errors]
    reference_close = all(
        torch.allclose(actual, expected, atol=tolerance, rtol=relative_tolerance)
        for actual, expected in zip(triton_grads, reference_grads, strict=True)
    )
    passed = reference_close and finite and nonzero
    if parallel_grads is not None:
        parallel_vendor_errors = [
            (actual - expected).abs()
            for actual, expected in zip(parallel_grads, vendor_grads, strict=True)
        ]
        parallel_reference_errors = [
            (actual - expected).abs()
            for actual, expected in zip(parallel_grads, reference_grads, strict=True)
        ]
        parallel_reference_close = all(
            torch.allclose(actual, expected, atol=tolerance, rtol=relative_tolerance)
            for actual, expected in zip(parallel_grads, reference_grads, strict=True)
        )
        parallel_finite = all(
            torch.isfinite(gradient).all().item() for gradient in parallel_grads
        )
        parallel_nonzero = all(
            torch.count_nonzero(gradient).item() > 0 for gradient in parallel_grads
        )
        passed = passed and parallel_reference_close and parallel_finite and parallel_nonzero

    vendor_measure = _measure(
        vendor_forward,
        inputs,
        causal=causal,
        scale=scale,
        warmup=args.warmup,
        iterations=args.iterations,
        rounds=args.rounds,
    )
    parallel_measure = None
    if args.parallel_dkdv:
        parallel_measure = _measure(
            parallel_forward,
            inputs,
            causal=causal,
            scale=scale,
            warmup=args.warmup,
            iterations=args.iterations,
            rounds=args.rounds,
        )
    triton_measure = _measure(
        triton_forward,
        inputs,
        causal=causal,
        scale=scale,
        warmup=args.warmup,
        iterations=args.iterations,
        rounds=args.rounds,
    )
    result = {
        "batch": 1,
        "seqlen": seqlen,
        "head_dim": head_dim,
        "q_heads": q_heads,
        "kv_heads": kv_heads,
        "gqa_ratio": q_heads // kv_heads,
        "dtype": str(dtype),
        "causal": causal,
        "max_abs_grad_error_vs_vendor_qkv": vendor_max_errors,
        "grad_rmse_vs_vendor_qkv": [
            float(error.square().mean().sqrt().item()) for error in vendor_errors
        ],
        "max_abs_grad_error_vs_reference_qkv": reference_max_errors,
        "grad_rmse_vs_reference_qkv": [
            float(error.square().mean().sqrt().item()) for error in reference_errors
        ],
        "reference_atol": tolerance,
        "reference_rtol": relative_tolerance,
        "reference_allclose": reference_close,
        "grad_norm_qkv": [float(grad.norm().item()) for grad in triton_grads],
        "max_abs_grad_tolerance": tolerance,
        "all_gradients_finite": finite,
        "all_gradients_nonzero": nonzero,
        "output_max_abs_error": float((triton_out - vendor_out).abs().max().item()),
        "passed": passed,
        "vendor_fwd_bwd": vendor_measure,
        "triton_bwd": triton_measure,
        "speedup_vs_vendor": vendor_measure["median_ms"] / triton_measure["median_ms"],
    }
    if parallel_grads is not None and parallel_measure is not None:
        q_blocks = triton.cdiv(seqlen, 32)
        parallel_workspace_bytes = (
            2
            * inputs[0].shape[0]
            * inputs[1].shape[2]
            * q_blocks
            * seqlen
            * head_dim
            * torch.tensor([], dtype=torch.float32).element_size()
        )
        result.update(
            {
                "parallel_max_abs_grad_error_vs_vendor_qkv": [
                    float(error.max().item()) for error in parallel_vendor_errors
                ],
                "parallel_grad_rmse_vs_vendor_qkv": [
                    float(error.square().mean().sqrt().item())
                    for error in parallel_vendor_errors
                ],
                "parallel_max_abs_grad_error_vs_reference_qkv": [
                    float(error.max().item()) for error in parallel_reference_errors
                ],
                "parallel_grad_rmse_vs_reference_qkv": [
                    float(error.square().mean().sqrt().item())
                    for error in parallel_reference_errors
                ],
                "parallel_reference_allclose": parallel_reference_close,
                "parallel_grad_norm_qkv": [
                    float(gradient.norm().item()) for gradient in parallel_grads
                ],
                "parallel_all_gradients_finite": parallel_finite,
                "parallel_all_gradients_nonzero": parallel_nonzero,
                "parallel_workspace_bytes": parallel_workspace_bytes,
                "parallel_triton_bwd": parallel_measure,
                "parallel_speedup_vs_vendor": (
                    vendor_measure["median_ms"] / parallel_measure["median_ms"]
                ),
                "parallel_speedup_vs_serial": (
                    triton_measure["median_ms"] / parallel_measure["median_ms"]
                ),
                "parallel_passed": (
                    parallel_reference_close and parallel_finite and parallel_nonzero
                ),
            }
        )
    del inputs, vendor_out, triton_out, vendor_grads, triton_grads
    del parallel_out, parallel_grads
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seqlens", type=int, nargs="+", default=[32, 128, 512])
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument(
        "--max-seconds",
        type=int,
        default=600,
        help="stop before starting another case after the budget; an active case is not interrupted",
    )
    parser.add_argument(
        "--smoke-only",
        action="store_true",
        help="run only three small cases covering causal, non-causal, FP16, BF16, and GQA",
    )
    parser.add_argument(
        "--parallel-dkdv",
        action="store_true",
        help="also measure the Q-tile-parallel dK/dV variant with an explicit partial-reduction workspace",
    )
    args = parser.parse_args()
    if min(*args.seqlens, args.iterations, args.rounds, args.max_seconds) <= 0:
        parser.error("sequence lengths and timing values must be positive")
    if not torch.cuda.is_available() or "C500" not in torch.cuda.get_device_name(0):
        raise RuntimeError("this experiment requires a visible MetaX C500")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("this experiment expects exactly one C500 device")

    cases = [
        (32, 64, 4, 2, torch.float16, False),
        (32, 64, 4, 2, torch.float16, True),
        (64, 64, 8, 1, torch.bfloat16, True),
    ]
    if not args.smoke_only:
        cases.extend(
            (seqlen, 64, 8, 2, dtype, True)
            for seqlen in args.seqlens
            for dtype in (torch.float16, torch.bfloat16)
        )
    payload = {
        "schema_version": 1,
        "kind": "c500_mxflashattn_triton_backward_prototype",
        "started_unix": time.time(),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "flash_attn": importlib.metadata.version("flash-attn"),
        "device": torch.cuda.get_device_name(0),
        "memory_total_bytes": torch.cuda.get_device_properties(0).total_memory,
        "measurement": "event time for full forward plus backward; custom path uses MetaX forward",
        "settings": {
            "warmup": args.warmup,
            "iterations": args.iterations,
            "rounds": args.rounds,
            "max_seconds": args.max_seconds,
        },
        "cases": [],
        "status": "running",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    for index, (seqlen, head_dim, q_heads, kv_heads, dtype, causal) in enumerate(cases):
        if time.monotonic() - started > args.max_seconds:
            payload["status"] = "time_budget_reached"
            break
        print(
            f"CASE {index + 1}/{len(cases)} S={seqlen} D={head_dim} "
            f"GQA={q_heads // kv_heads} dtype={dtype} causal={causal}",
            flush=True,
        )
        result = run_case(
            args,
            seqlen=seqlen,
            head_dim=head_dim,
            q_heads=q_heads,
            kv_heads=kv_heads,
            dtype=dtype,
            causal=causal,
            seed=771 + index,
        )
        result["index"] = index
        payload["cases"].append(result)
        payload["elapsed_seconds"] = time.monotonic() - started
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(args.output)
        summary = (
            f"  pass={result['passed']} "
            f"ref_grad_max={max(result['max_abs_grad_error_vs_reference_qkv']):.6g} "
            f"vendor_grad_max={max(result['max_abs_grad_error_vs_vendor_qkv']):.6g} "
            f"vendor={result['vendor_fwd_bwd']['median_ms']:.4f}ms "
            f"triton={result['triton_bwd']['median_ms']:.4f}ms "
            f"speedup={result['speedup_vs_vendor']:.3f}x"
        )
        if "parallel_triton_bwd" in result:
            summary += (
                f" parallel={result['parallel_triton_bwd']['median_ms']:.4f}ms"
                f" parallel_vs_serial={result['parallel_speedup_vs_serial']:.3f}x"
                f" workspace={result['parallel_workspace_bytes'] / (1024 ** 2):.2f}MiB"
                f" parallel_pass={result['parallel_passed']}"
            )
        print(summary, flush=True)
        if not result["passed"]:
            payload["status"] = "correctness_failure"
            break
    else:
        payload["status"] = "complete"
    payload["elapsed_seconds"] = time.monotonic() - started
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.output)
    print(f"RESULT {args.output} status={payload['status']}", flush=True)
    return 0 if payload["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
