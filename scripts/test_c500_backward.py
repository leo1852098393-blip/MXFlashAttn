"""Verify opt-in MetaX FlashAttention backward through the public MXFlashAttn APIs."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path

os.environ["MXFLASHATTN_AUTOGRAD_BACKEND"] = "metax"
os.environ.pop("MXFLASHATTN_ALLOW_FALLBACK", None)

import torch

from mxflashattn import (
    flash_attn_func,
    flash_attn_varlen_func,
    get_last_dispatch_info,
)


def dense_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, causal: bool
) -> torch.Tensor:
    batch, q_len, q_heads, head_dim = q.shape
    kv_len, kv_heads = k.shape[1:3]
    groups = q_heads // kv_heads
    q_heads_first = q.float().permute(0, 2, 1, 3)
    k_heads_first = k.float().repeat_interleave(groups, dim=2).permute(0, 2, 1, 3)
    v_heads_first = v.float().repeat_interleave(groups, dim=2).permute(0, 2, 1, 3)
    scores = (q_heads_first @ k_heads_first.transpose(-2, -1)) / math.sqrt(head_dim)
    if causal:
        q_positions = torch.arange(q_len, device=q.device) + kv_len - q_len
        k_positions = torch.arange(kv_len, device=q.device)
        mask = k_positions[None, :] > q_positions[:, None]
        scores = scores.masked_fill(mask[None, None], float("-inf"))
    return (scores.softmax(-1) @ v_heads_first).permute(0, 2, 1, 3).to(q.dtype)


def varlen_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q: list[int],
    cu_k: list[int],
    *,
    causal: bool,
) -> torch.Tensor:
    outputs = []
    groups = q.shape[1] // k.shape[1]
    for index in range(len(cu_q) - 1):
        q_start, q_end = cu_q[index : index + 2]
        k_start, k_end = cu_k[index : index + 2]
        q_part = q[q_start:q_end].float().permute(1, 0, 2)
        k_part = (
            k[k_start:k_end]
            .float()
            .repeat_interleave(groups, dim=1)
            .permute(1, 0, 2)
        )
        v_part = (
            v[k_start:k_end]
            .float()
            .repeat_interleave(groups, dim=1)
            .permute(1, 0, 2)
        )
        scores = (q_part @ k_part.transpose(-2, -1)) / math.sqrt(q.shape[-1])
        if causal:
            q_len = q_end - q_start
            kv_len = k_end - k_start
            q_positions = torch.arange(q_len, device=q.device) + kv_len - q_len
            k_positions = torch.arange(kv_len, device=q.device)
            scores = scores.masked_fill(
                k_positions[None, :] > q_positions[:, None], float("-inf")
            )
        outputs.append((scores.softmax(-1) @ v_part).permute(1, 0, 2).to(q.dtype))
    return torch.cat(outputs, dim=0)


def check_case(
    kind: str,
    dtype: torch.dtype,
    causal: bool,
    seed: int,
) -> dict[str, object]:
    torch.manual_seed(seed)
    if kind == "dense":
        q0 = torch.randn(1, 16, 4, 64, device="cuda", dtype=dtype)
        k0 = torch.randn(1, 24, 2, 64, device="cuda", dtype=dtype)
        v0 = torch.randn_like(k0)
        grad_output = torch.randn_like(q0, dtype=torch.float32)
        q, k, v = (tensor.detach().clone().requires_grad_() for tensor in (q0, k0, v0))
        output = flash_attn_func(q, k, v, causal=causal)
        reference_inputs = tuple(
            tensor.detach().clone().requires_grad_() for tensor in (q0, k0, v0)
        )
        expected = dense_reference(*reference_inputs, causal=causal)
    else:
        q0 = torch.randn(5, 4, 64, device="cuda", dtype=dtype)
        k0 = torch.randn(7, 2, 64, device="cuda", dtype=dtype)
        v0 = torch.randn_like(k0)
        cu_q = torch.tensor([0, 3, 5], device="cuda", dtype=torch.int32)
        cu_k = torch.tensor([0, 4, 7], device="cuda", dtype=torch.int32)
        grad_output = torch.randn_like(q0, dtype=torch.float32)
        q, k, v = (tensor.detach().clone().requires_grad_() for tensor in (q0, k0, v0))
        output = flash_attn_varlen_func(
            q, k, v, cu_q, cu_k, max_seqlen_q=3, max_seqlen_k=4, causal=causal
        )
        reference_inputs = tuple(
            tensor.detach().clone().requires_grad_() for tensor in (q0, k0, v0)
        )
        expected = varlen_reference(
            *reference_inputs, [0, 3, 5], [0, 4, 7], causal=causal
        )

    info = get_last_dispatch_info()
    if info is None or info.backend != "vendor_direct_autograd":
        raise AssertionError(f"expected vendor_direct_autograd dispatch, got {info}")
    (output.float() * grad_output).sum().backward()
    (expected.float() * grad_output).sum().backward()
    torch.cuda.synchronize()

    actual_grads = [tensor.grad.detach().float() for tensor in (q, k, v)]
    expected_grads = [tensor.grad.detach().float() for tensor in reference_inputs]
    errors = [
        (actual - reference).abs()
        for actual, reference in zip(actual_grads, expected_grads, strict=True)
    ]
    max_grad_error = max(float(error.max().item()) for error in errors)
    tolerance = 3e-3 if dtype == torch.float16 else 2e-2
    gradients_finite = all(torch.isfinite(gradient).all().item() for gradient in actual_grads)
    gradients_nonzero = all(torch.count_nonzero(gradient).item() > 0 for gradient in actual_grads)
    result = {
        "kind": kind,
        "dtype": str(dtype),
        "causal": causal,
        "dispatch": info.backend,
        "output_max_abs_error": float((output.float() - expected.float()).abs().max().item()),
        "grad_max_abs_error_qkv": [float(error.max().item()) for error in errors],
        "grad_rmse_qkv": [float(error.square().mean().sqrt().item()) for error in errors],
        "grad_norm_qkv": [float(gradient.norm().item()) for gradient in actual_grads],
        "all_gradients_finite": gradients_finite,
        "all_gradients_nonzero": gradients_nonzero,
        "max_grad_abs_tolerance": tolerance,
        "passed": max_grad_error <= tolerance
        and gradients_finite
        and gradients_nonzero,
    }
    if not result["passed"]:
        raise AssertionError(f"backward comparison failed: {result}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available() or "C500" not in torch.cuda.get_device_name(0):
        raise RuntimeError("this check requires a visible MetaX C500")

    results = [
        check_case(kind, dtype, causal, seed=771)
        for kind in ("dense", "varlen")
        for dtype in (torch.float16, torch.bfloat16)
        for causal in (False, True)
    ]
    report = {
        "schema_version": 1,
        "kind": "c500_metax_vendor_backward",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "flash_attn": importlib.metadata.version("flash-attn"),
        "autograd_backend": os.environ["MXFLASHATTN_AUTOGRAD_BACKEND"],
        "cases": results,
    }
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    print("C500_METAX_VENDOR_BACKWARD_PASS")


if __name__ == "__main__":
    main()
