from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from mxflashattn.accuracy import summarize_error
from mxflashattn.prefill import prefill_chunked_reference
from mxflashattn.reference import attention_batched
from mxflashattn.metrics import summarize_latency


def _sync(device: torch.device) -> None:
    module = getattr(torch, {"maca": "maca", "musa": "musa", "cuda": "cuda"}.get(device.type, ""), None)
    synchronize = getattr(module, "synchronize", None)
    if synchronize is not None:
        synchronize(device)


def _memory(device: torch.device) -> int | None:
    module = getattr(torch, {"maca": "maca", "musa": "musa", "cuda": "cuda"}.get(device.type, ""), None)
    getter = getattr(module, "max_memory_allocated", None)
    if getter is None:
        return None
    try:
        return int(getter(device))
    except (RuntimeError, TypeError):
        return None


def _reset_memory(device: torch.device) -> None:
    module = getattr(torch, {"maca": "maca", "musa": "musa", "cuda": "cuda"}.get(device.type, ""), None)
    reset = getattr(module, "reset_peak_memory_stats", None)
    if reset is not None:
        try:
            reset(device)
        except (RuntimeError, TypeError):
            pass


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _measure(fn, device: torch.device, warmup: int, repeats: int) -> list[float]:
    for _ in range(warmup):
        fn()
    _sync(device)
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        _sync(device)
        samples.append((time.perf_counter() - start) * 1000)
    return samples


def run_prefill_benchmarks(
    *,
    device: torch.device,
    cases: list[dict[str, object]],
    warmup: int = 1,
    repeats: int = 3,
    chunk_size: int = 256,
    seed: int = 20261018,
) -> dict[str, object]:
    if warmup < 0 or repeats <= 0 or chunk_size <= 0:
        raise ValueError("warmup must be non-negative; repeats and chunk_size must be positive")
    torch.manual_seed(seed)
    rows = []
    for index, case in enumerate(cases):
        batch = int(case["batch_size"])
        q_len = int(case["query_len"])
        kv_len = int(case["kv_len"])
        kv_heads = int(case.get("kv_heads", 2))
        gqa_ratio = int(case.get("gqa_ratio", 2))
        head_dim = int(case["head_dim"])
        dtype_name = str(case["dtype"])
        if dtype_name not in ("float32", "float16", "bfloat16"):
            raise ValueError(f"unsupported dtype: {dtype_name}")
        dtype = getattr(torch, dtype_name)
        if min(batch, q_len, kv_len, kv_heads, gqa_ratio, head_dim) <= 0:
            raise ValueError("case dimensions must be positive")
        if head_dim not in (64, 128):
            raise ValueError("head_dim must be 64 or 128")

        torch.manual_seed(seed + index)
        q = torch.randn(batch, q_len, kv_heads * gqa_ratio, head_dim, device=device, dtype=dtype)
        k = torch.randn(batch, kv_len, kv_heads, head_dim, device=device, dtype=dtype)
        v = torch.randn_like(k)
        causal = bool(case.get("causal", False))
        baseline = lambda: attention_batched(q, k, v, causal=causal)
        candidate = lambda: prefill_chunked_reference(
            q, k, v, chunk_size=chunk_size, causal=causal
        )

        expected = baseline()
        actual = candidate()
        error = summarize_error(actual, expected)
        _sync(device)
        _reset_memory(device)
        baseline_times = _measure(baseline, device, warmup, repeats)
        baseline_peak_memory = _memory(device)
        _reset_memory(device)
        candidate_times = _measure(candidate, device, warmup, repeats)
        candidate_peak_memory = _memory(device)
        rows.append(
            {
                "case_id": (
                    f"b{batch}-q{q_len}-kv{kv_len}-gqa{gqa_ratio}-"
                    f"hd{head_dim}-{dtype_name}-causal{int(causal)}"
                ),
                "batch_size": batch,
                "query_len": q_len,
                "kv_len": kv_len,
                "kv_heads": kv_heads,
                "gqa_ratio": gqa_ratio,
                "head_dim": head_dim,
                "dtype": dtype_name,
                "causal": causal,
                "chunk_size": chunk_size,
                "baseline_latency": summarize_latency(baseline_times).as_dict(),
                "prototype_latency": summarize_latency(candidate_times).as_dict(),
                "prototype_over_baseline_median": (
                    summarize_latency(candidate_times).median_ms
                    / summarize_latency(baseline_times).median_ms
                ),
                "error": error.as_dict(),
                "correctness_pass": error.finite and error.max_abs <= float(case.get("atol", 0.01)),
                "baseline_peak_memory_bytes": baseline_peak_memory,
                "prototype_peak_memory_bytes": candidate_peak_memory,
            }
        )
        del q, k, v, expected, actual

    try:
        torch_version = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        torch_version = str(torch.__version__)
    return {
        "schema_version": 1,
        "kind": "mxflashattn_prefill_local_benchmark",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "host": platform.node(),
        "device": str(device),
        "torch": torch_version,
        "seed": seed,
        "warmup": warmup,
        "repeats": repeats,
        "chunk_size": chunk_size,
        "notes": [
            "This benchmark measures a correctness-first PyTorch prototype.",
            "CPU/local results are not C500 performance evidence.",
            "The prototype is not connected to the production dispatcher.",
        ],
        "rows": rows,
    }


def _parse_case(value: str) -> dict[str, object]:
    fields = value.split(",")
    if len(fields) != 7:
        raise argparse.ArgumentTypeError(
            "case format: batch,query_len,kv_len,gqa_ratio,head_dim,dtype,causal(0|1)"
        )
    try:
        batch, q_len, kv_len, gqa, dim = map(int, fields[:5])
    except ValueError as error:
        raise argparse.ArgumentTypeError("case dimensions must be integers") from error
    if fields[6] not in ("0", "1"):
        raise argparse.ArgumentTypeError("causal must be 0 or 1")
    return {
        "batch_size": batch,
        "query_len": q_len,
        "kv_len": kv_len,
        "gqa_ratio": gqa,
        "head_dim": dim,
        "dtype": fields[5],
        "causal": fields[6] == "1",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the local Prefill prototype")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--case",
        action="append",
        type=_parse_case,
        dest="cases",
        help="repeatable: batch,query_len,kv_len,gqa_ratio,head_dim,dtype,causal(0|1)",
    )
    args = parser.parse_args()
    if args.config and args.cases:
        parser.error("--config and --case cannot be used together")
    if args.config:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        if config.get("schema_version") != 1 or config.get("kind") != "local_prefill_matrix":
            parser.error("config must use local_prefill_matrix schema version 1")
        cases = config.get("cases")
        if not isinstance(cases, list) or not cases:
            parser.error("config must contain a non-empty cases array")
    else:
        cases = args.cases or [
            {
                "batch_size": 1,
                "query_len": 64,
                "kv_len": 64,
                "gqa_ratio": 2,
                "head_dim": 64,
                "dtype": "float32",
                "causal": True,
            }
        ]
    result = run_prefill_benchmarks(
        device=torch.device(args.device),
        cases=cases,
        warmup=args.warmup,
        repeats=args.repeats,
        chunk_size=args.chunk_size,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(result['rows'])} Prefill benchmark rows to {args.output}")


if __name__ == "__main__":
    main()
