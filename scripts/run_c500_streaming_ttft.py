"""Measure streaming TTFT/P95 and decoder dispatch on the pinned C500 vLLM."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mxflashattn.metrics import percentile, summarize_streaming_records

# The spawned EngineCore worker is a fresh interpreter: CPython resolves
# ``sitecustomize`` during the ``site`` initialisation phase, using the
# PYTHONPATH it was started with.  Adding the repository root to sys.path at
# runtime is too late, so the worker would never run the registration and
# would keep the vendor backend.  Export PYTHONPATH before the engine starts.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_existing_pythonpath = os.environ.get("PYTHONPATH", "")
if _PROJECT_ROOT not in _existing_pythonpath.split(os.pathsep):
    os.environ["PYTHONPATH"] = os.pathsep.join(
        part for part in (_PROJECT_ROOT, _existing_pythonpath) if part
    )



PROMPTS = [
    "Explain paged KV cache in one sentence.",
    "List three practical benefits of grouped-query attention.",
    "Give a concise checklist for validating an attention kernel.",
    "Describe how causal masking changes autoregressive decoding.",
]


def _chunks(items: list[str], size: int) -> list[list[str]]:
    if size <= 0:
        raise ValueError("wave size must be positive")
    return [items[start : start + size] for start in range(0, len(items), size)]


def _mx_smi_used_bytes() -> int | None:
    try:
        output = subprocess.run(
            ["mx-smi", "--show-memory"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    values = []
    for line in output.splitlines():
        if "vram used" in line.lower():
            parts = line.split(":")
            if len(parts) == 2:
                digits = "".join(ch for ch in parts[1] if ch.isdigit())
                if digits:
                    values.append(int(digits) * 1024)
    return values[0] if values else None


def _accelerator():
    import torch

    for name in ("maca", "cuda", "musa"):
        module = getattr(torch, name, None)
        if module is not None and (
            not hasattr(module, "is_available") or module.is_available()
        ):
            return module
    return None


async def _run_request(engine, prompt: str, params, request_id: str) -> dict[str, Any]:
    arrival = time.perf_counter()
    first_token = None
    finish = None
    token_count = 0
    token_ids: list[int] = []
    text = ""
    last_output = None
    async for output in engine.generate(prompt, params, request_id):
        now = time.perf_counter()
        last_output = output
        completion = output.outputs[0]
        delta_tokens = len(completion.token_ids)
        if delta_tokens and first_token is None:
            first_token = now
        token_count += delta_tokens
        token_ids.extend(int(token_id) for token_id in completion.token_ids)
        text += completion.text
        if output.finished:
            finish = now
    if finish is None:
        finish = time.perf_counter()
    elapsed = finish - arrival
    elapsed = max(elapsed, 1e-12)
    return {
        "prompt": prompt,
        "generated_tokens": token_count,
        "output_token_ids": token_ids,
        "generated_text": text,
        "first_token_latency_ms": (
            (first_token - arrival) * 1000 if first_token is not None else None
        ),
        "request_finish_latency_ms": elapsed * 1000,
        "wall_latency_ms": elapsed * 1000,
        "tokens_per_second": token_count / elapsed,
        "finished": bool(last_output and last_output.finished),
    }


async def _run(args: argparse.Namespace) -> dict[str, Any]:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dispatch_module = None
    registration = None
    if args.candidate:
        os.environ["MXFLASHATTN_AUTOREGISTER"] = "1"
        os.environ.pop("MXFLASHATTN_DISABLE_AUTOREGISTER", None)
        os.environ["MXFA_NATIVE_DECODE"] = "1"
        os.environ["MXFA_M1_DECODE"] = "1" if args.m1_decode else "0"
        os.environ["MXFA_M1_UNROLLED_COMBINE"] = (
            "1" if args.unrolled_combine else "0"
        )
        os.environ["MXFLASHATTN_GRAPH_OFFICIAL_SPLIT"] = "1"
        os.environ.pop("MXFLASHATTN_DISABLE_DISPATCH_LOG", None)
        os.environ["MXFLASHATTN_DISPATCH_SAMPLE"] = str(args.dispatch_sample)
        os.environ["MXFLASHATTN_DISPATCH_LOG"] = str(
            args.output.with_suffix(".dispatch.jsonl").resolve()
        )
        os.environ["MXFLASHATTN_PLUGIN_IMPORT_LOG"] = str(
            args.output.with_suffix(".plugin.log").resolve()
        )
        # Read by vLLM before importing its V1 engine modules. Keeping the
        # engine core in-process exposes the adapter switches to the worker.
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        from integrations.vllm import backend as dispatch_module

        registration = dispatch_module.register_vllm_v1_backend()
        if registration.get("registered") != "true":
            raise RuntimeError(f"MXFlashAttn registration failed: {registration}")
    else:
        # A baseline run must exercise the vendor path.  The installed
        # vllm.general_plugins hook would otherwise claim FLASH_ATTN in the
        # EngineCore worker as well.
        os.environ["MXFLASHATTN_DISABLE_AUTOREGISTER"] = "1"

    import torch
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind, SamplingParams

    # vLLM 0.28 renamed the class to AsyncLLM and keeps AsyncLLMEngine as an
    # alias (vllm/engine/async_llm_engine.py).  Import the concrete class so
    # the harness works on both the 0.17 and the 0.28 contract.
    try:
        from vllm.v1.engine.async_llm import AsyncLLM as _AsyncEngineClass
    except ImportError:  # pragma: no cover - depends on the installed vLLM
        from vllm import AsyncLLMEngine as _AsyncEngineClass

    engine_kwargs = {
        "model": args.model,
        "trust_remote_code": True,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.batch_size,
        "enforce_eager": True,
        "dtype": args.dtype,
    }
    if args.disable_async_scheduling:
        engine_kwargs["async_scheduling"] = False
    engine_args = AsyncEngineArgs(**engine_kwargs)
    engine = _AsyncEngineClass.from_engine_args(engine_args)
    params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
        output_kind=RequestOutputKind.DELTA,
    )
    prompts = [
        f"{PROMPTS[i % len(PROMPTS)]} Case {i:02d}."
        for i in range(args.request_count)
    ]
    records = []
    try:
        warmup_prompts = [
            f"Warm-up request {index}: {PROMPTS[index % len(PROMPTS)]}"
            for index in range(args.warmup_requests)
        ]
        for wave_index, wave in enumerate(_chunks(warmup_prompts, args.batch_size)):
            await asyncio.gather(
                *(
                    _run_request(
                        engine,
                        prompt,
                        params,
                        f"warmup-{wave_index:03d}-{index:03d}",
                    )
                    for index, prompt in enumerate(wave)
                )
            )
        if dispatch_module is not None:
            dispatch_module.clear_dispatch_events(truncate_log=True)
        accelerator = _accelerator()
        if accelerator is not None and hasattr(accelerator, "reset_peak_memory_stats"):
            accelerator.reset_peak_memory_stats()
        # Keep each measured wave within max_num_seqs. Submitting every request
        # at once would fold scheduler queueing into TTFT for later waves.
        run_started = time.perf_counter()
        for wave_index, wave in enumerate(_chunks(prompts, args.batch_size)):
            records.extend(
                await asyncio.gather(
                    *(
                        _run_request(
                            engine,
                            prompt,
                            params,
                            f"stream-{wave_index:03d}-{index:03d}",
                        )
                        for index, prompt in enumerate(wave)
                    )
                )
            )
        run_elapsed_seconds = time.perf_counter() - run_started
        if accelerator is not None and hasattr(accelerator, "max_memory_reserved"):
            peak_reserved = accelerator.max_memory_reserved()
        else:
            peak_reserved = None
        for record in records:
            record["peak_memory_reserved_bytes"] = peak_reserved
            record["mx_smi_vram_used_bytes"] = _mx_smi_used_bytes()
    finally:
        engine.shutdown()

    dispatch_events = []
    dispatch_log = args.output.with_suffix(".dispatch.jsonl")
    if dispatch_log.exists():
        dispatch_events = [
            json.loads(line)
            for line in dispatch_log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    ttft = [r["first_token_latency_ms"] for r in records if r["first_token_latency_ms"] is not None]
    finish = [r["request_finish_latency_ms"] for r in records]
    throughput = [r["tokens_per_second"] for r in records]

    summary = summarize_streaming_records(
        [
            {
                "first_token_latency_ms": record["first_token_latency_ms"],
                "request_finish_latency_ms": record["request_finish_latency_ms"],
                "tokens_per_second": record["tokens_per_second"],
                "finished": record["finished"],
            }
            for record in records
        ]
    ).as_dict()
    dispatch_paths = sorted({event.get("path") for event in dispatch_events})
    dispatch_operations = sorted(
        {event.get("operation") for event in dispatch_events if event.get("operation")}
    )
    result = {
        "schema_version": 1,
        "kind": "c500_streaming_ttft",
        "mode": "candidate" if args.candidate else "baseline",
        "kernel_variant": (
            "m1_split_unrolled"
            if args.candidate and args.unrolled_combine
            else "m1_split"
            if args.candidate and args.m1_decode
            else "native_v7"
            if args.candidate
            else "vendor_baseline"
        ),
        "async_scheduling_disabled": args.disable_async_scheduling,
        "model": args.model,
        "vllm": __import__("importlib.metadata").metadata.version("vllm"),
        "torch": torch.__version__,
        "dtype": args.dtype,
        "warmup_requests": args.warmup_requests,
        "device": (
            _accelerator().get_device_name()
            if _accelerator() is not None and hasattr(_accelerator(), "get_device_name")
            else "unknown"
        ),
        "batch_size": args.batch_size,
        "max_model_len": args.max_model_len,
        "max_tokens": args.max_tokens,
        "request_count": args.request_count,
        "measurement_waves": len(_chunks(prompts, args.batch_size)),
        "measurement_wall_time_seconds": run_elapsed_seconds,
        "aggregate_tokens_per_second": (
            sum(record["generated_tokens"] for record in records) / run_elapsed_seconds
            if run_elapsed_seconds > 0
            else None
        ),
        "registration": registration,
        "dispatch_event_count": len(dispatch_events),
        "dispatch_paths": dispatch_paths,
        "dispatch_operations": dispatch_operations,
        "m1_split_dispatch_verified": any(
            event.get("path") in ("m1_split_decode", "m1_split_decode_unrolled")
            and event.get("fallback") in (False, "false", None)
            for event in dispatch_events
        ),
        "unrolled_combine_dispatch_verified": any(
            event.get("path") == "m1_split_decode_unrolled"
            and event.get("operation") == "paged_decode_split_unrolled"
            and event.get("fallback") in (False, "false", None)
            for event in dispatch_events
        ),
        "records": records,
        "summary": {
            **summary,
            "ttft_p50_ms": statistics.median(ttft) if ttft else None,
            "ttft_median_ms": statistics.median(ttft) if ttft else None,
            "ttft_p95_ms": percentile(ttft, 0.95),
            "finish_latency_median_ms": statistics.median(finish) if finish else None,
            "finish_latency_p95_ms": percentile(finish, 0.95),
            "tokens_per_second_median": statistics.median(throughput) if throughput else None,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate", action="store_true")
    parser.add_argument(
        "--m1-decode",
        action="store_true",
        help="Opt in to the C500 M1 split-KV decoder in the candidate integration.",
    )
    parser.add_argument(
        "--unrolled-combine",
        action="store_true",
        help="Opt in to the experimental compile-time-unrolled M1 combine.",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--request-count", type=int, default=4)
    parser.add_argument(
        "--warmup-requests",
        type=int,
        default=4,
        help="Unreported requests used to warm up model and kernels before measurement.",
    )
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--dispatch-sample", type=int, default=100)
    parser.add_argument(
        "--disable-async-scheduling",
        action="store_true",
        help="Disable vLLM async scheduling for C500 runtimes where requests stall.",
    )
    args = parser.parse_args()
    if args.request_count <= 0:
        parser.error("--request-count must be positive")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.warmup_requests < 0:
        parser.error("--warmup-requests must be non-negative")
    if args.dispatch_sample < 0:
        parser.error("--dispatch-sample must be non-negative")
    if args.m1_decode and not args.candidate:
        parser.error("--m1-decode requires --candidate")
    if args.unrolled_combine and not args.m1_decode:
        parser.error("--unrolled-combine requires --m1-decode")
    # vLLM reads this before importing its V1 engine modules. Keeping the
    # engine core in-process is required for the local C500 adapter registration
    # and matches the project's existing E2E harness.
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
