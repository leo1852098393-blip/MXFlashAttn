"""Trace one end to end decode and say where the step goes.

The operator level says how fast the attention kernel is, but not how much of
a decode step the attention is.  The end to end gain of the campaign is a
percentage of a step, so the two only add up when the share of the attention
in the step is known.  This script answers that directly: it runs the same
engine the campaign runs, profiles the cached pass (the part that is only
decode) and writes the Chrome trace of the device kernels.

The engine core of vLLM is a separate process, and a profiler only sees the
process it runs in, so the script turns the multiprocessing of the engine off
and the worker runs in this process.

The traced runs are for the breakdown and not for the timing: the profiler
itself costs time.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in os.environ.get("PYTHONPATH", "").split(os.pathsep):
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(_REPO_ROOT), os.environ.get("PYTHONPATH", "")]
    ).strip(os.pathsep)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _load_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/mnt/moark-models/Qwen3-4B")
    parser.add_argument("--mode", choices=("vendor", "mma_graph"), required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="The Chrome trace of the device kernels.")
    parser.add_argument("--result", type=Path, default=None,
                        help="Where the summary of the run is written.")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--prompt-tokens", type=int, default=8128)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--capture-sizes", default="1,2,4")
    parser.add_argument("--mma-so", default="mxmmadecv16_v7b8.so")
    parser.add_argument("--graph-profile", default="")
    parser.add_argument("--no-graphs", action="store_true",
                        help="Run without the CUDA graphs, to see the kernels "
                             "of the eager path.")
    args = parser.parse_args()

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    dispatch_log = output.with_suffix(".dispatch.jsonl")
    os.environ["MXFLASHATTN_DISPATCH_LOG"] = str(dispatch_log)
    os.environ["MXFLASHATTN_PLUGIN_IMPORT_LOG"] = str(output.with_suffix(".plugin.log"))
    os.environ["MXFLASHATTN_REGISTRATION_LOG"] = str(output.with_suffix(".registration.log"))
    # The profiler only sees the process it runs in and the engine core of
    # vLLM is a process of its own.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

    if args.mode == "vendor":
        os.environ["MXFLASHATTN_DISABLE_AUTOREGISTER"] = "1"
    else:
        os.environ["MXFLASHATTN_AUTOREGISTER"] = "1"
        os.environ["MXFA_MMA_DECODE"] = "auto"
        os.environ["MXFA_MMA_SO"] = args.mma_so
        os.environ["MXFLASHATTN_GRAPH_DECODE"] = "1"
        if args.graph_profile:
            os.environ["MXFA_MMA_GRAPH_PROFILE"] = args.graph_profile

    from vllm import LLM, SamplingParams

    engine_kwargs = {}
    if not args.no_graphs:
        sizes = [int(item) for item in args.capture_sizes.split(",") if item.strip()]
        engine_kwargs["compilation_config"] = {"cudagraph_capture_sizes": sizes}
    engine = LLM(
        model=args.model,
        enforce_eager=args.no_graphs,
        max_model_len=args.max_model_len,
        dtype="float16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        **engine_kwargs,
    )
    tokenizer = engine.get_tokenizer()
    seed = tokenizer.encode(
        "MXFlashAttn C500 decode path validation. ", add_special_tokens=False
    )
    prompt_ids = (seed * ((args.prompt_tokens + len(seed) - 1) // len(seed)))[
        : args.prompt_tokens
    ]
    prompts = [{"prompt_token_ids": prompt_ids}]
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    # The first pass fills the cache, the second one only decodes.
    outputs = engine.generate(prompts, params)
    tokens = list(outputs[0].outputs[0].token_ids)

    from torch.profiler import ProfilerActivity, profile

    started = time.perf_counter()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        cached = engine.generate(prompts, params)
    elapsed = time.perf_counter() - started
    cached_tokens = list(cached[0].outputs[0].token_ids)

    prof.export_chrome_trace(str(output))

    events = _load_events(dispatch_log)
    summary = {
        "schema_version": 1,
        "kind": "c500_e2e_trace",
        "mode": args.mode,
        "model": args.model,
        "prompt_tokens": args.prompt_tokens,
        "max_model_len": args.max_model_len,
        "max_tokens": args.max_tokens,
        "graphs": not args.no_graphs,
        "capture_sizes": args.capture_sizes if not args.no_graphs else None,
        "cached_pass_latency_s": elapsed,
        "cached_pass_tokens_per_second": len(cached_tokens) / elapsed if elapsed else None,
        "tokens_match": cached_tokens == tokens,
        "trace": str(output),
        "dispatch_by_path": dict(Counter(e.get("path") for e in events)),
        "dispatch_by_selection": dict(Counter(e.get("selection") for e in events)),
        "dispatch_kv_splits": dict(Counter(
            str(e.get("kv_splits")) for e in events
            if e.get("path") == "mma_split_decode"
        )),
    }
    result = args.result or output.with_suffix(".result.json")
    result.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Wrote", output)
    print("Wrote", result)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
