"""Run a real vLLM worker and record which attention backend served each call.

One invocation is one backend mode, because the backend registration, the
dispatch log and the CUDA-graph capture are all process global:

``vendor``
    The MXFlashAttn backend is not registered at all, so the MetaX vendor
    attention implementation serves every decode call.
``mma_eager``
    The MXFlashAttn backend is registered and the tensor-core decode kernel
    is enabled in ``auto`` mode.  The calibrated profile selects the split
    count, which needs the KV length and therefore runs eagerly.
``mma_graph``
    The same, but the engine captures CUDA graphs and the host-side routing
    table decides which shapes go to the tensor-core backend.  A capture may
    not synchronise with the device and it bakes its decision, so the table
    is the only source that can answer during a capture.

The recorded dispatch events carry the selection that produced them, so a
``graph_profile_class_match`` event proves that the call happened while a
CUDA graph was being captured.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

# The EngineCore worker is a separate process.  It only picks up the
# registration hook when the repository root is on PYTHONPATH, so the parent
# exports it before the engine starts.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in os.environ.get("PYTHONPATH", "").split(os.pathsep):
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(_REPO_ROOT), os.environ.get("PYTHONPATH", "")]
    ).strip(os.pathsep)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

MODES = ("vendor", "mma_eager", "mma_graph")


def _summarise(events: list[dict]) -> dict:
    counts = Counter(
        (event.get("path"), event.get("selection"), event.get("kv_splits"))
        for event in events
    )
    return {
        "events": len(events),
        "by_path": dict(Counter(event.get("path") for event in events)),
        "by_selection": dict(
            Counter(
                event.get("selection")
                for event in events
                if event.get("path") == "mma_split_decode"
            )
        ),
        "combinations": [
            {"path": path, "selection": selection, "kv_splits": splits, "count": count}
            for (path, selection, splits), count in sorted(
                counts.items(), key=lambda item: (str(item[0][0]), str(item[0][1]))
            )
        ],
    }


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
            # Several workers may append to the same file; a torn line is
            # evidence noise, not a failed run.
            continue
    return events


def _compare(baseline: dict, candidate: dict) -> dict:
    base_ids = baseline.get("generated_token_ids") or []
    cand_ids = candidate.get("generated_token_ids") or []
    shared = min(len(base_ids), len(cand_ids))
    first_diff = next(
        (index for index in range(shared) if base_ids[index] != cand_ids[index]),
        None,
    )
    if first_diff is None and len(base_ids) != len(cand_ids):
        first_diff = shared
    return {
        "baseline_tokens": len(base_ids),
        "candidate_tokens": len(cand_ids),
        "identical": list(base_ids) == list(cand_ids),
        "first_difference_index": first_diff,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/mnt/moark-models/Qwen3-4B")
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--prompt-tokens", type=int, default=256)
    parser.add_argument("--requests", type=int, default=1,
                        help="How many requests to run concurrently in one batch.")
    parser.add_argument("--distinct-prompts", action="store_true",
                        help="Give every request its own context.  Identical "
                             "requests share their KV blocks, so the second "
                             "request finds them in the cache of the first one "
                             "and the KV traffic stops scaling with the batch. "
                             "A server serves different requests, so the "
                             "contexts have to differ for the batch axis to "
                             "mean anything.")
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--mma-so", default="")
    parser.add_argument("--mma-profile", default="")
    parser.add_argument("--graph-profile", default="")
    parser.add_argument("--capture-sizes", default="1,2,4")
    parser.add_argument("--graphs", action="store_true",
                        help="Let the engine capture CUDA graphs instead of running eagerly.")
    parser.add_argument("--mma-mode", choices=("auto", "force", "off"), default="auto",
                        help="The MXFA_MMA_DECODE mode the worker runs with.")
    parser.add_argument("--mma-splits", type=int, default=0,
                        help="The MXFA_MMA_SPLITS limit; 0 leaves it unset.")
    parser.add_argument("--compare", type=Path, default=None,
                        help="A previous result JSON to compare the tokens with.")
    args = parser.parse_args()

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    dispatch_log = output.with_suffix(".dispatch.jsonl")
    plugin_log = output.with_suffix(".plugin.log")
    os.environ["MXFLASHATTN_DISPATCH_LOG"] = str(dispatch_log)
    os.environ["MXFLASHATTN_PLUGIN_IMPORT_LOG"] = str(plugin_log)
    os.environ["MXFLASHATTN_REGISTRATION_LOG"] = str(output.with_suffix(".registration.log"))

    if args.mode == "vendor":
        os.environ["MXFLASHATTN_DISABLE_AUTOREGISTER"] = "1"
    else:
        os.environ["MXFLASHATTN_AUTOREGISTER"] = "1"
        os.environ["MXFA_MMA_DECODE"] = args.mma_mode
        if args.mma_so:
            os.environ["MXFA_MMA_SO"] = args.mma_so
    if args.mma_splits:
        os.environ["MXFA_MMA_SPLITS"] = str(args.mma_splits)
    if args.mode == "mma_eager":
        os.environ["MXFLASHATTN_GRAPH_DECODE"] = "0"
        if args.mma_profile:
            os.environ["MXFA_MMA_PROFILE"] = args.mma_profile
    if args.mode == "mma_graph":
        os.environ["MXFLASHATTN_GRAPH_DECODE"] = "1"
        if args.graph_profile:
            os.environ["MXFA_MMA_GRAPH_PROFILE"] = args.graph_profile

    from vllm import LLM, SamplingParams

    engine_kwargs = {}
    if args.graphs:
        sizes = [int(item) for item in args.capture_sizes.split(",") if item.strip()]
        engine_kwargs["compilation_config"] = {"cudagraph_capture_sizes": sizes}
    engine = LLM(
        model=args.model,
        enforce_eager=not args.graphs,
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
    # The requests of one generate call are batched together, so the decode
    # runs at the batch size a server would see.
    prompts = []
    for index in range(args.requests):
        head = []
        if args.distinct_prompts and index:
            head = tokenizer.encode(
                "MXFlashAttn C500 decode path validation, request %d. " % index,
                add_special_tokens=False,
            )
        ids = (head + list(prompt_ids))[:args.prompt_tokens]
        ids = ids + list(prompt_ids)[:args.prompt_tokens - len(ids)]
        prompts.append({"prompt_token_ids": ids})
    started = time.perf_counter()
    outputs = engine.generate(
        prompts,
        SamplingParams(temperature=0.0, max_tokens=args.max_tokens),
    )
    elapsed = time.perf_counter() - started
    request = outputs[0]
    token_ids = list(request.outputs[0].token_ids)
    metrics = getattr(request, "metrics", None)
    arrival = getattr(metrics, "arrival_time", None)
    first_token = getattr(metrics, "first_token_time", None)
    finished = getattr(metrics, "finished_time", None)
    decode_seconds = None
    if arrival is not None and first_token is not None and finished is not None:
        decode_seconds = max(finished - first_token, 0.0)
    # A second pass over the same prompts hits the prefix cache, so the
    # prompts are not processed again and the wall time of that pass is the
    # decode part of the request.  It is the number that shows up as the
    # decode throughput of the server.
    cached_started = time.perf_counter()
    cached_outputs = engine.generate(
        prompts,
        SamplingParams(temperature=0.0, max_tokens=args.max_tokens),
    )
    cached_elapsed = time.perf_counter() - cached_started
    cached_tokens = list(cached_outputs[0].outputs[0].token_ids)
    cached_token_sets = [
        list(item.outputs[0].token_ids) for item in cached_outputs
    ]
    token_sets = [list(item.outputs[0].token_ids) for item in outputs]

    events = _load_events(dispatch_log)
    result = {
        "schema_version": 1,
        "kind": "vllm_graph_worker_validation",
        "mode": args.mode,
        "model": args.model,
        "dtype": "float16",
        "prompt_tokens": args.prompt_tokens,
        "generated_token_ids": token_ids,
        "generated_text": request.outputs[0].text,
        "wall_latency_s": elapsed,
        "decode_latency_s": decode_seconds,
        "decode_tokens_per_second": (
            (len(token_ids) - 1) / decode_seconds
            if decode_seconds and len(token_ids) > 1 else None
        ),
        "cached_pass_latency_s": cached_elapsed,
        "cached_pass_tokens_per_second": (
            len(cached_tokens) * args.requests / cached_elapsed
            if cached_elapsed > 0 else None
        ),
        "cached_pass_matches": cached_token_sets == token_sets,
        "requests": args.requests,
        "runtime_config": {
            "mxfa_mma_decode": os.getenv("MXFA_MMA_DECODE"),
            "mxfa_mma_so": os.getenv("MXFA_MMA_SO"),
            "mxfa_mma_profile": os.getenv("MXFA_MMA_PROFILE"),
            "mxfa_mma_graph_profile": os.getenv("MXFA_MMA_GRAPH_PROFILE"),
            "mxflashattn_graph_decode": os.getenv("MXFLASHATTN_GRAPH_DECODE"),
            "graphs": args.graphs,
            "capture_sizes": args.capture_sizes if args.graphs else None,
        },
        "dispatch": _summarise(events),
    }
    capture_events = [
        event for event in events
        if event.get("path") == "mma_split_decode"
        and event.get("selection") == "graph_profile_class_match"
    ]
    result["capture_time_mma_events"] = len(capture_events)
    result["capture_time_mma_classes"] = sorted(
        {
            (event.get("kv_splits"), event.get("selection"))
            for event in capture_events
        }
    )
    if args.compare is not None and args.compare.exists():
        baseline = json.loads(args.compare.read_text(encoding="utf-8"))
        result["comparison"] = _compare(baseline, result)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {output}")
    print(json.dumps(result["dispatch"]["by_path"], indent=2))


if __name__ == "__main__":
    main()
