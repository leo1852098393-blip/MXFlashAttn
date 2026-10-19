"""One engine/backend/UM mode per invocation; timings include prefill and logging."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def configure(path, um):
    os.environ["MXFA_NATIVE_DECODE"] = "0" if path == "vendor" else "1"
    os.environ["MXFA_M1_DECODE"] = "1" if path == "m1" else "0"
    os.environ["MXFA_M1_UM"] = str(um)
    os.environ["MXFLASHATTN_GRAPH_OFFICIAL_SPLIT"] = "1"
    os.environ["MXFLASHATTN_GRAPH_DECODE"] = "0"
    os.environ["MXFLASHATTN_TRANSPARENT"] = "0"
    os.environ["MXFLASHATTN_DISPATCH_SAMPLE"] = "0"


def make_prompts(tokenizer, batch, length):
    """Synthetic exact-length token prompts, identical across backends."""
    prompts = []
    for i in range(batch):
        ids = tokenizer.encode(
            f"Explain how paged attention works. Request {i}. ", add_special_tokens=False
        )
        if not ids:
            raise ValueError("tokenizer produced an empty prompt")
        ids = (ids * ((length + len(ids) - 1) // len(ids)))[:length]
        prompts.append({"prompt_token_ids": ids})
    return prompts


def collect_events(path):
    counts, successful = Counter(), Counter()
    for line in path.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        name = event.get("path", "?")
        counts[name] += 1
        if event.get("fallback") in (False, "false"):
            successful[name] += 1
    return dict(counts), dict(successful)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--path", choices=("vendor", "v7", "m1"), required=True)
    parser.add_argument("--um", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--batches", type=int, nargs="+", default=[1])
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args(argv)
    if min(*args.batches, args.prompt_tokens, args.max_tokens, args.repeats) <= 0:
        parser.error("batch, token counts and repeats must be positive")
    if args.prompt_tokens + args.max_tokens > args.max_model_len:
        parser.error("prompt + output exceeds max-model-len")
    configure(args.path, args.um)
    sys.path.insert(0, str(ROOT))
    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dispatch_log = args.output.with_suffix(".dispatch.jsonl")
    os.environ["MXFLASHATTN_DISPATCH_LOG"] = str(dispatch_log)
    os.environ["MXFLASHATTN_AUTOREGISTER"] = "1"

    import torch
    from integrations.vllm import backend
    from vllm import LLM, SamplingParams, __version__ as vllm_version

    registration = backend.register_vllm_v1_backend()
    if registration.get("registered") != "true":
        raise RuntimeError(registration)
    engine = LLM(
        model=args.model, enforce_eager=True, max_model_len=args.max_model_len,
        seed=0, enable_prefix_caching=False, trust_remote_code=args.trust_remote_code,
    )
    tokenizer = engine.get_tokenizer()
    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, ignore_eos=True)
    rows = []
    for batch in args.batches:
        prompts = make_prompts(tokenizer, batch, args.prompt_tokens)
        engine.generate(prompts, sampling, use_tqdm=False)
        prompt_hash = hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest()
        for repeat in range(args.repeats):
            backend.clear_dispatch_events(truncate_log=True)
            torch.cuda.synchronize()
            start = time.perf_counter()
            outputs = engine.generate(prompts, sampling, use_tqdm=False)
            torch.cuda.synchronize()
            wall = time.perf_counter() - start
            counts, successful = collect_events(dispatch_log)
            trial_log = args.output.with_suffix(f".b{batch}.r{repeat}.dispatch.jsonl")
            trial_log.write_bytes(dispatch_log.read_bytes())
            tokens = [list(o.outputs[0].token_ids) for o in outputs]
            lengths = [len(o.prompt_token_ids) for o in outputs]
            if len(outputs) != batch or lengths != [args.prompt_tokens] * batch:
                raise RuntimeError("unexpected request count or prompt lengths")
            total = sum(map(len, tokens))
            rows.append({
                "batch": batch, "repeat": repeat, "wall_s": wall,
                "gen_tokens": total, "tokens_per_s": total / wall,
                "prompt_tokens": lengths, "prompt_hash": prompt_hash,
                "output_token_ids": tokens, "dispatch_events": counts,
                "successful_dispatch_events": successful, "dispatch_log": str(trial_log),
            })
    payload = {
        "schema_version": 2, "kind": "fixed_path_e2e",
        "model": args.model, "path": args.path, "um": args.um,
        "prompt_tokens": args.prompt_tokens, "max_tokens": args.max_tokens,
        "max_model_len": args.max_model_len, "seed": 0,
        "enable_prefix_caching": False,
        "environment": {"torch": torch.__version__, "vllm": vllm_version,
                        "device": torch.cuda.get_device_name(0)},
        "launch": {"np": os.getenv("MXFA_M1_NP"), "chunk_len": os.getenv("MXFA_M1_CHUNK_LEN")},
        "measurement": "e2e_wall_with_dispatch_logging",
        "registration": registration, "runs": rows,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} measurements: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
