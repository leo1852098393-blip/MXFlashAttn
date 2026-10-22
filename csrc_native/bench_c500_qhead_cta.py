"""Bounded C500 experiment for one-CTA-per-query-head decode."""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import random
import statistics
import time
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


def paged_reference(q, k, v, block_table, seq_lens, scale):
    batch, _, q_heads, head_dim = q.shape
    kv_heads = k.shape[2]
    ratio = q_heads // kv_heads
    outputs = []
    for b in range(batch):
        length = int(seq_lens[b].item())
        positions = torch.arange(length, device=q.device)
        physical = block_table[b, positions // k.shape[1]].long()
        offsets = positions % k.shape[1]
        key = k[physical, offsets].float()[:, torch.arange(q_heads, device=q.device) // ratio]
        value = v[physical, offsets].float()[:, torch.arange(q_heads, device=q.device) // ratio]
        logits = torch.einsum("hd,shd->hs", q[b, 0].float(), key) * scale
        probs = torch.softmax(logits, dim=-1)
        outputs.append(torch.einsum("hs,shd->hd", probs, value))
    return torch.stack(outputs).unsqueeze(1).to(q.dtype)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--seqlens", type=int, nargs="+", default=[128, 256, 512])
    parser.add_argument("--gqa", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--nparts", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--max-seconds", type=int, default=240)
    args = parser.parse_args()
    if min(*args.batches, *args.seqlens, *args.gqa, *args.nparts,
           args.iterations, args.rounds, args.max_seconds) <= 0:
        parser.error("all counts must be positive")
    if any(n not in (2, 4, 8) for n in args.gqa):
        parser.error("gqa ratios must be one of 2, 4, or 8")
    if any(n & (n - 1) or n > 64 for n in args.nparts):
        parser.error("nparts must be powers of two <= 64")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected one available C500")

    extension = load_extension()
    payload = {
        "schema_version": 1,
        "kind": "c500_qhead_cta_experiment",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "measurement": "randomized_interleaved_cuda_event_rounds",
        "settings": vars(args) | {"output": str(args.output)},
        "cases": [],
        "status": "running",
        "started_unix": time.time(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    randomizer = random.Random(20261023)

    for batch in args.batches:
        for seqlen in args.seqlens:
            for ratio in args.gqa:
                if time.monotonic() - started >= args.max_seconds:
                    payload["status"] = "time_budget_reached"
                    break
                page_size, head_dim, q_heads = 16, 128, 16
                kv_heads = q_heads // ratio
                page_count = batch * math.ceil(seqlen / page_size)
                torch.manual_seed(20261023 + 17 * batch + 3 * seqlen + ratio)
                q = torch.randn(batch, 1, q_heads, head_dim, device="cuda",
                                dtype=torch.float16) * 0.25
                k = torch.randn(page_count, page_size, kv_heads, head_dim,
                                device="cuda", dtype=torch.float16) * 0.25
                v = torch.randn_like(k)
                bt = torch.randperm(page_count, device="cuda", dtype=torch.int32)
                bt = bt.reshape(batch, -1)
                sl = torch.full((batch,), seqlen, device="cuda", dtype=torch.int32)
                scale = head_dim ** -0.5
                stream = torch.cuda.current_stream().cuda_stream
                reference = paged_reference(q, k, v, bt, sl, scale)

                def vendor():
                    return flash_attn_with_kvcache(
                        q=q, k_cache=k, v_cache=v, block_table=bt,
                        cache_seqlens=sl, softmax_scale=scale, causal=True,
                    )

                def grouped():
                    return extension.paged_decode(
                        q, k, v, bt, sl, scale, seqlen, stream, 11
                    )

                def qhead():
                    return extension.paged_decode(
                        q, k, v, bt, sl, scale, seqlen, stream, 12
                    )

                arms = {"vendor": vendor, "m1_grouped_direct": grouped,
                        "m1_qhead_direct": qhead}
                for np_value in args.nparts:
                    if np_value > seqlen:
                        continue
                    chunk = math.ceil(seqlen / np_value / 16) * 16
                    arms[f"m1_split_np{np_value}"] = (
                        lambda np_value=np_value, chunk=chunk:
                        extension.paged_decode_split(
                            q, k, v, bt, sl, scale, stream, np_value, chunk
                        )
                    )
                    arms[f"m1_qhead_split_np{np_value}"] = (
                        lambda np_value=np_value, chunk=chunk:
                        extension.paged_decode_split_qhead(
                            q, k, v, bt, sl, scale, stream, np_value, chunk
                        )
                    )

                quality = {}
                for name, run in arms.items():
                    output = run()
                    torch.cuda.synchronize()
                    error = (output.float() - reference.float()).abs()
                    quality[name] = {
                        "max_abs_error_vs_fp32": error.max().item(),
                        "mean_abs_error_vs_fp32": error.mean().item(),
                        "all_finite": bool(torch.isfinite(output).all().item()),
                    }
                    if not quality[name]["all_finite"] or quality[name]["max_abs_error_vs_fp32"] > 2e-2:
                        raise RuntimeError(
                            f"correctness failure B={batch} S={seqlen} GQA={ratio} "
                            f"arm={name} metrics={quality[name]}"
                        )
                    for _ in range(args.warmup):
                        run()
                torch.cuda.synchronize()
                samples = {name: [] for name in arms}
                for _ in range(args.rounds):
                    names = list(arms)
                    randomizer.shuffle(names)
                    for name in names:
                        start = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        start.record()
                        for _ in range(args.iterations):
                            arms[name]()
                        end.record()
                        end.synchronize()
                        samples[name].append(start.elapsed_time(end) / args.iterations)

                medians = {name: statistics.median(values)
                           for name, values in samples.items()}
                case = {
                    "batch": batch,
                    "seqlen": seqlen,
                    "q_heads": q_heads,
                    "kv_heads": kv_heads,
                    "gqa": ratio,
                    "dtype": "float16",
                    "physical_page_mapping": "random_permutation",
                    "cta_grid_y": {
                        "m1_grouped_direct": batch * kv_heads,
                        "m1_qhead_direct": batch * q_heads,
                        "m1_split_np4": batch * kv_heads * 4,
                        "m1_qhead_split_np4": batch * q_heads * 4,
                    },
                    "quality": quality,
                    "arms": {
                        name: {
                            "median_ms": medians[name],
                            "min_ms": min(values),
                            "max_ms": max(values),
                            "rounds_ms": values,
                            "speedup_vs_vendor": medians["vendor"] / medians[name],
                        }
                        for name, values in samples.items()
                    },
                }
                payload["cases"].append(case)
                payload["elapsed_seconds"] = time.monotonic() - started
                tmp = args.output.with_suffix(".tmp")
                tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                tmp.replace(args.output)
                print(
                    f"CASE B={batch} S={seqlen} GQA={ratio} "
                    f"vendor={medians['vendor']:.6f}ms "
                    f"grouped={medians['m1_grouped_direct']:.6f}ms "
                    f"qhead={medians['m1_qhead_direct']:.6f}ms",
                    flush=True,
                )
                del q, k, v, bt, sl, reference
                gc.collect()
                torch.cuda.empty_cache()
            if payload["status"] == "time_budget_reached":
                break
        if payload["status"] == "time_budget_reached":
            break
    if payload["status"] == "running":
        payload["status"] = "complete"
    payload["elapsed_seconds"] = time.monotonic() - started
    payload["finished_unix"] = time.time()
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"QHEAD_DONE status={payload['status']} cases={len(payload['cases'])}",
          flush=True)


if __name__ == "__main__":
    main()
