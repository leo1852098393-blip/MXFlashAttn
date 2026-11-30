"""Map the ceiling of the weight GEMV of a decode step.

The attention of this campaign is measured against the roofline of the KV
read.  The weights are the other half of the step and they were never
measured: the device budget of the campaign says that the weight GEMV is
about 60 per cent of the time of a token at a batch of one, and that is a
number about a kernel nobody here wrote.

This script maps it.  For every matrix of the model it measures

* the time of the GEMV that the model actually runs (the vendor's own
  kernel, called exactly the way the model calls it),
* the time of a pure read of the same bytes, as the control of the same
  bytes in the same session, because a comparison across two sessions is not
  a comparison,
* the bytes the matrix moves, from the architecture, so that the bandwidth
  of both is a number and not a feeling.

It also measures the batch law: the weights are read once per step, so the
traffic per token falls with the batch, and the question of the weight GEMV
is a question of small batches only.

The timing instrument is the one of the campaign: the call is captured into
a CUDA graph and replayed, the L2 is flushed before every measurement, and
the time is read from the device with events.  The host side launch latency
is not inside the window, because inside the window it differs per arm and
it can invert the comparison.

usage:
    python map_weight_gemv.py --output artifacts/gemv_map.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch


def load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def model_matrices(config: dict) -> list[tuple[str, int, int, int]]:
    """The matrices a decode step reads, with the count of each.

    Each entry is (name, rows, cols, count): a weight of shape
    [rows, cols] read `count` times in one decode step.  The count of a
    matrix of a layer is the number of layers.
    """
    hidden = int(config["hidden_size"])
    inter = int(config["intermediate_size"])
    layers = int(config["num_hidden_layers"])
    heads = int(config["num_attention_heads"])
    kv_heads = int(config["num_key_value_heads"])
    head_dim = int(config["head_dim"])
    vocab = int(config["vocab_size"])
    q_out = heads * head_dim
    kv_out = kv_heads * head_dim
    rows = [
        ("q_proj", hidden, q_out, layers),
        ("k_proj", hidden, kv_out, layers),
        ("v_proj", hidden, kv_out, layers),
        ("o_proj", q_out, hidden, layers),
        ("gate_proj", hidden, inter, layers),
        ("up_proj", hidden, inter, layers),
        ("down_proj", inter, hidden, layers),
        ("lm_head", hidden, vocab, 1),
    ]
    return rows


def capture(fn):
    """Capture one call of the operator into a CUDA graph."""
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path("/mnt/moark-models/Qwen3-4B/config.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--flush-mb", type=int, default=256)
    parser.add_argument("--batches", default="1,2,4,8,16,32")
    args = parser.parse_args()

    config = load_config(args.config)
    matrices = model_matrices(config)
    batches = [int(x) for x in args.batches.split(",") if x]

    flush_buffer = torch.empty(
        (args.flush_mb * 1024 * 1024) // 4, dtype=torch.float32, device="cuda")
    flush_buffer.zero_()
    torch.cuda.synchronize()

    def flush():
        with torch.no_grad():
            flush_buffer.sum()
        torch.cuda.synchronize()

    def timed(fn):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        stop.record()
        torch.cuda.synchronize()
        return float(start.elapsed_time(stop))

    def measure(fn):
        """The median of the graph replay, with the L2 flushed every round."""
        graph = capture(fn)
        samples = []
        for _ in range(args.rounds):
            flush()
            samples.append(timed(graph.replay))
        return statistics.median(samples), samples

    rows = []
    for name, r, c, count in matrices:
        weight = torch.randn((r, c), device="cuda", dtype=torch.bfloat16)
        vector = torch.randn((1, r), device="cuda", dtype=torch.bfloat16)
        out = torch.empty((1, c), device="cuda", dtype=torch.bfloat16)
        bytes_moved = r * c * 2

        def gemv():
            torch.mm(vector, weight, out=out)

        def read():
            with torch.no_grad():
                weight.sum(dtype=torch.float32)

        gemv_ms, gemv_samples = measure(gemv)
        read_ms, read_samples = measure(read)
        entry = {
            "name": name,
            "rows": r,
            "cols": c,
            "count_per_step": count,
            "bytes": bytes_moved,
            "gemv_ms": gemv_ms,
            "gemv_gbs": bytes_moved / (gemv_ms / 1000.0) / 1e9,
            "read_ms": read_ms,
            "read_gbs": bytes_moved / (read_ms / 1000.0) / 1e9,
            "gemv_samples": gemv_samples,
            "read_samples": read_samples,
        }
        rows.append(entry)
        print("%-11s %5d x %-6d x %2d  %8.1f MB  gemv %8.3f ms %7.1f GB/s   "
              "read %8.3f ms %7.1f GB/s  gap %4.1f%%"
              % (name, r, c, count, bytes_moved / 1e6, gemv_ms,
                 entry["gemv_gbs"], read_ms, entry["read_gbs"],
                 100.0 * (1.0 - entry["gemv_gbs"] / entry["read_gbs"])),
              flush=True)
        del weight, vector, out
        torch.cuda.empty_cache()

    # the batch law: the weights are read once per step, so the traffic per
    # token falls with the batch, and the question of the weight GEMV is a
    # question of small batches only.
    law = []
    for batch in batches:
        r, c = 9728, 2560  # the largest matrix of a layer: down_proj
        weight = torch.randn((r, c), device="cuda", dtype=torch.bfloat16)
        x = torch.randn((batch, r), device="cuda", dtype=torch.bfloat16)
        out = torch.empty((batch, c), device="cuda", dtype=torch.bfloat16)
        bytes_moved = r * c * 2

        def gemm():
            torch.mm(x, weight, out=out)

        ms, samples = measure(gemm)
        entry = {
            "batch": batch,
            "bytes": bytes_moved,
            "ms": ms,
            "gbs": bytes_moved / (ms / 1000.0) / 1e9,
            "ms_per_token": ms / batch,
            "gbs_per_token": bytes_moved / batch / (ms / 1000.0) / 1e9,
            "samples": samples,
        }
        law.append(entry)
        print("batch %-4d  %8.1f MB  %8.3f ms  %7.1f GB/s   per token %7.3f ms"
              % (batch, bytes_moved / 1e6, ms, entry["gbs"], entry["ms_per_token"]),
              flush=True)
        del weight, x, out
        torch.cuda.empty_cache()

    total_bytes = sum(row["bytes"] * row["count_per_step"] for row in rows)
    total_gemv_ms = sum(row["gemv_ms"] * row["count_per_step"] for row in rows)
    total_read_ms = sum(row["read_ms"] * row["count_per_step"] for row in rows)
    payload = {
        "kind": "mxfa_gemv_map",
        "config": str(args.config),
        "rounds": args.rounds,
        "matrices": rows,
        "batch_law": law,
        "totals": {
            "bytes_per_step": total_bytes,
            "gemv_ms_per_step": total_gemv_ms,
            "read_ms_per_step": total_read_ms,
            "gemv_gbs": total_bytes / (total_gemv_ms / 1000.0) / 1e9,
            "read_gbs": total_bytes / (total_read_ms / 1000.0) / 1e9,
            "headroom_ms": total_gemv_ms - total_read_ms,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("totals: %.3f GB per step, gemv %.3f ms (%.1f GB/s), read %.3f ms "
          "(%.1f GB/s), headroom %.3f ms"
          % (total_bytes / 1e9, total_gemv_ms, payload["totals"]["gemv_gbs"],
             total_read_ms, payload["totals"]["read_gbs"],
             payload["totals"]["headroom_ms"]))


if __name__ == "__main__":
    main()
