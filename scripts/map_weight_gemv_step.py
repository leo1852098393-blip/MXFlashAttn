"""The weight GEMV of a whole decode step, the way the model runs it.

The micro benchmark of the weights measured one matrix at a time and added the
times up.  That is not the step: the model fuses the projections, so a step is
145 GEMV calls and not 253, and the calls run back to back inside the graph of
a decode step, so the launch of one call overlaps the tail of the previous
one.  The micro benchmark put a launch latency in every measurement window and
counted every matrix separately, and that is why it said 14.5 ms per step
while the trace of the running server said 5.7 ms.

This script measures the step directly:

  * the step as the model runs it: 36 layers of four fused GEMV calls and one
    lm_head, in order, inside one graph;
  * the step as the micro benchmark modelled it: every matrix on its own,
    which is 253 calls;
  * a pure read of the same bytes in the same structure, as the roofline;
  * an empty call, as the fixed cost of the measurement window itself.

The last two are what make the other two readable: the difference between the
step and its read is the gap of the GEMV, and the difference between the step
and the empty call is the part of the window that is not the work.

It also measures the window twice: once with the graph alone in it, and once
with the graph replayed many times back to back.  The second window is the
steady state of a server that never stops decoding, and it is the number that
belongs in a ceiling.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch


def load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def step_matrices(config: dict, fused: bool) -> list[tuple[str, int, int]]:
    """The matrices of one decode step, in the order the model reads them.

    Each entry is (name, rows, cols).  The order is the order of the decoder:
    the projections of a layer, then the feed forward of the layer, then the
    next layer, and the head at the very end.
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

    rows: list[tuple[str, int, int]] = []
    for layer in range(layers):
        if fused:
            rows.append(("layer%d.qkv_proj" % layer, hidden, q_out + 2 * kv_out))
            rows.append(("layer%d.o_proj" % layer, q_out, hidden))
            rows.append(("layer%d.gate_up_proj" % layer, hidden, 2 * inter))
            rows.append(("layer%d.down_proj" % layer, inter, hidden))
        else:
            rows.append(("layer%d.q_proj" % layer, hidden, q_out))
            rows.append(("layer%d.k_proj" % layer, hidden, kv_out))
            rows.append(("layer%d.v_proj" % layer, hidden, kv_out))
            rows.append(("layer%d.o_proj" % layer, q_out, hidden))
            rows.append(("layer%d.gate_proj" % layer, hidden, inter))
            rows.append(("layer%d.up_proj" % layer, hidden, inter))
            rows.append(("layer%d.down_proj" % layer, inter, hidden))
    rows.append(("lm_head", hidden, vocab))
    return rows


def capture(fn):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()
    return graph


def make_reader(flush_buffer):
    def flush():
        with torch.no_grad():
            flush_buffer.sum()
        torch.cuda.synchronize()
    return flush


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path("/mnt/moark-models/Qwen3-4B/config.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--replays", type=int, default=8)
    parser.add_argument("--flush-mb", type=int, default=256)
    args = parser.parse_args()

    config = load_config(args.config)
    flush_buffer = torch.empty(
        (args.flush_mb * 1024 * 1024) // 4, dtype=torch.float32, device="cuda")
    flush_buffer.zero_()
    torch.cuda.synchronize()
    flush = make_reader(flush_buffer)

    def isolated(graph):
        """One replay in its own window, with the cache flushed before it."""
        samples = []
        for _ in range(args.rounds):
            flush()
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            stop.record()
            torch.cuda.synchronize()
            samples.append(float(start.elapsed_time(stop)))
        return statistics.median(samples), samples

    def steady(graph):
        """Many replays back to back in one window: the state of a server."""
        graph.replay()
        torch.cuda.synchronize()
        samples = []
        for _ in range(args.rounds):
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(args.replays):
                graph.replay()
            stop.record()
            torch.cuda.synchronize()
            samples.append(float(start.elapsed_time(stop)) / args.replays)
        return statistics.median(samples), samples

    # the fixed cost of the window itself
    tiny = torch.zeros(1, device="cuda", dtype=torch.bfloat16)
    empty_graph = capture(lambda: tiny.add_(1.0))
    empty_isolated, empty_isolated_samples = isolated(empty_graph)
    empty_steady, empty_steady_samples = steady(empty_graph)

    results = []
    for label, fused in (("fused", True), ("unfused", False)):
        matrices = step_matrices(config, fused)
        weights = []
        vectors = []
        total_bytes = 0
        for name, r, c in matrices:
            w = torch.randn((r, c), device="cuda", dtype=torch.bfloat16)
            v = torch.randn((1, r), device="cuda", dtype=torch.bfloat16)
            weights.append(w)
            vectors.append(v)
            total_bytes += r * c * 2
        outs = [torch.empty((1, c), device="cuda", dtype=torch.bfloat16)
                for _, _, c in matrices]

        def gemv_step():
            for index, (w, v, o) in enumerate(zip(weights, vectors, outs)):
                torch.mm(v, w, out=o)

        def read_step():
            with torch.no_grad():
                for w in weights:
                    w.sum(dtype=torch.float32)

        gemv_graph = capture(gemv_step)
        read_graph = capture(read_step)

        gemv_isolated, gemv_isolated_samples = isolated(gemv_graph)
        gemv_steady, gemv_steady_samples = steady(gemv_graph)
        read_isolated, read_isolated_samples = isolated(read_graph)
        read_steady, read_steady_samples = steady(read_graph)

        entry = {
            "layout": label,
            "calls": len(matrices),
            "bytes_per_step": total_bytes,
            "gemv_isolated_ms": gemv_isolated,
            "gemv_steady_ms": gemv_steady,
            "read_isolated_ms": read_isolated,
            "read_steady_ms": read_steady,
            "gemv_isolated_gbs": total_bytes / (gemv_isolated / 1000.0) / 1e9,
            "gemv_steady_gbs": total_bytes / (gemv_steady / 1000.0) / 1e9,
            "read_isolated_gbs": total_bytes / (read_isolated / 1000.0) / 1e9,
            "read_steady_gbs": total_bytes / (read_steady / 1000.0) / 1e9,
            "window_overhead_isolated_ms": empty_isolated,
            "window_overhead_steady_ms": empty_steady,
            "gemv_isolated_samples": gemv_isolated_samples,
            "gemv_steady_samples": gemv_steady_samples,
            "read_isolated_samples": read_isolated_samples,
            "read_steady_samples": read_steady_samples,
        }
        results.append(entry)
        print("%-8s %4d calls  %7.3f GB/step" % (label, len(matrices),
                                                 total_bytes / 1e9))
        print("   gemv isolated %8.3f ms  %7.1f GB/s   (window %6.3f ms)"
              % (gemv_isolated, entry["gemv_isolated_gbs"], empty_isolated))
        print("   gemv steady   %8.3f ms  %7.1f GB/s   (window %6.3f ms)"
              % (gemv_steady, entry["gemv_steady_gbs"], empty_steady))
        print("   read isolated %8.3f ms  %7.1f GB/s"
              % (read_isolated, entry["read_isolated_gbs"]))
        print("   read steady   %8.3f ms  %7.1f GB/s"
              % (read_steady, entry["read_steady_gbs"]))
        print("   gap to the read, steady: %+.3f ms"
              % (gemv_steady - read_steady), flush=True)

        del weights, vectors, outs, gemv_graph, read_graph
        torch.cuda.empty_cache()

    payload = {
        "kind": "mxfa_gemv_step_map",
        "config": str(args.config),
        "rounds": args.rounds,
        "replays": args.replays,
        "window_overhead": {
            "isolated_ms": empty_isolated,
            "steady_ms": empty_steady,
            "isolated_samples": empty_isolated_samples,
            "steady_samples": empty_steady_samples,
        },
        "layouts": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("wrote %s" % args.output)


if __name__ == "__main__":
    main()
