"""The byte axis of the weight GEMV: what eight or four bit weights would cost.

Section 4.29 measured the weight GEMV of a decode step:  145 calls, 8.045 GB
of bfloat16 weights, 5.729 ms, 1404 GB/s, which is 87.4 per cent of the read
peak of the card.  It also said that the only way past that line is to move
fewer bytes, and it priced the move in the abstract:  eight bit weights would
be 4.02 GB and would save about 2.7 ms of a step.

That price was arithmetic, not a measurement.  **This script measures it.**

The structure of the step is the structure of the model:  36 layers of four
fused projections and one head, 145 calls, in order.  Every arm is the same
step in a different format, and every arm has a read of its own bytes beside
it, because the difference between the two is the price of the format and the
difference between the arms is the byte count.

  bf16_gemv      the step as the model runs it today
  bf16_read      the same bytes, read and reduced, and nothing else
  bf16_read_half the same read at the byte count of an eight bit step, in the
                 same format:  this is the control that says whether a fall in
                 the rate is the format or the instrument
  int8_gemv      the same step with eight bit weights and eight bit
                 activations, if the stack has an eight bit product at all
  int8_read      the same bytes of eight bit weights, read and reduced
  int4_read      the same step with four bit weights packed two to a byte,
                 read and reduced:  the floor under a W4A16 kernel that unpacks
                 in the registers

Two numbers decide the question:

  * the rate of an eight bit GEMV against the rate of a bfloat16 GEMV on the
    same card and the same instrument.  A rate that holds means the byte axis
    is open, and the size of the step says how wide;
  * the rate of the eight bit read against the rate of the bfloat16 read at
    the same byte count.  A read that falls with the format is a warning that
    the instrument, and not the format, is what the arm is measuring.

The four bit arm is a read and not a product on purpose:  the card has no four
bit matrix instruction, so a four bit weight has to be unpacked in the
registers of a kernel of our own, and the read is the floor under it.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch


def load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def step_matrices(config: dict) -> list[tuple[str, int, int]]:
    """The matrices of one decode step, in the order the model reads them."""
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
        rows.append(("layer%d.qkv_proj" % layer, hidden, q_out + 2 * kv_out))
        rows.append(("layer%d.o_proj" % layer, q_out, hidden))
        rows.append(("layer%d.gate_up_proj" % layer, hidden, 2 * inter))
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
    parser.add_argument("--step-ms", type=float, default=9.33,
                        help="the measured cost of a decode step today")
    parser.add_argument("--gemv-ms", type=float, default=5.729,
                        help="the measured cost of its weight GEMV today")
    args = parser.parse_args()

    config = load_config(args.config)
    matrices = step_matrices(config)
    # the row counts to try when the activation has to be padded:  the eight
    # bit product of this stack refuses a single row, and it wants more than
    # sixteen, so the shapes are tried in order
    PADS = (16, 17, 32, 64)
    flush_buffer = torch.empty(
        (args.flush_mb * 1024 * 1024) // 4, dtype=torch.float32, device="cuda")
    flush_buffer.zero_()
    torch.cuda.synchronize()
    flush = make_reader(flush_buffer)

    def isolated(graph):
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
        """Many replays back to back in one window:  the state of a server."""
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

    tiny = torch.zeros(1, device="cuda", dtype=torch.bfloat16)
    empty_graph = capture(lambda: tiny.add_(1.0))
    empty_isolated, _ = isolated(empty_graph)
    empty_steady, _ = steady(empty_graph)

    results = []

    def report(label, dtype, bytes_per_element, total_bytes, gemv_ms,
               read_ms, note=""):
        entry = {
            "arm": label,
            "dtype": dtype,
            "bytes_per_element": bytes_per_element,
            "calls": len(matrices),
            "bytes_per_step": total_bytes,
            "gemv_steady_ms": gemv_ms,
            "read_steady_ms": read_ms,
            "gemv_steady_gbs": (total_bytes / (gemv_ms / 1000.0) / 1e9
                                if gemv_ms else None),
            "read_steady_gbs": (total_bytes / (read_ms / 1000.0) / 1e9
                                if read_ms else None),
            "window_overhead_steady_ms": empty_steady,
            "note": note,
        }
        # the step if the weight GEMV of this byte count ran at this rate
        for rate_key, time_key in (("gemv", "gemv"), ("read", "read")):
            rate = entry["%s_steady_gbs" % rate_key]
            if rate:
                gemv_new = total_bytes / rate / 1000.0
                entry["step_if_%s_rate_ms" % time_key] = (
                    args.step_ms - args.gemv_ms + gemv_new)
                entry["tok_per_s_if_%s_rate" % time_key] = (
                    1000.0 / entry["step_if_%s_rate_ms" % time_key])
        results.append(entry)
        print("%-16s %-7s %7.3f GB/step" % (label, dtype, total_bytes / 1e9))
        if gemv_ms:
            print("   gemv steady %8.3f ms  %7.1f GB/s" % (gemv_ms, entry["gemv_steady_gbs"]))
        if read_ms:
            print("   read steady %8.3f ms  %7.1f GB/s" % (read_ms, entry["read_steady_gbs"]))
        for key in ("step_if_gemv_rate_ms", "step_if_read_rate_ms"):
            if key in entry:
                print("   %-28s %8.3f ms  %6.1f tok/s"
                      % (key.replace("_ms", ""), entry[key],
                         entry["tok_per_s_if_%s_rate" % ("gemv" if "gemv" in key else "read")]))
        if note:
            print("   note: %s" % note)
        print(flush=True)
        return entry

    def time_read(weights):
        def read_step():
            with torch.no_grad():
                for w in weights:
                    w.sum(dtype=torch.float32)
        graph = capture(read_step)
        value, _ = steady(graph)
        del graph
        torch.cuda.empty_cache()
        return value

    def time_gemv(run):
        graph = capture(run)
        value, _ = steady(graph)
        del graph
        torch.cuda.empty_cache()
        return value

    # ---- the step as it runs today -------------------------------------
    def build_bf16(pad):
        weights = []
        vectors = []
        outs = []
        for name, r, c in matrices:
            weights.append(torch.randn((r, c), device="cuda", dtype=torch.bfloat16))
            vectors.append(torch.randn((pad, r), device="cuda", dtype=torch.bfloat16))
            outs.append(torch.empty((pad, c), device="cuda", dtype=torch.bfloat16))

        def run():
            for w, v, o in zip(weights, vectors, outs):
                torch.mm(v, w, out=o)

        return {"weights": weights, "vectors": vectors, "outs": outs, "run": run}

    weights = []
    vectors = []
    outs = []
    for name, r, c in matrices:
        weights.append(torch.randn((r, c), device="cuda", dtype=torch.bfloat16))
        vectors.append(torch.randn((1, r), device="cuda", dtype=torch.bfloat16))
        outs.append(torch.empty((1, c), device="cuda", dtype=torch.bfloat16))
    bf16_bytes = sum(r * c * 2 for _, r, c in matrices)

    def bf16_gemv():
        for w, v, o in zip(weights, vectors, outs):
            torch.mm(v, w, out=o)

    bf16_gemv_ms = time_gemv(bf16_gemv)
    bf16_read_ms = time_read(weights)
    report("bf16_gemv", "bf16", 2, bf16_bytes, bf16_gemv_ms, None,
           "the step as the model runs it")
    report("bf16_read", "bf16", 2, bf16_bytes, None, bf16_read_ms,
           "the same bytes, read and reduced")
    del weights, vectors, outs
    torch.cuda.empty_cache()

    # ---- the same step with the activation padded to sixteen rows -------
    # The eight bit product of this stack refuses a single row, so the only
    # way to use it at a batch of one is to pad the activation to sixteen
    # rows and read the first one.  The weight bytes do not change:  a
    # product reads its right hand side once and multiplies it by sixteen
    # rows of the left hand side.  The padded bfloat16 arm is the control,
    # because a comparison of a padded product with an unpadded one would be
    # a comparison of two different shapes.
    for pad in PADS:
        state = build_bf16(pad)
        ms = time_gemv(state["run"])
        report("bf16_gemv_pad%d" % pad, "bf16", 2, bf16_bytes, ms, None,
               "the control of the padded shape")
        del state
        torch.cuda.empty_cache()

    # ---- the same read at the byte count of an eight bit step -----------
    half_weights = []
    for name, r, c in matrices:
        half_weights.append(torch.randn((r, max(1, c // 2)), device="cuda",
                                         dtype=torch.bfloat16))
    half_bytes = sum(r * max(1, c // 2) * 2 for _, r, c in matrices)
    half_read_ms = time_read(half_weights)
    report("bf16_read_half", "bf16", 2, half_bytes, None, half_read_ms,
           "the control of the read at the byte count of an eight bit step")
    del half_weights
    torch.cuda.empty_cache()

    # ---- eight bit weights ----------------------------------------------
    int8_weights = []
    int8_vectors = []
    int8_outs = []
    for name, r, c in matrices:
        int8_weights.append(torch.randint(-127, 127, (r, c), device="cuda",
                                           dtype=torch.int8))
        int8_vectors.append(torch.randint(-127, 127, (1, r), device="cuda",
                                           dtype=torch.int8))
        int8_outs.append(torch.empty((1, c), device="cuda", dtype=torch.int32))
    int8_bytes = sum(r * c for _, r, c in matrices)

    int8_gemv_ms = None
    int8_note = ""
    if hasattr(torch, "_int_mm"):
        try:
            def int8_gemv():
                for w, v, o in zip(int8_weights, int8_vectors, int8_outs):
                    torch._int_mm(v, w, out=o)
            int8_gemv_ms = time_gemv(int8_gemv)
        except Exception as exc:  # the stack may not have an eight bit product
            int8_note = "torch._int_mm failed: %s: %s" % (
                type(exc).__name__, str(exc)[:200])
    else:
        int8_note = "torch._int_mm is not in this build"

    int8_read_ms = time_read(int8_weights)
    report("int8_gemv", "int8", 1, int8_bytes, int8_gemv_ms, None, int8_note)
    report("int8_read", "int8", 1, int8_bytes, None, int8_read_ms,
           "the same bytes of eight bit weights, read and reduced")
    del int8_weights, int8_vectors, int8_outs
    torch.cuda.empty_cache()

    # ---- the eight bit product with the activation padded --------------
    for pad in PADS:
        pad_weights = []
        pad_vectors = []
        pad_outs = []
        for name, r, c in matrices:
            pad_weights.append(torch.randint(-127, 127, (r, c), device="cuda",
                                             dtype=torch.int8))
            pad_vectors.append(torch.randint(-127, 127, (pad, r), device="cuda",
                                             dtype=torch.int8))
            pad_outs.append(torch.empty((pad, c), device="cuda", dtype=torch.int32))

        def int8_gemv_padded():
            for w, v, o in zip(pad_weights, pad_vectors, pad_outs):
                torch._int_mm(v, w, out=o)

        pad_ms = None
        pad_note = ""
        try:
            pad_ms = time_gemv(int8_gemv_padded)
        except Exception as exc:
            pad_note = "the padded eight bit product failed: %s: %s" % (
                type(exc).__name__, str(exc)[:200])
        report("int8_gemv_pad%d" % pad, "int8", 1, int8_bytes, pad_ms, None,
               pad_note or ("the eight bit product with the activation padded "
                            "to %d rows" % pad))
        del pad_weights, pad_vectors, pad_outs
        torch.cuda.empty_cache()

    # ---- four bit weights, packed two to a byte --------------------------
    int4_weights = []
    for name, r, c in matrices:
        int4_weights.append(torch.randint(0, 255, (r, c // 2), device="cuda",
                                           dtype=torch.uint8))
    int4_bytes = sum(r * (c // 2) for _, r, c in matrices)
    int4_read_ms = time_read(int4_weights)
    report("int4_read", "uint8", 0.5, int4_bytes, None, int4_read_ms,
           "the floor under a W4A16 kernel that unpacks in the registers")
    del int4_weights
    torch.cuda.empty_cache()

    payload = {
        "kind": "mxfa_gemv_byte_axis",
        "config": str(args.config),
        "rounds": args.rounds,
        "replays": args.replays,
        "torch_version": torch.__version__,
        "has_int_mm": hasattr(torch, "_int_mm"),
        "measured_step_ms": args.step_ms,
        "measured_gemv_ms": args.gemv_ms,
        "window_overhead": {"isolated_ms": empty_isolated,
                            "steady_ms": empty_steady},
        "arms": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("wrote %s" % args.output)


if __name__ == "__main__":
    main()
