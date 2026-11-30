"""The weight GEMV of one step, per matrix.

The trace tells which shape every call uses, and the order inside a step is
fixed by the model, so the shape of a call and the matrix it reads can be
paired.  The head and the fused gate and up projection share one template, so
the head is separated by its position: it is the first call of a step.

The cycle length and the matrix sizes below are the ones of this campaign:
Qwen3-4B, thirty six layers, and the trace of the server.  They are the
campaign's facts and not the general rule, and a different model needs its
own numbers.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict

PERIOD = 145


def tag(name):
    if "b16gemvt_kernel<" in name:
        return "gemvt<" + name.split("b16gemvt_kernel<", 1)[1].split(",", 1)[0] + ">"
    if "b16gemvt_wave_kernel<" in name:
        return "gemvtwave<" + name.split("b16gemvt_wave_kernel<", 1)[1].split(",", 1)[0] + ">"
    return name[:40]


# the order of the four projections of a layer, and the bytes each one moves
LAYER_ORDER = [
    ("qkv", 2560 * 6144 * 2),
    ("o_proj", 4096 * 2560 * 2),
    ("gate_up", 2560 * 19456 * 2),
    ("down", 9728 * 2560 * 2),
]
HEAD_BYTES = 2560 * 151936 * 2
LAYERS = 36


def main():
    path = sys.argv[1]
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    events = payload["traceEvents"] if isinstance(payload, dict) else payload
    kernels = sorted((e for e in events if e.get("cat") == "kernel"),
                     key=lambda e: e["ts"])
    gemv = [e for e in kernels if "gemvt" in e["name"]]
    tags = [tag(e["name"]) for e in gemv]

    cycles = [list(range(i, i + PERIOD)) for i in range(0, len(gemv) - PERIOD + 1, PERIOD)]
    head = [cycles[0][0]]
    pattern = [tags[i] for i in cycles[0]]
    full = [c for c in cycles if [tags[i] for i in c] == pattern]
    print("cycles %d, the head is at the position 0 of the cycle" % len(full))

    # the head: the calls at the position 0 of every cycle
    head_calls = [gemv[c[0]] for c in full]
    head_dur = sorted(e["dur"] for e in head_calls)
    print("head: %d calls, median %.2f us, min %.2f, max %.2f, total %.3f ms"
          % (len(head_dur), statistics.median(head_dur), head_dur[0], head_dur[-1],
             sum(head_dur) / 1000.0))

    # the layers: the positions 1 to 144 of every cycle
    layer_calls = defaultdict(list)
    for c in full:
        for pos in range(1, PERIOD):
            layer_calls[pattern[pos]].append(gemv[c[pos]]["dur"])
    print()
    print("=== the four projections of a layer")
    order = []
    for pos in range(1, 5):
        shape = pattern[pos]
        order.append((shape, LAYER_ORDER[pos - 1][0], LAYER_ORDER[pos - 1][1]))
    total_us = 0.0
    total_bytes = 0
    for shape, name, nbytes in order:
        values = sorted(layer_calls[shape])
        med = statistics.median(values)
        per_step_bytes = nbytes * LAYERS
        per_step_us = med * LAYERS
        total_us += per_step_us
        total_bytes += per_step_bytes
        print("  %-8s %-14s %7.2f us x %d layers = %8.1f us   %8.3f GB/step   "
              "%7.1f GB/s"
              % (name, shape, med, LAYERS, per_step_us, per_step_bytes / 1e9,
                 per_step_bytes / (per_step_us / 1e6) / 1e9))
    head_med = statistics.median(head_dur)
    print("  %-8s %-14s %7.2f us x 1        = %8.1f us   %8.3f GB/step   %7.1f GB/s"
          % ("lm_head", "gemvt<128>", head_med, head_med, HEAD_BYTES / 1e9,
             HEAD_BYTES / (head_med / 1e6) / 1e9))
    total_us += head_med
    total_bytes += HEAD_BYTES
    print()
    print("the step: %.1f us, %.3f GB, %.1f GB/s"
          % (total_us, total_bytes / 1e9, total_bytes / (total_us / 1e6) / 1e9))

    # the shape totals, to check that every call is accounted for
    print()
    print("=== every call, by shape")
    agg = defaultdict(lambda: [0, 0.0])
    for e in gemv:
        slot = agg[tag(e["name"])]
        slot[0] += 1
        slot[1] += e["dur"]
    for name, (calls, total) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
        print("  %-14s %5d calls %9.3f ms %8.2f us each" % (name, calls, total / 1000.0,
                                                           total / calls))


if __name__ == "__main__":
    main()
