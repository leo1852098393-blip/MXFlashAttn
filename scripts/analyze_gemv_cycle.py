"""Which matrix is which GEMV call, and what does a whole step cost?

The first pass over the trace showed that the weight GEMV calls come in a cycle
of 145 calls and that the cycle repeats exactly.  This pass names the calls:
the order inside a cycle is fixed by the model, so the shape of the call and
the size of the matrix it reads can be paired, and the pair gives a bandwidth
per matrix instead of one aggregate number.

It also answers the question the micro benchmark could not: the wall clock of
one cycle, the device time inside it, and how much of the cycle the GPU
spends idle.  Those three separate "the kernels take this long" from "the step
takes this long".
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict


def load(path):
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload["traceEvents"] if isinstance(payload, dict) else payload


def tag(name):
    """A short name for a kernel, without the template argument list."""
    if "b16gemvt_kernel<" in name:
        return "gemvt<" + name.split("b16gemvt_kernel<", 1)[1].split(",", 1)[0] + ">"
    if "b16gemvt_wave_kernel<" in name:
        return "gemvtwave<" + name.split("b16gemvt_wave_kernel<", 1)[1].split(",", 1)[0] + ">"
    return name.split("(")[0][:60]


def main():
    path = sys.argv[1]
    events = load(path)
    kernels = [e for e in events if e.get("cat") == "kernel"]
    kernels.sort(key=lambda e: e["ts"])

    gemv = [e for e in kernels if "gemvt" in e["name"]]
    tags = [tag(e["name"]) for e in gemv]
    dur = [e["dur"] for e in gemv]

    # the cycle
    period = 145
    cycles = [list(range(i, i + period)) for i in range(0, len(gemv) - period + 1, period)]
    full = [c for c in cycles if [tags[i] for i in c] == [tags[i] for i in cycles[0]]]
    print("=== %s" % path)
    print("gemv calls %d, cycle length %d, full cycles %d, leftover %d"
          % (len(gemv), period, len(full), len(gemv) - period * len(full)))

    head = [tags[i] for i in full[0]]
    print("the cycle of the shapes (index: shape):")
    print("  " + " ".join("%d:%s" % (i, t) for i, t in enumerate(head)))

    # per shape inside one cycle: how long, and how many
    print()
    print("=== per shape inside a cycle (median over the cycles)")
    per_shape = defaultdict(list)
    shape_count = {}
    for c in full:
        counts = defaultdict(list)
        for i in c:
            counts[tags[i]].append(dur[i])
        for t, values in counts.items():
            per_shape[t].append(statistics.median(values))
            shape_count[t] = len(values)
    for t, values in sorted(per_shape.items(), key=lambda kv: -statistics.median(kv[1])):
        print("  %-22s %3d calls/cycle  median %8.2f us   min %8.2f  max %8.2f"
              % (t, shape_count[t], statistics.median(values),
                 min(values), max(values)))

    # the order of the shapes inside the cycle, with the duration of the first
    # cycle, so that the pairing of shape and matrix can be read off
    print()
    print("=== the first cycle, shape and duration, with the position of the shape")
    c = full[0]
    for pos, i in enumerate(c):
        print("  %3d  %-22s %8.2f us" % (pos, tags[i], dur[i]))

    # the wall clock of a cycle and the device time inside it
    print()
    print("=== the cost of one cycle")
    rows = []
    for c in full:
        start = gemv[c[0]]["ts"]
        end = gemv[c[-1]]["ts"] + gemv[c[-1]]["dur"]
        device = sum(dur[i] for i in c)
        rows.append((end - start, device, start, end))
    wall = sorted(r[0] for r in rows)
    dev = sorted(r[1] for r in rows)
    print("  wall clock of the cycle: median %.1f us, min %.1f, max %.1f"
          % (wall[len(wall) // 2], wall[0], wall[-1]))
    print("  device time of the cycle: median %.1f us, min %.1f, max %.1f"
          % (dev[len(dev) // 2], dev[0], dev[-1]))
    print("  the gap between the cycles: median %.1f us"
          % statistics.median([rows[i + 1][2] - rows[i][3] for i in range(len(rows) - 1)]))

    # all the device time of the trace inside the window of the cycles
    inside = 0.0
    span = (gemv[full[0][0]]["ts"], gemv[full[-1][-1]]["ts"] + gemv[full[-1][-1]]["dur"])
    for e in kernels:
        if span[0] <= e["ts"] <= span[1]:
            inside += e["dur"]
    print("  all the device time of the trace inside the cycles: %.1f ms"
          % (inside / 1000.0))
    print("  the wall clock of the cycles: %.1f ms"
          % ((span[1] - span[0]) / 1000.0))

    # the leftover call, if any
    if len(gemv) > period * len(full):
        left = gemv[period * len(full):]
        for e in left:
            print("  leftover call: %s  %.2f us  at %.0f"
                  % (tag(e["name"]), e["dur"], e["ts"]))

    # the attention inside the same cycles
    attn = [e for e in kernels if "mma_decode_kernel" in e["name"]
            or "flash_fwd_splitkv_kernel" in e["name"]]
    attn_total = sum(e["dur"] for e in attn)
    print("  attention kernels: %d calls, %.1f ms total" % (len(attn), attn_total / 1000.0))

    payload = {
        "kind": "mxfa_gemv_trace_cycle",
        "trace": path,
        "gemv_calls": len(gemv),
        "cycle_length": period,
        "full_cycles": len(full),
        "cycle_device_ms_median": dev[len(dev) // 2] / 1000.0,
        "cycle_wall_ms_median": wall[len(wall) // 2] / 1000.0,
        "per_shape_median_us": {t: statistics.median(v) for t, v in per_shape.items()},
        "cycle_order": head,
        "first_cycle": [
            {"pos": pos, "shape": tags[i], "dur_us": dur[i]} for pos, i in enumerate(full[0])
        ],
    }
    out = sys.argv[2] if len(sys.argv) > 2 else None
    if out:
        with open(out, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print("wrote %s" % out)


if __name__ == "__main__":
    main()
