"""The control of the session 23 sweep: the v16 build against the v17 build.

The v16 build and the v17 build share the decode kernel and differ in the
merge: the merge of v7 cannot take more than sixty four splits and the merge
of v8 can.  Every count the two builds share therefore has to give the same
answer, and the control says whether it does.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def median(samples):
    return statistics.median(samples)


def main() -> None:
    v16 = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    v17 = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    index = {}
    for case in v16["cases"]:
        index[(case["gq"], case["batch"], case["seqlen"])] = case
    worst = None
    rows = 0
    for case in v17["cases"]:
        key = (case["gq"], case["batch"], case["seqlen"])
        other = index.get(key)
        if other is None:
            continue
        v16_vendor = median(other["timing_samples_ms"]["vendor"])
        v17_vendor = median(case["timing_samples_ms"]["vendor"])
        for label, samples in case["timing_samples_ms"].items():
            if not label.startswith("mma_s"):
                continue
            count = label[len("mma_s"):].split("_")[0]
            peer = "mma_s%s_v7b8" % count
            peer_samples = other["timing_samples_ms"].get(peer)
            if not peer_samples:
                continue
            rows += 1
            v16_ms = median(peer_samples)
            v17_ms = median(samples)
            gap = (v17_ms - v16_ms) / v16_ms * 100.0
            if worst is None or abs(gap) > abs(worst[0]):
                worst = (gap, key, label, v16_ms, v17_ms)
    print("shared arms compared: %d" % rows)
    if worst:
        print(
            "the largest gap: %+.2f%% at %s %s  (v16 %.4f ms, v17 %.4f ms)"
            % (worst[0], worst[1], worst[2], worst[3], worst[4])
        )
    # the vendor baseline of the two runs, which is the other half of the
    # control: the same instrument, the same card, minutes apart
    print()
    print("%5s %8s %10s %12s %12s" % ("gqa", "kv", "vendor", "v16 arm", "v17 arm"))
    for case in sorted(v17["cases"], key=lambda c: (c["gq"], c["seqlen"])):
        key = (case["gq"], case["batch"], case["seqlen"])
        other = index.get(key)
        if other is None:
            continue
        a = median(other["timing_samples_ms"]["vendor"])
        b = median(case["timing_samples_ms"]["vendor"])
        # the count that wins at this length in the v17 run, and its peer
        best = None
        for label, samples in case["timing_samples_ms"].items():
            if not label.startswith("mma_s"):
                continue
            if best is None or median(samples) < best[1]:
                best = (label, median(samples))
        if best is None:
            continue
        count = best[0][len("mma_s"):].split("_")[0]
        peer_samples = other["timing_samples_ms"].get("mma_s%s_v7b8" % count)
        peer = median(peer_samples) if peer_samples else None
        print(
            "%5d %8d %+9.2f%% %12s %12s"
            % (
                case["gq"],
                case["seqlen"],
                (b - a) / a * 100.0,
                "%.4f ms" % peer if peer else "-",
                "%.4f ms" % best[1],
            )
        )


if __name__ == "__main__":
    main()
