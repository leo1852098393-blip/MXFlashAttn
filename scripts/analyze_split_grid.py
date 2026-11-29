"""What the session 23 sweep says about the split count of the table.

The table takes one split count for a class, and the count that wins at one KV
length is not the count that wins at another one, so the table has to pick a
compromise.  This script prints, for every count, the improvement at every
swept KV length and the lifetime improvement of every request profile, so that
the compromise is a choice and not an accident.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

PROFILES = [(512, 256), (1024, 512), (2048, 512), (4096, 1024), (8128, 64)]


def median(samples):
    return statistics.median(samples)


def interpolate(points, x):
    if not points:
        raise ValueError("no points")
    if x <= points[0][0]:
        return points[0][1]
    if x >= points[-1][0]:
        return points[-1][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= x <= x1:
            if x1 == x0:
                return y1
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return points[-1][1]


def lifetime(vendor_series, arm_series, prompt_len, generate_tokens):
    vt = at = 0.0
    worst = None
    for kv in range(prompt_len + 1, prompt_len + generate_tokens + 1):
        v = interpolate(vendor_series, kv)
        a = interpolate(arm_series, kv)
        if v <= 0.0:
            continue
        vt += v
        at += a
        step = (v - a) / v * 100.0
        worst = step if worst is None else min(worst, step)
    if vt <= 0.0:
        return 0.0, 0.0
    return (vt - at) / vt * 100.0, (worst if worst is not None else 0.0)


def main() -> None:
    path = Path(sys.argv[1])
    payload = json.loads(path.read_text(encoding="utf-8"))
    cases = payload["cases"]

    by_gq = {}
    for case in cases:
        by_gq.setdefault(case["gq"], []).append(case)

    for gq in sorted(by_gq):
        group = sorted(by_gq[gq], key=lambda c: c["seqlen"])
        kv_lens = [c["seqlen"] for c in group]
        vendor_series = [
            (c["seqlen"], median(c["timing_samples_ms"]["vendor"])) for c in group
        ]
        counts = sorted(
            {
                int(label[len("mma_s"):].split("_")[0])
                for c in group
                for label in c["timing_samples_ms"]
                if label.startswith("mma_s")
            }
        )
        print("=" * 100)
        print("gqa %d   KV lengths %s" % (gq, kv_lens))
        header = "splits " + " ".join("%9d" % kv for kv in kv_lens)
        print(header)
        rows = []
        for count in counts:
            label = "mma_s%d_v17" % count
            points = []
            missing = False
            for c in group:
                samples = c["timing_samples_ms"].get(label)
                if not samples:
                    missing = True
                    break
                points.append((c["seqlen"], median(samples)))
            if missing:
                continue
            imp = [
                (v - a) / v * 100.0
                for (kv, a), (kv2, v) in zip(points, vendor_series)
            ]
            rows.append((count, imp, points))
            print("%6d " % count + " ".join("%+8.2f%%" % x for x in imp))
        print()
        print("%6s " % "lifetime (min over the profiles) / worst step")
        for count, imp, points in rows:
            scores = []
            for prompt_len, generate_tokens in PROFILES:
                lt, worst = lifetime(vendor_series, points, prompt_len, generate_tokens)
                scores.append(lt)
            print(
                "%6d  min=%+7.2f%%  worst=%+7.2f%%  [%s]"
                % (
                    count,
                    min(scores),
                    min(
                        lifetime(vendor_series, points, p, t)[1]
                        for p, t in PROFILES
                    ),
                    " ".join("%+6.2f" % s for s in scores),
                )
            )
        print()
        # the quality gate of the table: one bad arm puts the whole class to the
        # vendor
        bad = []
        for case in group:
            for label, report in (case.get("quality") or {}).items():
                if not label.startswith("mma_s"):
                    continue
                err = report.get("max_abs_err_vs_vendor")
                if err is None or err > 1e-3 or not bool(report.get("all_finite")):
                    bad.append((case["seqlen"], label, err, report.get("all_finite")))
        print("arms failing the 1e-3 quality gate: %d" % len(bad))
        for row in bad[:20]:
            print("   ", row)


if __name__ == "__main__":
    main()
