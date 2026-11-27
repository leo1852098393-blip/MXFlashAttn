"""The traffic model of the decode, against every measurement we have.

The decode of one group reads the K and the V of its KV head.  With GQA, the
query heads of a KV head are separate groups, so the same K and V are read
once per query head: the traffic from the L2 to the SMs is the GQA factor
times the size of the KV cache, and the traffic from DRAM is the size of the
KV cache itself.

That gives two models of the time of a decode, and the measurements decide
between them:

* the **DRAM model** - the time is the compulsory traffic over the DRAM
  bandwidth, and the redundant reads are served by the L2 for free;
* the **L2 model** - the redundant reads are what costs, and the DRAM is
  only the compulsory part.

The two models make different predictions for the shapes, and the direction
of the next kernel follows from which one fits: if the L2 traffic is what
costs, then a kernel that shares the K and the V tiles across the query
heads of one KV head would divide that traffic by the GQA factor.

This model needs no device.  It reads the sweeps that were measured with the
faithful instrument and it regresses the measured time on the traffic of the
shape.

usage:
    python decode_traffic_model.py --sweep route_table_d128.json \
        --sweep route_table_b1_full.json --output traffic_model.json
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def _median(samples):
    return statistics.median(samples)


def load_cases(paths):
    """The measured cases, with the traffic of each shape.

    A case that appears in two sweeps is taken from the later one, which is
    the unified run of the single request shape.
    """
    cases = {}
    for path in paths:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        for case in payload.get("cases", []):
            key = (
                int(case["batch"]),
                int(case["seqlen"]),
                int(case["gq"]),
                int(case["head_dim"]),
            )
            cases[key] = case
    return cases


def shape_traffic(case) -> dict:
    """The traffic of one shape, in bytes.

    ``dram`` is the compulsory traffic: every key of every KV head is read
    once, for K and for V.  ``l2`` is the traffic from the L2 to the SMs: the
    query heads of a KV head are separate groups, so each of them reads the
    K and the V of that KV head.
    """
    batch = int(case["batch"])
    keys = int(case["seqlen"])
    gqa = int(case["gq"])
    kv_heads = int(case.get("kv_heads", 8))
    head_dim = int(case["head_dim"])
    element = 2  # fp16
    dram = batch * kv_heads * keys * head_dim * 2 * element
    return {
        "batch": batch,
        "seqlen": keys,
        "gqa": gqa,
        "head_dim": head_dim,
        "kv_heads": kv_heads,
        "dram_bytes": dram,
        "l2_bytes": dram * gqa,
        "groups": batch * kv_heads * gqa,
    }


def measured_time(case) -> tuple[float, str, float]:
    """The measured time of the best arm, the arm and the vendor's time."""
    timing = case.get("timing_samples_ms", {})
    if "vendor" not in timing:
        raise ValueError("the case has no vendor arm")
    vendor = _median(timing["vendor"])
    arms = {
        label: _median(samples)
        for label, samples in timing.items()
        if label != "vendor" and samples
    }
    label, value = min(arms.items(), key=lambda item: item[1])
    return value * 1000.0, label, vendor * 1000.0


def fit_linear_traffic(rows, key, time_key="measured_us") -> dict:
    """A least squares fit of a time on one traffic term.

    The fit is a line in the traffic, so the slope is the inverse of the
    bandwidth and the intercept is the fixed cost.
    """
    n = len(rows)
    xs = [row[key] / 1e9 for row in rows]  # gigabytes
    ys = [row[time_key] / 1000.0 for row in rows]  # milliseconds
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    sxx = sum((x - mean_x) ** 2 for x in xs)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    if sxx <= 0.0:
        raise ValueError("no spread in the traffic")
    slope = sxy / sxx
    intercept = mean_y - slope * mean_x
    residuals = [y - (intercept + slope * x) for x, y in zip(xs, ys)]
    ss_res = sum(r * r for r in residuals)
    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    return {
        "slope_ms_per_gb": slope,
        "intercept_ms": intercept,
        "bandwidth_gb_s": (1000.0 / slope) if slope > 0 else None,
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else None,
        "max_abs_residual_ms": max(abs(r) for r in residuals),
        "residual_rms_ms": (sum(r * r for r in residuals) / n) ** 0.5,
    }


def fit_by_batch(rows, key="dram_bytes") -> list[dict]:
    """The fit of every batch series, one series per GQA factor.

    A single fit over every shape hides the structure, because the large
    shapes carry the variance.  Inside one batch the traffic of the KV cache
    is the only thing that changes with the KV length, so the intercept of
    the series is the fixed cost of that shape and the slope is the
    bandwidth.

    The same fit is made for the vendor, because a fixed cost that the
    vendor pays as well is a property of the shape and not of this
    implementation.
    """
    series: dict[tuple, list[dict]] = {}
    for row in rows:
        series.setdefault((row["batch"], row["gqa"]), []).append(row)
    out = []
    for (batch, gqa), group in sorted(series.items()):
        if len(group) < 3:
            continue
        fit = fit_linear_traffic(group, key)
        vendor_fit = fit_linear_traffic(group, "dram_bytes", "vendor_us")
        out.append(
            {
                "batch": batch,
                "gqa": gqa,
                "keys": [row["seqlen"] for row in sorted(
                    group, key=lambda r: r["seqlen"]
                )],
                "fixed_cost_us": round(fit["intercept_ms"] * 1000.0, 2),
                "bandwidth_gb_s": round(fit["bandwidth_gb_s"], 1),
                "r2": round(fit["r2"], 5),
                "residual_rms_us": round(fit["residual_rms_ms"] * 1000.0, 2),
                "vendor_fixed_cost_us": round(
                    vendor_fit["intercept_ms"] * 1000.0, 2
                ),
                "vendor_bandwidth_gb_s": round(
                    vendor_fit["bandwidth_gb_s"], 1
                ),
                "vendor_r2": round(vendor_fit["r2"], 5),
            }
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--gqa", type=int, default=None,
                        help="only the shapes of this GQA factor")
    args = parser.parse_args()

    cases = load_cases(args.sweep)
    rows = []
    for case in cases.values():
        traffic = shape_traffic(case)
        measured, arm, vendor = measured_time(case)
        traffic["measured_us"] = measured
        traffic["vendor_us"] = vendor
        traffic["arm"] = arm
        rows.append(traffic)
    if args.gqa is not None:
        rows = [row for row in rows if row["gqa"] == args.gqa]

    dram = fit_linear_traffic(rows, "dram_bytes")
    l2 = fit_linear_traffic(rows, "l2_bytes")
    per_batch = fit_by_batch(rows)

    payload = {
        "schema_version": 1,
        "kind": "c500_decode_traffic_model",
        "instrument": "regression on the sweeps of the faithful instrument, "
                      "no device involved",
        "shapes": len(rows),
        "dram_model": dram,
        "l2_model": l2,
        "per_batch": per_batch,
        "rows": [
            {
                "batch": row["batch"],
                "seqlen": row["seqlen"],
                "gqa": row["gqa"],
                "measured_us": round(row["measured_us"], 2),
                "vendor_us": round(row["vendor_us"], 2),
                "dram_bytes": row["dram_bytes"],
                "l2_bytes": row["l2_bytes"],
                "arm": row["arm"],
            }
            for row in sorted(
                rows, key=lambda r: (r["gqa"], r["batch"], r["seqlen"])
            )
        ],
    }
    print("shapes: %d" % len(rows))
    print("DRAM model: %.0f GB/s, fixed %.1f us, R2 %.5f, rms %.1f us"
          % (dram["bandwidth_gb_s"], dram["intercept_ms"] * 1000.0,
             dram["r2"], dram["residual_rms_ms"] * 1000.0))
    print("L2   model: %.0f GB/s, fixed %.1f us, R2 %.5f, rms %.1f us"
          % (l2["bandwidth_gb_s"], l2["intercept_ms"] * 1000.0,
             l2["r2"], l2["residual_rms_ms"] * 1000.0))
    verdict = (
        "the compulsory traffic explains the time, the redundant traffic does "
        "not: the decode is DRAM bound and a kernel that shares the K and the "
        "V across the query heads would not pay"
        if dram["r2"] > l2["r2"]
        else "the redundant traffic explains the time better: a kernel that "
             "shares the K and the V across the query heads would pay"
    )
    print("verdict: %s" % verdict)
    print()
    print("%6s %4s %12s %12s %10s %8s %12s %12s"
          % ("batch", "gqa", "fixed us", "GB/s", "rms us", "R2",
             "vendor fix", "vendor GB/s"))
    for entry in per_batch:
        print("%6d %4d %12.1f %12.0f %10.1f %8.5f %12.1f %12.0f"
              % (entry["batch"], entry["gqa"], entry["fixed_cost_us"],
                 entry["bandwidth_gb_s"], entry["residual_rms_us"],
                 entry["r2"], entry["vendor_fixed_cost_us"],
                 entry["vendor_bandwidth_gb_s"]))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        print("WROTE", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
