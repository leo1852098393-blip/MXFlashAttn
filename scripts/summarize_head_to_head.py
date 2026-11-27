#!/usr/bin/env python3
"""Summarise the candidate against the vendor over every swept shape.

The dispatch profile decides per shape whether the self written kernel or the
vendor wins.  That decision is only as good as the evidence behind it, and the
evidence is the interleaved sweep: for every logical shape it holds the timing
samples of the candidate at every split count and of the vendor, measured in
the same process against the same tensors.

This script turns that sweep into the head to head table the project can
show: how many shapes the candidate wins, by how much, and with what error.
It reads the raw sweep, it does not re-measure anything.

    python scripts/summarize_head_to_head.py \
        --sweep artifacts/v16_ceiling_v6/v6_hd128_sweep.json \
        --sweep artifacts/v16_ceiling_v6/v6_hd64_sweep.json \
        --output docs/results/head_to_head_v6.json

The output is JSON with the per shape rows and the aggregates.  The exit code
is non zero when a shape has a non finite output or an error above the gate,
so the same command can guard a release.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

DEFAULT_ERROR_GATE = 1e-3


def load_cases(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") not in (None, "ok"):
        raise SystemExit(f"{path}: sweep status is {payload.get('status')!r}")
    return payload.get("cases", [])


def shape_key(case: dict) -> str:
    return "b{}_kv{}_gq{}_d{}_p{}".format(
        case["batch"], case["seqlen"], case["gq"], case["head_dim"], case["page_size"]
    )


def median_of(samples: list[float]) -> float:
    return statistics.median(samples)


def summarise(cases: list[dict], error_gate: float) -> list[dict]:
    rows = []
    for case in cases:
        timing = case.get("timing_samples_ms", {})
        quality = case.get("quality", {})
        if "vendor" not in timing:
            continue
        vendor_ms = median_of(timing["vendor"])
        best_label = None
        best_ms = None
        best_err = None
        best_finite = None
        for label, samples in timing.items():
            if label == "vendor" or not samples:
                continue
            value = median_of(samples)
            if best_ms is None or value < best_ms:
                best_ms = value
                best_label = label
                q = quality.get(label, {})
                best_err = q.get("max_abs_err_vs_vendor")
                best_finite = q.get("all_finite")
        if best_ms is None:
            continue
        improvement = (vendor_ms - best_ms) / vendor_ms * 100.0
        rows.append({
            "shape": shape_key(case),
            "batch": case["batch"],
            "seqlen": case["seqlen"],
            "gq": case["gq"],
            "head_dim": case["head_dim"],
            "kv_heads": case["kv_heads"],
            "page_size": case["page_size"],
            "best_split": best_label,
            "candidate_ms": best_ms,
            "vendor_ms": vendor_ms,
            "improvement_pct": improvement,
            "max_abs_err_vs_vendor": best_err,
            "all_finite": best_finite,
            "wins": improvement > 0.0,
            "passes_error_gate": (best_err is not None
                                  and best_err <= error_gate
                                  and bool(best_finite)),
        })
    rows.sort(key=lambda r: (r["head_dim"], r["batch"], r["seqlen"], r["gq"]))
    return rows


def _band_summary(rows: list[dict]) -> dict:
    gains = [r["improvement_pct"] for r in rows]
    return {
        "shapes": len(rows),
        "wins": sum(1 for r in rows if r["wins"]),
        "median_improvement_pct": statistics.median(gains),
        "mean_improvement_pct": statistics.fmean(gains),
        "best_improvement_pct": max(gains),
        "worst_improvement_pct": min(gains),
        "shapes_over_5pct": sum(1 for r in rows if r["improvement_pct"] >= 5.0),
    }


def aggregate(rows: list[dict]) -> dict:
    if not rows:
        return {"shapes": 0}
    gains = [r["improvement_pct"] for r in rows]
    wins = [r for r in rows if r["wins"]]
    routed = [r for r in rows if r["improvement_pct"] >= 5.0]
    payload = {
        "shapes": len(rows),
        "wins": len(wins),
        "losses": len(rows) - len(wins),
        "shapes_over_5pct": len(routed),
        "median_improvement_pct": statistics.median(gains),
        "mean_improvement_pct": statistics.fmean(gains),
        "best_improvement_pct": max(gains),
        "worst_improvement_pct": min(gains),
        "shapes_failing_the_error_gate": sum(
            1 for r in rows if not r["passes_error_gate"]),
        "max_abs_err_vs_vendor_overall": max(
            (r["max_abs_err_vs_vendor"] or 0.0) for r in rows),
        "all_outputs_finite": all(bool(r["all_finite"]) for r in rows),
    }
    # the query groups share the KV cache, so the ratio decides how much of
    # the MMA is useful: report the breakdown, it is what the routing rests on
    by_gq: dict[str, list[dict]] = {}
    by_head_dim: dict[str, list[dict]] = {}
    for row in rows:
        by_gq.setdefault(str(row["gq"]), []).append(row)
        by_head_dim.setdefault(str(row["head_dim"]), []).append(row)
    payload["by_gq"] = {k: _band_summary(v) for k, v in sorted(by_gq.items())}
    payload["by_head_dim"] = {k: _band_summary(v)
                              for k, v in sorted(by_head_dim.items())}
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", type=Path, action="append", required=True,
                        help="raw sweep json; repeatable")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--error-gate", type=float, default=DEFAULT_ERROR_GATE)
    args = parser.parse_args()

    rows: list[dict] = []
    sources = []
    for path in args.sweep:
        cases = load_cases(path)
        sources.append({
            "path": str(path),
            "cases": len(cases),
        })
        rows.extend(summarise(cases, args.error_gate))

    payload = {
        "schema_version": 1,
        "kind": "mxflashattn_head_to_head",
        "sources": sources,
        "error_gate": args.error_gate,
        "aggregate": aggregate(rows),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    agg = payload["aggregate"]
    print(f"shapes={agg['shapes']} wins={agg['wins']} losses={agg['losses']} "
          f"over5pct={agg['shapes_over_5pct']} "
          f"median={agg['median_improvement_pct']:.2f}% "
          f"best={agg['best_improvement_pct']:.2f}% "
          f"worst={agg['worst_improvement_pct']:.2f}%")
    failed = agg.get("shapes_failing_the_error_gate", 0)
    if failed:
        print(f"FAIL: {failed} shapes outside the error gate")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
