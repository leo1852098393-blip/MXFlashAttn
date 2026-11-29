#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compare two route tables that measured the same shapes.

The campaign of a new instance measures the same grid of shapes that the
campaign of the old instance measured.  The instrument is the same, the
binaries rebuild byte for byte, and the card is the same die, so the two
tables should agree: that agreement is the proof that a number of the new
session can be read next to a number of the old one.

The comparison is per arm and per case, on the median of the timing samples,
because the median is what the routing table scores and one sample out of
fifteen is a scheduling accident rather than a measurement.

usage:
    python compare_route_tables.py --old old.json --new new.json \
        --output repro.json
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def _medians(case: dict[str, Any]) -> dict[str, float]:
    """The median of every arm of one case."""
    out: dict[str, float] = {}
    samples = case.get("timing_samples_ms") or {}
    for name, values in samples.items():
        if not values:
            continue
        out[name] = statistics.median([float(v) for v in values])
    return out


def _key(case: dict[str, Any]) -> tuple:
    return (int(case.get("batch", 0)), int(case.get("gq", 0)),
            int(case.get("seqlen", 0)))


def _best(medians: dict[str, float]) -> str | None:
    if not medians:
        return None
    return min(medians, key=lambda name: medians[name])


def _drift_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"arms": 0}
    ordered = sorted(values)
    return {
        "arms": len(values),
        "median": statistics.median(ordered),
        "mean": statistics.fmean(ordered),
        "max": max(ordered),
        "min": min(ordered),
        "beyond_two_percent": sum(1 for v in values if abs(v) > 2.0),
    }


def compare(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    old_cases = {_key(c): c for c in old.get("cases", [])}
    new_cases = {_key(c): c for c in new.get("cases", [])}
    shared = sorted(set(old_cases) & set(new_cases))

    per_case: list[dict[str, Any]] = []
    drifts: list[float] = []
    vendor_drifts: list[float] = []
    our_drifts: list[float] = []
    best_agree = 0
    best_total = 0

    for key in shared:
        old_med = _medians(old_cases[key])
        new_med = _medians(new_cases[key])
        arms: dict[str, Any] = {}
        for name in sorted(set(old_med) | set(new_med)):
            if name not in old_med:
                arms[name] = {"new_ms": new_med[name], "only_in": "new"}
                continue
            if name not in new_med:
                arms[name] = {"old_ms": old_med[name], "only_in": "old"}
                continue
            drift = (new_med[name] / old_med[name] - 1.0) * 100.0
            drifts.append(drift)
            if name == "vendor":
                vendor_drifts.append(drift)
            else:
                our_drifts.append(drift)
            arms[name] = {"old_ms": old_med[name], "new_ms": new_med[name],
                          "drift_pct": drift}
        old_best = _best(old_med)
        new_best = _best(new_med)
        agrees = bool(old_best and new_best and old_best == new_best)
        if old_best and new_best:
            best_total += 1
            best_agree += 1 if agrees else 0
        per_case.append({
            "batch": key[0], "gq": key[1], "seqlen": key[2],
            "arms": arms,
            "best_old": old_best, "best_new": new_best,
            "best_agrees": agrees,
            "quality_new": new_cases[key].get("quality", {}),
        })

    drift_sorted = sorted(drifts)
    return {
        "schema_version": 1,
        "kind": "mma_route_table_reproducibility",
        "old": {
            "device": old.get("device"),
            "instrument": old.get("instrument"),
            "settings": old.get("settings"),
            "cases": len(old_cases),
        },
        "new": {
            "device": new.get("device"),
            "instrument": new.get("instrument"),
            "settings": new.get("settings"),
            "cases": len(new_cases),
        },
        "cases_compared": len(shared),
        "cases_only_in_old": [list(k) for k in sorted(set(old_cases) - set(new_cases))],
        "cases_only_in_new": [list(k) for k in sorted(set(new_cases) - set(old_cases))],
        "arms_compared": len(drifts),
        "drift_pct": {
            "median": statistics.median(drift_sorted) if drift_sorted else None,
            "mean": statistics.fmean(drift_sorted) if drift_sorted else None,
            "max": max(drift_sorted) if drift_sorted else None,
            "min": min(drift_sorted) if drift_sorted else None,
        },
        "drift_by_group": {
            # The comparison of the two tables is a comparison against the
            # vendor, so the uncertainty of the vendor arm is the uncertainty
            # of the comparison.  The two groups are reported apart for that
            # reason.
            "vendor": _drift_stats(vendor_drifts),
            "ours": _drift_stats(our_drifts),
        },
        "best_arm_agreement": {
            "cases": best_total,
            "agree": best_agree,
        },
        "per_case": per_case,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    old = json.loads(args.old.read_text(encoding="utf-8"))
    new = json.loads(args.new.read_text(encoding="utf-8"))
    payload = compare(old, new)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    drift = payload["drift_pct"]
    agreement = payload["best_arm_agreement"]
    print("cases compared      : %d" % payload["cases_compared"])
    print("arms compared       : %d" % payload["arms_compared"])
    if drift["median"] is not None:
        print("drift %%  median %.2f  mean %.2f  max %+.2f  min %+.2f"
              % (drift["median"], drift["mean"], drift["max"], drift["min"]))
    for group, stats in (payload.get("drift_by_group") or {}).items():
        if not stats.get("arms"):
            continue
        print("  %-7s n=%3d  median %+6.2f  max %+6.2f  min %+6.2f  beyond 2%%: %d"
              % (group, stats["arms"], stats["median"], stats["max"],
                 stats["min"], stats["beyond_two_percent"]))
    print("best arm agrees     : %d of %d"
          % (agreement["agree"], agreement["cases"]))
    print("WROTE %s" % args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
