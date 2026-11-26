#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compute the technical ceiling of the C500 MMA decode kernel family.

The ceiling is defined as the best coverage that the current kernel family
could reach if dispatch were perfect, that is, if for every logical shape the
runtime could pick the best variant and the best split.

For every variant sweep this script reports:

* the number of logical shapes whose best split clears the improvement gate
  and the error gate;
* the crossover boundary as a function of KV length, batch and GQA;
* which split wins on each passing shape, so that a dispatch heuristic can be
  derived instead of guessed.

The script is CPU-only and reads the sweep JSON files produced by
``scripts/run_mma_v16_sweep.py``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_sweep(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("status") != "ok":
        raise SystemExit("%s: status is %r, not 'ok'" % (path, data.get("status")))
    return data


def shape_key(case: dict[str, Any]) -> str:
    return "b%d_kv%d_gq%d" % (case["batch"], case["seqlen"], case["gq"])


def best_variant(case: dict[str, Any]) -> dict[str, Any] | None:
    variants = case.get("variants") or []
    if not variants:
        return None
    return min(variants, key=lambda item: item["mma_over_vendor"])


def passes(item: dict[str, Any], min_improvement: float, max_abs_error: float) -> bool:
    ratio = item["mma_over_vendor"]
    err = item.get("quality", {}).get("max_abs_err_vs_vendor")
    if ratio > (1.0 - min_improvement / 100.0):
        return False
    if err is None or err > max_abs_error:
        return False
    return True


def analyse(variant_name: str, sweep: dict[str, Any],
            min_improvement: float, max_abs_error: float) -> dict[str, Any]:
    per_shape: dict[str, Any] = {}
    for case in sweep.get("cases", []):
        best = best_variant(case)
        if best is None:
            continue
        key = shape_key(case)
        per_shape[key] = {
            "batch": case["batch"],
            "seqlen": case["seqlen"],
            "gq": case["gq"],
            "head_dim": case.get("head_dim"),
            "best_splits": best["splits"],
            "best_ratio": best["mma_over_vendor"],
            "best_mma_ms": best["mma_ms"],
            "vendor_ms": best["vendor_ms"],
            "max_abs_err": best.get("quality", {}).get("max_abs_err_vs_vendor"),
            "passed": passes(best, min_improvement, max_abs_error),
            "all_splits": [
                {
                    "splits": v["splits"],
                    "ratio": v["mma_over_vendor"],
                    "max_abs_err": v.get("quality", {}).get("max_abs_err_vs_vendor"),
                    "passed": passes(v, min_improvement, max_abs_error),
                }
                for v in case.get("variants", [])
            ],
        }

    passed = [v for v in per_shape.values() if v["passed"]]
    return {
        "variant": variant_name,
        "logical_shapes": len(per_shape),
        "passing_shapes": len(passed),
        "coverage": (len(passed) / len(per_shape)) if per_shape else 0.0,
        "best_ratio_overall": min((v["best_ratio"] for v in per_shape.values()),
                                  default=None),
        "max_abs_err_overall": max((v["max_abs_err"] for v in per_shape.values()
                                     if v["max_abs_err"] is not None), default=None),
        "per_shape": per_shape,
    }


def boundary_table(per_shape: dict[str, Any]) -> dict[str, Any]:
    by_kv: dict[int, list[bool]] = {}
    by_batch: dict[int, list[bool]] = {}
    by_gq: dict[int, list[bool]] = {}
    for value in per_shape.values():
        by_kv.setdefault(value["seqlen"], []).append(value["passed"])
        by_batch.setdefault(value["batch"], []).append(value["passed"])
        by_gq.setdefault(value["gq"], []).append(value["passed"])

    def rate(bucket: dict[int, list[bool]]) -> dict[str, Any]:
        return {
            str(k): {
                "passed": sum(1 for x in v if x),
                "total": len(v),
                "rate": round(sum(1 for x in v if x) / len(v), 4),
            }
            for k, v in sorted(bucket.items())
        }

    return {"by_kv_length": rate(by_kv), "by_batch": rate(by_batch),
            "by_gq": rate(by_gq)}


def oracle(analyses: list[dict[str, Any]],
           min_improvement: float, max_abs_error: float) -> dict[str, Any]:
    """Best possible coverage across every variant and split."""
    merged: dict[str, Any] = {}
    for analysis in analyses:
        for key, value in analysis["per_shape"].items():
            head = value.get("head_dim")
            merged_key = "%s_hd%s" % (key, head)
            candidate = {
                "batch": value["batch"],
                "seqlen": value["seqlen"],
                "gq": value["gq"],
                "head_dim": head,
                "variant": analysis["variant"],
                "splits": value["best_splits"],
                "ratio": value["best_ratio"],
                "max_abs_err": value["max_abs_err"],
                "passed": value["passed"],
            }
            current = merged.get(merged_key)
            if current is None or candidate["ratio"] < current["ratio"]:
                merged[merged_key] = candidate

    passed = [v for v in merged.values() if v["passed"]]
    split_hist: dict[str, int] = {}
    for value in passed:
        split_hist[str(value["splits"])] = split_hist.get(str(value["splits"]), 0) + 1

    return {
        "total_shapes": len(merged),
        "passing_shapes": len(passed),
        "coverage": (len(passed) / len(merged)) if merged else 0.0,
        "best_ratio_overall": min((v["ratio"] for v in merged.values()),
                                  default=None),
        "split_histogram_on_passing_shapes": split_hist,
        "per_shape": merged,
    }


def oversplit_penalty(analyses: list[dict[str, Any]], page_size: int = 16) -> dict[str, Any]:
    """Check whether split counts above the page count always cost time."""
    rows = []
    for analysis in analyses:
        for value in analysis["per_shape"].values():
            pages = -(-value["seqlen"] // page_size)
            eligible = [s for s in value["all_splits"] if s["splits"] <= pages]
            over = [s for s in value["all_splits"] if s["splits"] > pages]
            if not eligible or not over:
                continue
            best_eligible = min(s["ratio"] for s in eligible)
            best_over = min(s["ratio"] for s in over)
            rows.append({
                "variant": analysis["variant"],
                "shape": "%s_hd%s" % (shape_key(value), value.get("head_dim")),
                "pages": pages,
                "best_eligible_ratio": best_eligible,
                "best_over_ratio": best_over,
                "over_is_worse": best_over > best_eligible,
            })
    worse = sum(1 for r in rows if r["over_is_worse"])
    return {
        "compared_shapes": len(rows),
        "over_split_worse_count": worse,
        "over_split_worse_rate": (worse / len(rows)) if rows else 0.0,
        "samples": rows[:12],
    }


def render_text(report: dict[str, Any]) -> str:
    out: list[str] = []
    out.append("=" * 78)
    out.append("MXFlashAttn v1.6 technical ceiling probe")
    out.append("=" * 78)
    out.append("gates: improvement >= %.1f%%, max abs error <= %g"
               % (report["gates"]["min_improvement_pct"],
                  report["gates"]["max_abs_error"]))
    out.append("")
    out.append("--- per variant ---")
    for item in report["variants"]:
        out.append("%-10s shapes=%-4d passing=%-4d coverage=%5.1f%%  best_ratio=%s  max_err=%s"
                   % (item["variant"], item["logical_shapes"], item["passing_shapes"],
                      item["coverage"] * 100,
                      ("%.4f" % item["best_ratio_overall"]) if item["best_ratio_overall"] else "-",
                      ("%.3e" % item["max_abs_err_overall"]) if item["max_abs_err_overall"] else "-"))
        table = item["boundary"]
        out.append("    by KV length: " + ", ".join(
            "%s:%d/%d" % (k, v["passed"], v["total"])
            for k, v in table["by_kv_length"].items()))
        out.append("    by batch    : " + ", ".join(
            "%s:%d/%d" % (k, v["passed"], v["total"])
            for k, v in table["by_batch"].items()))
        out.append("    by GQ       : " + ", ".join(
            "%s:%d/%d" % (k, v["passed"], v["total"])
            for k, v in table["by_gq"].items()))
    o = report["oracle"]
    out.append("")
    out.append("--- ORACLE (best variant + best split per shape) ---")
    out.append("shapes=%d  passing=%d  coverage=%.1f%%  best_ratio=%s"
               % (o["total_shapes"], o["passing_shapes"], o["coverage"] * 100,
                  ("%.4f" % o["best_ratio_overall"]) if o["best_ratio_overall"] else "-"))
    out.append("best split on passing shapes: %s" % o["split_histogram_on_passing_shapes"])
    p = report["oversplit"]
    out.append("")
    out.append("--- over-split penalty (split > page count) ---")
    out.append("compared=%d  over-split worse in %d (%.1f%%)"
               % (p["compared_shapes"], p["over_split_worse_count"],
                  p["over_split_worse_rate"] * 100))
    out.append("")
    out.append("--- passing shapes (oracle) ---")
    for key, value in sorted(o["per_shape"].items()):
        if value["passed"]:
            out.append("  %-24s ratio=%.4f splits=%-3d variant=%s"
                       % (key, value["ratio"], value["splits"], value["variant"]))
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", action="append", required=True,
                        metavar="NAME=PATH",
                        help="variant name and sweep JSON path, repeatable")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-improvement-pct", type=float, default=5.0)
    parser.add_argument("--max-abs-error", type=float, default=1e-3)
    parser.add_argument("--page-size", type=int, default=16)
    args = parser.parse_args()

    analyses = []
    for spec in args.sweep:
        if "=" not in spec:
            raise SystemExit("--sweep expects NAME=PATH, got %r" % spec)
        name, path = spec.split("=", 1)
        sweep = load_sweep(Path(path))
        item = analyse(name, sweep, args.min_improvement_pct, args.max_abs_error)
        item["boundary"] = boundary_table(item["per_shape"])
        analyses.append(item)

    report = {
        "gates": {
            "min_improvement_pct": args.min_improvement_pct,
            "max_abs_error": args.max_abs_error,
        },
        "variants": analyses,
        "oracle": oracle(analyses, args.min_improvement_pct, args.max_abs_error),
        "oversplit": oversplit_penalty(analyses, args.page_size),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                           encoding="utf-8")
    print(render_text(report))
    print("\nwrote %s" % args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
