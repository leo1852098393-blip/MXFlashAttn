"""Audit a completed v1.6 MMA sweep before profile generation.

The audit is CPU-only and intentionally separate from the GPU benchmark.  It
checks that the frozen manifest was followed, that every logical shape and
split configuration is present exactly once, and that candidate points meet
the declared numerical/performance gates.  It never turns an unmeasured shape
into a profile point.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_mma_profile import _validate_split_sweep
from scripts.run_mma_v16_sweep import load_manifest


def _settings_match(
    sweep_settings: dict[str, Any],
    manifest_settings: dict[str, Any],
) -> bool:
    keys = (
        "batches",
        "seqlens",
        "gq",
        "splits",
        "kv_heads",
        "head_dim",
        "page_size",
        "warmup_rounds",
        "rounds",
        "seed",
        "mma_so",
        "mma_nwarp",
    )
    return all(sweep_settings.get(key) == manifest_settings.get(key) for key in keys)


def audit_sweep(
    sweep: dict[str, Any],
    manifest: dict[str, Any],
    *,
    minimum_improvement_pct: float | None = None,
    maximum_abs_error: float | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    checks: dict[str, bool] = {}

    checks["kind"] = sweep.get("kind") == "mma_split_sweep_interleaved"
    if not checks["kind"]:
        errors.append("sweep kind is not mma_split_sweep_interleaved")
    checks["status"] = sweep.get("status") == "ok"
    if not checks["status"]:
        errors.append("sweep status is not ok; incomplete data cannot form a profile")
    checks["manifest_identity"] = (
        sweep.get("experiment_manifest_sha256") == manifest["manifest_sha256"]
    )
    if not checks["manifest_identity"]:
        errors.append("sweep was not produced from the supplied frozen manifest")
    checks["settings_identity"] = _settings_match(
        sweep.get("settings", {}),
        manifest["settings"],
    )
    if not checks["settings_identity"]:
        errors.append("sweep settings do not match the frozen manifest")
    candidate = manifest.get("candidate", {})
    candidate_sha = candidate.get("sha256")
    source = sweep.get("source", {})
    checks["candidate_identity"] = (
        isinstance(candidate_sha, str)
        and re.fullmatch(r"[0-9a-f]{64}", candidate_sha) is not None
        and isinstance(source, dict)
        and Path(str(source.get("mma_so_path", ""))).name
        == candidate.get("mma_so")
        and source.get("mma_so_sha256") == candidate_sha
    )
    if not checks["candidate_identity"]:
        errors.append("sweep candidate file or SHA-256 does not match the manifest")

    validation: dict[str, Any] | None = None
    if not errors:
        try:
            validation = _validate_split_sweep(sweep)
            checks["matrix_complete"] = True
        except (TypeError, ValueError) as error:
            checks["matrix_complete"] = False
            errors.append(str(error))
    else:
        checks["matrix_complete"] = False

    threshold_defaults = manifest.get("thresholds", {})
    min_gain = (
        float(minimum_improvement_pct)
        if minimum_improvement_pct is not None
        else float(threshold_defaults["minimum_improvement_pct"])
    )
    max_error = (
        float(maximum_abs_error)
        if maximum_abs_error is not None
        else float(threshold_defaults["maximum_abs_error"])
    )
    if not 0 <= min_gain < 100:
        raise ValueError("minimum_improvement_pct must be in [0, 100)")
    if max_error < 0:
        raise ValueError("maximum_abs_error must be non-negative")

    accepted: list[dict[str, Any]] = []
    rejected = {
        "non_finite": 0,
        "error_above_threshold": 0,
        "improvement_below_threshold": 0,
    }
    if checks["matrix_complete"]:
        required_ratio = 1.0 - min_gain / 100.0
        for case in sweep["cases"]:
            # ``bench_mma_split_sweep.py`` stores the vendor median on every
            # MMA split row rather than adding a separate vendor variant.
            # The structural validator above already proves that those
            # repeated values agree, so one row is sufficient here.
            vendor_rows = [
                item["vendor_ms"]
                for item in case["variants"]
                if item.get("vendor_ms") is not None
            ]
            if not vendor_rows:
                errors.append(
                    f"shape {(case['batch'], case['seqlen'], case['gq'])} "
                    "has no vendor timing"
                )
                continue
            vendor_ms = vendor_rows[0]
            for item in case["variants"]:
                if item.get("splits") is None:
                    continue
                quality = item["quality"]
                error = float(quality["max_abs_err_vs_vendor"])
                ratio = float(item["mma_ms"]) / float(vendor_ms)
                reasons = []
                if not quality["all_finite"]:
                    rejected["non_finite"] += 1
                    reasons.append("non_finite")
                if not math.isfinite(error) or error > max_error:
                    rejected["error_above_threshold"] += 1
                    reasons.append("error_above_threshold")
                if ratio > required_ratio:
                    rejected["improvement_below_threshold"] += 1
                    reasons.append("improvement_below_threshold")
                if not reasons:
                    accepted.append(
                        {
                            "batch": case["batch"],
                            "seqlen": case["seqlen"],
                            "gq": case["gq"],
                            "splits": item["splits"],
                            "mma_ms": item["mma_ms"],
                            "vendor_ms": vendor_ms,
                            "improvement_pct": (1.0 - ratio) * 100.0,
                            "max_abs_err_vs_vendor": error,
                        }
                    )

    accepted_shapes = {
        (row["batch"], row["seqlen"], row["gq"]) for row in accepted
    }
    result = {
        "schema_version": 1,
        "kind": "mxflashattn_mma_v16_sweep_audit",
        "status": "pass" if not errors else "fail",
        "manifest_sha256": manifest["manifest_sha256"],
        "sweep": {
            "status": sweep.get("status"),
            "logical_shape_count": (
                validation["logical_shape_count"] if validation else 0
            ),
            "split_configuration_count": (
                validation["split_configuration_count"] if validation else 0
            ),
        },
        "thresholds": {
            "minimum_improvement_pct": min_gain,
            "maximum_abs_error": max_error,
        },
        "checks": checks,
        "errors": errors,
        "accepted": {
            "configuration_count": len(accepted),
            "logical_shape_count": len(accepted_shapes),
            "points": accepted,
        },
        "rejected": rejected,
        "profile_policy": (
            "Only accepted exact configurations may enter the profile; "
            "all other shapes/configurations must remain vendor fallback."
        ),
    }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-improvement-pct", type=float)
    parser.add_argument("--maximum-abs-error", type=float)
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest.resolve())
    sweep = json.loads(args.sweep.read_text(encoding="utf-8"))
    report = audit_sweep(
        sweep,
        manifest,
        minimum_improvement_pct=args.minimum_improvement_pct,
        maximum_abs_error=args.maximum_abs_error,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "status": report["status"],
                "logical_shape_count": report["sweep"]["logical_shape_count"],
                "accepted_configuration_count": report["accepted"][
                    "configuration_count"
                ],
            },
            ensure_ascii=False,
        )
    )
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
