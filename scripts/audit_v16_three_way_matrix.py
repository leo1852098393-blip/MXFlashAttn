"""Audit the v1.6 W4 / v1.5 M1 / vendor three-way C500 matrix."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any


def _point_key(point: dict[str, Any]) -> tuple[int, int, int, int]:
    return (
        int(point["gq"]),
        int(point["batch"]),
        int(point["seqlen"]),
        int(point["splits"]),
    )


def _shape_key(point: dict[str, Any]) -> tuple[int, int, int]:
    return (
        int(point["gq"]),
        int(point["batch"]),
        int(point["seqlen"]),
    )


def _serialise_key(key: tuple[int, ...]) -> list[int]:
    return list(key)


def audit_three_way(
    payload: dict[str, Any],
    *,
    prior_sweep_audit: dict[str, Any] | None = None,
    minimum_improvement_pct: float = 5.0,
    maximum_abs_error: float = 0.001,
) -> dict[str, Any]:
    errors: list[str] = []
    checks: dict[str, bool] = {}
    settings = payload.get("settings", {})
    cases = payload.get("cases", [])
    failures = payload.get("failures", [])
    rounds = int(settings.get("rounds", 0))
    expected_shapes = int(settings.get("logical_shape_count", 0))
    expected_shape_keys = {
        (gq, batch, seqlen)
        for gq in settings.get("gq", [])
        for batch in settings.get("batches", [])
        for seqlen in settings.get("seqlens", [])
    }

    checks["kind"] = (
        payload.get("kind") == "v16_w4_v15_m1_vendor_three_way_matrix"
    )
    checks["status"] = payload.get("status") == "ok"
    checks["no_failures"] = failures == []
    checks["shape_count"] = (
        expected_shapes == 70
        and len(expected_shape_keys) == 70
        and len(cases) == 70
    )
    for name, passed in checks.items():
        if not passed:
            errors.append(f"failed structural check: {name}")

    candidate_manifest = payload.get("candidate_manifest", {})
    candidate = candidate_manifest.get("candidate", {})
    binaries = payload.get("binaries", {})
    w4_sha = binaries.get("w4", {}).get("sha256")
    m1_sha = binaries.get("m1", {}).get("sha256")
    checks["candidate_identity"] = (
        isinstance(w4_sha, str)
        and re.fullmatch(r"[0-9a-f]{64}", w4_sha) is not None
        and candidate.get("sha256") == w4_sha
    )
    checks["m1_binary_identity"] = (
        isinstance(m1_sha, str)
        and re.fullmatch(r"[0-9a-f]{64}", m1_sha) is not None
    )
    if not checks["candidate_identity"]:
        errors.append("W4 candidate binary does not match its frozen manifest")
    if not checks["m1_binary_identity"]:
        errors.append("M1 binary SHA-256 is missing or malformed")

    seen_shapes: set[tuple[int, int, int]] = set()
    current_accepted: list[dict[str, Any]] = []
    faster_than_vendor = 0
    m1_faster_than_vendor_shapes = 0
    m1_gate_shapes = 0
    max_errors = {
        "w4_vs_vendor": 0.0,
        "w4_vs_fp32": 0.0,
        "m1_vs_vendor": 0.0,
        "m1_vs_fp32": 0.0,
        "vendor_vs_fp32": 0.0,
    }
    best_shape_improvements: list[float] = []
    m1_shape_improvements: list[float] = []
    split_configuration_count = 0

    for case in cases:
        shape = (
            int(case["gq"]),
            int(case["batch"]),
            int(case["seqlen"]),
        )
        if shape in seen_shapes:
            errors.append(f"duplicate logical shape: {shape}")
        seen_shapes.add(shape)
        timing = case.get("timing_us", {})
        samples = case.get("timing_samples_us", {})
        order_log = case.get("timing_round_order", [])
        w4_labels = [f"w4_split{split}" for split in case.get("w4_splits", [])]
        expected_labels = {*w4_labels, "m1_v15_default", "vendor"}
        if set(timing) != expected_labels or set(samples) != expected_labels:
            errors.append(f"timing arms do not match at shape {shape}")
            continue
        if any(len(samples[label]) != rounds for label in expected_labels):
            errors.append(f"raw timing sample count mismatch at shape {shape}")
        if (
            len(order_log) != rounds
            or any(set(order) != expected_labels for order in order_log)
        ):
            errors.append(f"timing order log mismatch at shape {shape}")

        quality = case.get("quality", {})
        if set(quality) != expected_labels:
            errors.append(f"quality arms do not match at shape {shape}")
            continue
        for label, values in quality.items():
            if not values.get("all_finite"):
                errors.append(f"non-finite output for {label} at shape {shape}")
            vendor_error = float(values["max_abs_err_vs_vendor"])
            fp32_error = float(values["max_abs_err_vs_fp32"])
            if not math.isfinite(vendor_error) or not math.isfinite(fp32_error):
                errors.append(f"non-finite error metric for {label} at shape {shape}")
            if label.startswith("w4_"):
                max_errors["w4_vs_vendor"] = max(
                    max_errors["w4_vs_vendor"],
                    vendor_error,
                )
                max_errors["w4_vs_fp32"] = max(
                    max_errors["w4_vs_fp32"],
                    fp32_error,
                )
            elif label == "m1_v15_default":
                max_errors["m1_vs_vendor"] = max(
                    max_errors["m1_vs_vendor"],
                    vendor_error,
                )
                max_errors["m1_vs_fp32"] = max(
                    max_errors["m1_vs_fp32"],
                    fp32_error,
                )
            else:
                max_errors["vendor_vs_fp32"] = max(
                    max_errors["vendor_vs_fp32"],
                    fp32_error,
                )

        vendor_us = float(timing["vendor"]["median"])
        best_improvement = -math.inf
        for label in w4_labels:
            split_configuration_count += 1
            candidate_us = float(timing[label]["median"])
            improvement = (1.0 - candidate_us / vendor_us) * 100.0
            best_improvement = max(best_improvement, improvement)
            if improvement > 0:
                faster_than_vendor += 1
            split = int(label.removeprefix("w4_split"))
            if (
                improvement >= minimum_improvement_pct
                and quality[label]["all_finite"]
                and float(quality[label]["max_abs_err_vs_vendor"])
                <= maximum_abs_error
            ):
                current_accepted.append(
                    {
                        "gq": shape[0],
                        "batch": shape[1],
                        "seqlen": shape[2],
                        "splits": split,
                        "w4_us": candidate_us,
                        "vendor_us": vendor_us,
                        "improvement_pct": improvement,
                        "max_abs_err_vs_vendor": float(
                            quality[label]["max_abs_err_vs_vendor"]
                        ),
                    }
                )
        best_shape_improvements.append(best_improvement)
        m1_us = float(timing["m1_v15_default"]["median"])
        m1_improvement = (1.0 - m1_us / vendor_us) * 100.0
        m1_shape_improvements.append(m1_improvement)
        m1_faster_than_vendor_shapes += int(m1_improvement > 0)
        m1_gate_shapes += int(m1_improvement >= minimum_improvement_pct)

    checks["shape_identity"] = seen_shapes == expected_shape_keys
    checks["configuration_count"] = split_configuration_count == 280
    checks["error_threshold"] = all(
        value <= maximum_abs_error for value in max_errors.values()
    )
    for name in ("shape_identity", "configuration_count", "error_threshold"):
        if not checks[name]:
            errors.append(f"failed matrix check: {name}")

    current_keys = {_point_key(point) for point in current_accepted}
    current_shapes = {_shape_key(point) for point in current_accepted}
    stability: dict[str, Any] | None = None
    if prior_sweep_audit is not None:
        prior_points = prior_sweep_audit.get("accepted", {}).get("points", [])
        prior_keys = {_point_key(point) for point in prior_points}
        prior_shapes = {_shape_key(point) for point in prior_points}
        robust_keys = current_keys & prior_keys
        robust_shapes = {key[:3] for key in robust_keys}
        stability = {
            "prior_configuration_count": len(prior_keys),
            "prior_logical_shape_count": len(prior_shapes),
            "current_configuration_count": len(current_keys),
            "current_logical_shape_count": len(current_shapes),
            "robust_intersection_configuration_count": len(robust_keys),
            "robust_intersection_logical_shape_count": len(robust_shapes),
            "prior_only": [
                _serialise_key(key) for key in sorted(prior_keys - current_keys)
            ],
            "current_only": [
                _serialise_key(key) for key in sorted(current_keys - prior_keys)
            ],
            "profile_policy": (
                "Only the intersection of independently measured accepted "
                "points is recommended for a future exact-shape profile."
            ),
        }

    return {
        "schema_version": 1,
        "kind": "mxflashattn_v16_three_way_matrix_audit",
        "status": "pass" if not errors else "fail",
        "thresholds": {
            "minimum_improvement_pct": minimum_improvement_pct,
            "maximum_abs_error": maximum_abs_error,
        },
        "checks": checks,
        "errors": errors,
        "matrix": {
            "logical_shape_count": len(seen_shapes),
            "split_configuration_count": split_configuration_count,
            "raw_samples_per_arm": rounds,
        },
        "w4": {
            "configurations_faster_than_vendor": faster_than_vendor,
            "accepted_configuration_count": len(current_keys),
            "accepted_logical_shape_count": len(current_shapes),
            "logical_shapes_faster_than_vendor": sum(
                improvement > 0 for improvement in best_shape_improvements
            ),
            "best_improvement_pct": max(best_shape_improvements, default=None),
            "worst_best_split_improvement_pct": min(
                best_shape_improvements,
                default=None,
            ),
            "accepted_points": current_accepted,
        },
        "m1_v15_default": {
            "logical_shapes_faster_than_vendor": m1_faster_than_vendor_shapes,
            "logical_shapes_meeting_gate": m1_gate_shapes,
            "best_improvement_pct": max(m1_shape_improvements, default=None),
            "worst_improvement_pct": min(m1_shape_improvements, default=None),
        },
        "maximum_errors": max_errors,
        "stability_against_prior_sweep": stability,
        "claim_scope": {
            "operator_level_only": True,
            "end_to_end_speedup_claimed": False,
            "publish_allowed": False,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--prior-sweep-audit", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-improvement-pct", type=float, default=5.0)
    parser.add_argument("--maximum-abs-error", type=float, default=0.001)
    args = parser.parse_args(argv)

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    prior = (
        json.loads(args.prior_sweep_audit.read_text(encoding="utf-8"))
        if args.prior_sweep_audit is not None
        else None
    )
    report = audit_three_way(
        payload,
        prior_sweep_audit=prior,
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
                "logical_shape_count": report["matrix"]["logical_shape_count"],
                "accepted_shape_count": report["w4"][
                    "accepted_logical_shape_count"
                ],
            },
            ensure_ascii=False,
        )
    )
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
