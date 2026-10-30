"""Audit a development MMA candidate without enabling or publishing it."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mxflashattn.profile import PerformanceProfile, ProfilePoint, load_profile


SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
EXPECTED_MANIFEST_KIND = "mxflashattn_mma_candidate_manifest"
EXPECTED_VALIDATION_KIND = "mxflashattn_mma_candidate_recheck"
EXPECTED_DEVELOPMENT_STATUS = "development_candidate_not_released"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_object(path: Path, label: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{label} root must be a JSON object")
    return payload


def _safe_relative_path(base: Path, value: object, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty relative path")
    relative = Path(value)
    if relative.is_absolute():
        raise ValueError(f"{label} must be relative")
    resolved = (base / relative).resolve()
    try:
        resolved.relative_to(base.resolve())
    except ValueError as error:
        raise ValueError(f"{label} escapes its base directory") from error
    return resolved


def _sha256(value: object, label: str) -> str:
    if not isinstance(value, str) or not SHA256_PATTERN.fullmatch(value):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _finite_number(value: object, label: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    number = float(value)
    if not math.isfinite(number) or (positive and number <= 0):
        qualifier = "finite positive" if positive else "finite"
        raise ValueError(f"{label} must be a {qualifier} number")
    return number


def _shape_key_from_mapping(
    value: object,
    label: str,
) -> tuple[str, int, int, int, int, int, int]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    phase = value.get("phase")
    if phase != "decode":
        raise ValueError(f"{label}.phase must be 'decode'")
    return (
        phase,
        _positive_int(value.get("batch_size"), f"{label}.batch_size"),
        _positive_int(value.get("query_len"), f"{label}.query_len"),
        _positive_int(value.get("kv_len"), f"{label}.kv_len"),
        _positive_int(value.get("head_dim"), f"{label}.head_dim"),
        _positive_int(value.get("gqa_ratio"), f"{label}.gqa_ratio"),
        _positive_int(value.get("mma_splits"), f"{label}.mma_splits"),
    )


def _shape_key_from_point(
    point: ProfilePoint,
) -> tuple[str, int, int, int, int, int, int]:
    if point.mma_splits is None:
        raise ValueError("MMA profile point is missing mma_splits")
    return (
        point.phase,
        point.batch_size,
        point.query_len,
        point.kv_len,
        point.head_dim,
        point.gqa_ratio,
        point.mma_splits,
    )


def _vendor_key_from_point(
    point: ProfilePoint,
) -> tuple[str, int, int, int, int, int]:
    return (
        point.phase,
        point.batch_size,
        point.query_len,
        point.kv_len,
        point.head_dim,
        point.gqa_ratio,
    )


def _record(
    checks: dict[str, bool],
    errors: list[str],
    name: str,
    condition: bool,
    message: str,
) -> None:
    checks[name] = bool(condition)
    if not condition:
        errors.append(message)


def _validate_profile(
    profile: PerformanceProfile,
    profile_spec: dict[str, Any],
    candidate_spec: dict[str, Any],
    expected_shapes: set[tuple[str, int, int, int, int, int, int]],
    checks: dict[str, bool],
    errors: list[str],
) -> None:
    _record(
        checks,
        errors,
        "profile_schema_version",
        profile.schema_version == profile_spec.get("schema_version"),
        "profile schema version does not match the manifest",
    )
    _record(
        checks,
        errors,
        "profile_calibrated",
        profile.calibrated is True and profile_spec.get("calibrated") is True,
        "candidate profile must be explicitly calibrated",
    )

    environment = profile.environment
    candidate_sha = candidate_spec.get("sha256")
    expected_environment = {
        "mma_so": candidate_spec.get("file"),
        "mma_so_sha256": candidate_sha,
        "mma_variant": candidate_spec.get("variant"),
        "mma_nwarp": str(candidate_spec.get("nwarp")),
        "kv_heads": str(profile_spec.get("kv_heads")),
        "page_size": str(profile_spec.get("page_size")),
    }
    for key, expected in expected_environment.items():
        _record(
            checks,
            errors,
            f"profile_environment_{key}",
            environment.get(key) == expected,
            f"profile environment {key!r} does not match the manifest",
        )

    vendor_points = [point for point in profile.points if point.backend == "vendor"]
    mma_points = [point for point in profile.points if point.backend == "mma_split_kv"]
    _record(
        checks,
        errors,
        "profile_vendor_point_count",
        len(vendor_points) == profile_spec.get("expected_vendor_points"),
        "profile vendor point count does not match the manifest",
    )
    _record(
        checks,
        errors,
        "profile_mma_point_count",
        len(mma_points) == profile_spec.get("expected_mma_points"),
        "profile MMA point count does not match the manifest",
    )

    actual_shapes = {_shape_key_from_point(point) for point in mma_points}
    _record(
        checks,
        errors,
        "profile_exact_mma_shapes",
        actual_shapes == expected_shapes,
        "profile MMA shape set does not match the manifest",
    )

    candidate_name = candidate_spec.get("file")
    candidate_variant = candidate_spec.get("variant")
    _record(
        checks,
        errors,
        "profile_mma_candidate_identity",
        all(
            point.mma_so == candidate_name and point.mma_variant == candidate_variant
            for point in mma_points
        ),
        "one or more MMA profile points use a different candidate identity",
    )

    vendor_shapes = {_vendor_key_from_point(point) for point in vendor_points}
    selected_vendor_shapes = {shape[:-1] for shape in expected_shapes}
    _record(
        checks,
        errors,
        "profile_vendor_pairs",
        selected_vendor_shapes.issubset(vendor_shapes),
        "one or more selected MMA shapes lack a vendor comparison point",
    )


def _validate_recheck(
    payload: dict[str, Any],
    validation_spec: dict[str, Any],
    candidate_spec: dict[str, Any],
    profile_spec: dict[str, Any],
    expected_shapes: set[tuple[str, int, int, int, int, int, int]],
    checks: dict[str, bool],
    errors: list[str],
) -> None:
    _record(
        checks,
        errors,
        "validation_kind",
        payload.get("kind") == EXPECTED_VALIDATION_KIND,
        f"validation kind must be {EXPECTED_VALIDATION_KIND!r}",
    )
    _record(
        checks,
        errors,
        "validation_status",
        payload.get("status") == "ok",
        "validation status must be 'ok'",
    )

    candidate = payload.get("candidate")
    profile = payload.get("profile")
    _record(
        checks,
        errors,
        "validation_candidate_identity",
        isinstance(candidate, dict)
        and candidate.get("file") == candidate_spec.get("file")
        and candidate.get("sha256") == candidate_spec.get("sha256")
        and candidate.get("size_bytes") == candidate_spec.get("size_bytes"),
        "validation candidate identity does not match the manifest",
    )
    _record(
        checks,
        errors,
        "validation_profile_identity",
        isinstance(profile, dict)
        and profile.get("file") == profile_spec.get("file")
        and profile.get("sha256") == profile_spec.get("sha256"),
        "validation profile identity does not match the manifest",
    )

    thresholds = payload.get("thresholds")
    if not isinstance(thresholds, dict):
        errors.append("validation thresholds must be an object")
        checks["validation_thresholds"] = False
        return
    checks["validation_thresholds"] = True
    minimum_samples = _positive_int(
        validation_spec.get("minimum_samples_per_backend"),
        "manifest validation.minimum_samples_per_backend",
    )
    minimum_improvement = _finite_number(
        validation_spec.get("minimum_improvement_pct"),
        "manifest validation.minimum_improvement_pct",
    )
    maximum_error = _finite_number(
        validation_spec.get("maximum_abs_error"),
        "manifest validation.maximum_abs_error",
        positive=True,
    )
    _record(
        checks,
        errors,
        "validation_threshold_identity",
        thresholds.get("minimum_samples_per_backend") == minimum_samples
        and thresholds.get("minimum_improvement_pct") == minimum_improvement
        and thresholds.get("maximum_abs_error") == maximum_error,
        "validation thresholds do not match the manifest",
    )

    common = payload.get("common_shape")
    if not isinstance(common, dict):
        errors.append("validation common_shape must be an object")
        checks["validation_common_shape"] = False
        return
    checks["validation_common_shape"] = True

    rows = payload.get("rows")
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        errors.append("validation rows must be an array of objects")
        checks["validation_rows"] = False
        return
    checks["validation_rows"] = True

    row_shapes: set[tuple[str, int, int, int, int, int, int]] = set()
    improvements: list[float] = []
    errors_seen: list[float] = []
    rows_valid = True
    for index, row in enumerate(rows):
        label = f"validation row {index}"
        try:
            shape = _shape_key_from_mapping(
                {
                    "phase": common.get("phase"),
                    "batch_size": row.get("batch_size"),
                    "query_len": common.get("query_len"),
                    "kv_len": row.get("kv_len"),
                    "head_dim": common.get("head_dim"),
                    "gqa_ratio": common.get("gqa_ratio"),
                    "mma_splits": row.get("mma_splits"),
                },
                label,
            )
            if shape in row_shapes:
                raise ValueError(f"{label} duplicates an earlier shape")
            row_shapes.add(shape)

            candidate_ms = _finite_number(
                row.get("candidate_median_ms"),
                f"{label}.candidate_median_ms",
                positive=True,
            )
            vendor_ms = _finite_number(
                row.get("vendor_median_ms"),
                f"{label}.vendor_median_ms",
                positive=True,
            )
            improvement = _finite_number(
                row.get("improvement_pct"),
                f"{label}.improvement_pct",
            )
            calculated = (vendor_ms - candidate_ms) / vendor_ms * 100.0
            if not math.isclose(improvement, calculated, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(f"{label} improvement does not match its medians")
            if improvement < minimum_improvement:
                raise ValueError(f"{label} is below the improvement threshold")

            sample_count = _positive_int(row.get("sample_count"), f"{label}.sample_count")
            if sample_count < minimum_samples:
                raise ValueError(f"{label} has too few timing samples")
            if row.get("all_finite") is not True:
                raise ValueError(f"{label} did not report finite output")
            maximum_abs_error = _finite_number(
                row.get("max_abs_error_vs_vendor"),
                f"{label}.max_abs_error_vs_vendor",
            )
            if maximum_abs_error < 0 or maximum_abs_error > maximum_error:
                raise ValueError(f"{label} exceeds the numerical error threshold")

            improvements.append(improvement)
            errors_seen.append(maximum_abs_error)
        except ValueError as error:
            rows_valid = False
            errors.append(str(error))

    _record(
        checks,
        errors,
        "validation_exact_shapes",
        row_shapes == expected_shapes,
        "validation recheck shape set does not match the manifest",
    )
    checks["validation_row_values"] = rows_valid

    aggregates = payload.get("aggregates")
    if not isinstance(aggregates, dict) or not improvements or not errors_seen:
        errors.append("validation aggregates are missing or rows are empty")
        checks["validation_aggregates"] = False
        return
    aggregate_matches = (
        math.isclose(
            _finite_number(
                aggregates.get("minimum_improvement_pct"),
                "validation aggregates.minimum_improvement_pct",
            ),
            min(improvements),
            rel_tol=1e-9,
            abs_tol=1e-9,
        )
        and math.isclose(
            _finite_number(
                aggregates.get("median_improvement_pct"),
                "validation aggregates.median_improvement_pct",
            ),
            statistics.median(improvements),
            rel_tol=1e-9,
            abs_tol=1e-9,
        )
        and math.isclose(
            _finite_number(
                aggregates.get("maximum_abs_error"),
                "validation aggregates.maximum_abs_error",
            ),
            max(errors_seen),
            rel_tol=1e-9,
            abs_tol=1e-12,
        )
    )
    _record(
        checks,
        errors,
        "validation_aggregates",
        aggregate_matches,
        "validation aggregate values do not match the rows",
    )


def audit_candidate(
    manifest_path: Path,
    *,
    repository_root: Path | None = None,
    candidate_so: Path | None = None,
) -> dict[str, Any]:
    manifest_path = manifest_path.resolve()
    root = (repository_root or REPO_ROOT).resolve()
    checks: dict[str, bool] = {}
    errors: list[str] = []
    warnings: list[str] = []

    try:
        manifest = _read_object(manifest_path, "manifest")
        _record(
            checks,
            errors,
            "manifest_kind",
            manifest.get("kind") == EXPECTED_MANIFEST_KIND,
            f"manifest kind must be {EXPECTED_MANIFEST_KIND!r}",
        )
        _record(
            checks,
            errors,
            "development_status",
            manifest.get("status") == EXPECTED_DEVELOPMENT_STATUS
            and manifest.get("publish_allowed") is False,
            "candidate must remain explicitly marked as not released and not publishable",
        )

        candidate_spec = manifest.get("candidate")
        profile_spec = manifest.get("profile")
        validation_spec = manifest.get("validation")
        if not all(
            isinstance(value, dict)
            for value in (candidate_spec, profile_spec, validation_spec)
        ):
            raise ValueError("candidate, profile, and validation manifest sections are required")
        assert isinstance(candidate_spec, dict)
        assert isinstance(profile_spec, dict)
        assert isinstance(validation_spec, dict)

        candidate_sha = _sha256(candidate_spec.get("sha256"), "candidate.sha256")
        candidate_size = _positive_int(candidate_spec.get("size_bytes"), "candidate.size_bytes")
        _positive_int(candidate_spec.get("nwarp"), "candidate.nwarp")

        profile_path = _safe_relative_path(
            manifest_path.parent,
            profile_spec.get("file"),
            "profile.file",
        )
        expected_profile_sha = _sha256(profile_spec.get("sha256"), "profile.sha256")
        _record(
            checks,
            errors,
            "profile_file_exists",
            profile_path.is_file(),
            f"profile file is missing: {profile_path}",
        )
        if not profile_path.is_file():
            raise ValueError("cannot continue without the candidate profile")
        _record(
            checks,
            errors,
            "profile_sha256",
            sha256_file(profile_path) == expected_profile_sha,
            "candidate profile SHA-256 does not match the manifest",
        )

        raw_expected_shapes = manifest.get("expected_mma_shapes")
        if not isinstance(raw_expected_shapes, list) or not raw_expected_shapes:
            raise ValueError("expected_mma_shapes must be a non-empty array")
        expected_shapes = {
            _shape_key_from_mapping(item, f"expected_mma_shapes[{index}]")
            for index, item in enumerate(raw_expected_shapes)
        }
        if len(expected_shapes) != len(raw_expected_shapes):
            raise ValueError("expected_mma_shapes contains duplicates")

        profile = load_profile(profile_path)
        _validate_profile(
            profile,
            profile_spec,
            candidate_spec,
            expected_shapes,
            checks,
            errors,
        )

        validation_path = _safe_relative_path(
            manifest_path.parent,
            validation_spec.get("file"),
            "validation.file",
        )
        expected_validation_sha = _sha256(
            validation_spec.get("sha256"),
            "validation.sha256",
        )
        _record(
            checks,
            errors,
            "validation_file_exists",
            validation_path.is_file(),
            f"validation file is missing: {validation_path}",
        )
        if not validation_path.is_file():
            raise ValueError("cannot continue without the candidate recheck")
        _record(
            checks,
            errors,
            "validation_sha256",
            sha256_file(validation_path) == expected_validation_sha,
            "candidate recheck SHA-256 does not match the manifest",
        )
        validation = _read_object(validation_path, "validation")
        _validate_recheck(
            validation,
            validation_spec,
            candidate_spec,
            profile_spec,
            expected_shapes,
            checks,
            errors,
        )

        source_files = manifest.get("source_files")
        if not isinstance(source_files, list) or not source_files:
            raise ValueError("source_files must be a non-empty array")
        source_paths: set[Path] = set()
        source_ok = True
        for index, source in enumerate(source_files):
            if not isinstance(source, dict):
                raise ValueError(f"source_files[{index}] must be an object")
            source_path = _safe_relative_path(
                root,
                source.get("path"),
                f"source_files[{index}].path",
            )
            if source_path in source_paths:
                raise ValueError("source_files contains duplicate paths")
            source_paths.add(source_path)
            source_sha = _sha256(
                source.get("sha256"),
                f"source_files[{index}].sha256",
            )
            if not source_path.is_file() or sha256_file(source_path) != source_sha:
                source_ok = False
                errors.append(
                    f"source file is missing or changed: {source_path.relative_to(root)}"
                )
        checks["source_file_hashes"] = source_ok

        binary_checked = candidate_so is not None
        binary_matches = False
        if candidate_so is None:
            warnings.append(
                "candidate .so was not supplied; binary bytes and rebuild reproducibility "
                "remain unverified on this machine"
            )
        else:
            candidate_so = candidate_so.resolve()
            binary_matches = (
                candidate_so.is_file()
                and candidate_so.name == candidate_spec.get("file")
                and candidate_so.stat().st_size == candidate_size
                and sha256_file(candidate_so) == candidate_sha
            )
            _record(
                checks,
                errors,
                "candidate_binary_identity",
                binary_matches,
                "candidate .so name, size, or SHA-256 does not match the manifest",
            )

        return {
            "kind": "mxflashattn_mma_candidate_audit",
            "manifest": str(manifest_path),
            "status": manifest.get("status"),
            "publish_allowed": False,
            "candidate_binary_checked": binary_checked,
            "candidate_binary_matches": binary_matches if binary_checked else None,
            "rebuild_reproducibility_verified": False,
            "checks": checks,
            "warnings": warnings,
            "errors": errors,
            "pass": not errors,
        }
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
        errors.append(str(error))
        return {
            "kind": "mxflashattn_mma_candidate_audit",
            "manifest": str(manifest_path),
            "status": "invalid",
            "publish_allowed": False,
            "candidate_binary_checked": candidate_so is not None,
            "candidate_binary_matches": None,
            "rebuild_reproducibility_verified": False,
            "checks": checks,
            "warnings": warnings,
            "errors": errors,
            "pass": False,
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit a local v1.6 MMA candidate without publishing it."
    )
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--repository-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--candidate-so", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    result = audit_candidate(
        args.manifest,
        repository_root=args.repository_root,
        candidate_so=args.candidate_so,
    )
    rendered = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    raise SystemExit(0 if result["pass"] else 1)


if __name__ == "__main__":
    main()
