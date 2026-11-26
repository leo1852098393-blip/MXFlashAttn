"""Build an exact-shape MMA dispatch profile from an interleaved C500 sweep."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from itertools import product
from pathlib import Path

# Allow ``python scripts/build_mma_profile.py`` from the repository root.
# Without this bootstrap, Python puts ``scripts/`` (rather than the repository
# root) on sys.path and the local package cannot be imported.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mxflashattn.profile import PerformanceProfile, ProfilePoint, save_profile
from mxflashattn.mma_metadata import infer_mma_metadata


def _positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _positive_float(value: object, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{label} must be a finite positive number")
    return float(value)


def _quality_record(
    value: object,
    label: str,
    *,
    require_finite_output: bool = False,
) -> tuple[bool, float]:
    if not isinstance(value, dict) or not isinstance(value.get("all_finite"), bool):
        raise ValueError(f"{label} must contain a boolean all_finite field")
    all_finite = value["all_finite"]
    error = value.get("max_abs_err_vs_vendor")
    if (
        isinstance(error, bool)
        or not isinstance(error, (int, float))
        or (math.isnan(error) and all_finite)
        or error < 0
    ):
        raise ValueError(f"{label} has an invalid max_abs_err_vs_vendor")
    error = float(error)
    if all_finite and not math.isfinite(error):
        raise ValueError(f"{label} claims finite output but reports non-finite error")
    if require_finite_output and not all_finite:
        raise ValueError(f"{label} reports non-finite output")
    return all_finite, error


def _quality_records_match(left: object, right: object, *, label: str) -> None:
    left_finite, left_error = _quality_record(left, f"{label} case quality")
    right_finite, right_error = _quality_record(right, f"{label} variant quality")
    if left_finite != right_finite:
        raise ValueError(f"{label} quality status disagrees across sweep records")
    if math.isfinite(left_error) and math.isfinite(right_error):
        matches = math.isclose(left_error, right_error, rel_tol=1e-12, abs_tol=0.0)
    elif math.isnan(left_error) and math.isnan(right_error):
        matches = True
    else:
        matches = left_error == right_error
    if not matches:
        raise ValueError(f"{label} numerical error disagrees across sweep records")


def _manifest_sha256(manifest: dict[str, object]) -> str:
    encoded = json.dumps(
        manifest,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _optional_sha256(value: object, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-fA-F]{64}", value) is None:
        raise ValueError(f"{label} must be a 64-character hexadecimal SHA-256")
    return value.casefold()


def _positive_int_axis(settings: dict, key: str) -> list[int]:
    values = settings.get(key)
    if not isinstance(values, list) or not values:
        raise ValueError(f"sweep settings must declare a non-empty {key} axis")
    parsed = [_positive_int(value, f"settings.{key}") for value in values]
    if len(set(parsed)) != len(parsed):
        raise ValueError(f"sweep settings.{key} contains duplicate values")
    return parsed


def _validate_shape_metadata(
    case: dict,
    *,
    batch: int,
    seqlen: int,
    gq: int,
    kv_heads: int,
    head_dim: int,
    page_size: int,
) -> None:
    expected = {
        "batch": batch,
        "seqlen": seqlen,
        "gq": gq,
        "kv_heads": kv_heads,
        "q_heads": kv_heads * gq,
        "head_dim": head_dim,
        "page_size": page_size,
    }
    for key, value in expected.items():
        if _positive_int(case.get(key), f"case.{key}") != value:
            raise ValueError(f"case.{key} does not match declared sweep settings")


def _validate_split_sweep(payload: dict) -> dict[str, object]:
    schema_version = payload.get("schema_version", 1)
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version < 1
    ):
        raise ValueError("schema_version must be a positive integer")
    settings = payload.get("settings")
    if not isinstance(settings, dict):
        raise ValueError("sweep settings must be an object")
    batches = _positive_int_axis(settings, "batches")
    seqlens = _positive_int_axis(settings, "seqlens")
    gqs = _positive_int_axis(settings, "gq")
    splits = _positive_int_axis(settings, "splits")
    kv_heads = _positive_int(settings.get("kv_heads"), "settings.kv_heads")
    head_dim = _positive_int(settings.get("head_dim"), "settings.head_dim")
    page_size = _positive_int(settings.get("page_size"), "settings.page_size")
    rounds = _positive_int(settings.get("rounds"), "settings.rounds")
    warmup_rounds = settings.get("warmup_rounds")
    if schema_version >= 2:
        if (
            isinstance(warmup_rounds, bool)
            or not isinstance(warmup_rounds, int)
            or warmup_rounds < 0
        ):
            raise ValueError(
                "settings.warmup_rounds must be a non-negative integer"
            )
    expected_shapes = set(product(batches, seqlens, gqs))

    cases = payload.get("cases")
    if not isinstance(cases, list):
        raise ValueError("sweep cases must be an array")
    actual_shapes = set()
    vendor_ms_by_shape = {}
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("sweep cases must contain objects")
        batch = _positive_int(case.get("batch"), "case.batch")
        seqlen = _positive_int(case.get("seqlen"), "case.seqlen")
        gq = _positive_int(case.get("gq"), "case.gq")
        shape_key = (batch, seqlen, gq)
        if shape_key not in expected_shapes:
            raise ValueError(f"sweep contains an undeclared logical shape: {shape_key}")
        if shape_key in actual_shapes:
            raise ValueError(f"sweep contains a duplicate logical shape: {shape_key}")
        actual_shapes.add(shape_key)
        _validate_shape_metadata(
            case,
            batch=batch,
            seqlen=seqlen,
            gq=gq,
            kv_heads=kv_heads,
            head_dim=head_dim,
            page_size=page_size,
        )

        variants = case.get("variants")
        if not isinstance(variants, list):
            raise ValueError(f"sweep variants must be an array for shape {shape_key}")
        by_split = {}
        explicit_vendor = []
        for item in variants:
            if not isinstance(item, dict):
                raise ValueError(f"sweep variant must be an object for shape {shape_key}")
            if item.get("splits") is None:
                explicit_vendor.append(item)
                continue
            split = _positive_int(item.get("splits"), "variant.splits")
            if split in by_split:
                raise ValueError(f"duplicate split={split} for shape {shape_key}")
            by_split[split] = item
        if len(explicit_vendor) > 1:
            raise ValueError(f"duplicate vendor rows for shape {shape_key}")
        if set(by_split) != set(splits):
            raise ValueError(
                f"incomplete split matrix for shape {shape_key}: "
                f"expected {sorted(splits)}, got {sorted(by_split)}"
            )

        case_quality = case.get("quality")
        expected_quality_keys = {f"mma_s{split}" for split in splits} | {"vendor"}
        if not isinstance(case_quality, dict) or set(case_quality) != expected_quality_keys:
            raise ValueError(f"missing quality data for shape {shape_key}")
        _quality_record(
            case_quality["vendor"],
            f"vendor quality for shape {shape_key}",
            require_finite_output=True,
        )
        timing_samples = case.get("timing_samples_ms")
        if schema_version >= 2:
            if (
                not isinstance(timing_samples, dict)
                or set(timing_samples) != expected_quality_keys
            ):
                raise ValueError(
                    f"timing samples are incomplete for shape {shape_key}"
                )
            for label, values in timing_samples.items():
                if not isinstance(values, list) or len(values) != rounds:
                    raise ValueError(
                        f"{label} timing samples are incomplete for shape {shape_key}"
                    )
                if any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value <= 0
                    for value in values
                ):
                    raise ValueError(
                        f"{label} has invalid timing samples for shape {shape_key}"
                    )

        vendor_latencies = []
        for split, item in by_split.items():
            mma_ms = _positive_float(item.get("mma_ms"), f"split={split}.mma_ms")
            if item.get("vendor_ms") is not None:
                vendor_latencies.append(
                    _positive_float(item["vendor_ms"], f"split={split}.vendor_ms")
                )
            sample_count = _positive_int(
                item.get("sample_count"), f"split={split}.sample_count"
            )
            if sample_count != rounds:
                raise ValueError(
                    f"split={split} sample_count={sample_count} does not match "
                    f"settings.rounds={rounds} for shape {shape_key}"
                )
            if schema_version >= 2:
                measured_median = statistics.median(
                    float(value)
                    for value in timing_samples[f"mma_s{split}"]
                )
                if not math.isclose(
                    mma_ms,
                    measured_median,
                    rel_tol=1e-9,
                    abs_tol=1e-12,
                ):
                    raise ValueError(
                        f"split={split} median does not match timing samples "
                        f"for shape {shape_key}"
                    )
            _quality_records_match(
                case_quality[f"mma_s{split}"],
                item.get("quality"),
                label=f"shape {shape_key}, split={split}",
            )
        for item in explicit_vendor:
            _positive_float(item.get("vendor_ms"), "vendor.vendor_ms")
            sample_count = _positive_int(
                item.get("sample_count"), "vendor.sample_count"
            )
            if sample_count != rounds:
                raise ValueError(
                    f"vendor sample_count={sample_count} does not match "
                    f"settings.rounds={rounds} for shape {shape_key}"
                )
            _quality_records_match(
                case_quality["vendor"],
                item.get("quality"),
                label=f"shape {shape_key}, vendor",
            )
            vendor_latencies.append(float(item["vendor_ms"]))

        if not vendor_latencies:
            raise ValueError(f"missing vendor latency for shape {shape_key}")
        if any(
            not math.isclose(value, vendor_latencies[0], rel_tol=1e-9, abs_tol=1e-12)
            for value in vendor_latencies[1:]
        ):
            raise ValueError(f"vendor latency differs across splits for shape {shape_key}")
        if schema_version >= 2:
            measured_vendor_median = statistics.median(
                float(value) for value in timing_samples["vendor"]
            )
            if not math.isclose(
                vendor_latencies[0],
                measured_vendor_median,
                rel_tol=1e-9,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    f"vendor median does not match timing samples for shape {shape_key}"
                )
        vendor_ms_by_shape[shape_key] = vendor_latencies[0]

    if actual_shapes != expected_shapes:
        missing = sorted(expected_shapes - actual_shapes)
        raise ValueError(f"sweep is missing declared logical shapes: {missing}")
    manifest = {
        "kind": "mma_split_sweep_interleaved",
        "batches": sorted(batches),
        "seqlens": sorted(seqlens),
        "gq": sorted(gqs),
        "splits": sorted(splits),
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "page_size": page_size,
        "rounds": rounds,
    }
    if schema_version >= 2:
        manifest.update(
            {
                "schema_version": schema_version,
                "warmup_rounds": warmup_rounds,
            }
        )
    return {
        "settings": settings,
        "schema_version": schema_version,
        "logical_shape_count": len(expected_shapes),
        "split_configuration_count": len(expected_shapes) * len(splits),
        "rounds": rounds,
        "manifest_sha256": _manifest_sha256(manifest),
        "vendor_ms_by_shape": vendor_ms_by_shape,
    }


def _validate_warp_sweep(
    payload: dict, *, variant: str, all_variants: bool = False
) -> dict[str, object]:
    settings = payload.get("settings")
    if not isinstance(settings, dict):
        raise ValueError("sweep settings must be an object")
    batches = _positive_int_axis(settings, "batches")
    seqlens = _positive_int_axis(settings, "seqlens")
    gqs = _positive_int_axis(settings, "gq")
    splits = _positive_int_axis(settings, "splits")
    kv_heads = _positive_int(settings.get("kv_heads"), "settings.kv_heads")
    head_dim = _positive_int(settings.get("head_dim"), "settings.head_dim")
    page_size = _positive_int(settings.get("page_size"), "settings.page_size")
    rounds = _positive_int(settings.get("rounds"), "settings.rounds")
    expected_variants = payload.get("variants")
    if not isinstance(expected_variants, list) or not expected_variants:
        raise ValueError("warp sweep variants are missing or duplicated")
    if not all(
        isinstance(item, str) and item and item != "vendor"
        for item in expected_variants
    ):
        raise ValueError("warp sweep variants are missing or duplicated")
    if not all_variants and variant not in expected_variants:
        raise ValueError("warp sweep variants are missing or duplicated")
    if len(set(expected_variants)) != len(expected_variants):
        raise ValueError("warp sweep variants are missing or duplicated")
    expected_configurations = set(product(batches, seqlens, gqs, splits))
    cases = payload.get("cases")
    if not isinstance(cases, list):
        raise ValueError("sweep cases must be an array")
    actual_configurations = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("sweep cases must contain objects")
        batch = _positive_int(case.get("batch"), "case.batch")
        seqlen = _positive_int(case.get("seqlen"), "case.seqlen")
        gq = _positive_int(case.get("gq"), "case.gq")
        split = _positive_int(case.get("splits"), "case.splits")
        config_key = (batch, seqlen, gq, split)
        if config_key not in expected_configurations:
            raise ValueError(f"sweep contains an undeclared configuration: {config_key}")
        if config_key in actual_configurations:
            raise ValueError(f"sweep contains a duplicate configuration: {config_key}")
        actual_configurations.add(config_key)
        _validate_shape_metadata(
            case,
            batch=batch,
            seqlen=seqlen,
            gq=gq,
            kv_heads=kv_heads,
            head_dim=head_dim,
            page_size=page_size,
        )

        measured = case.get("variants")
        quality = case.get("quality")
        required = set(expected_variants) | {"vendor"}
        if not isinstance(measured, dict) or set(measured) != required:
            raise ValueError(
                f"incomplete backend measurements for configuration {config_key}"
            )
        if not isinstance(quality, dict) or set(quality) != required:
            raise ValueError(
                f"incomplete numerical quality data for configuration {config_key}"
            )
        for label, result in measured.items():
            if not isinstance(result, dict):
                raise ValueError(f"invalid timing result for {label} at {config_key}")
            median_ms = _positive_float(result.get("median_ms"), f"{label}.median_ms")
            if _positive_int(result.get("sample_count"), f"{label}.sample_count") != rounds:
                raise ValueError(
                    f"{label} sample_count does not match settings.rounds at {config_key}"
                )
            samples = result.get("timing_samples_ms")
            if not isinstance(samples, list) or len(samples) != rounds:
                raise ValueError(f"{label} timing samples are incomplete at {config_key}")
            if any(
                isinstance(sample, bool)
                or not isinstance(sample, (int, float))
                or not math.isfinite(sample)
                or sample <= 0
                for sample in samples
            ):
                raise ValueError(f"{label} has invalid timing samples at {config_key}")
            measured_median = statistics.median(float(sample) for sample in samples)
            if not math.isclose(
                median_ms,
                measured_median,
                rel_tol=1e-9,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    f"{label} median does not match timing samples at {config_key}"
                )
            _quality_record(
                quality[label],
                f"{label} quality at {config_key}",
                require_finite_output=label == "vendor",
            )

    if actual_configurations != expected_configurations:
        missing = sorted(expected_configurations - actual_configurations)
        raise ValueError(f"sweep is missing declared configurations: {missing}")
    manifest = {
        "kind": "mma_warp_variant_ab_same_process",
        "batches": sorted(batches),
        "seqlens": sorted(seqlens),
        "gq": sorted(gqs),
        "splits": sorted(splits),
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "page_size": page_size,
        "rounds": rounds,
        "variants": sorted(expected_variants),
    }
    return {
        "settings": settings,
        "logical_shape_count": len(batches) * len(seqlens) * len(gqs),
        "split_configuration_count": len(expected_configurations),
        "rounds": rounds,
        "manifest_sha256": _manifest_sha256(manifest),
    }


def build_profile(
    payload: dict,
    *,
    minimum_improvement_pct: float = 5.0,
    max_abs_error: float = 1e-2,
    variant: str | None = None,
    all_variants: bool = False,
) -> PerformanceProfile:
    if (
        isinstance(minimum_improvement_pct, bool)
        or not isinstance(minimum_improvement_pct, (int, float))
        or not math.isfinite(minimum_improvement_pct)
        or minimum_improvement_pct < 0
        or minimum_improvement_pct >= 100
    ):
        raise ValueError("minimum_improvement_pct must be finite and in [0, 100)")
    if (
        isinstance(max_abs_error, bool)
        or not isinstance(max_abs_error, (int, float))
        or not math.isfinite(max_abs_error)
        or max_abs_error < 0
    ):
        raise ValueError("max_abs_error must be finite and non-negative")
    if payload.get("kind") == "mma_warp_variant_ab_same_process":
        return _build_warp_variant_profile(
            payload,
            minimum_improvement_pct=minimum_improvement_pct,
            max_abs_error=float(max_abs_error),
            variant=variant,
            all_variants=all_variants,
        )
    if payload.get("kind") != "mma_split_sweep_interleaved":
        raise ValueError("input is not an interleaved MMA split sweep")
    if payload.get("status") != "ok":
        raise ValueError("input sweep did not finish successfully")
    validation = _validate_split_sweep(payload)
    settings = validation["settings"]
    environment = {
        "device": str(payload.get("device", "unknown")),
        "torch": str(payload.get("torch", "unknown")),
        "source_kind": str(payload.get("kind")),
        "source_rounds": str(settings.get("rounds", "unknown")),
        "source_seed": str(settings.get("seed", "unknown")),
        "source_logical_shape_count": str(validation["logical_shape_count"]),
        "source_split_configuration_count": str(
            validation["split_configuration_count"]
        ),
        "source_manifest_sha256": str(validation["manifest_sha256"]),
        "source_max_abs_error": repr(float(max_abs_error)),
        "kv_heads": str(settings.get("kv_heads", "unknown")),
        "page_size": str(settings.get("page_size", "unknown")),
    }
    source = payload.get("source")
    if isinstance(source, dict):
        for key in ("mma_so_sha256", "benchmark_sha256"):
            value = source.get(key)
            if isinstance(value, str) and value:
                environment[key] = value
    manifest_sha256 = payload.get("experiment_manifest_sha256")
    if isinstance(manifest_sha256, str) and manifest_sha256:
        environment["experiment_manifest_sha256"] = manifest_sha256
    environment.update(
        infer_mma_metadata(
            settings.get("mma_so", "unknown"),
            nwarp=settings.get("mma_nwarp"),
            variant=settings.get("mma_variant"),
        )
    )
    mma_metadata = {
        key: value
        for key, value in environment.items()
        if key in {"mma_variant", "mma_so"}
        and value not in {"", "unknown"}
    }
    points: list[ProfilePoint] = []
    required_ratio = 1.0 - minimum_improvement_pct / 100.0

    for case in payload.get("cases", []):
        variants = case.get("variants", [])
        shape_key = (
            int(case["batch"]),
            int(case["seqlen"]),
            int(case["gq"]),
        )
        vendor_ms = validation["vendor_ms_by_shape"][shape_key]

        if not isinstance(vendor_ms, (int, float)) or vendor_ms <= 0:
            raise ValueError(f"missing vendor latency for case: {case}")
        if not case.get("quality", {}).get("vendor", {}).get("all_finite", True):
            raise ValueError(f"vendor result is non-finite for case: {case}")

        shape = {
            "phase": "decode",
            "batch_size": int(case["batch"]),
            "query_len": 1,
            "kv_len": int(case["seqlen"]),
            "head_dim": int(case["head_dim"]),
            "gqa_ratio": int(case["gq"]),
        }
        sample_count = int(
            max(
                int(item.get("sample_count", 0))
                for item in variants
                if item.get("sample_count") is not None
            )
            if variants
            else 0
        )
        points.append(
            ProfilePoint(
                **shape,
                backend="vendor",
                median_latency_ms=float(vendor_ms),
                sample_count=max(sample_count, 1),
            )
        )

        mma_variants = [
            item
            for item in variants
            if item.get("splits") is not None
            and item.get("quality", {}).get("all_finite", False)
            and isinstance(item.get("mma_ms"), (int, float))
            and math.isfinite(item["mma_ms"])
            and item["mma_ms"] > 0
            and item.get("quality", {}).get("max_abs_err_vs_vendor", math.inf)
            <= max_abs_error
        ]
        if not mma_variants:
            continue
        best = min(mma_variants, key=lambda item: item["mma_ms"])
        ratio = float(best["mma_ms"]) / float(vendor_ms)
        if ratio > required_ratio:
            continue
        points.append(
            ProfilePoint(
                **shape,
                backend="mma_split_kv",
                median_latency_ms=float(best["mma_ms"]),
                sample_count=int(best.get("sample_count", sample_count or 1)),
                mma_splits=int(best["splits"]),
                **mma_metadata,
            )
        )

    return PerformanceProfile(
        calibrated=True,
        environment=environment,
        points=points,
    )


def _build_warp_variant_profile(
    payload: dict,
    *,
    minimum_improvement_pct: float,
    max_abs_error: float,
    variant: str | None,
    all_variants: bool = False,
) -> PerformanceProfile:
    """Build one exact-shape profile from the multi-variant warp benchmark.

    The benchmark emits one row per split count, so vendor measurements repeat
    for the same logical shape.  Aggregate those rows before constructing
    ``ProfilePoint`` values; otherwise the profile would contain duplicate
    vendor identities and could not be loaded by ``PerformanceProfile``.
    """

    if payload.get("status") != "ok":
        raise ValueError("input warp benchmark did not finish successfully")
    if not variant and not all_variants:
        raise ValueError(
            "warp-variant profiles require --variant so the compiled build is explicit"
        )

    validation = _validate_warp_sweep(
        payload, variant=variant, all_variants=all_variants
    )
    variants = payload.get("variants", [])
    variant_metadata = payload.get("variant_metadata", {})
    if all_variants:
        selected_labels = list(variants)
        metadata = {}
    else:
        if variant not in variants:
            raise ValueError(f"unknown warp benchmark variant: {variant}")
        selected_labels = [variant]
        metadata = variant_metadata.get(variant)
        if not isinstance(metadata, dict):
            raise ValueError(
                f"missing metadata for warp benchmark variant: {variant}"
            )

    settings = payload.get("settings", {})
    environment = {
        "device": str(payload.get("device", "unknown")),
        "torch": str(payload.get("torch", "unknown")),
        "source_kind": str(payload.get("kind")),
        "source_rounds": str(settings.get("rounds", "unknown")),
        "source_seed": str(settings.get("seed", "unknown")),
        "source_logical_shape_count": str(validation["logical_shape_count"]),
        "source_split_configuration_count": str(
            validation["split_configuration_count"]
        ),
        "source_manifest_sha256": str(validation["manifest_sha256"]),
        "source_max_abs_error": repr(float(max_abs_error)),
        "kv_heads": str(settings.get("kv_heads", "unknown")),
        "page_size": str(settings.get("page_size", "unknown")),
        "mma_so": str(metadata.get("mma_so", variant)),
        "mma_variant": str(metadata.get("mma_variant", "unknown")),
    }
    if all_variants:
        # The profile dispatches to more than one compiled build, so the
        # environment cannot name a single shared object.  Every point carries
        # the identity of the build it selected.
        environment["mma_so"] = "mixed"
        environment["mma_variant"] = "mixed"
    else:
        so_sha256 = _optional_sha256(
            metadata.get("so_sha256"),
            f"variant_metadata.{variant}.so_sha256",
        )
        if so_sha256 is not None:
            environment["mma_so_sha256"] = so_sha256
        if metadata.get("mma_nwarp") is not None:
            environment["mma_nwarp"] = str(metadata["mma_nwarp"])

    shape_rows: dict[
        tuple[int, int, int, int, int, int], dict[str, list[object]]
    ] = {}
    for case in payload.get("cases", []):
        case_variants = case.get("variants", {})
        quality = case.get("quality", {})
        vendor = case_variants.get("vendor")
        if not isinstance(vendor, dict):
            raise ValueError(f"missing vendor data for case: {case}")
        vendor_ms = vendor.get("median_ms")
        if not isinstance(vendor_ms, (int, float)) or vendor_ms <= 0:
            raise ValueError(f"missing vendor latency for case: {case}")

        shape = (
            1,
            int(case["batch"]),
            int(case["seqlen"]),
            int(case["head_dim"]),
            int(case["gq"]),
            int(case["splits"]),
        )
        row = shape_rows.setdefault(
            shape[:-1], {"vendor": [], "vendor_samples": [], "candidates": []}
        )
        row["vendor"].append(vendor_ms)
        row["vendor_samples"].append(
            int(vendor.get("sample_count", settings.get("rounds", 1)))
        )
        for label in selected_labels:
            selected = case_variants.get(label)
            selected_quality = quality.get(label, {})
            if not isinstance(selected, dict):
                raise ValueError(f"missing {label} data for case: {case}")
            selected_ms = selected.get("median_ms")
            if not isinstance(selected_ms, (int, float)) or selected_ms <= 0:
                raise ValueError(f"missing {label} latency for case: {case}")
            row["candidates"].append(
                {
                    "median_ms": float(selected_ms),
                    "splits": int(case["splits"]),
                    "sample_count": int(
                        selected.get("sample_count", settings.get("rounds", 1))
                    ),
                    "all_finite": bool(selected_quality.get("all_finite", False)),
                    "max_abs_err_vs_vendor": float(
                        selected_quality.get("max_abs_err_vs_vendor", math.inf)
                    ),
                    "variant": label,
                }
            )

    points: list[ProfilePoint] = []
    required_ratio = 1.0 - minimum_improvement_pct / 100.0
    for (query_len, batch, seqlen, head_dim, gq), row in sorted(shape_rows.items()):
        vendor_ms = float(statistics.median(row["vendor"]))
        points.append(
            ProfilePoint(
                phase="decode",
                batch_size=batch,
                query_len=query_len,
                kv_len=seqlen,
                head_dim=head_dim,
                gqa_ratio=gq,
                backend="vendor",
                median_latency_ms=vendor_ms,
                sample_count=max(1, max(row["vendor_samples"])),
            )
        )
        candidates = [
            candidate
            for candidate in row["candidates"]
            if candidate["all_finite"]
            and candidate["max_abs_err_vs_vendor"] <= max_abs_error
            and candidate["median_ms"] <= vendor_ms * required_ratio
        ]
        if not candidates:
            continue
        best = min(candidates, key=lambda candidate: candidate["median_ms"])
        best_metadata = variant_metadata.get(best["variant"], {})
        points.append(
            ProfilePoint(
                phase="decode",
                batch_size=batch,
                query_len=query_len,
                kv_len=seqlen,
                head_dim=head_dim,
                gqa_ratio=gq,
                backend="mma_split_kv",
                median_latency_ms=float(best["median_ms"]),
                sample_count=int(best["sample_count"]),
                mma_splits=int(best["splits"]),
                mma_variant=str(
                    best_metadata.get("mma_variant", best["variant"])
                ),
                mma_so=str(best_metadata.get("mma_so", best["variant"])),
            )
        )

    return PerformanceProfile(
        calibrated=True,
        environment=environment,
        points=points,
    )


def build_multi_sweep_profile(
    payloads: list[dict],
    *,
    minimum_improvement_pct: float = 5.0,
    max_abs_error: float = 1e-2,
) -> PerformanceProfile:
    """Build one exact-shape profile from several interleaved split sweeps.

    Every sweep measures one compiled build over the same shape grid.  The
    profile selects, per exact shape, the fastest candidate across all of the
    builds that still passes the improvement gate and the numerical gate, and
    records which build won.  The vendor reference of a shape is the median of
    the vendor measurements of that shape across the sweeps.
    """

    if not payloads:
        raise ValueError("at least one sweep is required")
    required_ratio = 1.0 - minimum_improvement_pct / 100.0
    shape_rows: dict[tuple[int, int, int, int], dict[str, list]] = {}
    environment: dict[str, str] = {}
    for payload in payloads:
        if payload.get("kind") != "mma_split_sweep_interleaved":
            raise ValueError("input is not an interleaved MMA split sweep")
        if payload.get("status") != "ok":
            raise ValueError("input sweep did not finish successfully")
        validation = _validate_split_sweep(payload)
        settings = validation["settings"]
        metadata = infer_mma_metadata(
            settings.get("mma_so", "unknown"),
            nwarp=settings.get("mma_nwarp"),
            variant=settings.get("mma_variant"),
        )
        so_name = str(metadata.get("mma_so") or settings.get("mma_so", "unknown"))
        label = str(
            metadata.get("mma_variant")
            or settings.get("mma_variant")
            or so_name
        )
        source = payload.get("source")
        if isinstance(source, dict):
            digest = source.get("mma_so_sha256")
            if isinstance(digest, str) and digest:
                environment[f"mma_so_sha256::{label}"] = digest
        for case in payload.get("cases", []):
            key = (
                int(case["head_dim"]),
                int(case["batch"]),
                int(case["seqlen"]),
                int(case["gq"]),
            )
            row = shape_rows.setdefault(key, {"vendor": [], "candidates": []})
            vendor_ms = validation["vendor_ms_by_shape"].get(
                (int(case["batch"]), int(case["seqlen"]), int(case["gq"]))
            )
            if not isinstance(vendor_ms, (int, float)) or vendor_ms <= 0:
                raise ValueError(f"missing vendor latency for case: {case}")
            row["vendor"].append(float(vendor_ms))
            for item in case.get("variants", []):
                if item.get("splits") is None:
                    continue
                quality = item.get("quality", {})
                if not quality.get("all_finite", False):
                    continue
                if quality.get("max_abs_err_vs_vendor", math.inf) > max_abs_error:
                    continue
                mma_ms = item.get("mma_ms")
                if not isinstance(mma_ms, (int, float)) or not math.isfinite(mma_ms):
                    continue
                if mma_ms <= 0:
                    continue
                row["candidates"].append(
                    {
                        "median_ms": float(mma_ms),
                        "splits": int(item["splits"]),
                        "sample_count": int(item.get("sample_count", 0) or 0),
                        "variant": label,
                        "mma_so": so_name,
                    }
                )

    points: list[ProfilePoint] = []
    for (head_dim, batch, seqlen, gq), row in sorted(shape_rows.items()):
        vendor_ms = statistics.median(row["vendor"])
        points.append(
            ProfilePoint(
                phase="decode",
                batch_size=batch,
                query_len=1,
                kv_len=seqlen,
                head_dim=head_dim,
                gqa_ratio=gq,
                backend="vendor",
                median_latency_ms=float(vendor_ms),
                sample_count=max(1, len(row["vendor"])),
            )
        )
        candidates = [
            candidate
            for candidate in row["candidates"]
            if candidate["median_ms"] <= vendor_ms * required_ratio
        ]
        if not candidates:
            continue
        best = min(candidates, key=lambda candidate: candidate["median_ms"])
        points.append(
            ProfilePoint(
                phase="decode",
                batch_size=batch,
                query_len=1,
                kv_len=seqlen,
                head_dim=head_dim,
                gqa_ratio=gq,
                backend="mma_split_kv",
                median_latency_ms=float(best["median_ms"]),
                sample_count=max(1, int(best["sample_count"])),
                mma_splits=int(best["splits"]),
                mma_variant=str(best["variant"]),
                mma_so=str(best["mma_so"]),
            )
        )

    environment.update(
        {
            "source_kind": "mma_split_sweep_interleaved_multi",
            "source_sweeps": str(len(payloads)),
            "mma_so": "mixed",
            "mma_variant": "mixed",
        }
    )
    return PerformanceProfile(
        calibrated=True,
        environment=environment,
        points=points,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path)
    parser.add_argument(
        "--split-sweeps",
        type=Path,
        nargs="+",
        default=None,
        help=(
            "several interleaved split sweeps of different compiled builds; "
            "the profile selects the fastest build per exact shape"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-improvement-pct", type=float, default=5.0)
    parser.add_argument(
        "--max-abs-error",
        type=float,
        default=1e-2,
        help="maximum absolute error vs vendor for an MMA profile candidate",
    )
    parser.add_argument(
        "--variant",
        default=None,
        help="selected shared-object label for mma_warp_variant_ab_same_process",
    )
    parser.add_argument(
        "--all-variants",
        action="store_true",
        help=(
            "profile every measured variant and select the fastest candidate "
            "per exact shape (mma_warp_variant_ab_same_process)"
        ),
    )
    args = parser.parse_args()

    if args.split_sweeps:
        if args.input:
            raise SystemExit("use either --input or --split-sweeps, not both")
        payloads = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in args.split_sweeps
        ]
        profile = build_multi_sweep_profile(
            payloads,
            minimum_improvement_pct=args.minimum_improvement_pct,
            max_abs_error=args.max_abs_error,
        )
    else:
        if not args.input:
            raise SystemExit("--input or --split-sweeps is required")
        payload = json.loads(args.input.read_text(encoding="utf-8"))
        profile = build_profile(
            payload,
            minimum_improvement_pct=args.minimum_improvement_pct,
            max_abs_error=args.max_abs_error,
            variant=args.variant,
            all_variants=args.all_variants,
        )
    save_profile(profile, args.output)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "points": len(profile.points),
                "mma_points": sum(
                    point.backend == "mma_split_kv" for point in profile.points
                ),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
