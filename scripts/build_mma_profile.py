"""Build an exact-shape MMA dispatch profile from an interleaved C500 sweep."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

# Allow ``python scripts/build_mma_profile.py`` from the repository root.
# Without this bootstrap, Python puts ``scripts/`` (rather than the repository
# root) on sys.path and the local package cannot be imported.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mxflashattn.profile import PerformanceProfile, ProfilePoint, save_profile
from mxflashattn.mma_metadata import infer_mma_metadata


def build_profile(
    payload: dict,
    *,
    minimum_improvement_pct: float = 5.0,
    variant: str | None = None,
) -> PerformanceProfile:
    if payload.get("kind") == "mma_warp_variant_ab_same_process":
        return _build_warp_variant_profile(
            payload,
            minimum_improvement_pct=minimum_improvement_pct,
            variant=variant,
        )
    if payload.get("kind") != "mma_split_sweep_interleaved":
        raise ValueError("input is not an interleaved MMA split sweep")
    if payload.get("status") != "ok":
        raise ValueError("input sweep did not finish successfully")
    if minimum_improvement_pct < 0:
        raise ValueError("minimum_improvement_pct must be non-negative")

    settings = payload.get("settings", {})
    environment = {
        "device": str(payload.get("device", "unknown")),
        "torch": str(payload.get("torch", "unknown")),
        "source_kind": str(payload.get("kind")),
        "source_rounds": str(settings.get("rounds", "unknown")),
        "source_seed": str(settings.get("seed", "unknown")),
        "kv_heads": str(settings.get("kv_heads", "unknown")),
        "page_size": str(settings.get("page_size", "unknown")),
    }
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
        vendor = next((item for item in variants if item.get("splits") is None), None)
        # The current benchmark repeats vendor_ms on every MMA variant rather
        # than emitting a separate vendor row.  Keep support for both forms.
        if vendor is not None:
            vendor_ms = vendor.get("vendor_ms")
        elif variants:
            vendor_ms = variants[0].get("vendor_ms")
        else:
            vendor_ms = case.get("vendor_ms")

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
            and item["mma_ms"] > 0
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
    variant: str | None,
) -> PerformanceProfile:
    """Build one exact-shape profile from the multi-variant warp benchmark.

    The benchmark emits one row per split count, so vendor measurements repeat
    for the same logical shape.  Aggregate those rows before constructing
    ``ProfilePoint`` values; otherwise the profile would contain duplicate
    vendor identities and could not be loaded by ``PerformanceProfile``.
    """

    if payload.get("status") != "ok":
        raise ValueError("input warp benchmark did not finish successfully")
    if not variant:
        raise ValueError(
            "warp-variant profiles require --variant so the compiled build is explicit"
        )

    variants = payload.get("variants", [])
    if variant not in variants:
        raise ValueError(f"unknown warp benchmark variant: {variant}")
    metadata = payload.get("variant_metadata", {}).get(variant)
    if not isinstance(metadata, dict):
        raise ValueError(f"missing metadata for warp benchmark variant: {variant}")

    settings = payload.get("settings", {})
    environment = {
        "device": str(payload.get("device", "unknown")),
        "torch": str(payload.get("torch", "unknown")),
        "source_kind": str(payload.get("kind")),
        "source_rounds": str(settings.get("rounds", "unknown")),
        "source_seed": str(settings.get("seed", "unknown")),
        "kv_heads": str(settings.get("kv_heads", "unknown")),
        "page_size": str(settings.get("page_size", "unknown")),
        "mma_so": str(metadata.get("mma_so", variant)),
        "mma_variant": str(metadata.get("mma_variant", "unknown")),
    }
    if metadata.get("mma_nwarp") is not None:
        environment["mma_nwarp"] = str(metadata["mma_nwarp"])

    shape_rows: dict[
        tuple[int, int, int, int, int, int], dict[str, list[object]]
    ] = {}
    for case in payload.get("cases", []):
        case_variants = case.get("variants", {})
        quality = case.get("quality", {})
        vendor = case_variants.get("vendor")
        selected = case_variants.get(variant)
        selected_quality = quality.get(variant, {})
        if not isinstance(vendor, dict) or not isinstance(selected, dict):
            raise ValueError(f"missing vendor or selected variant data: {case}")
        vendor_ms = vendor.get("median_ms")
        selected_ms = selected.get("median_ms")
        if not isinstance(vendor_ms, (int, float)) or vendor_ms <= 0:
            raise ValueError(f"missing vendor latency for case: {case}")
        if not isinstance(selected_ms, (int, float)) or selected_ms <= 0:
            raise ValueError(f"missing selected variant latency for case: {case}")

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
        row["candidates"].append(
            {
                "median_ms": float(selected_ms),
                "splits": int(case["splits"]),
                "sample_count": int(
                    selected.get("sample_count", settings.get("rounds", 1))
                ),
                "all_finite": bool(selected_quality.get("all_finite", False)),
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
            and candidate["median_ms"] <= vendor_ms * required_ratio
        ]
        if not candidates:
            continue
        best = min(candidates, key=lambda candidate: candidate["median_ms"])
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
                mma_variant=environment["mma_variant"],
                mma_so=environment["mma_so"],
            )
        )

    return PerformanceProfile(
        calibrated=True,
        environment=environment,
        points=points,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-improvement-pct", type=float, default=5.0)
    parser.add_argument(
        "--variant",
        default=None,
        help="selected shared-object label for mma_warp_variant_ab_same_process",
    )
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    profile = build_profile(
        payload,
        minimum_improvement_pct=args.minimum_improvement_pct,
        variant=args.variant,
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
