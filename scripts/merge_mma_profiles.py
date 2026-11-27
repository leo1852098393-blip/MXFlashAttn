"""Merge calibrated exact-shape MMA profiles without unsafe extrapolation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mxflashattn.profile import PerformanceProfile, ProfilePoint, load_profile, save_profile


_COMPATIBLE_ENVIRONMENT_KEYS = (
    "device",
    "torch",
    "source_kind",
    "kv_heads",
    "page_size",
)


def merge_profiles(profiles: list[PerformanceProfile]) -> PerformanceProfile:
    """Merge profiles from the same runtime environment.

    Each profile remains exact-shape only. Duplicate shape/backend identities
    are rejected instead of silently preferring one experiment.
    """

    if not profiles:
        raise ValueError("at least one profile is required")
    if any(not profile.calibrated for profile in profiles):
        raise ValueError("all input profiles must be calibrated")

    for key in _COMPATIBLE_ENVIRONMENT_KEYS:
        values = {
            profile.environment.get(key, "unknown")
            for profile in profiles
        }
        if len(values) > 1:
            raise ValueError(
                f"incompatible profile environment for {key}: {sorted(values)}"
            )

    # Different compiled variants may share one merged profile, but only when
    # every MMA point carries its own identity.  Legacy profiles that only
    # identify the variant globally remain deliberately incompatible.
    for key, point_field in (
        ("mma_variant", "mma_variant"),
        ("mma_so", "mma_so"),
        ("mma_nwarp", "mma_variant"),
    ):
        values = {
            profile.environment.get(key, "unknown")
            for profile in profiles
        }
        if len(values) <= 1:
            continue
        mma_points = [
            point
            for profile in profiles
            for point in profile.points
            if point.backend == "mma_split_kv"
        ]
        if not mma_points or any(
            getattr(point, point_field) is None for point in mma_points
        ):
            raise ValueError(
                f"incompatible profile environment for {key}: {sorted(values)}"
            )

    points: list[ProfilePoint] = []
    identities: set[tuple[object, ...]] = set()
    input_descriptions: list[str] = []
    for index, profile in enumerate(profiles, start=1):
        input_descriptions.append(
            profile.environment.get("source_seed", f"profile_{index}")
        )
        for point in profile.points:
            identity = (
                point.phase,
                point.batch_size,
                point.query_len,
                point.kv_len,
                point.head_dim,
                point.gqa_ratio,
                point.backend,
                point.mma_variant,
                point.mma_so,
            )
            if identity in identities:
                raise ValueError(
                    "duplicate shape/backend point while merging profiles: "
                    f"{identity}"
                )
            identities.add(identity)
            points.append(point)

    environment = {
        key: profiles[0].environment.get(key, "unknown")
        for key in _COMPATIBLE_ENVIRONMENT_KEYS
    }
    for key in ("mma_variant", "mma_so", "mma_nwarp"):
        values = {
            profile.environment.get(key, "unknown")
            for profile in profiles
        }
        if len(values) == 1:
            environment[key] = next(iter(values))
        else:
            environment[key] = "mixed"
    # The digest of the shared object is the runtime's identity check: the
    # decoder adapter refuses a profile whose digest does not match the
    # extension it is about to load.  It is only carried when every input
    # profile was measured against the same build.
    so_sha256_values = {
        profile.environment.get("mma_so_sha256", "unknown")
        for profile in profiles
    }
    if len(so_sha256_values) == 1:
        environment["mma_so_sha256"] = next(iter(so_sha256_values))
    environment.update(
        {
            "source_kind": "mma_split_sweep_interleaved_merged",
            "source_profiles": str(len(profiles)),
            "source_seeds": ",".join(input_descriptions),
            "source_rounds": ",".join(
                profile.environment.get("source_rounds", "unknown")
                for profile in profiles
            ),
        }
    )
    return PerformanceProfile(
        calibrated=True,
        environment=environment,
        points=points,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    profiles = [load_profile(path) for path in args.input]
    merged = merge_profiles(profiles)
    save_profile(merged, args.output)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "input_profiles": len(profiles),
                "points": len(merged.points),
                "mma_points": sum(
                    point.backend == "mma_split_kv" for point in merged.points
                ),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
