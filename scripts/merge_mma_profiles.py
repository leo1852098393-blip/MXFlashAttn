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
    "mma_variant",
    "mma_nwarp",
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
