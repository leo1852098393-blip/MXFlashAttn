"""Build an exact-shape MMA dispatch profile from an interleaved C500 sweep."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# Allow ``python scripts/build_mma_profile.py`` from the repository root.
# Without this bootstrap, Python puts ``scripts/`` (rather than the repository
# root) on sys.path and the local package cannot be imported.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mxflashattn.profile import PerformanceProfile, ProfilePoint, save_profile


def _mma_build_metadata(settings: dict) -> dict[str, str]:
    """Record the compiled MMA variant so profiles cannot cross-contaminate.

    ``mxmmadec.so`` is the repository's default two-warp build.  Explicit
    ``*_wN.so`` names are used by the C500 research builds.  Older sweep
    payloads do not carry this metadata; those remain loadable, but new
    profiles always identify the build variant.
    """
    raw_so = str(settings.get("mma_so", "unknown"))
    so_name = Path(raw_so).name
    raw_nwarp = settings.get("mma_nwarp")
    if raw_nwarp is not None:
        try:
            nwarp = int(raw_nwarp)
        except (TypeError, ValueError):
            nwarp = None
    else:
        match = re.search(r"(?:^|[_-])w([1-9][0-9]*)\.so$", so_name)
        if match:
            nwarp = int(match.group(1))
        elif so_name == "mxmmadec.so":
            nwarp = 2
        else:
            nwarp = None

    metadata = {"mma_so": so_name}
    if nwarp is not None:
        metadata["mma_nwarp"] = str(nwarp)
        metadata["mma_variant"] = f"nwarp{nwarp}"
    else:
        metadata["mma_variant"] = "unknown"
    return metadata


def build_profile(
    payload: dict,
    *,
    minimum_improvement_pct: float = 5.0,
) -> PerformanceProfile:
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
    environment.update(_mma_build_metadata(settings))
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
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    profile = build_profile(
        payload,
        minimum_improvement_pct=args.minimum_improvement_pct,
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
