from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .policy import Backend, WorkloadShape


PROFILE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ProfilePoint:
    phase: str
    batch_size: int
    query_len: int
    kv_len: int
    head_dim: int
    gqa_ratio: int
    backend: Backend
    median_latency_ms: float
    sample_count: int

    def __post_init__(self) -> None:
        if self.phase not in ("prefill", "decode"):
            raise ValueError("profile phase must be 'prefill' or 'decode'")
        if self.backend not in ("vendor", "m1_prefill_chunked", "m1_split_kv"):
            raise ValueError(f"unsupported profile backend: {self.backend}")
        if min(self.batch_size, self.query_len, self.kv_len, self.head_dim, self.gqa_ratio) <= 0:
            raise ValueError("profile shape values must be positive")
        if not math.isfinite(self.median_latency_ms) or self.median_latency_ms <= 0:
            raise ValueError("median_latency_ms must be finite and positive")
        if self.sample_count <= 0:
            raise ValueError("sample_count must be positive")

    def matches(self, shape: WorkloadShape) -> bool:
        return (
            self.phase == shape.phase
            and self.batch_size == shape.batch_size
            and self.query_len == shape.query_len
            and self.kv_len == shape.kv_len
            and self.head_dim == shape.head_dim
            and self.gqa_ratio == shape.gqa_ratio
        )


@dataclass
class PerformanceProfile:
    """Portable, explicit benchmark profile for future dispatch calibration.

    A profile is inert until ``calibrated`` is true. Exact shape matching is
    intentional: local measurements must not silently become extrapolated
    production thresholds.
    """

    calibrated: bool = False
    environment: dict[str, str] = field(default_factory=dict)
    points: list[ProfilePoint] = field(default_factory=list)
    schema_version: int = PROFILE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != PROFILE_SCHEMA_VERSION:
            raise ValueError(f"unsupported profile schema version: {self.schema_version}")
        if not isinstance(self.calibrated, bool):
            raise TypeError("calibrated must be a boolean")
        if not isinstance(self.environment, dict) or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in self.environment.items()
        ):
            raise TypeError("environment must be a string map")
        if not isinstance(self.points, list) or not all(
            isinstance(point, ProfilePoint) for point in self.points
        ):
            raise TypeError("points must be a list of ProfilePoint values")
        identities = [
            (
                point.phase,
                point.batch_size,
                point.query_len,
                point.kv_len,
                point.head_dim,
                point.gqa_ratio,
                point.backend,
            )
            for point in self.points
        ]
        if len(set(identities)) != len(identities):
            raise ValueError("profile contains duplicate shape/backend points")

    def candidates(self, shape: WorkloadShape) -> list[ProfilePoint]:
        return [point for point in self.points if point.matches(shape)]

    def best_backend(
        self,
        shape: WorkloadShape,
        *,
        minimum_improvement_pct: float = 5.0,
    ) -> tuple[Backend, str] | None:
        if not self.calibrated:
            return None
        if minimum_improvement_pct < 0:
            raise ValueError("minimum_improvement_pct must be non-negative")
        candidates = self.candidates(shape)
        by_backend = {point.backend: point for point in candidates}
        vendor = by_backend.get("vendor")
        if vendor is None:
            return None
        fastest = min(candidates, key=lambda point: point.median_latency_ms)
        required = vendor.median_latency_ms * (1.0 - minimum_improvement_pct / 100.0)
        if fastest.backend == "vendor" or fastest.median_latency_ms > required:
            return "vendor", "profile_no_material_improvement"
        return fastest.backend, "profile_exact_shape_match"

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "calibrated": self.calibrated,
            "environment": dict(self.environment),
            "points": [asdict(point) for point in self.points],
        }


def save_profile(profile: PerformanceProfile, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(profile.as_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return destination


def load_profile(path: str | Path) -> PerformanceProfile:
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("profile root must be a JSON object")
    raw_points = payload.get("points", [])
    if not isinstance(raw_points, list) or not all(isinstance(point, dict) for point in raw_points):
        raise ValueError("profile points must be an array of objects")
    points = [ProfilePoint(**point) for point in raw_points]
    environment = payload.get("environment", {})
    if not isinstance(environment, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in environment.items()
    ):
        raise ValueError("profile environment must be a string map")
    calibrated = payload.get("calibrated", False)
    if not isinstance(calibrated, bool):
        raise ValueError("profile calibrated field must be a boolean")
    return PerformanceProfile(
        schema_version=int(payload.get("schema_version", -1)),
        calibrated=calibrated,
        environment=dict(environment),
        points=points,
    )
