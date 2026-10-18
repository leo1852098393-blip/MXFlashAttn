from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Iterable


def percentile(values: Iterable[float], quantile: float) -> float | None:
    """Return a linearly interpolated percentile for finite samples."""
    samples = [float(value) for value in values]
    if not samples:
        return None
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be between 0 and 1")
    if not all(math.isfinite(value) for value in samples):
        raise ValueError("percentile samples must be finite")
    ordered = sorted(samples)
    rank = (len(ordered) - 1) * quantile
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


@dataclass(frozen=True)
class LatencySummary:
    sample_count: int
    median_ms: float | None
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    min_ms: float | None
    max_ms: float | None

    def as_dict(self) -> dict[str, float | int | None]:
        return {
            "sample_count": self.sample_count,
            "median_ms": self.median_ms,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
            "min_ms": self.min_ms,
            "max_ms": self.max_ms,
        }


def summarize_latency(values: Iterable[float]) -> LatencySummary:
    samples = [float(value) for value in values]
    if not all(math.isfinite(value) and value >= 0 for value in samples):
        raise ValueError("latency samples must be finite and non-negative")
    return LatencySummary(
        sample_count=len(samples),
        median_ms=statistics.median(samples) if samples else None,
        p50_ms=percentile(samples, 0.50),
        p95_ms=percentile(samples, 0.95),
        p99_ms=percentile(samples, 0.99),
        min_ms=min(samples) if samples else None,
        max_ms=max(samples) if samples else None,
    )


@dataclass(frozen=True)
class TTFTSummary:
    request_count: int
    first_token_count: int
    finished_count: int
    ttft_ms: LatencySummary
    finish_latency_ms: LatencySummary
    tokens_per_second_median: float | None

    def as_dict(self) -> dict[str, object]:
        return {
            "request_count": self.request_count,
            "first_token_count": self.first_token_count,
            "finished_count": self.finished_count,
            "all_requests_have_first_token": self.first_token_count == self.request_count,
            "all_requests_finished": self.finished_count == self.request_count,
            "ttft": self.ttft_ms.as_dict(),
            "finish_latency": self.finish_latency_ms.as_dict(),
            "tokens_per_second_median": self.tokens_per_second_median,
        }


def summarize_streaming_records(records: Iterable[dict[str, object]]) -> TTFTSummary:
    """Summarize records emitted by the streaming TTFT harness.

    Missing first-token measurements are retained in the counts instead of
    being silently discarded from the quality signal.
    """
    rows = list(records)
    ttft = [
        _number(row.get("first_token_latency_ms"), "first_token_latency_ms")
        for row in rows
        if row.get("first_token_latency_ms") is not None
    ]
    finish = [
        _number(row.get("request_finish_latency_ms"), "request_finish_latency_ms")
        for row in rows
        if row.get("request_finish_latency_ms") is not None
    ]
    throughput = [
        _number(row.get("tokens_per_second"), "tokens_per_second")
        for row in rows
        if row.get("tokens_per_second") is not None
    ]
    return TTFTSummary(
        request_count=len(rows),
        first_token_count=len(ttft),
        finished_count=sum(bool(row.get("finished")) for row in rows),
        ttft_ms=summarize_latency(ttft),
        finish_latency_ms=summarize_latency(finish),
        tokens_per_second_median=statistics.median(throughput) if throughput else None,
    )


def _number(value: object, name: str) -> float:
    if value is None:
        raise ValueError(f"{name} is missing")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be numeric") from error
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return number
