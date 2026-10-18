from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mxflashattn.metrics import summarize_streaming_records


def _load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("kind") != "c500_streaming_ttft":
        raise ValueError(f"{path} is not a supported streaming TTFT result")
    if not isinstance(payload.get("records"), list):
        raise ValueError(f"{path} has no records list")
    return payload


def compare_ttft(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    minimum_requests: int = 100,
) -> dict[str, Any]:
    if minimum_requests <= 0:
        raise ValueError("minimum_requests must be positive")
    comparison_keys = ("model", "vllm", "torch", "batch_size", "max_model_len", "max_tokens")
    mismatches = [
        key
        for key in comparison_keys
        if baseline.get(key) != candidate.get(key)
    ]
    base_summary = summarize_streaming_records(baseline["records"]).as_dict()
    candidate_summary = summarize_streaming_records(candidate["records"]).as_dict()
    paths = candidate.get("dispatch_paths", [])
    m1_observed = "m1_split_decode" in paths
    enough_samples = (
        base_summary["request_count"] >= minimum_requests
        and candidate_summary["request_count"] >= minimum_requests
    )
    comparable = not mismatches
    measured = (
        comparable
        and enough_samples
        and base_summary["all_requests_have_first_token"]
        and candidate_summary["all_requests_have_first_token"]
    )
    baseline_ttft = base_summary["ttft"]["p50_ms"]
    candidate_ttft = candidate_summary["ttft"]["p50_ms"]
    return {
        "schema_version": 1,
        "kind": "mxflashattn_ttft_comparison",
        "comparison": {
            "comparable": comparable,
            "mismatched_fields": mismatches,
            "minimum_requests": minimum_requests,
            "enough_samples": enough_samples,
            "m1_split_decode_observed": m1_observed,
            "m1_ttft_claim_eligible": measured and m1_observed,
            "baseline_ttft_p50_ms": baseline_ttft,
            "candidate_ttft_p50_ms": candidate_ttft,
            "ttft_change_pct": (
                (candidate_ttft - baseline_ttft) / baseline_ttft * 100
                if measured and baseline_ttft and candidate_ttft is not None
                else None
            ),
        },
        "baseline": base_summary,
        "candidate": candidate_summary,
        "interpretation": (
            "Comparable sample collected, but no M1 split-decode dispatch was observed; "
            "do not claim an M1 TTFT result."
            if measured and not m1_observed
            else "TTFT comparison is descriptive only; it does not establish causality."
            if measured
            else "Insufficient or mismatched data for a release-quality TTFT comparison."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize and compare streaming TTFT runs")
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/ttft-comparison.json"))
    parser.add_argument("--minimum-requests", type=int, default=100)
    args = parser.parse_args()
    result = compare_ttft(
        _load(args.baseline),
        _load(args.candidate),
        minimum_requests=args.minimum_requests,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result["comparison"], ensure_ascii=False))


if __name__ == "__main__":
    main()
