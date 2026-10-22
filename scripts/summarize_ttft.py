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
    comparison_keys = (
        "model",
        "vllm",
        "torch",
        "dtype",
        "device",
        "warmup_requests",
        "batch_size",
        "max_model_len",
        "max_tokens",
        "async_scheduling_disabled",
        "request_count",
        "measurement_waves",
    )
    mismatches = [
        key
        for key in comparison_keys
        if baseline.get(key) != candidate.get(key)
    ]
    baseline_records = baseline["records"]
    candidate_records = candidate["records"]
    baseline_count_matches = (
        isinstance(baseline.get("request_count"), int)
        and len(baseline_records) == baseline["request_count"]
    )
    candidate_count_matches = (
        isinstance(candidate.get("request_count"), int)
        and len(candidate_records) == candidate["request_count"]
    )
    prompts_match = (
        len(baseline_records) == len(candidate_records)
        and all(
            left.get("prompt") == right.get("prompt")
            for left, right in zip(baseline_records, candidate_records)
        )
    )
    token_ids_available = (
        len(baseline_records) == len(candidate_records)
        and all(
            isinstance(left.get("output_token_ids"), list)
            and isinstance(right.get("output_token_ids"), list)
            for left, right in zip(baseline_records, candidate_records)
        )
    )
    token_counts_match_ids = token_ids_available and all(
        isinstance(record.get("generated_tokens"), int)
        and len(record["output_token_ids"]) == record["generated_tokens"]
        for record in baseline_records + candidate_records
    )
    output_tokens_match = (
        prompts_match
        and token_ids_available
        and token_counts_match_ids
        and all(
            left["output_token_ids"] == right["output_token_ids"]
            for left, right in zip(baseline_records, candidate_records)
        )
    )
    base_summary = summarize_streaming_records(baseline["records"]).as_dict()
    candidate_summary = summarize_streaming_records(candidate["records"]).as_dict()
    paths = candidate.get("dispatch_paths", [])
    m1_path_observed = any(
        path in ("m1_split_decode", "m1_split_decode_unrolled") for path in paths
    )
    m1_observed = m1_path_observed and candidate.get(
        "m1_split_dispatch_verified", False
    )
    unrolled_path_observed = "m1_split_decode_unrolled" in paths
    unrolled_observed = unrolled_path_observed and candidate.get(
        "unrolled_combine_dispatch_verified", False
    )
    selected_kernel_observed = (
        unrolled_observed
        if candidate.get("kernel_variant") == "m1_split_unrolled"
        else m1_observed
    )
    enough_samples = (
        base_summary["request_count"] >= minimum_requests
        and candidate_summary["request_count"] >= minimum_requests
    )
    record_counts_match = baseline_count_matches and candidate_count_matches
    comparable = not mismatches and prompts_match and record_counts_match
    measured = (
        comparable
        and enough_samples
        and base_summary["all_requests_have_first_token"]
        and candidate_summary["all_requests_have_first_token"]
        and base_summary["all_requests_finished"]
        and candidate_summary["all_requests_finished"]
    )
    baseline_ttft = base_summary["ttft"]["p50_ms"]
    candidate_ttft = candidate_summary["ttft"]["p50_ms"]
    return {
        "schema_version": 1,
        "kind": "mxflashattn_ttft_comparison",
        "comparison": {
            "comparable": comparable,
            "mismatched_fields": mismatches,
            "baseline_record_count_matches": baseline_count_matches,
            "candidate_record_count_matches": candidate_count_matches,
            "record_counts_match": record_counts_match,
            "prompts_match": prompts_match,
            "output_token_ids_available": token_ids_available,
            "token_counts_match_ids": token_counts_match_ids,
            "output_tokens_match": output_tokens_match,
            "minimum_requests": minimum_requests,
            "enough_samples": enough_samples,
            "m1_split_decode_observed": m1_observed,
            "unrolled_combine_dispatch_observed": unrolled_observed,
            "m1_ttft_claim_eligible": measured and output_tokens_match and m1_observed,
            "unrolled_ttft_claim_eligible": (
                measured and output_tokens_match and unrolled_observed
            ),
            "baseline_ttft_p50_ms": baseline_ttft,
            "candidate_ttft_p50_ms": candidate_ttft,
            "ttft_change_pct": (
                (candidate_ttft - baseline_ttft) / baseline_ttft * 100
                if (
                    measured
                    and output_tokens_match
                    and selected_kernel_observed
                    and baseline_ttft
                    and candidate_ttft is not None
                )
                else None
            ),
        },
        "baseline": base_summary,
        "candidate": candidate_summary,
        "interpretation": (
            "Prompt, declared request count, or run configuration differs; "
            "do not compare these TTFT results."
            if not comparable
            else "Output token IDs are missing, inconsistent with token counts, or differ; "
            "do not claim a kernel TTFT result."
            if measured and not output_tokens_match
            else "Comparable sample collected, but no M1 split-decode dispatch was observed; "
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
