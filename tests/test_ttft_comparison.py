import pytest

from scripts.summarize_ttft import compare_ttft


def run(mode, *, dispatch_paths=None, request_count=3, model="model-a", missing_first=False):
    return {
        "kind": "c500_streaming_ttft",
        "mode": mode,
        "model": model,
        "vllm": "0.17.0",
        "torch": "2.8.0",
        "batch_size": 3,
        "max_model_len": 4096,
        "max_tokens": 32,
        "dispatch_paths": dispatch_paths or [],
        "records": [
            {
                "first_token_latency_ms": (
                    10.0 + index
                    if not missing_first or index < request_count - 1
                    else None
                ),
                "request_finish_latency_ms": 40.0 + index,
                "tokens_per_second": 100.0,
                "finished": True,
            }
            for index in range(request_count)
        ],
    }


def test_comparison_reports_sample_shortfall_and_missing_first_token():
    result = compare_ttft(
        run("baseline", missing_first=True),
        run("candidate", missing_first=True),
        minimum_requests=4,
    )
    comparison = result["comparison"]
    assert not comparison["enough_samples"]
    assert comparison["candidate_ttft_p50_ms"] is not None
    assert not result["candidate"]["all_requests_have_first_token"]
    assert comparison["ttft_change_pct"] is None


def test_m1_claim_requires_matching_runs_enough_samples_and_m1_dispatch():
    baseline = run("baseline", request_count=100)
    candidate = run(
        "candidate",
        dispatch_paths=["m1_split_decode"],
        request_count=100,
    )
    result = compare_ttft(baseline, candidate, minimum_requests=100)
    assert result["comparison"]["m1_ttft_claim_eligible"]
    assert result["comparison"]["ttft_change_pct"] == pytest.approx(0)


def test_no_m1_dispatch_blocks_m1_ttft_claim():
    result = compare_ttft(
        run("baseline", request_count=100),
        run("candidate", request_count=100),
        minimum_requests=100,
    )
    assert not result["comparison"]["m1_ttft_claim_eligible"]
    assert "no M1" in result["interpretation"]


def test_mismatched_model_blocks_comparison():
    result = compare_ttft(
        run("baseline", request_count=100),
        run("candidate", request_count=100, model="different"),
        minimum_requests=100,
    )
    assert not result["comparison"]["comparable"]
    assert "model" in result["comparison"]["mismatched_fields"]
