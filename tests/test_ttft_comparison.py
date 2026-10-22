import pytest

from scripts.summarize_ttft import compare_ttft


def run(
    mode,
    *,
    dispatch_paths=None,
    request_count=3,
    model="model-a",
    missing_first=False,
    prompts=None,
    token_ids=None,
):
    return {
        "kind": "c500_streaming_ttft",
        "mode": mode,
        "kernel_variant": (
            "m1_split_unrolled"
            if dispatch_paths and "m1_split_decode_unrolled" in dispatch_paths
            else "m1_split"
            if dispatch_paths and "m1_split_decode" in dispatch_paths
            else "vendor_baseline"
            if mode == "baseline"
            else "candidate_default"
        ),
        "model": model,
        "vllm": "0.17.0",
        "torch": "2.8.0",
        "dtype": "auto",
        "device": "MetaX C500",
        "warmup_requests": 4,
        "batch_size": 3,
        "max_model_len": 4096,
        "max_tokens": 32,
        "async_scheduling_disabled": True,
        "request_count": request_count,
        "dispatch_paths": dispatch_paths or [],
        "m1_split_dispatch_verified": bool(
            dispatch_paths
            and any(path in ("m1_split_decode", "m1_split_decode_unrolled") for path in dispatch_paths)
        ),
        "unrolled_combine_dispatch_verified": bool(
            dispatch_paths and "m1_split_decode_unrolled" in dispatch_paths
        ),
        "records": [
            {
                "prompt": (
                    prompts[index]
                    if prompts is not None
                    else f"Prompt {index}"
                ),
                "output_token_ids": (
                    token_ids[index]
                    if token_ids is not None
                    else [1000 + index, 2000 + index]
                ),
                "generated_tokens": (
                    len(token_ids[index])
                    if token_ids is not None
                    else 2
                ),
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
    assert result["comparison"]["ttft_change_pct"] is None
    assert "no M1" in result["interpretation"]


def test_unrolled_dispatch_is_counted_separately_from_m1_dispatch():
    candidate = run(
        "candidate",
        dispatch_paths=["m1_split_decode_unrolled"],
        request_count=100,
    )
    result = compare_ttft(run("baseline", request_count=100), candidate)
    assert result["comparison"]["m1_split_decode_observed"]
    assert result["comparison"]["unrolled_combine_dispatch_observed"]
    assert result["comparison"]["m1_ttft_claim_eligible"]
    assert result["comparison"]["unrolled_ttft_claim_eligible"]


def test_output_token_mismatch_blocks_kernel_ttft_claim():
    baseline = run("baseline", request_count=100)
    candidate = run(
        "candidate",
        dispatch_paths=["m1_split_decode_unrolled"],
        request_count=100,
        token_ids=[[1000 + index, 9000 + index] for index in range(100)],
    )
    result = compare_ttft(baseline, candidate)
    assert result["comparison"]["comparable"]
    assert not result["comparison"]["output_tokens_match"]
    assert not result["comparison"]["m1_ttft_claim_eligible"]
    assert not result["comparison"]["unrolled_ttft_claim_eligible"]
    assert "token IDs" in result["interpretation"]


def test_prompt_mismatch_blocks_comparison():
    baseline = run("baseline", request_count=100)
    candidate = run(
        "candidate",
        dispatch_paths=["m1_split_decode"],
        request_count=100,
        prompts=["Different prompt" if index == 0 else f"Prompt {index}" for index in range(100)],
    )
    result = compare_ttft(baseline, candidate)
    assert not result["comparison"]["comparable"]
    assert not result["comparison"]["m1_ttft_claim_eligible"]
    assert not result["comparison"]["prompts_match"]


def test_missing_token_ids_block_kernel_ttft_claim():
    baseline = run("baseline", request_count=100)
    candidate = run("candidate", dispatch_paths=["m1_split_decode"], request_count=100)
    for record in candidate["records"]:
        record.pop("output_token_ids")
    result = compare_ttft(baseline, candidate)
    assert result["comparison"]["comparable"]
    assert not result["comparison"]["output_token_ids_available"]
    assert not result["comparison"]["m1_ttft_claim_eligible"]


def test_declared_request_count_must_match_record_count():
    baseline = run("baseline", request_count=100)
    candidate = run("candidate", dispatch_paths=["m1_split_decode"], request_count=100)
    candidate["records"].pop()

    result = compare_ttft(baseline, candidate)

    assert not result["comparison"]["comparable"]
    assert not result["comparison"]["candidate_record_count_matches"]
    assert not result["comparison"]["m1_ttft_claim_eligible"]


def test_output_token_count_must_match_recorded_token_ids():
    baseline = run("baseline", request_count=100)
    candidate = run("candidate", dispatch_paths=["m1_split_decode"], request_count=100)
    candidate["records"][0]["generated_tokens"] = 3

    result = compare_ttft(baseline, candidate)

    assert result["comparison"]["comparable"]
    assert not result["comparison"]["token_counts_match_ids"]
    assert not result["comparison"]["output_tokens_match"]
    assert not result["comparison"]["m1_ttft_claim_eligible"]


def test_dispatch_path_without_explicit_verification_is_not_claim_eligible():
    baseline = run("baseline", request_count=100)
    candidate = run("candidate", dispatch_paths=["m1_split_decode"], request_count=100)
    candidate.pop("m1_split_dispatch_verified")

    result = compare_ttft(baseline, candidate)

    assert not result["comparison"]["m1_split_decode_observed"]
    assert not result["comparison"]["m1_ttft_claim_eligible"]
    assert result["comparison"]["ttft_change_pct"] is None


def test_unrolled_variant_requires_verified_unrolled_dispatch_for_percentage():
    baseline = run("baseline", request_count=100)
    candidate = run(
        "candidate",
        dispatch_paths=["m1_split_decode"],
        request_count=100,
    )
    candidate["kernel_variant"] = "m1_split_unrolled"

    result = compare_ttft(baseline, candidate)

    assert result["comparison"]["m1_split_decode_observed"]
    assert not result["comparison"]["unrolled_combine_dispatch_observed"]
    assert result["comparison"]["ttft_change_pct"] is None


def test_mismatched_model_blocks_comparison():
    result = compare_ttft(
        run("baseline", request_count=100),
        run("candidate", request_count=100, model="different"),
        minimum_requests=100,
    )
    assert not result["comparison"]["comparable"]
    assert "model" in result["comparison"]["mismatched_fields"]
