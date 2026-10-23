from integrations.vllm.compat import classify_vllm
from integrations.vllm.smoke_generate import candidate_dispatch_verified, mma_dispatch_verified


def test_vllm_017_is_the_only_currently_supported_contract():
    result = classify_vllm("0.17.0")
    assert result.supported
    assert result.status == "supported"


def test_vllm_030_requires_a_real_api_probe():
    result = classify_vllm("0.30.0")
    assert not result.supported
    assert result.status == "probe_required"


def test_unknown_or_missing_vllm_is_explicitly_reported():
    assert classify_vllm(None).status == "not_installed"
    assert classify_vllm("future-build").status == "unknown"
    assert classify_vllm("0.40.0").status == "unsupported"


def test_candidate_dispatch_verdict_accepts_native_m1_event():
    records = [{"dispatch_events": [{"path": "m1_split_decode", "np": 64}]}]
    assert candidate_dispatch_verified(records)


def test_candidate_dispatch_verdict_accepts_unrolled_m1_event():
    records = [{
        "dispatch_events": [{"path": "m1_split_decode_unrolled", "np": 64}],
    }]
    assert candidate_dispatch_verified(records)


def test_candidate_dispatch_verdict_rejects_empty_or_unrelated_events():
    assert not candidate_dispatch_verified([])
    assert not candidate_dispatch_verified([{"dispatch_events": [{"path": "vendor_prefill"}]}])


def test_mma_dispatch_verdict_requires_a_successful_mma_event():
    records = [{
        "dispatch_events": [{
            "path": "mma_split_decode",
            "fallback": "false",
            "selection": "profile_exact_shape_match",
            "kv_splits": 4,
        }],
    }]
    assert mma_dispatch_verified(records)
    assert not mma_dispatch_verified([{
        "dispatch_events": [{"path": "vendor_direct", "fallback": "false"}],
    }])
    assert not mma_dispatch_verified([{
        "dispatch_events": [{"path": "mma_split_decode", "fallback": "true"}],
    }])
