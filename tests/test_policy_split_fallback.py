"""The parameterised split fallback: off by default, bounded when enabled."""

import pytest

from mxflashattn.policy import (
    AdaptiveDispatchPolicy,
    DispatchPolicyConfig,
    WorkloadShape,
    split_rule_fallback,
)
from mxflashattn.profile import PerformanceProfile, ProfilePoint


def decode_shape(**overrides):
    values = {
        "phase": "decode",
        "batch_size": 32,
        "query_len": 1,
        "kv_len": 4096,
        "head_dim": 128,
        "gqa_ratio": 4,
    }
    values.update(overrides)
    return WorkloadShape(**values)


def profile_for_other_shape():
    return PerformanceProfile(
        calibrated=True,
        environment={"mma_variant": "v4_n3"},
        points=[
            ProfilePoint(
                phase="decode",
                batch_size=1,
                query_len=1,
                kv_len=128,
                head_dim=64,
                gqa_ratio=8,
                backend="vendor",
                median_latency_ms=1.0,
                sample_count=10,
            )
        ],
    )


def test_split_rule_never_exceeds_the_page_count():
    # 4096 keys with a 16-key page is 256 pages; a 16-way divisor asks for 16.
    assert split_rule_fallback(decode_shape(kv_len=4096)) == 16
    # 128 keys are 8 pages, so the rule has to stay inside the sequence.
    assert split_rule_fallback(decode_shape(kv_len=128)) == 1
    assert split_rule_fallback(decode_shape(kv_len=128), divisor=1) == 8


def test_split_rule_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        split_rule_fallback(decode_shape(), page_size=0)
    with pytest.raises(ValueError):
        split_rule_fallback(decode_shape(), divisor=0)
    with pytest.raises(ValueError):
        split_rule_fallback(decode_shape(), max_splits=0)


def test_fallback_is_disabled_by_default():
    policy = AdaptiveDispatchPolicy(
        DispatchPolicyConfig(enabled=True, calibrated=True),
        profile=profile_for_other_shape(),
    )
    decision = policy.select(decode_shape())
    assert decision.backend == "vendor"
    assert decision.reason == "profile_no_exact_match"
    assert not decision.eligible


def test_fallback_returns_a_bounded_split_when_enabled():
    policy = AdaptiveDispatchPolicy(
        DispatchPolicyConfig(enabled=True, calibrated=True, fallback_split_enabled=True),
        profile=profile_for_other_shape(),
    )
    decision = policy.select(decode_shape())
    assert decision.backend == "mma_split_kv"
    assert decision.reason == "profile_fallback_split_rule"
    assert decision.eligible
    assert decision.mma_splits == 16
