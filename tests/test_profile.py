import json

import pytest

from mxflashattn.policy import AdaptiveDispatchPolicy, DispatchPolicyConfig, WorkloadShape
from mxflashattn.profile import PerformanceProfile, ProfilePoint, load_profile, save_profile


def shape(**overrides):
    values = {
        "phase": "prefill",
        "batch_size": 8,
        "query_len": 512,
        "kv_len": 1024,
        "head_dim": 128,
        "gqa_ratio": 4,
    }
    values.update(overrides)
    return WorkloadShape(**values)


def point(backend, latency):
    return ProfilePoint(
        phase="prefill",
        batch_size=8,
        query_len=512,
        kv_len=1024,
        head_dim=128,
        gqa_ratio=4,
        backend=backend,
        median_latency_ms=latency,
        sample_count=10,
    )


def test_profile_round_trip_preserves_explicit_calibration(tmp_path):
    path = tmp_path / "profile.json"
    profile = PerformanceProfile(
        calibrated=True,
        environment={"device": "MetaX C500", "vllm": "0.17.0"},
        points=[point("vendor", 10), point("m1_prefill_chunked", 7)],
    )
    save_profile(profile, path)
    loaded = load_profile(path)
    assert loaded.as_dict() == profile.as_dict()


def test_profile_policy_requires_exact_shape_and_material_improvement():
    profile = PerformanceProfile(
        calibrated=True,
        points=[point("vendor", 10), point("m1_prefill_chunked", 7)],
    )
    policy = AdaptiveDispatchPolicy(
        DispatchPolicyConfig(enabled=True, calibrated=True),
        profile=profile,
    )
    assert policy.select(shape()).backend == "m1_prefill_chunked"
    assert policy.select(shape(batch_size=4)).reason == "profile_no_exact_match"


def test_profile_policy_does_not_activate_uncalibrated_profile():
    profile = PerformanceProfile(points=[point("vendor", 10), point("m1_prefill_chunked", 1)])
    policy = AdaptiveDispatchPolicy(
        DispatchPolicyConfig(enabled=True, calibrated=True),
        profile=profile,
    )
    decision = policy.select(shape())
    assert decision.backend == "vendor"
    assert decision.reason == "profile_not_calibrated"


def test_profile_policy_keeps_vendor_when_gain_is_below_margin():
    profile = PerformanceProfile(
        calibrated=True,
        points=[point("vendor", 10), point("m1_prefill_chunked", 9.6)],
    )
    policy = AdaptiveDispatchPolicy(
        DispatchPolicyConfig(enabled=True, calibrated=True, profile_min_improvement_pct=5),
        profile=profile,
    )
    assert policy.select(shape()).reason == "profile_no_material_improvement"


def test_profile_rejects_unknown_backend_and_malformed_environment(tmp_path):
    with pytest.raises(ValueError, match="unsupported profile backend"):
        point("cuda", 1)

    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "calibrated": False,
                "environment": {"device": 500},
                "points": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="environment"):
        load_profile(path)


def test_profile_rejects_truthy_string_for_calibration_flag(tmp_path):
    path = tmp_path / "bad-calibration.json"
    path.write_text(
        json.dumps({"schema_version": 1, "calibrated": "false", "environment": {}, "points": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must be a boolean"):
        load_profile(path)


def test_profile_rejects_duplicate_shape_backend_points():
    with pytest.raises(ValueError, match="duplicate"):
        PerformanceProfile(points=[point("vendor", 10), point("vendor", 11)])


def test_mma_profile_round_trip_and_policy_exposes_split_count(tmp_path):
    decode_shape = shape(
        phase="decode",
        batch_size=1,
        query_len=1,
        kv_len=128,
    )
    vendor = ProfilePoint(
        phase="decode",
        batch_size=1,
        query_len=1,
        kv_len=128,
        head_dim=128,
        gqa_ratio=4,
        backend="vendor",
        median_latency_ms=0.10,
        sample_count=5,
    )
    mma = ProfilePoint(
        phase="decode",
        batch_size=1,
        query_len=1,
        kv_len=128,
        head_dim=128,
        gqa_ratio=4,
        backend="mma_split_kv",
        median_latency_ms=0.08,
        sample_count=5,
        mma_splits=4,
    )
    path = tmp_path / "mma-profile.json"
    profile = PerformanceProfile(calibrated=True, points=[vendor, mma])
    save_profile(profile, path)
    loaded = load_profile(path)
    decision = AdaptiveDispatchPolicy(
        DispatchPolicyConfig(enabled=True, calibrated=True),
        profile=loaded,
    ).select(decode_shape)

    assert decision.backend == "mma_split_kv"
    assert decision.mma_splits == 4
    assert loaded.as_dict() == profile.as_dict()


def test_mma_profile_requires_split_count():
    with pytest.raises(ValueError, match="require positive mma_splits"):
        ProfilePoint(
            phase="decode",
            batch_size=1,
            query_len=1,
            kv_len=128,
            head_dim=128,
            gqa_ratio=4,
            backend="mma_split_kv",
            median_latency_ms=0.08,
            sample_count=5,
        )
