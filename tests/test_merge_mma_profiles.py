import pytest

from mxflashattn.profile import PerformanceProfile, ProfilePoint
from scripts.merge_mma_profiles import merge_profiles


def profile(*, head_dim=64, seed="a", calibrated=True):
    points = [
        ProfilePoint(
            phase="decode",
            batch_size=1,
            query_len=1,
            kv_len=128,
            head_dim=head_dim,
            gqa_ratio=4,
            backend="vendor",
            median_latency_ms=0.1,
            sample_count=100,
        )
    ]
    return PerformanceProfile(
        calibrated=calibrated,
        environment={
            "device": "MetaX C500",
            "torch": "2.8.0+metax3.5.3.9",
            "source_kind": "mma_split_sweep_interleaved",
            "source_rounds": "100",
            "source_seed": seed,
        },
        points=points,
    )


def test_merge_profiles_preserves_exact_shape_points():
    merged = merge_profiles([profile(head_dim=64), profile(head_dim=128, seed="b")])

    assert merged.calibrated
    assert len(merged.points) == 2
    assert merged.environment["source_kind"] == "mma_split_sweep_interleaved_merged"
    assert merged.environment["source_profiles"] == "2"
    assert merged.environment["source_seeds"] == "a,b"


def test_merge_profiles_rejects_duplicate_shape_backend():
    with pytest.raises(ValueError, match="duplicate"):
        merge_profiles([profile(), profile(seed="b")])


def test_merge_profiles_rejects_uncalibrated_profile():
    with pytest.raises(ValueError, match="calibrated"):
        merge_profiles([profile(calibrated=False)])


def test_merge_profiles_rejects_incompatible_device():
    other = profile()
    other.environment["device"] = "other"
    with pytest.raises(ValueError, match="device"):
        merge_profiles([profile(), other])


def test_merge_profiles_rejects_incompatible_mma_variant():
    first = profile()
    second = profile(seed="b")
    first.environment["mma_variant"] = "nwarp2"
    second.environment["mma_variant"] = "nwarp4"
    with pytest.raises(ValueError, match="mma_variant"):
        merge_profiles([first, second])


def test_merge_profiles_allows_tagged_mma_variants():
    first = profile()
    first.points.append(
        ProfilePoint(
            phase="decode",
            batch_size=1,
            query_len=1,
            kv_len=128,
            head_dim=64,
            gqa_ratio=4,
            backend="mma_split_kv",
            median_latency_ms=0.08,
            sample_count=100,
            mma_splits=4,
            mma_variant="nwarp2",
            mma_so="mxmmadec_w2.so",
        )
    )
    second = profile(seed="b")
    second.points[0] = ProfilePoint(
        phase="decode",
        batch_size=1,
        query_len=1,
        kv_len=128,
        head_dim=128,
        gqa_ratio=4,
        backend="vendor",
        median_latency_ms=0.1,
        sample_count=100,
    )
    second.points.append(
        ProfilePoint(
            phase="decode",
            batch_size=1,
            query_len=1,
            kv_len=128,
            head_dim=128,
            gqa_ratio=4,
            backend="mma_split_kv",
            median_latency_ms=0.07,
            sample_count=100,
            mma_splits=4,
            mma_variant="nwarp4",
            mma_so="mxmmadec_w4.so",
        )
    )
    second.environment["mma_variant"] = "nwarp4"
    second.environment["mma_so"] = "mxmmadec_w4.so"
    first.environment["mma_variant"] = "nwarp2"
    first.environment["mma_so"] = "mxmmadec_w2.so"

    merged = merge_profiles([first, second])

    assert merged.environment["mma_variant"] == "mixed"
    assert {point.mma_variant for point in merged.points if point.backend == "mma_split_kv"} == {
        "nwarp2",
        "nwarp4",
    }
