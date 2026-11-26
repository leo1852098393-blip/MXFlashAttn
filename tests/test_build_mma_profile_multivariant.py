"""Multi-variant profile selection: the profile picks the fastest build per shape."""

import pytest

from scripts.build_mma_profile import build_profile


def timed_result(median_ms, rounds=100):
    return {
        "median_ms": median_ms,
        "sample_count": rounds,
        "timing_samples_ms": [median_ms] * rounds,
    }


def warp_case(splits, vendor_ms, per_variant_ms):
    quality = {"vendor": {"all_finite": True, "max_abs_err_vs_vendor": 0.0}}
    measured = {"vendor": timed_result(vendor_ms)}
    for label, median_ms in per_variant_ms.items():
        measured[label] = timed_result(median_ms)
        quality[label] = {"all_finite": True, "max_abs_err_vs_vendor": 1e-4}
    return {
        "batch": 1,
        "seqlen": 512,
        "kv_heads": 4,
        "q_heads": 16,
        "head_dim": 64,
        "gq": 4,
        "splits": splits,
        "page_size": 16,
        "quality": quality,
        "variants": measured,
    }


def warp_payload(cases, variants, metadata):
    return {
        "kind": "mma_warp_variant_ab_same_process",
        "status": "ok",
        "device": "MetaX C500",
        "torch": "2.8.0+metax3.5.3.9",
        "settings": {
            "batches": [1],
            "seqlens": [512],
            "gq": [4],
            "splits": [4, 8],
            "rounds": 100,
            "seed": 20261024,
            "kv_heads": 4,
            "head_dim": 64,
            "page_size": 16,
        },
        "variants": variants,
        "variant_metadata": metadata,
        "cases": cases,
    }


METADATA = {
    "nx2": {
        "mma_so": "mxmmadec_v4_n2.so",
        "mma_variant": "v4_n2",
        "mma_nwarp": "2",
        "so_sha256": "a" * 64,
    },
    "nx3": {
        "mma_so": "mxmmadec_v4_n3.so",
        "mma_variant": "v4_n3",
        "mma_nwarp": "3",
        "so_sha256": "b" * 64,
    },
}


def test_all_variants_picks_the_fastest_candidate_per_shape():
    payload = warp_payload(
        [
            warp_case(4, 1.00, {"nx2": 0.90, "nx3": 0.80}),
            warp_case(8, 1.00, {"nx2": 0.88, "nx3": 0.70}),
        ],
        ["nx2", "nx3"],
        METADATA,
    )

    profile = build_profile(payload, all_variants=True)

    assert profile.environment["mma_variant"] == "mixed"
    assert profile.environment["mma_so"] == "mixed"
    mma_points = [
        point for point in profile.points if point.backend == "mma_split_kv"
    ]
    assert len(mma_points) == 1
    winner = mma_points[0]
    assert winner.mma_variant == "v4_n3"
    assert winner.mma_so == "mxmmadec_v4_n3.so"
    assert winner.mma_splits == 8
    assert winner.median_latency_ms == pytest.approx(0.70)


def test_all_variants_applies_the_gate_to_every_candidate():
    payload = warp_payload(
        [
            warp_case(4, 1.00, {"nx2": 0.98, "nx3": 0.99}),
            warp_case(8, 1.00, {"nx2": 0.98, "nx3": 0.99}),
        ],
        ["nx2", "nx3"],
        METADATA,
    )

    profile = build_profile(payload, all_variants=True)

    assert [point.backend for point in profile.points] == ["vendor"]


def test_all_variants_rejects_a_non_warp_payload():
    payload = {
        "kind": "mma_split_sweep_interleaved",
        "status": "ok",
        "settings": {
            "batches": [1],
            "seqlens": [128],
            "gq": [4],
            "splits": [4],
            "rounds": 5,
            "seed": 1,
            "kv_heads": 4,
            "head_dim": 64,
            "page_size": 16,
        },
        "cases": [],
    }

    with pytest.raises(ValueError):
        build_profile(payload, all_variants=True)


def test_single_variant_mode_still_selects_one_build():
    payload = warp_payload(
        [
            warp_case(4, 1.00, {"nx2": 0.90, "nx3": 0.80}),
            warp_case(8, 1.00, {"nx2": 0.70, "nx3": 0.85}),
        ],
        ["nx2", "nx3"],
        METADATA,
    )

    profile = build_profile(payload, variant="nx2")

    assert profile.environment["mma_variant"] == "v4_n2"
    mma_points = [
        point for point in profile.points if point.backend == "mma_split_kv"
    ]
    assert len(mma_points) == 1
    assert mma_points[0].mma_variant == "v4_n2"
    assert mma_points[0].mma_splits == 8
