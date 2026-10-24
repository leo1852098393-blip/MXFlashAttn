import pytest

from scripts.build_mma_profile import build_profile


def sweep_case(*, gq=4, batch=1, seqlen=128, vendor_ms=1.0, variants=None):
    return {
        "gq": gq,
        "batch": batch,
        "seqlen": seqlen,
        "head_dim": 128,
        "quality": {"vendor": {"all_finite": True}},
        "variants": (
            variants
            if variants is not None
            else [
                {
                    "splits": 4,
                    "mma_ms": 0.8,
                    "vendor_ms": vendor_ms,
                    "quality": {"all_finite": True},
                    "sample_count": 5,
                }
            ]
        ),
    }


def test_build_profile_keeps_vendor_and_best_mma_split():
    payload = {
        "kind": "mma_split_sweep_interleaved",
        "status": "ok",
        "device": "MetaX C500",
        "torch": "2.8.0+metax3.5.3.9",
        "settings": {
            "rounds": 5,
            "seed": 20261024,
            "mma_so": "mxmmadec_w2.so",
            "kv_heads": 4,
            "page_size": 16,
        },
        "cases": [
            sweep_case(
                variants=[
                    {
                        "splits": 2,
                        "mma_ms": 0.90,
                        "vendor_ms": 1.0,
                        "quality": {"all_finite": True},
                        "sample_count": 5,
                    },
                    {
                        "splits": 4,
                        "mma_ms": 0.80,
                        "vendor_ms": 1.0,
                        "quality": {"all_finite": True},
                        "sample_count": 5,
                    },
                ]
            )
        ],
    }

    profile = build_profile(payload)

    assert profile.calibrated
    assert len(profile.points) == 2
    vendor, mma = profile.points
    assert vendor.backend == "vendor"
    assert mma.backend == "mma_split_kv"
    assert mma.mma_splits == 4
    assert mma.mma_variant == "nwarp2"
    assert mma.mma_so == "mxmmadec_w2.so"
    assert mma.median_latency_ms == pytest.approx(0.8)
    assert profile.environment == {
        "device": "MetaX C500",
        "torch": "2.8.0+metax3.5.3.9",
        "source_kind": "mma_split_sweep_interleaved",
        "source_rounds": "5",
        "source_seed": "20261024",
        "kv_heads": "4",
        "page_size": "16",
        "mma_so": "mxmmadec_w2.so",
        "mma_nwarp": "2",
        "mma_variant": "nwarp2",
    }


def test_build_profile_drops_mma_below_improvement_margin():
    payload = {
        "kind": "mma_split_sweep_interleaved",
        "status": "ok",
        "cases": [
            sweep_case(
                variants=[
                    {
                        "splits": 4,
                        "mma_ms": 0.96,
                        "vendor_ms": 1.0,
                        "quality": {"all_finite": True},
                        "sample_count": 5,
                    }
                ]
            )
        ],
    }

    profile = build_profile(payload, minimum_improvement_pct=5.0)

    assert [point.backend for point in profile.points] == ["vendor"]


def test_build_profile_recognizes_base_build_as_nwarp2():
    payload = {
        "kind": "mma_split_sweep_interleaved",
        "status": "ok",
        "settings": {
            "rounds": 100,
            "seed": 20261024,
            "mma_so": "csrc_native/mxmmadec_base.so",
        },
        "cases": [
            sweep_case(
                variants=[
                    {
                        "splits": 8,
                        "mma_ms": 0.8,
                        "vendor_ms": 1.0,
                        "quality": {"all_finite": True},
                        "sample_count": 100,
                    }
                ]
            )
        ],
    }

    profile = build_profile(payload)

    assert profile.environment["mma_so"] == "mxmmadec_base.so"
    assert profile.environment["mma_nwarp"] == "2"
    assert profile.environment["mma_variant"] == "nwarp2"
    assert profile.points[1].mma_so == "mxmmadec_base.so"


def test_build_profile_aggregates_warp_variant_rows_by_shape():
    payload = {
        "kind": "mma_warp_variant_ab_same_process",
        "status": "ok",
        "device": "MetaX C500",
        "torch": "2.8.0+metax3.5.3.9",
        "settings": {
            "rounds": 100,
            "seed": 20261024,
            "kv_heads": 4,
            "page_size": 16,
        },
        "variants": ["mxmmadec_w6db", "vendor"],
        "variant_metadata": {
            "mxmmadec_w6db": {
                "mma_so": "mxmmadec_w6db.so",
                "mma_variant": "nwarp6",
                "mma_nwarp": "6",
            }
        },
        "cases": [
            {
                "batch": 1,
                "seqlen": 512,
                "head_dim": 64,
                "gq": 4,
                "splits": 4,
                "quality": {
                    "mxmmadec_w6db": {"all_finite": True},
                    "vendor": {"all_finite": True},
                },
                "variants": {
                    "mxmmadec_w6db": {
                        "median_ms": 0.80,
                        "sample_count": 100,
                    },
                    "vendor": {"median_ms": 1.00, "sample_count": 100},
                },
            },
            {
                "batch": 1,
                "seqlen": 512,
                "head_dim": 64,
                "gq": 4,
                "splits": 8,
                "quality": {
                    "mxmmadec_w6db": {"all_finite": True},
                    "vendor": {"all_finite": True},
                },
                "variants": {
                    "mxmmadec_w6db": {
                        "median_ms": 0.70,
                        "sample_count": 100,
                    },
                    "vendor": {"median_ms": 1.10, "sample_count": 100},
                },
            },
        ],
    }

    profile = build_profile(payload, variant="mxmmadec_w6db")

    assert len(profile.points) == 2
    vendor, mma = profile.points
    assert vendor.backend == "vendor"
    assert vendor.median_latency_ms == pytest.approx(1.05)
    assert vendor.sample_count == 100
    assert mma.backend == "mma_split_kv"
    assert mma.mma_splits == 8
    assert mma.mma_variant == "nwarp6"
    assert mma.mma_so == "mxmmadec_w6db.so"
    assert mma.median_latency_ms == pytest.approx(0.70)


def test_build_profile_requires_explicit_variant_for_warp_benchmark():
    payload = {
        "kind": "mma_warp_variant_ab_same_process",
        "status": "ok",
        "variants": ["mxmmadec_w6db"],
        "variant_metadata": {
            "mxmmadec_w6db": {
                "mma_so": "mxmmadec_w6db.so",
                "mma_variant": "nwarp6",
            }
        },
        "cases": [],
    }

    with pytest.raises(ValueError, match="require --variant"):
        build_profile(payload)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"kind": "other", "status": "ok", "cases": []}, "not an interleaved"),
        (
            {
                "kind": "mma_split_sweep_interleaved",
                "status": "failed",
                "cases": [],
            },
            "did not finish",
        ),
        (
            {
                "kind": "mma_split_sweep_interleaved",
                "status": "ok",
                "cases": [sweep_case(variants=[])],
            },
            "missing vendor latency",
        ),
    ],
)
def test_build_profile_rejects_malformed_input(payload, message):
    with pytest.raises(ValueError, match=message):
        build_profile(payload)
