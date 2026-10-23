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
