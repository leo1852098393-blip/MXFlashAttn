import pytest

from scripts.build_mma_profile import build_profile


def sweep_case(
    *,
    gq=4,
    batch=1,
    seqlen=128,
    vendor_ms=1.0,
    variants=None,
    kv_heads=4,
    head_dim=128,
    page_size=16,
):
    variants = (
        variants
        if variants is not None
        else [
            {
                "splits": 4,
                "mma_ms": 0.8,
                "vendor_ms": vendor_ms,
                "quality": {"all_finite": True, "max_abs_err_vs_vendor": 0.0},
                "sample_count": 5,
            }
        ]
    )
    quality = {
        "vendor": {"all_finite": True, "max_abs_err_vs_vendor": 0.0},
    }
    for item in variants:
        if item.get("splits") is None:
            continue
        item_quality = dict(item.get("quality", {}))
        item_quality.setdefault("max_abs_err_vs_vendor", 0.0)
        item["quality"] = item_quality
        quality[f"mma_s{item['splits']}"] = dict(item_quality)
    return {
        "gq": gq,
        "batch": batch,
        "seqlen": seqlen,
        "kv_heads": kv_heads,
        "q_heads": kv_heads * gq,
        "head_dim": head_dim,
        "page_size": page_size,
        "quality": quality,
        "variants": variants,
    }


def split_payload(cases, *, rounds=5, splits=None, **settings):
    if splits is None:
        splits = sorted(
            {
                item["splits"]
                for case in cases
                for item in case["variants"]
                if item.get("splits") is not None
            }
        )
    return {
        "kind": "mma_split_sweep_interleaved",
        "status": "ok",
        "device": "MetaX C500",
        "torch": "2.8.0+metax3.5.3.9",
        "settings": {
            "batches": sorted({case["batch"] for case in cases}),
            "seqlens": sorted({case["seqlen"] for case in cases}),
            "gq": sorted({case["gq"] for case in cases}),
            "splits": splits,
            "rounds": rounds,
            "seed": 20261024,
            "mma_so": "mxmmadec_w2.so",
            "kv_heads": settings.get("kv_heads", cases[0]["kv_heads"]),
            "head_dim": settings.get("head_dim", cases[0]["head_dim"]),
            "page_size": settings.get("page_size", cases[0]["page_size"]),
        },
        "cases": cases,
    }


def test_build_profile_keeps_vendor_and_best_mma_split():
    payload = split_payload(
        [
            sweep_case(
                variants=[
                    {
                        "splits": 2,
                        "mma_ms": 0.90,
                        "vendor_ms": 1.0,
                        "quality": {
                            "all_finite": True,
                            "max_abs_err_vs_vendor": 1e-4,
                        },
                        "sample_count": 5,
                    },
                    {
                        "splits": 4,
                        "mma_ms": 0.80,
                        "vendor_ms": 1.0,
                        "quality": {
                            "all_finite": True,
                            "max_abs_err_vs_vendor": 2e-4,
                        },
                        "sample_count": 5,
                    },
                ]
            )
        ]
    )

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
    expected_environment = {
        "device": "MetaX C500",
        "torch": "2.8.0+metax3.5.3.9",
        "source_kind": "mma_split_sweep_interleaved",
        "source_rounds": "5",
        "source_seed": "20261024",
        "source_logical_shape_count": "1",
        "source_split_configuration_count": "2",
        "source_max_abs_error": "0.01",
        "kv_heads": "4",
        "page_size": "16",
        "mma_so": "mxmmadec_w2.so",
        "mma_nwarp": "2",
        "mma_variant": "nwarp2",
    }
    assert {key: profile.environment[key] for key in expected_environment} == (
        expected_environment
    )
    assert len(profile.environment["source_manifest_sha256"]) == 64


def test_build_profile_drops_mma_below_improvement_margin():
    payload = split_payload(
        [
            sweep_case(
                variants=[
                    {
                        "splits": 4,
                        "mma_ms": 0.96,
                        "vendor_ms": 1.0,
                        "quality": {
                            "all_finite": True,
                            "max_abs_err_vs_vendor": 1e-4,
                        },
                        "sample_count": 5,
                    }
                ]
            )
        ]
    )

    profile = build_profile(payload, minimum_improvement_pct=5.0)

    assert [point.backend for point in profile.points] == ["vendor"]


def test_build_profile_accepts_explicit_vendor_row():
    payload = split_payload(
        [
            sweep_case(
                variants=[
                    {
                        "splits": None,
                        "vendor_ms": 1.0,
                        "quality": {
                            "all_finite": True,
                            "max_abs_err_vs_vendor": 0.0,
                        },
                        "sample_count": 5,
                    },
                    {
                        "splits": 4,
                        "mma_ms": 0.8,
                        "vendor_ms": 1.0,
                        "quality": {
                            "all_finite": True,
                            "max_abs_err_vs_vendor": 1e-4,
                        },
                        "sample_count": 5,
                    },
                ]
            )
        ],
        splits=[4],
    )

    profile = build_profile(payload)

    assert [point.backend for point in profile.points] == [
        "vendor",
        "mma_split_kv",
    ]


def test_build_profile_recognizes_base_build_as_nwarp2():
    payload = split_payload(
        [
            sweep_case(
                variants=[
                    {
                        "splits": 8,
                        "mma_ms": 0.8,
                        "vendor_ms": 1.0,
                        "quality": {
                            "all_finite": True,
                            "max_abs_err_vs_vendor": 1e-4,
                        },
                        "sample_count": 100,
                    }
                ]
            )
        ],
        rounds=100,
    )
    payload["settings"]["mma_so"] = "csrc_native/mxmmadec_base.so"

    profile = build_profile(payload)

    assert profile.environment["mma_so"] == "mxmmadec_base.so"
    assert profile.environment["mma_nwarp"] == "2"
    assert profile.environment["mma_variant"] == "nwarp2"
    assert profile.points[1].mma_so == "mxmmadec_base.so"


def test_build_profile_aggregates_warp_variant_rows_by_shape():
    def timed_result(median_ms, rounds=100):
        return {
            "median_ms": median_ms,
            "sample_count": rounds,
            "timing_samples_ms": [median_ms] * rounds,
        }

    payload = {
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
        "variants": ["mxmmadec_w6db"],
        "variant_metadata": {
            "mxmmadec_w6db": {
                "mma_so": "mxmmadec_w6db.so",
                "mma_variant": "nwarp6",
                "mma_nwarp": "6",
                "so_sha256": "a" * 64,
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
                    "vendor": {
                        "all_finite": True,
                        "max_abs_err_vs_vendor": 0.0,
                    },
                },
                "variants": {
                    "mxmmadec_w6db": timed_result(0.80),
                    "vendor": timed_result(1.00),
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
                    "vendor": {
                        "all_finite": True,
                        "max_abs_err_vs_vendor": 0.0,
                    },
                },
                "variants": {
                    "mxmmadec_w6db": timed_result(0.70),
                    "vendor": timed_result(1.10),
                },
            },
        ],
    }
    for case in payload["cases"]:
        case["kv_heads"] = 4
        case["q_heads"] = 16
        case["head_dim"] = 64
        case["page_size"] = 16
        for label in ("mxmmadec_w6db", "vendor"):
            case["quality"][label].setdefault("max_abs_err_vs_vendor", 1e-4)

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
    assert profile.environment["mma_so_sha256"] == "a" * 64


def test_build_warp_profile_rejects_invalid_shared_object_digest():
    payload = {
        "kind": "mma_warp_variant_ab_same_process",
        "status": "ok",
        "device": "MetaX C500",
        "torch": "2.8.0+metax3.5.3.9",
        "settings": {
            "batches": [1],
            "seqlens": [128],
            "gq": [4],
            "splits": [1],
            "rounds": 1,
            "kv_heads": 4,
            "head_dim": 64,
            "page_size": 16,
        },
        "variants": ["candidate"],
        "variant_metadata": {
            "candidate": {
                "mma_so": "candidate.so",
                "mma_variant": "nwarp2",
                "so_sha256": "not-a-digest",
            }
        },
        "cases": [
            {
                "batch": 1,
                "seqlen": 128,
                "gq": 4,
                "kv_heads": 4,
                "q_heads": 16,
                "head_dim": 64,
                "page_size": 16,
                "splits": 1,
                "quality": {
                    "candidate": {
                        "all_finite": True,
                        "max_abs_err_vs_vendor": 0.0,
                    },
                    "vendor": {
                        "all_finite": True,
                        "max_abs_err_vs_vendor": 0.0,
                    },
                },
                "variants": {
                    "candidate": {
                        "median_ms": 0.8,
                        "sample_count": 1,
                        "timing_samples_ms": [0.8],
                    },
                    "vendor": {
                        "median_ms": 1.0,
                        "sample_count": 1,
                        "timing_samples_ms": [1.0],
                    },
                },
            }
        ],
    }

    with pytest.raises(ValueError, match="64-character hexadecimal SHA-256"):
        build_profile(payload, variant="candidate")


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
                **split_payload(
                    [sweep_case(variants=[])],
                    splits=[4],
                ),
            },
            "incomplete split matrix",
        ),
    ],
)
def test_build_profile_rejects_malformed_input(payload, message):
    with pytest.raises(ValueError, match=message):
        build_profile(payload)


def test_build_profile_rejects_missing_logical_shape():
    payload = split_payload(
        [sweep_case()],
        splits=[4],
    )
    payload["settings"]["seqlens"] = [128, 512]

    with pytest.raises(ValueError, match="missing declared logical shapes"):
        build_profile(payload)


def test_build_profile_rejects_duplicate_logical_shape():
    case = sweep_case()
    payload = split_payload([case, dict(case)], splits=[4])

    with pytest.raises(ValueError, match="duplicate logical shape"):
        build_profile(payload)


def test_build_profile_rejects_missing_split_configuration():
    payload = split_payload(
        [sweep_case()],
        splits=[2, 4],
    )

    with pytest.raises(ValueError, match="incomplete split matrix"):
        build_profile(payload)


def test_build_profile_rejects_disagreeing_quality_records():
    payload = split_payload([sweep_case()], splits=[4])
    payload["cases"][0]["quality"]["mma_s4"]["max_abs_err_vs_vendor"] = 0.02

    with pytest.raises(ValueError, match="error disagrees"):
        build_profile(payload)


def test_build_profile_rejects_sample_count_mismatch():
    payload = split_payload([sweep_case()], splits=[4])
    payload["cases"][0]["variants"][0]["sample_count"] = 4

    with pytest.raises(ValueError, match="does not match settings.rounds"):
        build_profile(payload)


def test_build_profile_accepts_schema_v2_raw_timing_samples():
    payload = split_payload([sweep_case()], splits=[4])
    payload["schema_version"] = 2
    payload["settings"]["warmup_rounds"] = 3
    payload["cases"][0]["timing_samples_ms"] = {
        "mma_s4": [0.78, 0.79, 0.8, 0.81, 0.82],
        "vendor": [0.98, 0.99, 1.0, 1.01, 1.02],
    }

    profile = build_profile(payload)

    assert profile.calibrated
    assert profile.points[1].median_latency_ms == pytest.approx(0.8)


def test_build_profile_rejects_schema_v2_missing_timing_samples():
    payload = split_payload([sweep_case()], splits=[4])
    payload["schema_version"] = 2
    payload["settings"]["warmup_rounds"] = 3

    with pytest.raises(ValueError, match="timing samples are incomplete"):
        build_profile(payload)


def test_build_profile_rejects_schema_v2_median_mismatch():
    payload = split_payload([sweep_case()], splits=[4])
    payload["schema_version"] = 2
    payload["settings"]["warmup_rounds"] = 3
    payload["cases"][0]["timing_samples_ms"] = {
        "mma_s4": [0.7] * 5,
        "vendor": [1.0] * 5,
    }

    with pytest.raises(ValueError, match="split=4 median does not match"):
        build_profile(payload)


def test_build_profile_rejects_candidate_above_error_threshold():
    payload = split_payload(
        [
            sweep_case(
                variants=[
                    {
                        "splits": 4,
                        "mma_ms": 0.8,
                        "vendor_ms": 1.0,
                        "quality": {
                            "all_finite": True,
                            "max_abs_err_vs_vendor": 0.02,
                        },
                        "sample_count": 5,
                    }
                ]
            )
        ],
        splits=[4],
    )

    profile = build_profile(payload, max_abs_error=0.01)

    assert [point.backend for point in profile.points] == ["vendor"]


def test_build_profile_rejects_invalid_thresholds():
    payload = split_payload([sweep_case()], splits=[4])

    with pytest.raises(ValueError, match=r"\[0, 100\)"):
        build_profile(payload, minimum_improvement_pct=100)

    with pytest.raises(ValueError, match="max_abs_error must be finite"):
        build_profile(payload, max_abs_error=float("inf"))


def test_warp_profile_drops_candidate_above_error_threshold():
    rounds = 5
    samples = [1.0] * rounds
    payload = {
        "kind": "mma_warp_variant_ab_same_process",
        "status": "ok",
        "settings": {
            "batches": [1],
            "seqlens": [128],
            "gq": [4],
            "splits": [4],
            "rounds": rounds,
            "kv_heads": 4,
            "head_dim": 64,
            "page_size": 16,
        },
        "variants": ["candidate"],
        "variant_metadata": {
            "candidate": {
                "mma_so": "candidate.so",
                "mma_variant": "nwarp2",
            }
        },
        "cases": [
            {
                "batch": 1,
                "seqlen": 128,
                "gq": 4,
                "kv_heads": 4,
                "q_heads": 16,
                "head_dim": 64,
                "page_size": 16,
                "splits": 4,
                "quality": {
                    "candidate": {
                        "all_finite": True,
                        "max_abs_err_vs_vendor": 0.02,
                    },
                    "vendor": {
                        "all_finite": True,
                        "max_abs_err_vs_vendor": 0.0,
                    },
                },
                "variants": {
                    "candidate": {
                        "median_ms": 0.8,
                        "sample_count": rounds,
                        "timing_samples_ms": [0.8] * rounds,
                    },
                    "vendor": {
                        "median_ms": 1.0,
                        "sample_count": rounds,
                        "timing_samples_ms": samples,
                    },
                },
            }
        ],
    }

    profile = build_profile(payload, variant="candidate", max_abs_error=0.01)

    assert [point.backend for point in profile.points] == ["vendor"]
