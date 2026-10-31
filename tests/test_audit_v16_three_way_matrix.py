from __future__ import annotations

from scripts.audit_v16_three_way_matrix import audit_three_way


def _quality(error: float = 0.0) -> dict:
    return {
        "max_abs_err_vs_vendor": error,
        "mean_abs_err_vs_vendor": error,
        "max_abs_err_vs_fp32": error,
        "mean_abs_err_vs_fp32": error,
        "all_finite": True,
    }


def test_audit_uses_latency_reduction_gate_and_prior_intersection():
    labels = {"w4_split1", "m1_v15_default", "vendor"}
    case = {
        "gq": 4,
        "batch": 1,
        "seqlen": 128,
        "w4_splits": [1],
        "quality": {label: _quality() for label in labels},
        "timing_us": {
            "w4_split1": {"median": 94.0},
            "m1_v15_default": {"median": 99.0},
            "vendor": {"median": 100.0},
        },
        "timing_samples_us": {label: [1.0, 1.0] for label in labels},
        "timing_round_order": [sorted(labels), sorted(labels)],
    }
    payload = {
        "kind": "v16_w4_v15_m1_vendor_three_way_matrix",
        "status": "ok",
        "settings": {
            "rounds": 2,
            "logical_shape_count": 70,
            "gq": [4],
            "batches": [1],
            "seqlens": [128],
        },
        "candidate_manifest": {"candidate": {"sha256": "a" * 64}},
        "binaries": {
            "w4": {"sha256": "a" * 64},
            "m1": {"sha256": "b" * 64},
        },
        "cases": [case] * 70,
        "failures": [],
    }

    # Reduce the structural expectations for this focused synthetic unit.
    payload["settings"]["logical_shape_count"] = 1
    payload["cases"] = [case]
    report = audit_three_way(
        payload,
        prior_sweep_audit={
            "accepted": {
                "points": [
                    {"gq": 4, "batch": 1, "seqlen": 128, "splits": 1}
                ]
            }
        },
    )

    # The production audit requires the frozen 70-shape matrix, so only the
    # performance and stability fields are asserted for this unit payload.
    assert report["w4"]["accepted_configuration_count"] == 1
    assert report["w4"]["accepted_logical_shape_count"] == 1
    assert report["m1_v15_default"]["logical_shapes_meeting_gate"] == 0
    assert report["stability_against_prior_sweep"][
        "robust_intersection_configuration_count"
    ] == 1


def test_audit_rejects_a_four_percent_latency_reduction():
    labels = {"w4_split1", "m1_v15_default", "vendor"}
    case = {
        "gq": 4,
        "batch": 1,
        "seqlen": 128,
        "w4_splits": [1],
        "quality": {label: _quality() for label in labels},
        "timing_us": {
            "w4_split1": {"median": 96.0},
            "m1_v15_default": {"median": 100.0},
            "vendor": {"median": 100.0},
        },
        "timing_samples_us": {label: [1.0] for label in labels},
        "timing_round_order": [sorted(labels)],
    }
    report = audit_three_way(
        {
            "kind": "v16_w4_v15_m1_vendor_three_way_matrix",
            "status": "ok",
            "settings": {
                "rounds": 1,
                "logical_shape_count": 1,
                "gq": [4],
                "batches": [1],
                "seqlens": [128],
            },
            "candidate_manifest": {"candidate": {"sha256": "a" * 64}},
            "binaries": {
                "w4": {"sha256": "a" * 64},
                "m1": {"sha256": "b" * 64},
            },
            "cases": [case],
            "failures": [],
        }
    )

    assert report["w4"]["accepted_configuration_count"] == 0
