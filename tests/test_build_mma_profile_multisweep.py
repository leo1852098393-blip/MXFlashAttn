"""Multi-sweep profile: the fastest build across several ceiling sweeps wins."""

import pytest

from scripts.build_mma_profile import build_multi_sweep_profile


ROUNDS = 100


def _timed(median_ms):
    return [median_ms] * ROUNDS


def split_case(per_split_ms, vendor_ms):
    quality = {"vendor": {"all_finite": True, "max_abs_err_vs_vendor": 0.0}}
    measured = {"vendor": _timed(vendor_ms)}
    variants = []
    for split, median_ms in sorted(per_split_ms.items()):
        quality["mma_s%d" % split] = {
            "all_finite": True,
            "max_abs_err_vs_vendor": 1e-4,
        }
        measured["mma_s%d" % split] = _timed(median_ms)
        variants.append({
            "splits": split,
            "mma_ms": median_ms,
            "vendor_ms": vendor_ms,
            "sample_count": ROUNDS,
            "quality": {
                "all_finite": True,
                "max_abs_err_vs_vendor": 1e-4,
            },
        })
    return {
        "batch": 1,
        "seqlen": 512,
        "kv_heads": 4,
        "q_heads": 16,
        "head_dim": 64,
        "gq": 4,
        "page_size": 16,
        "quality": quality,
        "timing_samples_ms": measured,
        "variants": variants,
    }


def split_payload(mma_so, mma_nwarp, per_split_ms, vendor_ms):
    return {
        "schema_version": 2,
        "kind": "mma_split_sweep_interleaved",
        "status": "ok",
        "device": "MetaX C500",
        "settings": {
            "batches": [1],
            "seqlens": [512],
            "gq": [4],
            "splits": sorted(per_split_ms),
            "kv_heads": 4,
            "head_dim": 64,
            "page_size": 16,
            "warmup_rounds": 10,
            "rounds": ROUNDS,
            "seed": 20261130,
            "mma_so": mma_so,
            "mma_nwarp": mma_nwarp,
        },
        "cases": [split_case(per_split_ms, vendor_ms)],
    }


def test_the_fastest_build_across_sweeps_wins_per_shape():
    slow = split_payload("mxmmadecv4_v4_n3_sp0.so", 3, {1: 0.80, 2: 0.70}, 1.0)
    fast = split_payload("mxmmadecv4_v4_n2_sp0.so", 2, {1: 0.40, 2: 0.55}, 1.0)

    profile = build_multi_sweep_profile([slow, fast])

    mma_points = [p for p in profile.points if p.backend == "mma_split_kv"]
    assert len(mma_points) == 1
    point = mma_points[0]
    assert point.mma_so == "mxmmadecv4_v4_n2_sp0.so"
    assert point.mma_splits == 1
    assert point.median_latency_ms == pytest.approx(0.40)
    assert profile.environment["source_sweeps"] == "2"


def test_a_candidate_without_a_material_gain_is_dropped():
    # The vendor reference is 1.0 ms; the best candidate is only 2 % faster,
    # so it must not become a dispatch point.
    payload = split_payload("mxmmadecv4_v4_n3_sp0.so", 3, {1: 0.98}, 1.0)

    profile = build_multi_sweep_profile([payload])

    assert [p for p in profile.points if p.backend == "mma_split_kv"] == []


def test_the_gate_uses_the_median_vendor_of_all_sweeps():
    # The second sweep measured a slow vendor reference (1.90 ms).  Its
    # candidate beats that slow reference by 21 %, so the per-sweep ratio
    # would accept it, but the median vendor latency over both sweeps is
    # 1.45 ms and the candidate needs 1.3775 ms to pass.  The profile has to
    # drop it, because the runtime only knows one vendor number.
    fast_vendor = split_payload("mxmmadecv4_v4_n3_sp0.so", 3, {1: 1.60}, 1.00)
    slow_vendor = split_payload("mxmmadecv4_v4_n2_sp0.so", 2, {1: 1.50}, 1.90)

    profile = build_multi_sweep_profile([fast_vendor, slow_vendor])

    assert [p for p in profile.points if p.backend == "mma_split_kv"] == []


def test_a_non_finite_candidate_is_ignored():
    payload = split_payload("mxmmadecv4_v4_n3_sp0.so", 3, {1: 0.40}, 1.0)
    payload["cases"][0]["variants"][0]["quality"]["all_finite"] = False
    payload["cases"][0]["quality"]["mma_s1"]["all_finite"] = False

    profile = build_multi_sweep_profile([payload])

    assert [p for p in profile.points if p.backend == "mma_split_kv"] == []


def test_an_empty_input_is_rejected():
    with pytest.raises(ValueError):
        build_multi_sweep_profile([])
