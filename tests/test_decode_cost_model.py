"""The cost model of the decode, and the laws it found.

The model reads the sweeps of the faithful instrument and regresses the
measured time on the traffic of the shape.  These tests pin the three laws
that came out of it, because they are what the next campaign is built on:

* the decode of the vendor is a line: a flat fixed cost and a flat bandwidth;
* the fixed cost that this implementation pays over the vendor is the traffic
  of the split partials, which grows with the batch and with the number of
  splits;
* the bandwidth of the decode is a function of the number of CTAs and of
  nothing else, so the number of splits that a shape should use follows from
  the number of CTAs that it can afford.

The last law is what says that the sweep never probed the right number of
splits for a large batch, and the tests below keep that claim honest.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
RESULTS = ROOT / "docs" / "results"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import decode_cost_model as model  # noqa: E402


SWEEPS = [
    RESULTS / "route_table_d128.json",
    RESULTS / "route_table_b1_full.json",
]


@pytest.fixture(scope="module")
def fitted():
    cases = model.load_cases(SWEEPS)
    ours = model.collect_ours(cases)
    vendor = model.collect_vendor(cases)
    ours_series = model.series_fit(ours)
    vendor_series = model.series_fit(vendor)
    excess = model.excess_over_vendor(ours_series, vendor_series)
    return {
        "cases": cases,
        "ours": ours,
        "vendor": vendor,
        "ours_series": ours_series,
        "vendor_series": vendor_series,
        "excess": excess,
        "excess_fit": model.fit_excess(excess),
        "structure": model.fit_fixed_structure(ours_series),
        "curve": model.bandwidth_curve(ours_series),
        "optimized": model.optimize_splits(ours, ours_series),
    }


def _series(series, batch, gqa, splits, variant):
    for entry in series:
        if (entry["batch"], entry["gqa"], entry["splits"],
                entry["variant"]) == (batch, gqa, splits, variant):
            return entry
    return None


def test_the_vendor_decode_is_a_line(fitted):
    """A flat fixed cost and a flat bandwidth, over every shape."""
    fit = model.fit(fitted["vendor"], ["compulsory"])
    assert fit["r2"] > 0.999
    assert fit["residual_rms_us"] < 10.0
    assert 40.0 < fit["fixed_cost_us"] < 70.0
    assert 1400.0 < fit["compulsory_gb_s"] < 1560.0


def test_the_vendor_fixed_cost_does_not_grow_with_the_batch(fitted):
    """The shape does not pay more when more requests are in flight."""
    fixed = [
        entry["fixed_cost_us"] for entry in fitted["vendor_series"]
    ]
    assert max(fixed) - min(fixed) < 20.0


def test_the_excess_is_the_traffic_of_the_split_partials(fitted):
    """What this implementation pays over the vendor is the partial traffic."""
    fit = fitted["excess_fit"]
    assert fit is not None
    assert fit["r2"] > 0.90
    assert fit["partial_t"] > 10.0
    assert 400.0 < fit["partial_gb_s"] < 1000.0


def test_the_partial_bytes_follow_the_source(fitted):
    """The partial is a vector of D floats and four floats per group and split."""
    entry = _series(fitted["ours_series"], 64, 4, 64, "v3")
    assert entry is not None
    groups = 64 * 8 * 4
    expected = 2 * groups * 64 * (128 * 4 + 4 * 4)
    assert entry["partial_bytes"] == expected


def test_the_bandwidth_is_a_function_of_the_number_of_ctas(fitted):
    """Two shapes with the same number of CTAs reach the same bandwidth."""
    series = fitted["ours_series"]
    by_ctas = {}
    for entry in series:
        if not entry["bandwidth_gb_s"]:
            continue
        by_ctas.setdefault(entry["decode_ctas"], []).append(
            entry["bandwidth_gb_s"]
        )
    checked = 0
    for ctas, values in by_ctas.items():
        if len(values) < 2:
            continue
        spread = (max(values) - min(values)) / (sum(values) / len(values))
        assert spread < 0.06, "%d CTAs spread %.3f" % (ctas, spread)
        checked += 1
    assert checked >= 8


def test_the_bandwidth_grows_with_the_number_of_ctas(fitted):
    curve = fitted["curve"]["points"]
    assert len(curve) >= 6
    values = [point["bandwidth_gb_s"] for point in curve]
    for before, after in zip(values, values[1:]):
        assert after >= before - 1.0
    assert values[-1] > values[0] * 3.0


def test_the_model_picks_the_measured_splits_at_the_production_shape(fitted):
    """Where the splits were measured, the model picks the same ones."""
    picks = {
        (row["batch"], row["gqa"], row["seqlen"]): row["model_best_splits"]
        for row in fitted["optimized"] if row["variant"] == "v7b8"
    }
    assert picks[(1, 4, 8192)] == 64
    assert picks[(1, 4, 512)] == 32
    assert picks[(1, 4, 2048)] == 32


def test_the_model_finds_the_splits_that_were_never_measured(fitted):
    """The sweep stopped at eight splits; a large batch wants fewer."""
    rows = {
        (row["batch"], row["gqa"], row["seqlen"]): row
        for row in fitted["optimized"] if row["variant"] == "v7b8"
    }
    row = rows[(64, 4, 128)]
    assert row["model_best_splits"] < 8
    assert row["measured_best_splits"] == 8
    assert row["predicted_gain_percent"] > 5.0


def test_the_merge_cannot_take_more_than_sixty_four_splits():
    """The reason the model does not ask for more than sixty four splits.

    The merge of v7 keeps the maxima and the sums of the splits in sixty four
    shared floats and gives one split to each lane, so a number of splits
    above sixty four would silently drop the rest.  The law of the CTA count
    asks for more splits at one request and a long KV, and that ask needs a
    merge that can answer it.
    """
    source = (ROOT / "csrc_native" / "mma_decode_kernel_v16.cpp").read_text(
        encoding="utf-8"
    )
    assert "__shared__ float s_m[64];" in source
    assert "if (lane < ns)" in source


PROFILES = [(512, 256), (1024, 512), (2048, 512), (4096, 1024)]


@pytest.fixture(scope="module")
def trajectories(fitted):
    return model.class_trajectory(
        fitted["ours"], fitted["ours_series"], fitted["vendor"],
        list(fitted["cases"].values()), PROFILES,
    )


def test_the_trajectory_score_is_the_score_of_the_routing_table(trajectories):
    """The model has to score an arm the way the table scores it.

    The table judges an arm over the whole trajectory of a served request and
    takes the worst profile.  If the model scored it differently, the model
    would be answering a different question, and the two would not be
    comparable.
    """
    import build_graph_profile as table

    cases = []
    for path in SWEEPS:
        loaded, _ = table.load_cases(path)
        cases.extend(loaded)
    b1 = sorted(
        (c for c in cases if c["batch"] == 1 and c["gq"] == 4),
        key=lambda c: c["seqlen"],
    )
    vendor_series = [
        (c["seqlen"], table._case_times(c)["vendor"]) for c in b1
    ]
    scores = {}
    for label in ("mma_s32_v7b8", "mma_s64_v7b8"):
        points = [
            (c["seqlen"], table._case_times(c)[label]) for c in b1
        ]
        scores[label] = min(
            table._lifetime_improvements(vendor_series, points, p, t)[0]
            for p, t in PROFILES
        )

    row = next(
        r for r in trajectories if r["batch"] == 1 and r["gqa"] == 4
    )
    measured = row["measured_best"]
    assert measured is not None
    expected = scores[
        "mma_s%d_%s" % (measured["splits"], measured["variant"])
    ]
    assert measured["trajectory_improvement_percent"] == pytest.approx(
        expected, abs=0.01
    )


def test_the_model_is_told_how_far_it_is_from_the_measurement(trajectories):
    """The model has to publish its own error, not only its prediction."""
    pairs = [
        pair for row in trajectories for pair in row["fidelity"]["pairs"]
    ]
    assert len(pairs) >= 50
    for row in trajectories:
        assert row["fidelity"]["arms"] == len(row["fidelity"]["pairs"])
    errors = [abs(pair["error"]) for pair in pairs]
    assert sum(errors) / len(errors) < 8.0


def test_the_price_of_the_class_key_is_measured(trajectories):
    """The table cannot name a number of splits per KV length, and that has a
    price: the difference between the best single number and the best number
    at every KV length of the trajectory."""
    row = next(
        r for r in trajectories if r["batch"] == 1 and r["gqa"] == 4
    )
    assert row["ceiling_with_a_kv_aware_table"] is not None
    assert row["price_of_the_class_key"] is not None
    assert row["ceiling_with_a_kv_aware_table"] >= (
        row["measured_best"]["trajectory_improvement_percent"]
    )


def test_the_batches_above_one_stay_with_the_vendor(trajectories):
    """The lever that looked large in the model is worth nothing under the
    rule of the table.

    The model said that a large batch with a short KV wants two splits and
    predicted a large gain.  The gain was against another arm of the same
    build, and the table compares against the vendor.  Under the rule of the
    table a large batch stays with the vendor, and the ceiling of a table
    that could follow the KV length does not reach it either.
    """
    row = next(
        r for r in trajectories if r["batch"] == 64 and r["gqa"] == 4
    )
    assert row["route_today"] == "vendor"
    assert row["ceiling_with_a_kv_aware_table"] < 0.0


def test_the_price_of_the_class_key_is_the_price_of_the_table(fitted):
    """A table that re-captures at every band of the KV length is worth more
    than the table of today, and only at the classes that are on the MMA
    backend."""
    banded = model.class_banded_trajectory(
        fitted["ours"], fitted["ours_series"], fitted["vendor"],
        list(fitted["cases"].values()), PROFILES,
    )
    row = next(r for r in banded if r["batch"] == 1 and r["gqa"] == 4)
    assert row["banded_score_measured_arms"] is not None
    assert row["banded_score_measured_arms"] > row["one_arm_score"]
    assert row["gain_of_a_band_table"] > 2.0
    # a batch above one gains nothing from it
    row = next(r for r in banded if r["batch"] == 64 and r["gqa"] == 4)
    assert abs(row["gain_of_a_band_table"]) < 1.0
