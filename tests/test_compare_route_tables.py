"""The reproducibility comparison has to compare the right things."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from compare_route_tables import compare  # noqa: E402


def _case(batch, gq, seqlen, arms):
    return {
        "batch": batch, "gq": gq, "seqlen": seqlen,
        "timing_samples_ms": {name: [value, value] for name, value in arms.items()},
    }


def _table(cases):
    return {"device": "MetaX C500", "cases": cases}


def test_the_same_table_against_itself_has_no_drift():
    cases = [_case(1, 4, 128, {"vendor": 0.05, "mma_s8_v7b8": 0.04})]
    payload = compare(_table(cases), _table(cases))
    assert payload["cases_compared"] == 1
    assert payload["arms_compared"] == 2
    assert payload["drift_pct"]["median"] == 0.0
    assert payload["best_arm_agreement"] == {"cases": 1, "agree": 1}


def test_a_slower_arm_is_seen_as_a_positive_drift():
    old = _table([_case(1, 4, 128, {"vendor": 0.10})])
    new = _table([_case(1, 4, 128, {"vendor": 0.11})])
    payload = compare(old, new)
    arm = payload["per_case"][0]["arms"]["vendor"]
    assert abs(arm["drift_pct"] - 10.0) < 1e-9


def test_the_best_arm_is_the_fastest_one_and_the_disagreement_is_reported():
    old = _table([_case(1, 4, 128, {"vendor": 0.10, "mma_s8_v7b8": 0.08})])
    new = _table([_case(1, 4, 128, {"vendor": 0.10, "mma_s8_v7b8": 0.12})])
    payload = compare(old, new)
    case = payload["per_case"][0]
    assert case["best_old"] == "mma_s8_v7b8"
    assert case["best_new"] == "vendor"
    assert case["best_agrees"] is False
    assert payload["best_arm_agreement"] == {"cases": 1, "agree": 0}


def test_an_arm_that_only_one_side_has_is_reported_not_dropped():
    old = _table([_case(1, 4, 128, {"vendor": 0.10})])
    new = _table([_case(1, 4, 128, {"vendor": 0.10, "mma_s8_g256": 0.09})])
    payload = compare(old, new)
    arms = payload["per_case"][0]["arms"]
    assert arms["mma_s8_g256"]["only_in"] == "new"
    assert payload["arms_compared"] == 1


def test_a_case_that_only_one_side_has_is_listed():
    old = _table([_case(1, 4, 128, {"vendor": 0.10})])
    new = _table([_case(1, 4, 128, {"vendor": 0.10}),
                  _case(1, 4, 256, {"vendor": 0.20})])
    payload = compare(old, new)
    assert payload["cases_compared"] == 1
    assert payload["cases_only_in_new"] == [[1, 4, 256]]


def test_the_median_of_the_samples_is_the_number_that_is_compared():
    old = _table([{"batch": 1, "gq": 4, "seqlen": 128,
                   "timing_samples_ms": {"vendor": [0.10, 0.10, 0.90]}}])
    new = _table([{"batch": 1, "gq": 4, "seqlen": 128,
                   "timing_samples_ms": {"vendor": [0.11, 0.11, 0.11]}}])
    payload = compare(old, new)
    arm = payload["per_case"][0]["arms"]["vendor"]
    assert abs(arm["old_ms"] - 0.10) < 1e-9
    assert abs(arm["drift_pct"] - 10.0) < 1e-9


def test_the_payload_is_json_serialisable_and_carries_the_provenance():
    cases = [_case(1, 4, 128, {"vendor": 0.05})]
    payload = compare(_table(cases), _table(cases))
    assert json.loads(json.dumps(payload))["kind"] == "mma_route_table_reproducibility"
    assert payload["old"]["device"] == "MetaX C500"


def test_the_vendor_arm_and_our_arms_are_counted_apart():
    # The comparison of two tables is a comparison against the vendor, so the
    # uncertainty of the vendor arm is the uncertainty of the comparison.
    old = _table([_case(1, 4, 128, {"vendor": 0.10, "mma_s8_v7b8": 0.08})])
    new = _table([_case(1, 4, 128, {"vendor": 0.13, "mma_s8_v7b8": 0.08})])
    payload = compare(old, new)
    groups = payload["drift_by_group"]
    assert groups["vendor"]["arms"] == 1
    assert abs(groups["vendor"]["median"] - 30.0) < 1e-9
    assert groups["vendor"]["beyond_two_percent"] == 1
    assert groups["ours"]["arms"] == 1
    assert abs(groups["ours"]["median"]) < 1e-9
    assert groups["ours"]["beyond_two_percent"] == 0


def test_a_table_without_a_vendor_arm_leaves_the_group_empty():
    old = _table([_case(1, 4, 128, {"mma_s8_v7b8": 0.08})])
    new = _table([_case(1, 4, 128, {"mma_s8_v7b8": 0.08})])
    payload = compare(old, new)
    assert payload["drift_by_group"]["vendor"]["arms"] == 0
    assert payload["drift_by_group"]["ours"]["arms"] == 1
