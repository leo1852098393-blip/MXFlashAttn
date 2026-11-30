import pytest

from scripts.build_count_policy import build_policy, count_for_length


def sweep_case(gq=4, batch=1, seqlen=128, vendor_ms=1.0, arms=None):
    """One case of an interleaved split sweep.

    The arms of a case are the counts of one build, named the way the
    campaign names them: the count and then the build.
    """
    arms = arms if arms is not None else {"swz": {52: 0.8}}
    samples = {"vendor": [vendor_ms, vendor_ms, vendor_ms]}
    for build, counts in arms.items():
        for count, ms in counts.items():
            samples["mma_s%d_%s" % (count, build)] = [ms, ms, ms]
    return {
        "gq": gq,
        "batch": batch,
        "seqlen": seqlen,
        "kv_heads": 8,
        "q_heads": 8 * gq,
        "head_dim": 128,
        "page_size": 16,
        "timing_samples_ms": samples,
    }


def test_the_fastest_arm_of_a_case_is_the_count_that_the_case_wants():
    payload = {"cases": [
        sweep_case(seqlen=1024, arms={"swz": {52: 0.70, 104: 0.60}}),
        sweep_case(seqlen=8192, arms={"swz": {52: 0.60, 104: 0.50}}),
    ]}
    policy = build_policy(payload, build="swz")
    group = policy["groups"]["4"]
    assert group["1024"]["count"] == 104
    assert group["8192"]["count"] == 104
    assert group["1024"]["improvement_pct"] == pytest.approx(40.0)


def test_the_build_of_the_table_is_the_one_that_is_asked_for():
    payload = {"cases": [
        sweep_case(arms={"swz": {52: 0.60}, "v17": {52: 0.80}}),
    ]}
    swz = build_policy(payload, build="swz")
    v17 = build_policy(payload, build="v17")
    assert swz["groups"]["4"]["128"]["count"] == 52
    assert v17["groups"]["4"]["128"]["count"] == 52
    assert swz["groups"]["4"]["128"]["improvement_pct"] > \
        v17["groups"]["4"]["128"]["improvement_pct"]


def test_a_call_takes_the_count_of_the_length_below_it():
    policy = build_policy({"cases": [
        sweep_case(seqlen=1024, arms={"swz": {52: 0.70}}),
        sweep_case(seqlen=8192, arms={"swz": {104: 0.60}}),
    ]}, build="swz")
    # the length of the call is between the two measured ones
    assert count_for_length(policy, 4, 4096) == 52
    # the length of the call is the measured one
    assert count_for_length(policy, 4, 8192) == 104
    # the call is above every measured length
    assert count_for_length(policy, 4, 32768) == 104


def test_a_call_below_every_measured_length_takes_the_smallest_count():
    policy = build_policy({"cases": [
        sweep_case(seqlen=1024, arms={"swz": {52: 0.70}}),
        sweep_case(seqlen=8192, arms={"swz": {104: 0.60}}),
    ]}, build="swz")
    assert count_for_length(policy, 4, 128) == 52


def test_a_group_that_was_not_measured_has_no_count():
    policy = build_policy({"cases": [
        sweep_case(gq=4, arms={"swz": {52: 0.70}}),
    ]}, build="swz")
    assert count_for_length(policy, 8, 4096) is None


def test_the_policy_states_its_own_rule():
    policy = build_policy({"cases": [sweep_case()]}, build="swz")
    assert policy["kind"] == "mma_count_policy"
    assert policy["build"] == "swz"
    assert "largest measured" in policy["rule"]
