import copy
import json
from pathlib import Path

import pytest

from scripts.audit_mma_v16_sweep import audit_sweep
from scripts.prepare_mma_v16_manifest import build_manifest, write_manifest
from scripts.run_mma_v16_sweep import (
    _cases_from_child,
    _case_from_child,
    command_for_shape,
    group_keys,
    group_shapes,
    merge_case,
    new_aggregate,
    run as run_sweep,
    shape_key,
    validate_child_identity,
)


def manifest(**overrides):
    values = {
        "stage": "coarse",
        "batches": [1, 2],
        "kv_lengths": [128, 256],
        "gq": [4],
        "splits": [1, 2],
        "kv_heads": 8,
        "head_dim": 128,
        "page_size": 16,
        "warmup_rounds": 2,
        "rounds": 5,
        "seed": 7,
        "mma_so": "mxmmadec_w4sbwbnh.so",
        "mma_nwarp": 4,
        "candidate_sha256": "a" * 64,
        "minimum_improvement_pct": 5.0,
        "maximum_abs_error": 0.001,
        "source_commit": "test-commit",
    }
    values.update(overrides)
    return build_manifest(**values)


def child_case(batch, seqlen, gq=4):
    variants = [
        {
            "splits": 1,
            "mma_ms": 0.8,
            "vendor_ms": 1.0,
            "mma_over_vendor": 0.8,
            "quality": {"all_finite": True, "max_abs_err_vs_vendor": 0.0001},
            "sample_count": 5,
        },
        {
            "splits": 2,
            "mma_ms": 0.9,
            "vendor_ms": 1.0,
            "mma_over_vendor": 0.9,
            "quality": {"all_finite": True, "max_abs_err_vs_vendor": 0.0001},
            "sample_count": 5,
        },
    ]
    return {
        "gq": gq,
        "batch": batch,
        "seqlen": seqlen,
        "kv_heads": 8,
        "q_heads": 32,
        "head_dim": 128,
        "page_size": 16,
        "quality": {
            "vendor": {"all_finite": True, "max_abs_err_vs_vendor": 0.0},
            "mma_s1": {"all_finite": True, "max_abs_err_vs_vendor": 0.0001},
            "mma_s2": {"all_finite": True, "max_abs_err_vs_vendor": 0.0001},
        },
        "timing_samples_ms": {
            "vendor": [1.0] * 5,
            "mma_s1": [0.8] * 5,
            "mma_s2": [0.9] * 5,
        },
        "variants": variants,
    }


def complete_sweep(plan):
    aggregate = new_aggregate(plan, Path("manifest.json"))
    for batch in plan["settings"]["batches"]:
        for seqlen in plan["settings"]["seqlens"]:
            merge_case(aggregate, child_case(batch, seqlen))
    aggregate["status"] = "ok"
    return aggregate


def test_manifest_is_frozen_and_counts_logical_vs_split_configurations():
    plan = manifest()
    assert plan["expected"] == {
        "logical_shape_count": 4,
        "split_configuration_count": 8,
    }
    assert len(plan["manifest_sha256"]) == 64
    assert plan["publish_allowed"] is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"splits": [1, 3]},
        {"batches": [1, 1]},
        {"kv_lengths": [0]},
    ],
)
def test_manifest_rejects_unsafe_axes(kwargs):
    with pytest.raises(ValueError):
        manifest(**kwargs)


def test_child_merge_is_idempotent_and_shape_checked():
    plan = manifest()
    aggregate = new_aggregate(plan, Path("manifest.json"))
    case = child_case(1, 128)
    merge_case(aggregate, case)
    merge_case(aggregate, copy.deepcopy(case))
    assert len(aggregate["cases"]) == 1
    assert aggregate["run_state"]["completed_logical_shape_count"] == 1
    assert shape_key(1, 128, 4) in aggregate["run_state"]["completed_shapes"]
    with pytest.raises(ValueError, match="shape"):
        _case_from_child(
            {"status": "ok", "cases": [child_case(2, 128)]},
            {"batch": 1, "seqlen": 128, "gq": 4},
        )


def test_child_identity_matches_single_shape_projection_of_manifest():
    plan = manifest()
    shape = {"batch": 1, "seqlen": 128, "gq": 4}
    child_settings = copy.deepcopy(plan["settings"])
    child_settings["batches"] = [shape["batch"]]
    child_settings["seqlens"] = [shape["seqlen"]]
    child_settings["gq"] = [shape["gq"]]
    child = {
        "experiment_manifest_sha256": plan["manifest_sha256"],
        "settings": child_settings,
        "source": {
            "mma_so_path": "/tmp/mxmmadec_w4sbwbnh.so",
            "mma_so_sha256": plan["candidate"]["sha256"],
        },
    }

    validate_child_identity(child, plan, shape)

    child["settings"]["seqlens"] = [256]
    with pytest.raises(ValueError, match="settings"):
        validate_child_identity(child, plan, shape)


def test_command_is_single_shape_and_carries_candidate_identity():
    plan = manifest()
    command = command_for_shape(
        plan,
        {"batch": 2, "seqlen": 256, "gq": 4},
        Path("case.json"),
    )
    assert command[command.index("--batches") + 1] == "2"
    assert command[command.index("--seqlens") + 1] == "256"
    assert command[command.index("--mma-so") + 1] == "mxmmadec_w4sbwbnh.so"
    assert command[command.index("--rounds") + 1] == "5"
    assert command[command.index("--experiment-manifest-sha256") + 1] == plan[
        "manifest_sha256"
    ]


def test_dry_run_writes_a_plan_without_launching_benchmark(tmp_path, monkeypatch):
    plan = manifest(candidate_sha256=None)
    manifest_path = tmp_path / "manifest.json"
    output = tmp_path / "dry_run.json"
    work_dir = tmp_path / "cases"
    write_manifest(manifest_path, plan)

    def fail_if_launched(*args, **kwargs):
        pytest.fail("dry-run must not start a benchmark subprocess")

    monkeypatch.setattr("scripts.run_mma_v16_sweep.subprocess.run", fail_if_launched)

    assert run_sweep(
        manifest_path,
        output,
        work_dir=work_dir,
        dry_run=True,
    ) == 0
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["status"] == "planned"
    assert len(result["run_state"]["planned_commands"]) == 4
    assert result["cases"] == []
    assert list(work_dir.iterdir()) == []


def test_group_modes_cover_exactly_the_same_logical_shapes():
    plan = manifest()
    expected = {
        (batch, seqlen, gq)
        for gq in plan["settings"]["gq"]
        for batch in plan["settings"]["batches"]
        for seqlen in plan["settings"]["seqlens"]
    }
    for mode in ("shape", "gq"):
        groups = group_shapes(plan, mode)
        covered = [key for group in groups for key in group_keys(group)]
        assert set(covered) == expected
        assert len(covered) == len(expected), "a shape must not be measured twice"
    assert len(group_shapes(plan, "shape")) == len(expected)
    assert len(group_shapes(plan, "gq")) == len(plan["settings"]["gq"])


def test_group_child_merges_every_shape_it_measured():
    plan = manifest()
    group = group_shapes(plan, "gq")[0]
    child = {
        "status": "ok",
        "experiment_manifest_sha256": plan["manifest_sha256"],
        "settings": dict(
            plan["settings"],
            batches=group["batches"],
            seqlens=group["seqlens"],
            gq=group["gq"],
        ),
        "source": {
            "mma_so_path": "/tmp/mxmmadec_w4sbwbnh.so",
            "mma_so_sha256": plan["candidate"]["sha256"],
        },
        "cases": [
            child_case(batch, seqlen, group["gq"][0])
            for batch in group["batches"]
            for seqlen in group["seqlens"]
        ],
    }
    validate_child_identity(child, plan, group)
    cases = _cases_from_child(child, group)
    assert len(cases) == len(group_keys(group))

    aggregate = new_aggregate(plan, Path("manifest.json"))
    for case in cases:
        merge_case(aggregate, case)
    assert aggregate["run_state"]["completed_logical_shape_count"] == len(cases)

    foreign = copy.deepcopy(child)
    foreign["cases"][0]["batch"] = 999
    with pytest.raises(ValueError, match="outside its group"):
        _cases_from_child(foreign, group)


def test_audit_accepts_complete_sweep_and_reports_exact_candidates():
    plan = manifest()
    sweep = complete_sweep(plan)
    report = audit_sweep(sweep, plan)
    assert report["status"] == "pass"
    assert report["checks"]["matrix_complete"] is True
    assert report["accepted"]["configuration_count"] == 8
    assert report["accepted"]["logical_shape_count"] == 4


def test_audit_rejects_running_or_wrong_manifest():
    plan = manifest()
    sweep = complete_sweep(plan)
    running = copy.deepcopy(sweep)
    running["status"] = "running"
    report = audit_sweep(running, plan)
    assert report["status"] == "fail"
    assert report["checks"]["status"] is False

    other_plan = manifest(seed=99)
    report = audit_sweep(sweep, other_plan)
    assert report["status"] == "fail"
    assert report["checks"]["manifest_identity"] is False


def test_audit_counts_below_threshold_without_promoting_it():
    plan = manifest()
    sweep = complete_sweep(plan)
    sweep["cases"][0]["variants"][0]["mma_ms"] = 0.99
    sweep["cases"][0]["variants"][0]["mma_over_vendor"] = 0.99
    sweep["cases"][0]["timing_samples_ms"]["mma_s1"] = [0.99] * 5
    report = audit_sweep(sweep, plan)
    assert report["status"] == "pass"
    assert report["rejected"]["improvement_below_threshold"] == 1
    assert report["accepted"]["configuration_count"] == 7
