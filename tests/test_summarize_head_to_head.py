import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.summarize_head_to_head import aggregate, summarise

REPO = Path(__file__).resolve().parents[1]


def sweep_case(
    *,
    gq=4,
    batch=1,
    seqlen=128,
    kv_heads=8,
    head_dim=128,
    page_size=16,
    timing=None,
    quality=None,
):
    timing = timing if timing is not None else {
        "mma_s1": [0.9, 0.9, 0.9],
        "mma_s4": [0.8, 0.8, 0.8],
        "vendor": [1.0, 1.0, 1.0],
    }
    quality = quality if quality is not None else {
        "mma_s1": {"all_finite": True, "max_abs_err_vs_vendor": 1e-4},
        "mma_s4": {"all_finite": True, "max_abs_err_vs_vendor": 2e-4},
        "vendor": {"all_finite": True, "max_abs_err_vs_vendor": 0.0},
    }
    return {
        "gq": gq,
        "batch": batch,
        "seqlen": seqlen,
        "kv_heads": kv_heads,
        "q_heads": kv_heads * gq,
        "head_dim": head_dim,
        "page_size": page_size,
        "quality": quality,
        "timing_samples_ms": timing,
    }


def write_sweep(path: Path, cases):
    path.write_text(
        json.dumps({"status": "ok", "cases": cases}) + "\n", encoding="utf-8")


def test_the_best_split_is_chosen_and_the_improvement_is_reported():
    rows = summarise([sweep_case()], error_gate=1e-3)
    assert len(rows) == 1
    row = rows[0]
    assert row["best_split"] == "mma_s4"
    assert row["improvement_pct"] == pytest.approx(20.0)
    assert row["wins"] is True
    assert row["passes_error_gate"] is True
    assert row["shape"] == "b1_kv128_gq4_d128_p16"


def test_a_shape_the_vendor_wins_is_reported_as_a_loss():
    case = sweep_case(timing={
        "mma_s1": [1.2, 1.2, 1.2],
        "vendor": [1.0, 1.0, 1.0],
    }, quality={
        "mma_s1": {"all_finite": True, "max_abs_err_vs_vendor": 1e-4},
        "vendor": {"all_finite": True, "max_abs_err_vs_vendor": 0.0},
    })
    rows = summarise([case], error_gate=1e-3)
    assert rows[0]["wins"] is False
    assert rows[0]["improvement_pct"] == pytest.approx(-20.0)


def test_a_non_finite_output_fails_the_error_gate():
    case = sweep_case(quality={
        "mma_s1": {"all_finite": False, "max_abs_err_vs_vendor": 1e-4},
        "mma_s4": {"all_finite": True, "max_abs_err_vs_vendor": 2e-4},
        "vendor": {"all_finite": True, "max_abs_err_vs_vendor": 0.0},
    })
    rows = summarise([case], error_gate=1e-3)
    # the best split is mma_s4, which is finite, so the row passes
    assert rows[0]["passes_error_gate"] is True
    # but a shape whose only candidate arm is not finite must fail
    only_bad = sweep_case(timing={
        "mma_s1": [0.8, 0.8, 0.8],
        "vendor": [1.0, 1.0, 1.0],
    }, quality={
        "mma_s1": {"all_finite": False, "max_abs_err_vs_vendor": 1e-4},
        "vendor": {"all_finite": True, "max_abs_err_vs_vendor": 0.0},
    })
    bad_rows = summarise([only_bad], error_gate=1e-3)
    assert bad_rows[0]["passes_error_gate"] is False


def test_an_error_above_the_gate_fails_the_row():
    case = sweep_case(quality={
        "mma_s1": {"all_finite": True, "max_abs_err_vs_vendor": 1e-2},
        "mma_s4": {"all_finite": True, "max_abs_err_vs_vendor": 2e-4},
        "vendor": {"all_finite": True, "max_abs_err_vs_vendor": 0.0},
    })
    rows = summarise([case], error_gate=1e-3)
    assert rows[0]["passes_error_gate"] is True
    strict = summarise([sweep_case(quality={
        "mma_s1": {"all_finite": True, "max_abs_err_vs_vendor": 1e-2},
        "vendor": {"all_finite": True, "max_abs_err_vs_vendor": 0.0},
    })], error_gate=1e-4)
    assert strict[0]["passes_error_gate"] is False


def test_the_aggregate_counts_the_wins_and_the_routed_shapes():
    rows = summarise([
        sweep_case(batch=1, seqlen=128),
        sweep_case(batch=2, seqlen=128, timing={
            "mma_s1": [0.96, 0.96, 0.96],
            "vendor": [1.0, 1.0, 1.0],
        }, quality={
            "mma_s1": {"all_finite": True, "max_abs_err_vs_vendor": 1e-4},
            "vendor": {"all_finite": True, "max_abs_err_vs_vendor": 0.0},
        }),
        sweep_case(batch=4, seqlen=128, timing={
            "mma_s1": [1.1, 1.1, 1.1],
            "vendor": [1.0, 1.0, 1.0],
        }, quality={
            "mma_s1": {"all_finite": True, "max_abs_err_vs_vendor": 1e-4},
            "vendor": {"all_finite": True, "max_abs_err_vs_vendor": 0.0},
        }),
    ], error_gate=1e-3)
    agg = aggregate(rows)
    assert agg["shapes"] == 3
    assert agg["wins"] == 2
    assert agg["losses"] == 1
    assert agg["shapes_over_5pct"] == 1
    assert agg["shapes_failing_the_error_gate"] == 0
    assert agg["all_outputs_finite"] is True


def test_the_command_writes_the_summary_and_fails_on_a_bad_shape(tmp_path):
    sweep = tmp_path / "sweep.json"
    out = tmp_path / "summary.json"
    write_sweep(sweep, [sweep_case()])
    result = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "summarize_head_to_head.py"),
         "--sweep", str(sweep), "--output", str(out)],
        capture_output=True, text=True, cwd=str(REPO))
    assert result.returncode == 0, result.stderr
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["kind"] == "mxflashattn_head_to_head"
    assert payload["aggregate"]["shapes"] == 1
    assert payload["rows"][0]["best_split"] == "mma_s4"

    bad = tmp_path / "bad.json"
    write_sweep(bad, [sweep_case(quality={
        "mma_s1": {"all_finite": False, "max_abs_err_vs_vendor": 1e-4},
        "vendor": {"all_finite": True, "max_abs_err_vs_vendor": 0.0},
    })])
    result = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "summarize_head_to_head.py"),
         "--sweep", str(bad), "--output", str(out)],
        capture_output=True, text=True, cwd=str(REPO))
    assert result.returncode == 1
