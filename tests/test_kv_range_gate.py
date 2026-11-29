"""The KV range of a routing table, and the gate that holds the table to it.

The number of splits is baked into a captured graph, and the graph serves any
KV length up to the extent it was captured at.  A table that names a split
count is therefore a claim about a KV range, and a table that does not say
which range it was proven over is a claim that cannot be checked.

These tests pin both halves of the fix:

* the builder publishes the KV range over which the chosen arm is not slower
  than the vendor, and says so when the swept range goes past it;
* the capture refuses a graph that can serve past the range of the table,
  because the decision of a captured graph cannot be taken back at replay
  time.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import build_graph_profile  # noqa: E402
from integrations.vllm import decoder_adapter  # noqa: E402


def _case(batch, seqlen, gq, head_dim, ratios, err=1e-4):
    """One swept shape: the vendor takes 1 ms, every split its own ratio."""
    timing = {"vendor": [1.0] * 5}
    quality = {"vendor": {"max_abs_err_vs_vendor": 0.0, "all_finite": True}}
    for splits, ratio in ratios.items():
        timing[f"mma_s{splits}"] = [ratio] * 5
        quality[f"mma_s{splits}"] = {
            "max_abs_err_vs_vendor": err,
            "all_finite": True,
        }
    return {
        "batch": batch,
        "seqlen": seqlen,
        "gq": gq,
        "head_dim": head_dim,
        "kv_heads": 8,
        "page_size": 16,
        "timing_samples_ms": timing,
        "quality": quality,
    }


def test_the_table_says_over_which_kv_range_the_arm_was_proven():
    """The arm wins up to 512 and loses at 8192, so the range ends at 512."""
    cases = [
        _case(1, 128, 4, 128, {4: 0.5}),
        _case(1, 512, 4, 128, {4: 0.5}),
        _case(1, 8192, 4, 128, {4: 1.05}),
    ]
    classes = build_graph_profile.build_classes(cases, 5.0, 1e-3)
    entry = classes[0]
    assert entry["route"] == "vendor"
    assert entry["max_kv_len"] == 512
    assert entry["kv_range"] == [128, 512]


def test_a_class_that_wins_everywhere_has_no_coverage_note():
    cases = [
        _case(1, kv, 4, 128, {4: 0.5})
        for kv in (128, 512, 8192)
    ]
    classes = build_graph_profile.build_classes(cases, 5.0, 1e-3)
    entry = classes[0]
    assert entry["route"] == "mma"
    assert entry["max_kv_len"] == 8192
    assert entry["coverage_note"] is None


def test_the_lifetime_rule_reports_the_range_it_could_not_prove():
    """The rule judged the request and the request is short; the swept range
    is not, and the table has to say where its proof stops."""
    cases = [
        _case(1, 128, 4, 128, {4: 0.5}),
        _case(1, 512, 4, 128, {4: 0.5}),
        _case(1, 8192, 4, 128, {4: 1.05}),
    ]
    classes = build_graph_profile.build_lifetime_classes(
        cases, 5.0, 1e-3, [(128, 1)]
    )
    entry = classes[0]
    assert entry["route"] == "mma"
    assert entry["max_kv_len"] == 512
    assert entry["coverage_note"] is not None
    assert "512" in entry["coverage_note"]
    assert entry["improvement_by_kv_len"]["512"] == pytest.approx(50.0)


def _write_profile(tmp_path, max_kv_len, min_kv_len=None):
    path = tmp_path / "graph_profile.json"
    entry = {
        "batch": 1,
        "gqa": 4,
        "head_dim": 128,
        "kv_heads": 8,
        "page_size": 16,
        "route": "mma",
        "splits": 64,
        "worst_case_improvement_pct": 25.0,
    }
    if max_kv_len is not None:
        entry["max_kv_len"] = max_kv_len
    if min_kv_len is not None:
        entry["min_kv_len"] = min_kv_len
    path.write_text(
        json.dumps({"schema_version": 1, "kind": "c500_graph_routing",
                    "classes": [entry]}),
        encoding="utf-8",
    )
    return path


def _reset(monkeypatch, profile):
    monkeypatch.setenv("MXFA_MMA_GRAPH_PROFILE", str(profile))
    monkeypatch.setattr(decoder_adapter, "_GRAPH_PROFILE", None)
    monkeypatch.setattr(decoder_adapter, "_GRAPH_PROFILE_PATH", None)
    monkeypatch.setattr(decoder_adapter, "_GRAPH_PROFILE_ERROR", None)


def _shapes(blocks=4, page=16):
    query = torch.zeros(1, 1, 32, 128, dtype=torch.float16)
    key_cache = torch.zeros(blocks, page, 8, 128, dtype=torch.float16)
    block_table = torch.zeros(1, blocks, dtype=torch.int32)
    return query, key_cache, block_table


def test_a_graph_inside_the_range_of_the_table_is_served(monkeypatch, tmp_path):
    profile = _write_profile(tmp_path, 8192)
    _reset(monkeypatch, profile)
    query, key_cache, block_table = _shapes(blocks=4, page=16)
    splits, reason, _build = decoder_adapter._graph_mma_selection(
        query, key_cache, block_table
    )
    assert splits == 64
    assert reason == "graph_profile_class_match"


def test_a_graph_that_can_serve_past_the_range_falls_back_to_the_vendor(
    monkeypatch, tmp_path
):
    """The block table of a capture is padded to the extent of the graph, so
    a graph captured at 16384 tokens cannot use a table that was proven over
    8192."""
    profile = _write_profile(tmp_path, 8192)
    _reset(monkeypatch, profile)
    query, key_cache, block_table = _shapes(blocks=1024, page=16)
    splits, reason, _build = decoder_adapter._graph_mma_selection(
        query, key_cache, block_table
    )
    assert splits is None
    assert reason.startswith("graph_profile_kv_extent_beyond_the_table")
    assert "16384>8192" in reason


def test_a_table_without_a_range_is_not_gated(monkeypatch, tmp_path):
    """A table that says nothing about its range keeps the old behaviour."""
    profile = _write_profile(tmp_path, None)
    _reset(monkeypatch, profile)
    query, key_cache, block_table = _shapes(blocks=1024, page=16)
    splits, reason, _build = decoder_adapter._graph_mma_selection(
        query, key_cache, block_table
    )
    assert splits == 64
    assert reason == "graph_profile_class_match"


def test_a_graph_whose_whole_window_is_below_the_range_falls_back_to_the_vendor(
    monkeypatch, tmp_path
):
    """The lower end of the range is a claim too.

    The table of the campaign was proven between 512 and 12288 tokens, and the
    arm is slower than the vendor below 512.  An engine whose whole context
    window is 256 tokens cannot serve one request inside the range of the
    table, so the graph must not take the baked decision.
    """
    profile = _write_profile(tmp_path, 12288, min_kv_len=512)
    _reset(monkeypatch, profile)
    query, key_cache, block_table = _shapes(blocks=16, page=16)
    splits, reason, _build = decoder_adapter._graph_mma_selection(
        query, key_cache, block_table
    )
    assert splits is None
    assert reason.startswith("graph_profile_kv_extent_below_the_table")
    assert "256<512" in reason


def test_the_lower_end_of_the_range_is_read_from_the_range_of_a_published_table(
    monkeypatch, tmp_path
):
    """A table that was published before the lower end was its own field still
    carries it in the range it names."""
    profile = _write_profile(tmp_path, 12288)
    entry = json.loads(profile.read_text(encoding="utf-8"))["classes"][0]
    entry["kv_range"] = [512, 12288]
    profile.write_text(json.dumps(
        {"schema_version": 1, "kind": "c500_graph_routing", "classes": [entry]}
    ), encoding="utf-8")
    _reset(monkeypatch, profile)
    query, key_cache, block_table = _shapes(blocks=16, page=16)
    splits, reason, _build = decoder_adapter._graph_mma_selection(
        query, key_cache, block_table
    )
    assert splits is None
    assert reason.startswith("graph_profile_kv_extent_below_the_table")


def test_the_table_publishes_the_lower_end_of_its_range():
    """The builder names both ends of the range it was proven over."""
    cases = [
        _case(1, 128, 4, 128, {4: 0.5}),
        _case(1, 512, 4, 128, {4: 0.5}),
        _case(1, 8192, 4, 128, {4: 1.05}),
    ]
    classes = build_graph_profile.build_classes(cases, 5.0, 1e-3)
    entry = classes[0]
    assert entry["min_kv_len"] == 128
    assert entry["max_kv_len"] == 512


def test_the_extent_of_a_graph_is_its_block_table_times_its_page():
    query, key_cache, block_table = _shapes(blocks=1024, page=16)
    assert decoder_adapter._graph_kv_extent(key_cache, block_table) == 16384
    assert decoder_adapter._graph_kv_extent(key_cache, None) is None
