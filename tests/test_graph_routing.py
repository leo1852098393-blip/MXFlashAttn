"""The graph routing table and the capture-time decision.

A CUDA graph capture may not synchronize with the device, and the decision
it bakes has to stay valid while the KV length grows.  These tests pin the
rule that makes both possible: a shape class is routed to the MMA backend
only when it wins by the gate at every swept KV length, and the capture
reads that table without touching the device.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from integrations.vllm import backend, decoder_adapter
from integrations.vllm.decoder_adapter import DecoderAdapterBlocked, decode_forward

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import build_graph_profile  # noqa: E402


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


def test_a_class_that_wins_everywhere_is_routed_to_the_mma_backend():
    cases = [
        _case(1, kv, 4, 128, {4: 0.5, 8: 0.6})
        for kv in (128, 512, 8192)
    ]
    classes = build_graph_profile.build_classes(cases, 5.0, 1e-3)
    assert len(classes) == 1
    entry = classes[0]
    assert entry["route"] == "mma"
    # split 4 wins at every KV length, split 8 does not
    assert entry["splits"] == 4
    assert entry["worst_case_improvement_pct"] == pytest.approx(50.0)


def test_a_class_that_loses_at_a_long_kv_length_stays_on_the_vendor():
    cases = [
        _case(8, 128, 8, 128, {4: 0.5}),
        _case(8, 512, 8, 128, {4: 0.7}),
        _case(8, 8192, 8, 128, {4: 1.05}),
    ]
    classes = build_graph_profile.build_classes(cases, 5.0, 1e-3)
    assert classes[0]["route"] == "vendor"
    assert classes[0]["worst_case_improvement_pct"] < 0.0


def test_a_class_that_fails_the_error_gate_stays_on_the_vendor():
    cases = [_case(2, kv, 4, 64, {4: 0.5}, err=0.01) for kv in (128, 8192)]
    classes = build_graph_profile.build_classes(cases, 5.0, 1e-3)
    assert classes[0]["route"] == "vendor"


class _Stream:
    cuda_stream = 0


def _install_capture(monkeypatch, calls):
    monkeypatch.setenv("MXFA_MMA_DECODE", "auto")
    monkeypatch.setattr(decoder_adapter, "_cuda_graph_capturing", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: _Stream())
    monkeypatch.setattr(
        decoder_adapter, "_mma_split_scratch", lambda *a, **k: (0, 0)
    )
    monkeypatch.setattr(backend, "_record_event", lambda payload: None)

    class Extension:
        def decode(self, *args):
            calls.append(("decode", args))

        def combine(self, *args):
            calls.append(("combine", args))

    monkeypatch.setattr(
        decoder_adapter, "_load_mma_extension", lambda build=None: Extension()
    )


def _shapes(batch=1, q_heads=32, kv_heads=8, head_dim=128):
    query = torch.zeros(batch, 1, q_heads, head_dim, dtype=torch.float16)
    key_cache = torch.zeros(4, 16, kv_heads, head_dim, dtype=torch.float16)
    value_cache = torch.zeros(4, 16, kv_heads, head_dim, dtype=torch.float16)
    block_table = torch.zeros(batch, 4, dtype=torch.int32)
    cache_seqlens = torch.full((batch,), 128, dtype=torch.int32)
    return query, key_cache, value_cache, block_table, cache_seqlens


def _write_profile(tmp_path, route, splits):
    path = tmp_path / "graph_profile.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "c500_graph_routing",
                "classes": [
                    {
                        "batch": 1,
                        "gqa": 4,
                        "head_dim": 128,
                        "kv_heads": 8,
                        "page_size": 16,
                        "route": route,
                        "splits": splits,
                        "worst_case_improvement_pct": 25.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_the_capture_uses_the_routing_table_without_synchronizing(
    monkeypatch, tmp_path
):
    profile = _write_profile(tmp_path, "mma", 8)
    monkeypatch.setenv("MXFA_MMA_GRAPH_PROFILE", str(profile))
    monkeypatch.setattr(decoder_adapter, "_GRAPH_PROFILE", None)
    monkeypatch.setattr(decoder_adapter, "_GRAPH_PROFILE_PATH", None)
    monkeypatch.setattr(decoder_adapter, "_GRAPH_PROFILE_ERROR", None)

    calls: list = []
    _install_capture(monkeypatch, calls)

    def _must_not_run(*args, **kwargs):
        raise AssertionError("the capture must not read the KV length")

    monkeypatch.setattr(decoder_adapter, "_profile_mma_selection", _must_not_run)

    query, key, value, block_table, cache_seqlens = _shapes()
    result = decoder_adapter._try_mma_split_decode(
        query, key, value, block_table, cache_seqlens, softmax_scale=0.088
    )

    assert result is not None
    assert [name for name, _ in calls] == ["decode", "combine"]
    # the split count of the routing table is the one that was launched
    # (argument 17 of the decode call is num_splits)
    assert calls[0][1][17] == 8


def test_a_class_keeps_the_build_that_wins_at_every_kv_length():
    """The build is part of the decision, not only the split count."""
    cases = []
    for kv, ratios in (
        (128, {(16, "v3"): 0.5, (16, "v7"): 0.7}),
        (8192, {(16, "v3"): 0.95, (16, "v7"): 0.9}),
    ):
        timing = {"vendor": [1.0] * 5}
        quality = {"vendor": {"max_abs_err_vs_vendor": 0.0, "all_finite": True}}
        for (splits, build), ratio in ratios.items():
            label = f"mma_s{splits}" + (f"_{build}" if build else "")
            timing[label] = [ratio] * 5
            quality[label] = {"max_abs_err_vs_vendor": 1e-5, "all_finite": True}
        cases.append({
            "batch": 1, "seqlen": kv, "gq": 4, "head_dim": 128,
            "kv_heads": 8, "page_size": 16,
            "timing_samples_ms": timing, "quality": quality,
        })
    classes = build_graph_profile.build_classes(cases, 5.0, 1e-3)
    entry = classes[0]
    assert entry["route"] == "mma"
    assert entry["splits"] == 16
    assert entry["build"] == "v7"
    assert entry["worst_case_improvement_pct"] == pytest.approx(10.0)


def test_a_label_without_a_build_is_the_default_build():
    assert build_graph_profile._parse_arm("mma_s32") == (32, "")
    assert build_graph_profile._parse_arm("mma_s32_v7b8") == (32, "v7b8")
    assert build_graph_profile._parse_arm("vendor") is None


def _profile_with_build(tmp_path, build_entry, sha_of):
    """A routing table that names one build, with its fingerprint."""
    so = tmp_path / "mxmmadec_test.so"
    so.write_bytes(b"the measured artifact")
    path = tmp_path / "graph_profile.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "c500_graph_routing",
                "builds": {
                    "v7b8": {
                        "file": "mxmmadec_test.so",
                        "sha256": sha_of(so),
                        "recipe": "723ac97c06c0fe57",
                    }
                },
                "classes": [
                    {
                        "batch": 1,
                        "gqa": 4,
                        "head_dim": 128,
                        "kv_heads": 8,
                        "page_size": 16,
                        "route": "mma",
                        "splits": 64,
                        "build": "v7b8",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return path, so


def _reset_profile_cache(monkeypatch):
    monkeypatch.setattr(decoder_adapter, "_GRAPH_PROFILE", None)
    monkeypatch.setattr(decoder_adapter, "_GRAPH_PROFILE_PATH", None)
    monkeypatch.setattr(decoder_adapter, "_GRAPH_PROFILE_ERROR", None)
    monkeypatch.setattr(decoder_adapter, "_GRAPH_PROFILE_BUILDS", {})
    monkeypatch.delenv("MXFA_GRAPH_SPLITS", raising=False)


def test_the_capture_refuses_a_build_whose_fingerprint_does_not_match(
    monkeypatch, tmp_path
):
    """A rebuilt file is not the artifact the table was measured with."""
    path, so = _profile_with_build(tmp_path, None, lambda _so: "0" * 64)
    monkeypatch.setenv("MXFA_MMA_SO", str(so))
    monkeypatch.setenv("MXFA_MMA_GRAPH_PROFILE", str(path))
    _reset_profile_cache(monkeypatch)

    query, key, _value, _table, _seqlens = _shapes()
    splits, reason, build = decoder_adapter._graph_mma_selection(query, key)
    assert splits is None
    assert "sha_mismatch" in reason
    assert build is None


def test_the_capture_accepts_a_build_whose_fingerprint_matches(
    monkeypatch, tmp_path
):
    import hashlib

    path, so = _profile_with_build(
        tmp_path, None,
        lambda target: hashlib.sha256(target.read_bytes()).hexdigest(),
    )
    monkeypatch.setenv("MXFA_MMA_SO", str(so))
    monkeypatch.setenv("MXFA_MMA_GRAPH_PROFILE", str(path))
    _reset_profile_cache(monkeypatch)

    query, key, _value, _table, _seqlens = _shapes()
    splits, reason, build = decoder_adapter._graph_mma_selection(query, key)
    assert splits == 64
    assert reason == "graph_profile_class_match"
    assert build == "v7b8"


def test_a_table_without_a_fingerprint_still_works(monkeypatch, tmp_path):
    """The fingerprint is a guard, not a requirement."""
    path = tmp_path / "graph_profile.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "c500_graph_routing",
                "builds": {"v7b8": "mxmmadecv16_v7b8.so"},
                "classes": [
                    {
                        "batch": 1,
                        "gqa": 4,
                        "head_dim": 128,
                        "kv_heads": 8,
                        "page_size": 16,
                        "route": "mma",
                        "splits": 64,
                        "build": "v7b8",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("MXFA_MMA_GRAPH_PROFILE", str(path))
    _reset_profile_cache(monkeypatch)

    query, key, _value, _table, _seqlens = _shapes()
    splits, reason, _build = decoder_adapter._graph_mma_selection(query, key)
    assert splits == 64
    assert reason == "graph_profile_class_match"


def _timed_case(batch, kv, gq, head_dim, vendor_ms, arms, err=1e-4):
    """One swept shape whose times are given per arm."""
    timing = {"vendor": [vendor_ms] * 5}
    quality = {"vendor": {"max_abs_err_vs_vendor": 0.0, "all_finite": True}}
    for label, ms in arms.items():
        timing[label] = [ms] * 5
        quality[label] = {
            "max_abs_err_vs_vendor": err,
            "all_finite": True,
        }
    return {
        "batch": batch,
        "seqlen": kv,
        "gq": gq,
        "head_dim": head_dim,
        "kv_heads": 8,
        "page_size": 16,
        "timing_samples_ms": timing,
        "quality": quality,
    }


def test_the_lifetime_rule_judges_the_request_and_not_the_shortest_step():
    """A decision that loses at the short end can still win the request.

    A captured graph bakes one decision for a request whose KV length only
    grows, so the steps at the short end of the trajectory are a few of many.
    The envelope rule asks the decision to win at every length, which is
    stronger than the request needs.
    """
    cases = [
        _timed_case(1, 128, 4, 128, 1.0, {"mma_s64": 1.10}),
        _timed_case(1, 4096, 4, 128, 4.0, {"mma_s64": 3.0}),
    ]
    envelope = build_graph_profile.build_classes(cases, 5.0, 1e-3)
    assert envelope[0]["route"] == "vendor"

    lifetime = build_graph_profile.build_lifetime_classes(
        cases, 5.0, 1e-3, [(128, 2048)]
    )
    entry = lifetime[0]
    assert entry["route"] == "mma"
    assert entry["splits"] == 64
    # the request spends almost all of its steps at the long end
    assert entry["lifetime_improvement_pct"] > 8.0
    # the single worst step of the request is the one that loses
    assert entry["worst_case_improvement_pct"] < 0.0


def test_the_lifetime_rule_judges_the_worst_profile():
    """One decision serves every request of the deployment."""
    cases = [
        _timed_case(1, 128, 4, 128, 1.0, {"mma_s64": 1.10}),
        _timed_case(1, 4096, 4, 128, 4.0, {"mma_s64": 3.0}),
    ]
    classes = build_graph_profile.build_lifetime_classes(
        cases, 5.0, 1e-3, [(128, 64), (2048, 64)]
    )
    entry = classes[0]
    # the short profile is the one that fails, and it decides the class
    assert entry["route"] == "vendor"
    assert entry["lifetime_improvement_pct"] < 0.0
    assert entry["request_profiles"][0]["lifetime_improvement_pct"] < 0.0
    assert entry["request_profiles"][1]["lifetime_improvement_pct"] > 0.0


def test_a_request_that_leaves_the_swept_lengths_stays_on_the_vendor():
    cases = [
        _timed_case(1, 128, 4, 128, 1.0, {"mma_s64": 0.50}),
        _timed_case(1, 512, 4, 128, 1.5, {"mma_s64": 0.75}),
    ]
    classes = build_graph_profile.build_lifetime_classes(
        cases, 5.0, 1e-3, [(512, 4096)]
    )
    entry = classes[0]
    assert entry["route"] == "vendor"
    assert "do not cover" in entry["note"]


def test_the_kv_bounds_skip_the_lengths_outside_the_deployment():
    cases = [
        _timed_case(1, 128, 4, 128, 1.0, {"mma_s64": 2.0}),
        _timed_case(1, 1024, 4, 128, 2.0, {"mma_s64": 1.0}),
        _timed_case(1, 8192, 4, 128, 8.0, {"mma_s64": 4.0}),
    ]
    classes = build_graph_profile.build_classes(
        cases, 5.0, 1e-3, max_kv_len=1024, min_kv_len=1024
    )
    entry = classes[0]
    assert entry["route"] == "mma"
    assert entry["kv_lens"] == [1024]


def test_the_interpolation_between_the_swept_lengths_is_linear():
    points = [(128, 1.0), (1024, 2.0)]
    assert build_graph_profile._interpolate(points, 128) == pytest.approx(1.0)
    assert build_graph_profile._interpolate(points, 576) == pytest.approx(1.5)
    assert build_graph_profile._interpolate(points, 1024) == pytest.approx(2.0)
    # the ends of the series are held, the model never extrapolates
    assert build_graph_profile._interpolate(points, 64) == pytest.approx(1.0)
    assert build_graph_profile._interpolate(points, 4096) == pytest.approx(2.0)


def test_the_capture_loads_the_build_the_routing_table_names(
    monkeypatch, tmp_path
):
    """The build is part of the decision.

    The warp count of the decode and the variant of the split merge are
    compile time properties of the shared object, so a shape class can be
    served by a different build than another class.  The table names the build
    and the adapter has to load that one.
    """
    path = tmp_path / "graph_profile.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "c500_graph_routing",
                "builds": {"v7b8": "mxmmadecv16_v7b8.so"},
                "classes": [
                    {
                        "batch": 1,
                        "gqa": 4,
                        "head_dim": 128,
                        "kv_heads": 8,
                        "page_size": 16,
                        "route": "mma",
                        "splits": 64,
                        "build": "v7b8",
                        "worst_case_improvement_pct": 8.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("MXFA_MMA_GRAPH_PROFILE", str(path))
    monkeypatch.setattr(decoder_adapter, "_GRAPH_PROFILE", None)
    monkeypatch.setattr(decoder_adapter, "_GRAPH_PROFILE_PATH", None)
    monkeypatch.setattr(decoder_adapter, "_GRAPH_PROFILE_ERROR", None)
    monkeypatch.setattr(decoder_adapter, "_GRAPH_PROFILE_BUILDS", {})

    loaded: list = []

    class Extension:
        def decode(self, *args):
            loaded.append("decode")

        def combine(self, *args):
            loaded.append("combine")

    monkeypatch.setenv("MXFA_MMA_DECODE", "auto")
    monkeypatch.setattr(decoder_adapter, "_cuda_graph_capturing", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda: _Stream()
    )
    monkeypatch.setattr(
        decoder_adapter, "_mma_split_scratch", lambda *a, **k: (0, 0)
    )
    monkeypatch.setattr(backend, "_record_event", lambda payload: None)
    monkeypatch.setattr(
        decoder_adapter,
        "_load_mma_extension",
        lambda build=None: loaded.append(build) or Extension(),
    )

    query, key, value, block_table, cache_seqlens = _shapes()
    result = decoder_adapter._try_mma_split_decode(
        query, key, value, block_table, cache_seqlens, softmax_scale=0.088
    )

    assert result is not None
    assert loaded[0] == "v7b8"


def test_the_capture_falls_back_to_the_vendor_for_a_class_that_is_not_routed(
    monkeypatch, tmp_path
):
    profile = _write_profile(tmp_path, "vendor", 8)
    monkeypatch.setenv("MXFA_MMA_GRAPH_PROFILE", str(profile))
    monkeypatch.setattr(decoder_adapter, "_GRAPH_PROFILE", None)
    monkeypatch.setattr(decoder_adapter, "_GRAPH_PROFILE_PATH", None)
    monkeypatch.setattr(decoder_adapter, "_GRAPH_PROFILE_ERROR", None)

    calls: list = []
    _install_capture(monkeypatch, calls)

    query, key, value, block_table, cache_seqlens = _shapes()
    result = decoder_adapter._try_mma_split_decode(
        query, key, value, block_table, cache_seqlens, softmax_scale=0.088
    )

    assert result is None
    assert calls == []


def test_the_capture_without_a_routing_table_skips_the_mma_backend(
    monkeypatch, tmp_path
):
    monkeypatch.delenv("MXFA_MMA_GRAPH_PROFILE", raising=False)
    monkeypatch.setattr(decoder_adapter, "_GRAPH_PROFILE", None)
    monkeypatch.setattr(decoder_adapter, "_GRAPH_PROFILE_PATH", None)
    monkeypatch.setattr(decoder_adapter, "_GRAPH_PROFILE_ERROR", None)

    calls: list = []
    _install_capture(monkeypatch, calls)

    query, key, value, block_table, cache_seqlens = _shapes()
    result = decoder_adapter._try_mma_split_decode(
        query, key, value, block_table, cache_seqlens, softmax_scale=0.088
    )

    assert result is None
    assert calls == []


def _graph_metadata(**overrides):
    """The metadata of a call that the graph path has to classify."""
    metadata = SimpleNamespace(
        num_actual_tokens=1,
        max_query_len=1,
        num_prefill_tokens=0,
        num_decode_tokens=1,
        num_decodes=1,
        query_start_loc=torch.tensor([0, 1]),
        max_seq_len=17,
        seq_lens=torch.tensor([16]),
        block_table=torch.tensor([[0, 1]]),
        slot_mapping=torch.tensor([0]),
        decode_seq_lens=torch.tensor([16]),
        decode_block_table=torch.tensor([[0, 1]]),
        scheduler_metadata=None,
        causal=True,
        use_cascade=False,
    )
    for name, value in overrides.items():
        setattr(metadata, name, value)
    return metadata


def test_the_graph_path_rejects_a_prefill(monkeypatch):
    """A prefill looks exactly like a padded decode.

    One metadata row and fewer rows than query tokens is the shape of both.
    Sending a prefill to the paged decoder computes the attention of a single
    token instead of the whole prompt, so the first generated token is already
    wrong.  The bridge has to fall back to the vendor implementation.
    """
    monkeypatch.setenv("MXFLASHATTN_GRAPH_DECODE", "1")
    query = torch.zeros(8, 4, 64, dtype=torch.float16)
    cache = torch.zeros(2, 4, 16, 2, 64, dtype=torch.float16)
    metadata = _graph_metadata(
        num_actual_tokens=8,
        max_query_len=8,
        num_prefill_tokens=8,
        num_decode_tokens=0,
        num_decodes=0,
        query_start_loc=torch.tensor([0, 8]),
        seq_lens=torch.tensor([16]),
        block_table=torch.tensor([[0, 1]]),
    )
    with pytest.raises(DecoderAdapterBlocked, match="single_token_decode"):
        decode_forward(query, cache, metadata, softmax_scale=64 ** -0.5)


def test_the_graph_path_keeps_a_padded_decode(monkeypatch):
    """The padded decode is the case the graph path exists for."""
    monkeypatch.setenv("MXFLASHATTN_GRAPH_DECODE", "1")
    monkeypatch.setenv("MXFLASHATTN_ALLOW_FALLBACK", "1")
    query = torch.zeros(4, 4, 64, dtype=torch.float16)
    cache = torch.zeros(2, 4, 16, 2, 64, dtype=torch.float16)
    metadata = _graph_metadata()
    result, layout = decode_forward(
        query, cache, metadata, softmax_scale=64 ** -0.5
    )
    assert result.shape == (1, 4 * 64)
    assert layout is None
