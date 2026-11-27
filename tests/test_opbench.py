"""The in-process operator comparison.

The operator level benchmark said the tensor-core decode kernel was 8.4 %
faster than the vendor, and the end to end record of the same kernel inside a
real worker said 1.9 % slower.  The comparison module that settles this has
to be diagnostic only: it runs once, it never runs inside a CUDA graph
capture, and it writes a record that names the operator behind every number.

These tests pin that contract without a GPU.
"""

from __future__ import annotations

import json

import pytest
import torch

from integrations.vllm import opbench


@pytest.fixture(autouse=True)
def _reset_run_flag():
    opbench._RAN = False
    yield
    opbench._RAN = False


def _decode_tensors(batch=2, kv_heads=8, q_heads=32, head_dim=128, pages=8):
    query = torch.zeros((batch, 1, q_heads, head_dim), dtype=torch.float16)
    key_cache = torch.zeros((pages, 16, kv_heads, head_dim), dtype=torch.float16)
    value_cache = torch.zeros_like(key_cache)
    block_table = torch.zeros((batch, 4), dtype=torch.int32)
    cache_seqlens = torch.full((batch,), 64, dtype=torch.int32)
    return query, key_cache, value_cache, block_table, cache_seqlens


def test_disabled_without_env(monkeypatch, tmp_path):
    monkeypatch.delenv("MXFA_OPBENCH", raising=False)
    query, key, value, block_table, seqlens = _decode_tensors()
    assert opbench.maybe_run_opbench(
        query, key, value, block_table, seqlens, softmax_scale=0.088
    ) is None


def test_skips_a_multi_token_query(monkeypatch, tmp_path):
    """A prefill shaped query is not a decode and must not be measured."""
    monkeypatch.setenv("MXFA_OPBENCH", str(tmp_path / "op.json"))
    query, key, value, block_table, seqlens = _decode_tensors()
    query = torch.zeros((2, 5, 32, 128), dtype=torch.float16)
    assert opbench.maybe_run_opbench(
        query, key, value, block_table, seqlens, softmax_scale=0.088
    ) is None
    assert not (tmp_path / "op.json").exists()


def test_writes_one_record_with_every_arm(monkeypatch, tmp_path):
    """Every operator that can serve the call appears in the record."""
    monkeypatch.setenv("MXFA_OPBENCH", str(tmp_path / "op.json"))
    # The capture needs a device; the arms are fakes here.
    monkeypatch.setenv("MXFA_OPBENCH_MODE", "eager")
    monkeypatch.setattr(
        opbench, "_vendor_arms",
        lambda *args, **kwargs: ({"vendor_varlen": lambda: None}, {}))
    monkeypatch.setattr(
        opbench, "_our_arms",
        lambda *args, **kwargs: {"ours_decode_merge": lambda: None})
    monkeypatch.setattr(
        opbench, "_time_arm",
        lambda fn, iters, warmup, flusher=None: {
            "cold_ms": 1.0, "min_ms": 0.5, "median_ms": 0.6,
            "max_ms": 0.7, "samples_ms": [0.5, 0.6, 0.7],
        })

    query, key, value, block_table, seqlens = _decode_tensors()
    record = opbench.maybe_run_opbench(
        query, key, value, block_table, seqlens, softmax_scale=0.088,
        splits=32,
    )
    assert record is not None
    written = json.loads((tmp_path / "op.json").read_text(encoding="utf-8"))
    assert written == record
    assert set(record["arms"]) == {"vendor_varlen", "ours_decode_merge"}
    # 64 keys per sequence, 8 kv heads, 128 dim, fp16, keys and values.
    assert record["bytes"]["kv"] == 2 * 64 * 8 * 128 * 2 * 2
    assert record["gqa"] == 4
    assert record["splits"] == 32


def test_runs_only_once_per_process(monkeypatch, tmp_path):
    monkeypatch.setenv("MXFA_OPBENCH", str(tmp_path / "op.json"))
    monkeypatch.setattr(
        opbench, "_vendor_arms", lambda *args, **kwargs: ({}, {}))
    monkeypatch.setattr(opbench, "_our_arms", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        opbench, "_time_arm",
        lambda fn, iters, warmup: {"cold_ms": 1.0, "min_ms": 1.0,
                                    "median_ms": 1.0, "max_ms": 1.0,
                                    "samples_ms": [1.0]})
    query, key, value, block_table, seqlens = _decode_tensors()
    first = opbench.maybe_run_opbench(
        query, key, value, block_table, seqlens, softmax_scale=0.088)
    second = opbench.maybe_run_opbench(
        query, key, value, block_table, seqlens, softmax_scale=0.088)
    assert first is not None
    assert second is None
