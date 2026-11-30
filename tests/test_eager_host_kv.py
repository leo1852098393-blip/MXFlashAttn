"""The eager path reads the length of the KV from the host.

The eager path used to read the length of the KV from the device, once per
layer per token, and a device to host copy is a synchronisation:  the host
waits for the device to drain before it can dispatch the next layer, so the
pipeline of the thirty six layers is broken and the time of a token becomes
the sum of the layers instead of their maximum.  vLLM carries the maximum of
the lengths on the host in its metadata - it hands the same number to the
kernel as the maximum key length of the call - so the length is read from
there, and the state of the batch is read from the device once per step
instead of once per layer.

The second rule of this file is the refusal of the routing table:  a refusal
has to send the request to the vendor, and a decode with one split is an
order of magnitude slower than the vendor.
"""

from __future__ import annotations

import json

import torch

from integrations.vllm import decoder_adapter
from mxflashattn.profile import PerformanceProfile, ProfilePoint, save_profile


class _Stream:
    cuda_stream = 0


class _Lengths:
    """The lengths of the sequences, counted every time they are read.

    The number of reads is the number of synchronisations of a step, so the
    tests can pin it.
    """

    def __init__(self, values):
        self.values = list(values)
        self.max_reads = 0
        self.uniform_reads = 0

    def numel(self):
        return len(self.values)

    def data_ptr(self):
        return 0

    def max(self, *args, **kwargs):
        self.max_reads += 1
        return torch.tensor([max(self.values)])

    def __eq__(self, other):
        self.uniform_reads += 1
        return torch.tensor([value == other for value in self.values])


class _NoDeviceRead(_Lengths):
    """The lengths of the sequences, with no way to read them back.

    The path that must not synchronise uses this one, and it raises if it
    does.
    """

    def max(self, *args, **kwargs):
        raise AssertionError("the eager path read the device")

    def __eq__(self, other):
        raise AssertionError("the eager path read the device")


class _Metadata:
    """The metadata of vLLM, with the host side maximum of the lengths."""

    def __init__(self, max_seq_len):
        self.max_seq_len = max_seq_len


class _Extension:
    def __init__(self):
        self.decode_splits = []
        self.combine_splits = []
        self.calls = []

    def decode(self, *args):
        self.decode_splits.append(args[17])
        self.calls.append("decode")

    def combine(self, *args):
        self.combine_splits.append(args[7])
        self.calls.append("combine")


def _shapes(batch=1, q_heads=32, kv_heads=8, head_dim=128):
    query = torch.zeros(batch, 1, q_heads, head_dim, dtype=torch.float16)
    key_cache = torch.zeros(4, 16, kv_heads, head_dim, dtype=torch.float16)
    value_cache = torch.zeros(4, 16, kv_heads, head_dim, dtype=torch.float16)
    block_table = torch.zeros(batch, 4, dtype=torch.int32)
    return query, key_cache, value_cache, block_table


def _profile(tmp_path, batch, kv_len, splits):
    """A profile with a vendor point and an MMA point of one shape."""
    path = tmp_path / ("mma-profile-%d-%d.json" % (batch, kv_len))
    save_profile(
        PerformanceProfile(
            calibrated=True,
            points=[
                ProfilePoint(
                    phase="decode", batch_size=batch, query_len=1,
                    kv_len=kv_len, head_dim=128, gqa_ratio=4,
                    backend="vendor", median_latency_ms=0.10, sample_count=5,
                ),
                ProfilePoint(
                    phase="decode", batch_size=batch, query_len=1,
                    kv_len=kv_len, head_dim=128, gqa_ratio=4,
                    backend="mma_split_kv", median_latency_ms=0.08,
                    sample_count=5, mma_splits=splits,
                ),
            ],
        ),
        path,
    )
    return path


def _install(monkeypatch, extension, capturing=False):
    monkeypatch.setattr(
        decoder_adapter, "_load_mma_extension", lambda build=None: extension)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: _Stream())
    monkeypatch.setattr(
        decoder_adapter, "_cuda_graph_capturing", lambda: capturing)


def test_the_eager_path_takes_the_length_of_the_kv_from_the_host(monkeypatch):
    """The count of the eager path follows the length of the call.

    The length comes from the host, so the device is never read:  a
    synchronisation per layer per token is the whole price of the eager path.
    """
    extension = _Extension()
    monkeypatch.setenv("MXFA_MMA_DECODE", "force")
    monkeypatch.setenv("MXFA_MMA_SPLITS", "8")
    _install(monkeypatch, extension)

    query, key, value, block_table = _shapes()
    lengths = _NoDeviceRead([4096])
    metadata = _Metadata(4096)

    result = decoder_adapter._try_mma_split_decode(
        query, key, value, block_table, lengths,
        softmax_scale=128**-0.5, attn_metadata=metadata,
    )

    assert result is not None
    # eight is the ceiling of the operator, and 4096 tokens are far more
    # tiles than that
    assert extension.decode_splits == [8]
    assert extension.combine_splits == [8]


def test_the_auto_path_does_not_read_the_device_for_a_batch_of_one(
    tmp_path, monkeypatch
):
    """A batch of one is uniform, and its length is the one of the host."""
    extension = _Extension()
    monkeypatch.setenv("MXFA_MMA_DECODE", "auto")
    monkeypatch.setenv("MXFA_MMA_PROFILE", str(_profile(tmp_path, 1, 128, 4)))
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE", None)
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE_PATH", None)
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE_ERROR", None)
    _install(monkeypatch, extension)

    query, key, value, block_table = _shapes()
    lengths = _NoDeviceRead([128])
    metadata = _Metadata(128)

    result = decoder_adapter._try_mma_split_decode(
        query, key, value, block_table, lengths,
        softmax_scale=128**-0.5, attn_metadata=metadata,
    )

    assert result is not None
    assert extension.decode_splits == [4]


def test_the_state_of_a_batch_is_read_once_per_step(tmp_path, monkeypatch):
    """The layers of a step ask the device once, not once each."""
    extension = _Extension()
    monkeypatch.setenv("MXFA_MMA_DECODE", "auto")
    monkeypatch.setenv("MXFA_MMA_PROFILE", str(_profile(tmp_path, 2, 128, 4)))
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE", None)
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE_PATH", None)
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE_ERROR", None)
    _install(monkeypatch, extension)

    query, key, value, block_table = _shapes(batch=2)
    lengths = _Lengths([128, 128])
    metadata = _Metadata(128)

    for _ in range(3):
        decoder_adapter._try_mma_split_decode(
            query, key, value, block_table, lengths,
            softmax_scale=128**-0.5, attn_metadata=metadata,
        )

    assert lengths.max_reads == 1
    assert lengths.uniform_reads == 1
    assert extension.decode_splits == [4, 4, 4]


def test_the_state_is_read_again_when_the_length_of_the_batch_moves(
    tmp_path, monkeypatch
):
    """A step that grew is a step that has to be measured again."""
    extension = _Extension()
    monkeypatch.setenv("MXFA_MMA_DECODE", "auto")
    monkeypatch.setenv("MXFA_MMA_PROFILE", str(_profile(tmp_path, 2, 128, 4)))
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE", None)
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE_PATH", None)
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE_ERROR", None)
    _install(monkeypatch, extension)

    query, key, value, block_table = _shapes(batch=2)
    lengths = _Lengths([128, 128])
    metadata = _Metadata(128)

    decoder_adapter._try_mma_split_decode(
        query, key, value, block_table, lengths,
        softmax_scale=128**-0.5, attn_metadata=metadata,
    )
    # the next step grew by one token
    lengths.values = [129, 129]
    metadata.max_seq_len = 129
    decoder_adapter._try_mma_split_decode(
        query, key, value, block_table, lengths,
        softmax_scale=128**-0.5, attn_metadata=metadata,
    )

    assert lengths.max_reads == 2


def test_the_auto_path_still_refuses_a_ragged_batch(tmp_path, monkeypatch):
    """The uniformity is a claim of the profile, and it is still checked."""
    extension = _Extension()
    monkeypatch.setenv("MXFA_MMA_DECODE", "auto")
    monkeypatch.setenv("MXFA_MMA_PROFILE", str(_profile(tmp_path, 2, 128, 4)))
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE", None)
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE_PATH", None)
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE_ERROR", None)
    _install(monkeypatch, extension)

    query, key, value, block_table = _shapes(batch=2)
    lengths = _Lengths([128, 96])
    metadata = _Metadata(128)

    result = decoder_adapter._try_mma_split_decode(
        query, key, value, block_table, lengths,
        softmax_scale=128**-0.5, attn_metadata=metadata,
    )

    assert result is None
    assert extension.calls == []
    assert lengths.uniform_reads == 1


def test_a_refused_table_sends_the_request_to_the_vendor(tmp_path, monkeypatch):
    """A refusal of the table is a refusal, and not a decode with one split.

    A decode with one split is an order of magnitude slower than the vendor,
    so the refusal of the table has to send the request to the vendor.
    """
    profile = tmp_path / "graph_profile.json"
    profile.write_text(
        json.dumps({
            "schema_version": 1,
            "kind": "c500_graph_routing",
            "classes": [{
                "batch": 1,
                "gqa": 4,
                "head_dim": 128,
                "kv_heads": 8,
                "page_size": 16,
                "route": "mma",
                "splits": 8,
                "max_kv_len": 32,
                "worst_case_improvement_pct": 25.0,
            }],
        }),
        encoding="utf-8",
    )
    extension = _Extension()
    monkeypatch.setenv("MXFA_MMA_DECODE", "force")
    monkeypatch.setenv("MXFA_MMA_SPLITS", "8")
    monkeypatch.setenv("MXFA_MMA_GRAPH_PROFILE", str(profile))
    monkeypatch.setattr(decoder_adapter, "_GRAPH_PROFILE", None)
    monkeypatch.setattr(decoder_adapter, "_GRAPH_PROFILE_PATH", None)
    monkeypatch.setattr(decoder_adapter, "_GRAPH_PROFILE_ERROR", None)
    _install(monkeypatch, extension, capturing=True)

    query, key, value, block_table = _shapes()
    lengths = _NoDeviceRead([128])

    result = decoder_adapter._try_mma_split_decode(
        query, key, value, block_table, lengths, softmax_scale=128**-0.5,
    )

    # the extent of the graph is the width of the block table times the page
    # size, 4 x 16 = 64, and the table was proven over 32 tokens
    assert result is None
    assert extension.calls == []


def test_a_forced_capture_with_a_table_takes_the_count_of_the_table(
    tmp_path, monkeypatch
):
    """The refusal is a refusal, and not a rule against the table.

    A capture that the table serves uses the count of the table, and the
    count is the one that was measured.
    """
    profile = tmp_path / "graph_profile.json"
    profile.write_text(
        json.dumps({
            "schema_version": 1,
            "kind": "c500_graph_routing",
            "classes": [{
                "batch": 1,
                "gqa": 4,
                "head_dim": 128,
                "kv_heads": 8,
                "page_size": 16,
                "route": "mma",
                "splits": 8,
                "max_kv_len": 8192,
                "worst_case_improvement_pct": 25.0,
            }],
        }),
        encoding="utf-8",
    )
    extension = _Extension()
    monkeypatch.setenv("MXFA_MMA_DECODE", "force")
    monkeypatch.setenv("MXFA_MMA_SPLITS", "16")
    monkeypatch.setenv("MXFA_MMA_GRAPH_PROFILE", str(profile))
    monkeypatch.setattr(decoder_adapter, "_GRAPH_PROFILE", None)
    monkeypatch.setattr(decoder_adapter, "_GRAPH_PROFILE_PATH", None)
    monkeypatch.setattr(decoder_adapter, "_GRAPH_PROFILE_ERROR", None)
    monkeypatch.setattr(
        decoder_adapter, "_mma_split_scratch", lambda *a, **k: (0, 0))
    _install(monkeypatch, extension, capturing=True)

    query, key, value, block_table = _shapes()
    lengths = _NoDeviceRead([128])

    result = decoder_adapter._try_mma_split_decode(
        query, key, value, block_table, lengths, softmax_scale=128**-0.5,
    )

    assert result is not None
    assert extension.decode_splits == [8]
