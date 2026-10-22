from dataclasses import dataclass

import pytest
import torch

from integrations.vllm import decoder_adapter
from integrations.vllm.decoder_adapter import DecoderAdapterBlocked, decode_forward, inspect_layout
from integrations.vllm.m1_config import choose_m1_launch


@dataclass
class Metadata:
    num_actual_tokens: int
    max_query_len: int
    query_start_loc: torch.Tensor
    max_seq_len: int
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    use_cascade: bool = False
    scheduler_metadata: torch.Tensor | None = None
    causal: bool = True


def make_case(query_lens=(1, 1)):
    q = torch.randn(sum(query_lens), 4, 64, dtype=torch.float16)
    cache = torch.randn(2, 4, 16, 2, 64, dtype=torch.float16)
    starts = [0]
    for length in query_lens:
        starts.append(starts[-1] + length)
    metadata = Metadata(
        num_actual_tokens=sum(query_lens), max_query_len=max(query_lens),
        query_start_loc=torch.tensor(starts), max_seq_len=17,
        seq_lens=torch.tensor([17, 16]), block_table=torch.tensor([[0, 1], [2, 3]]),
        slot_mapping=torch.tensor([0, 1]),
    )
    return q, cache, metadata


def test_decode_adapter_exercises_paged_api_with_explicit_fallback(monkeypatch):
    monkeypatch.setenv("MXFLASHATTN_ALLOW_FALLBACK", "1")
    q, cache, metadata = make_case()
    output, layout = decode_forward(q, cache, metadata, softmax_scale=64**-0.5)
    assert output.shape == (2, 4 * 64)
    assert layout.query_lens == (1, 1)


def test_prefill_is_blocked_instead_of_delegated():
    q, cache, metadata = make_case((2, 1))
    with pytest.raises(DecoderAdapterBlocked, match="single_token_decode"):
        decode_forward(q, cache, metadata, softmax_scale=64**-0.5)


def test_layout_rejects_wrong_cache_rank():
    q, _, metadata = make_case()
    with pytest.raises(DecoderAdapterBlocked, match="kv_cache_shape"):
        inspect_layout(q, torch.empty(2, 4, 16, 64), metadata)


def test_vllm028_packed_cache_is_split_as_zero_copy_views(monkeypatch):
    q, cache, metadata = make_case()
    packed = torch.cat((cache[0], cache[1]), dim=-1).transpose(1, 2).contiguous()
    seen = {}

    def fake_flash(query, key_cache, value_cache, **kwargs):
        seen["key"] = key_cache
        seen["value"] = value_cache
        return torch.zeros_like(query)

    monkeypatch.setattr(decoder_adapter, "flash_attn_with_kvcache", fake_flash)
    output, layout = decode_forward(q, packed, metadata, softmax_scale=64**-0.5)

    assert output.shape == (2, 4 * 64)
    assert layout.kv_cache_shape == (4, 2, 16, 128)
    assert seen["key"].shape == (4, 16, 2, 64)
    assert seen["value"].shape == (4, 16, 2, 64)
    assert torch.equal(seen["key"], cache[0])
    assert torch.equal(seen["value"], cache[1])
    assert seen["key"].untyped_storage().data_ptr() == packed.untyped_storage().data_ptr()
    assert not seen["key"].is_contiguous()


def test_m1_uses_strided_split_api_for_vllm028_cache(monkeypatch):
    monkeypatch.setenv("MXFA_M1_DECODE", "1")
    q = torch.randn(1, 1, 8, 64, dtype=torch.float16)
    packed = torch.randn(4, 2, 16, 128, dtype=torch.float16)
    key, value = packed.transpose(1, 2).split(64, dim=-1)
    block_table = torch.tensor([[2, 0]], dtype=torch.int32)
    cache_seqlens = torch.tensor([19], dtype=torch.int32)
    seen = {}

    class Extension:
        def paged_decode_split(self, *args):
            seen["contiguous"] = True
            return torch.zeros_like(q)

        def paged_decode_split_strided(self, *args):
            seen["strided"] = (args[1].stride(), args[2].stride())
            return torch.zeros_like(q)

    class Stream:
        cuda_stream = 0

    monkeypatch.setattr(decoder_adapter, "_load_m1_extension", lambda: Extension())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: Stream())
    result = decoder_adapter._try_m1_split_decode(
        q, key, value, block_table, cache_seqlens, softmax_scale=64**-0.5,
    )

    assert result.shape == q.shape
    assert "strided" in seen
    assert "contiguous" not in seen
    assert seen["strided"][0][-1] == seen["strided"][1][-1] == 1


def test_m1_unrolled_combine_is_explicit_and_records_actual_dispatch(monkeypatch):
    monkeypatch.setenv("MXFA_M1_DECODE", "1")
    monkeypatch.setenv("MXFA_M1_UNROLLED_COMBINE", "1")
    q = torch.randn(1, 1, 8, 64, dtype=torch.float16)
    key = torch.randn(4, 16, 2, 64, dtype=torch.float16)
    value = torch.randn_like(key)
    block_table = torch.tensor([[2, 0]], dtype=torch.int32)
    cache_seqlens = torch.tensor([19], dtype=torch.int32)
    called = []
    events = []

    class Extension:
        def paged_decode_split(self, *args):
            pytest.fail("unrolled opt-in must select the experimental binding")

        def paged_decode_split_unrolled(self, *args):
            called.append(True)
            return torch.zeros_like(q)

    class Stream:
        cuda_stream = 0

    monkeypatch.setattr(decoder_adapter, "_load_m1_extension", lambda: Extension())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: Stream())
    from integrations.vllm import backend

    monkeypatch.setattr(backend, "_record_event", events.append)
    result = decoder_adapter._try_m1_split_decode(
        q, key, value, block_table, cache_seqlens, softmax_scale=64**-0.5,
    )

    assert result.shape == q.shape
    assert called == [True]
    assert events == [{
        "path": "m1_split_decode_unrolled",
        "operation": "paged_decode_split_unrolled",
        "fallback": "false",
        "nparts": "64",
    }]


def test_unrolled_opt_in_uses_safe_strided_or_legacy_fallback():
    from integrations.vllm.m1_config import select_m1_split_function

    class Extension:
        paged_decode_split = object()
        paged_decode_split_strided = object()

    extension = Extension()
    fn, operation = select_m1_split_function(
        extension, cache_contiguous=False, unrolled_combine=True,
    )
    assert fn is extension.paged_decode_split_strided
    assert operation == "paged_decode_split_strided"

    fn, operation = select_m1_split_function(
        extension, cache_contiguous=True, unrolled_combine=True,
    )
    assert fn is extension.paged_decode_split
    assert operation == "paged_decode_split"


def test_transparent_path_flattens_capture_seq_lens(monkeypatch):
    monkeypatch.setenv("MXFLASHATTN_TRANSPARENT", "1")
    monkeypatch.setenv("MXFLASHATTN_ALLOW_FALLBACK", "1")
    q, cache, metadata = make_case()
    metadata.seq_lens = metadata.seq_lens.reshape(1, -1)
    seen = {}

    def fake_flash(q, key_cache, value_cache, **kwargs):
        seen["cache_seqlens"] = kwargs["cache_seqlens"]
        seen["block_table"] = kwargs["block_table"]
        return torch.zeros_like(q)

    monkeypatch.setattr(decoder_adapter, "flash_attn_with_kvcache", fake_flash)
    output, layout = decode_forward(q, cache, metadata, softmax_scale=64**-0.5)
    assert output.shape == (2, 4 * 64)
    assert layout is None
    assert seen["cache_seqlens"].shape == (2,)
    assert seen["block_table"].shape == (2, 2)


def test_m1_launch_default_and_explicit_profile_override(monkeypatch):
    monkeypatch.delenv("MXFA_M1_NP", raising=False)
    monkeypatch.delenv("MXFA_M1_CHUNK_LEN", raising=False)
    assert choose_m1_launch(32, 8192, 16) == (64, 128)

    monkeypatch.setenv("MXFA_M1_NP", "16")
    monkeypatch.setenv("MXFA_M1_CHUNK_LEN", "576")
    assert choose_m1_launch(32, 8192, 16) == (16, 576)


def test_m1_launch_rejects_explicit_chunk_without_full_cache_coverage(monkeypatch):
    monkeypatch.setenv("MXFA_M1_NP", "16")
    monkeypatch.setenv("MXFA_M1_CHUNK_LEN", "511")
    with pytest.raises(ValueError, match="cover the cache capacity"):
        choose_m1_launch(32, 8192, 16)


@pytest.mark.parametrize("value", ["3", "128", "0", "-1", "abc"])
def test_m1_launch_rejects_invalid_np(monkeypatch, value):
    monkeypatch.setenv("MXFA_M1_NP", value)
    with pytest.raises(ValueError, match="MXFA_M1_NP"):
        choose_m1_launch(32, 8192, 16)
