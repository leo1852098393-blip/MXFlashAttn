"""The native M1 path must publish package level dispatch evidence.

The vLLM bridge fails closed: when a decoder call returns without dispatch
info it raises inside the EngineCore worker, which kills the engine.  The
M1 kernel is reached through the native extension, not through the
mxflashattn public API, so it has to publish the evidence itself.  Before
that was added, every call that actually used our own kernel took the
EngineCore down (observed on 2026-10-23 with MXFA_M1_DECODE=1 on the
vLLM 0.17 instance: "MXFlashAttn decoder returned without dispatch
evidence").
"""

from dataclasses import dataclass

import torch

from integrations.vllm import decoder_adapter
from mxflashattn.dispatch import get_last_dispatch_info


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


class FakeExtension:
    def __init__(self):
        self.calls = []

    def paged_decode_split(self, query, key_cache, value_cache, block_table,
                           cache_seqlens, scale, stream, nparts, chunk):
        self.calls.append({"nparts": nparts, "chunk": chunk})
        return torch.zeros_like(query)


def make_case():
    # 2 tokens, 4 query heads; the packed cache carries 2 kv heads, so the
    # GQA ratio is 2 and head_dim is 64: both are inside the M1 contract.
    q = torch.randn(2, 4, 64, dtype=torch.float16)
    cache = torch.randn(2, 4, 16, 2, 64, dtype=torch.float16)
    metadata = Metadata(
        num_actual_tokens=2, max_query_len=1,
        query_start_loc=torch.tensor([0, 1, 2]), max_seq_len=17,
        seq_lens=torch.tensor([17, 16]), block_table=torch.tensor([[0, 1], [2, 3]]),
        slot_mapping=torch.tensor([0, 1]),
    )
    return q, cache, metadata


class FakeStream:
    cuda_stream = 0


def test_m1_split_decode_publishes_dispatch_evidence(monkeypatch):
    monkeypatch.setenv("MXFA_M1_DECODE", "1")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: FakeStream())
    monkeypatch.delenv("MXFLASHATTN_M1_DEBUG_LOG", raising=False)
    q, cache, metadata = make_case()
    extension = FakeExtension()
    monkeypatch.setattr(decoder_adapter, "_load_m1_extension", lambda: extension)
    monkeypatch.setattr(decoder_adapter, "flash_attn_with_kvcache",
                        lambda *args, **kwargs: torch.zeros_like(q))
    output, _ = decoder_adapter.decode_forward(
        q, cache, metadata, softmax_scale=64 ** -0.5)
    assert extension.calls, "the native M1 kernel was not reached"
    info = get_last_dispatch_info()
    assert info is not None, "the M1 path published no dispatch evidence"
    assert info.backend == "m1_split_decode"
    assert info.operation == "paged_decode_split"


def test_m1_flag_off_never_reaches_the_native_kernel(monkeypatch):
    """With the opt-in flag off the native kernel must stay untouched."""
    monkeypatch.setenv("MXFA_M1_DECODE", "0")
    q, cache, metadata = make_case()
    extension = FakeExtension()
    monkeypatch.setattr(decoder_adapter, "_load_m1_extension", lambda: extension)
    monkeypatch.setattr(decoder_adapter, "flash_attn_with_kvcache",
                        lambda *args, **kwargs: torch.zeros_like(q))
    decoder_adapter.decode_forward(q, cache, metadata, softmax_scale=64 ** -0.5)
    assert not extension.calls
