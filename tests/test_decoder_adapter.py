from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from integrations.vllm import decoder_adapter
from integrations.vllm.decoder_adapter import DecoderAdapterBlocked, decode_forward, inspect_layout
from integrations.vllm.m1_config import choose_m1_launch
from mxflashattn.profile import PerformanceProfile, ProfilePoint, save_profile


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


def test_mma_extension_loader_uses_shared_object_stem(monkeypatch, tmp_path):
    module = object()
    loaded_names = []

    class Loader:
        def exec_module(self, loaded_module):
            assert loaded_module is module

    spec = SimpleNamespace(loader=Loader())
    monkeypatch.setenv("MXFA_MMA_SO", str(tmp_path / "mxmmadec_w4.so"))
    monkeypatch.setattr(decoder_adapter, "_mma_extension", None)
    monkeypatch.setattr(
        decoder_adapter.importlib.util,
        "spec_from_file_location",
        lambda name, path: (
            loaded_names.append((name, Path(path))),
            spec,
        )[1],
    )
    monkeypatch.setattr(
        decoder_adapter.importlib.util,
        "module_from_spec",
        lambda loaded_spec: module,
    )

    assert decoder_adapter._load_mma_extension() is module
    assert loaded_names == [
        ("mxmmadec_w4", tmp_path / "mxmmadec_w4.so"),
    ]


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


class FakeMmaExtension:
    def __init__(self):
        self.decode_splits = []
        self.combine_splits = []
        self.output_ptrs = []

    def decode(self, *args):
        self.decode_splits.append(args[17])
        self.output_ptrs.append(args[3])

    def combine(self, *args):
        self.combine_splits.append(args[7])


def make_mma_case():
    query = torch.randn(1, 1, 16, 128, dtype=torch.float16)
    key = torch.randn(8, 16, 4, 128, dtype=torch.float16)
    value = torch.randn_like(key)
    block_table = torch.zeros((1, 8), dtype=torch.int32)
    cache_seqlens = torch.tensor([128], dtype=torch.int32)
    return query, key, value, block_table, cache_seqlens


def test_mma_auto_uses_exact_profile_split_count(tmp_path, monkeypatch):
    profile_path = tmp_path / "mma-profile.json"
    save_profile(
        PerformanceProfile(
            calibrated=True,
            points=[
                ProfilePoint(
                    phase="decode",
                    batch_size=1,
                    query_len=1,
                    kv_len=128,
                    head_dim=128,
                    gqa_ratio=4,
                    backend="vendor",
                    median_latency_ms=0.10,
                    sample_count=5,
                ),
                ProfilePoint(
                    phase="decode",
                    batch_size=1,
                    query_len=1,
                    kv_len=128,
                    head_dim=128,
                    gqa_ratio=4,
                    backend="mma_split_kv",
                    median_latency_ms=0.08,
                    sample_count=5,
                    mma_splits=4,
                    mma_variant="nwarp2",
                    mma_so="mxmmadec.so",
                ),
            ],
        ),
        profile_path,
    )
    extension = FakeMmaExtension()
    events = []
    query, key, value, block_table, cache_seqlens = make_mma_case()

    monkeypatch.setenv("MXFA_MMA_DECODE", "auto")
    monkeypatch.setenv("MXFA_MMA_PROFILE", str(profile_path))
    monkeypatch.delenv("MXFA_MMA_SPLITS", raising=False)
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE", None)
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE_PATH", None)
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE_ERROR", None)
    monkeypatch.setattr(decoder_adapter, "_load_mma_extension", lambda build=None: extension)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: type("S", (), {"cuda_stream": 0})())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    from integrations.vllm import backend

    monkeypatch.setattr(backend, "_record_event", events.append)
    result = decoder_adapter._try_mma_split_decode(
        query, key, value, block_table, cache_seqlens, softmax_scale=128**-0.5,
    )

    assert result.shape == (1, 16, 128)
    assert extension.decode_splits == [4]
    assert extension.combine_splits == [4]
    assert events == [{
        "path": "mma_split_decode",
        "operation": "mma_decode_paged",
        "fallback": "false",
        "kv_splits": 4,
        "selection": "profile_exact_shape_match",
    }]


def test_mma_auto_rejects_profile_from_other_warp_variant(tmp_path, monkeypatch):
    profile_path = tmp_path / "mma-w4-profile.json"
    query, key, value, block_table, cache_seqlens = make_mma_case()
    save_profile(
        PerformanceProfile(
            calibrated=True,
            environment={
                "mma_variant": "nwarp4",
                "kv_heads": "4",
                "page_size": "16",
            },
            points=[
                ProfilePoint(
                    phase="decode",
                    batch_size=1,
                    query_len=1,
                    kv_len=128,
                    head_dim=128,
                    gqa_ratio=4,
                    backend="vendor",
                    median_latency_ms=0.10,
                    sample_count=100,
                ),
                ProfilePoint(
                    phase="decode",
                    batch_size=1,
                    query_len=1,
                    kv_len=128,
                    head_dim=128,
                    gqa_ratio=4,
                    backend="mma_split_kv",
                    median_latency_ms=0.08,
                    sample_count=100,
                    mma_splits=4,
                ),
            ],
        ),
        profile_path,
    )
    extension = FakeMmaExtension()
    monkeypatch.setenv("MXFA_MMA_DECODE", "auto")
    monkeypatch.setenv("MXFA_MMA_PROFILE", str(profile_path))
    monkeypatch.delenv("MXFA_MMA_SO", raising=False)
    monkeypatch.delenv("MXFA_MMA_VARIANT", raising=False)
    monkeypatch.delenv("MXFA_MMA_NWARP", raising=False)
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE", None)
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE_PATH", None)
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE_ERROR", None)
    monkeypatch.setattr(decoder_adapter, "_load_mma_extension", lambda build=None: extension)

    assert decoder_adapter._try_mma_split_decode(
        query, key, value, block_table, cache_seqlens,
        softmax_scale=128**-0.5,
    ) is None
    assert extension.decode_splits == []


def test_mma_auto_rejects_profile_with_wrong_kv_head_count(tmp_path, monkeypatch):
    profile_path = tmp_path / "qwen3-kv8-profile.json"
    query, key, value, block_table, cache_seqlens = make_mma_case()
    save_profile(
        PerformanceProfile(
            calibrated=True,
            environment={
                "mma_variant": "nwarp2",
                "mma_so": "mxmmadec_w2.so",
                "kv_heads": "8",
                "page_size": "16",
            },
            points=[
                ProfilePoint(
                    phase="decode",
                    batch_size=1,
                    query_len=1,
                    kv_len=128,
                    head_dim=128,
                    gqa_ratio=4,
                    backend="vendor",
                    median_latency_ms=0.10,
                    sample_count=100,
                ),
                ProfilePoint(
                    phase="decode",
                    batch_size=1,
                    query_len=1,
                    kv_len=128,
                    head_dim=128,
                    gqa_ratio=4,
                    backend="mma_split_kv",
                    median_latency_ms=0.08,
                    sample_count=100,
                    mma_splits=4,
                    mma_variant="nwarp2",
                    mma_so="mxmmadec_w2.so",
                ),
            ],
        ),
        profile_path,
    )
    load_calls = []
    monkeypatch.setenv("MXFA_MMA_DECODE", "auto")
    monkeypatch.setenv("MXFA_MMA_PROFILE", str(profile_path))
    monkeypatch.delenv("MXFA_MMA_SO", raising=False)
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE", None)
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE_PATH", None)
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE_ERROR", None)
    monkeypatch.setattr(decoder_adapter, "_runtime_mma_variant", lambda: "nwarp2")
    monkeypatch.setattr(
        decoder_adapter, "_runtime_mma_so", lambda: "mxmmadec_w2.so"
    )
    monkeypatch.setattr(
        decoder_adapter,
        "_load_mma_extension",
        lambda build=None: load_calls.append(True),
    )

    assert key.shape[2] == value.shape[2] == 4
    assert decoder_adapter._try_mma_split_decode(
        query, key, value, block_table, cache_seqlens,
        softmax_scale=128**-0.5,
    ) is None
    assert load_calls == []


def test_mma_auto_rejects_profile_for_different_shared_object_digest(
    tmp_path, monkeypatch
):
    profile_path = tmp_path / "mma-profile.json"
    query, key, value, block_table, cache_seqlens = make_mma_case()
    save_profile(
        PerformanceProfile(
            calibrated=True,
            environment={
                "mma_variant": "nwarp2",
                "mma_so": "mxmmadec.so",
                "mma_so_sha256": "a" * 64,
                "kv_heads": "4",
                "page_size": "16",
            },
            points=[
                ProfilePoint(
                    phase="decode",
                    batch_size=1,
                    query_len=1,
                    kv_len=128,
                    head_dim=128,
                    gqa_ratio=4,
                    backend="vendor",
                    median_latency_ms=0.10,
                    sample_count=100,
                ),
                ProfilePoint(
                    phase="decode",
                    batch_size=1,
                    query_len=1,
                    kv_len=128,
                    head_dim=128,
                    gqa_ratio=4,
                    backend="mma_split_kv",
                    median_latency_ms=0.08,
                    sample_count=100,
                    mma_splits=1,
                    mma_variant="nwarp2",
                    mma_so="mxmmadec.so",
                ),
            ],
        ),
        profile_path,
    )
    load_calls = []
    monkeypatch.setenv("MXFA_MMA_DECODE", "auto")
    monkeypatch.setenv("MXFA_MMA_PROFILE", str(profile_path))
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE", None)
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE_PATH", None)
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE_ERROR", None)
    monkeypatch.setattr(
        decoder_adapter, "_runtime_mma_so_sha256", lambda: "b" * 64
    )
    monkeypatch.setattr(
        decoder_adapter,
        "_load_mma_extension",
        lambda build=None: load_calls.append(True),
    )

    assert decoder_adapter._try_mma_split_decode(
        query,
        key,
        value,
        block_table,
        cache_seqlens,
        softmax_scale=128**-0.5,
    ) is None
    assert load_calls == []


def test_mma_auto_selects_only_runtime_variant_from_mixed_profile(tmp_path, monkeypatch):
    profile_path = tmp_path / "mixed-mma-profile.json"
    save_profile(
        PerformanceProfile(
            calibrated=True,
            environment={"kv_heads": "4", "page_size": "16", "mma_variant": "mixed"},
            points=[
                ProfilePoint(
                    phase="decode",
                    batch_size=1,
                    query_len=1,
                    kv_len=128,
                    head_dim=128,
                    gqa_ratio=4,
                    backend="vendor",
                    median_latency_ms=0.20,
                    sample_count=100,
                ),
                ProfilePoint(
                    phase="decode",
                    batch_size=1,
                    query_len=1,
                    kv_len=128,
                    head_dim=128,
                    gqa_ratio=4,
                    backend="mma_split_kv",
                    median_latency_ms=0.10,
                    sample_count=100,
                    mma_splits=4,
                    mma_variant="nwarp4",
                    mma_so="mxmmadec_w4.so",
                ),
                ProfilePoint(
                    phase="decode",
                    batch_size=1,
                    query_len=1,
                    kv_len=128,
                    head_dim=128,
                    gqa_ratio=4,
                    backend="mma_split_kv",
                    median_latency_ms=0.05,
                    sample_count=100,
                    mma_splits=4,
                    mma_variant="nwarp2",
                    mma_so="mxmmadec.so",
                ),
            ],
        ),
        profile_path,
    )
    extension = FakeMmaExtension()
    query, key, value, block_table, cache_seqlens = make_mma_case()
    monkeypatch.setenv("MXFA_MMA_DECODE", "auto")
    monkeypatch.setenv("MXFA_MMA_PROFILE", str(profile_path))
    monkeypatch.delenv("MXFA_MMA_SO", raising=False)
    monkeypatch.delenv("MXFA_MMA_VARIANT", raising=False)
    monkeypatch.delenv("MXFA_MMA_NWARP", raising=False)
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE", None)
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE_PATH", None)
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE_ERROR", None)
    monkeypatch.setattr(decoder_adapter, "_load_mma_extension", lambda build=None: extension)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: type("S", (), {"cuda_stream": 0})())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    from integrations.vllm import backend

    events = []
    monkeypatch.setattr(backend, "_record_event", events.append)
    result = decoder_adapter._try_mma_split_decode(
        query, key, value, block_table, cache_seqlens,
        softmax_scale=128**-0.5,
    )

    assert result.shape == (1, 16, 128)
    assert extension.decode_splits == [4]


def test_mma_auto_rejects_mixed_kv_lengths(tmp_path, monkeypatch):
    profile_path = tmp_path / "mma-profile.json"
    query = torch.randn(2, 1, 16, 128, dtype=torch.float16)
    key = torch.randn(16, 16, 4, 128, dtype=torch.float16)
    value = torch.randn_like(key)
    block_table = torch.zeros((2, 8), dtype=torch.int32)
    cache_seqlens = torch.tensor([128, 64], dtype=torch.int32)
    save_profile(
        PerformanceProfile(
            calibrated=True,
            points=[
                ProfilePoint(
                    phase="decode",
                    batch_size=2,
                    query_len=1,
                    kv_len=128,
                    head_dim=128,
                    gqa_ratio=4,
                    backend="vendor",
                    median_latency_ms=0.10,
                    sample_count=100,
                )
            ],
        ),
        profile_path,
    )
    monkeypatch.setenv("MXFA_MMA_DECODE", "auto")
    monkeypatch.setenv("MXFA_MMA_PROFILE", str(profile_path))
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE", None)
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE_PATH", None)
    monkeypatch.setattr(decoder_adapter, "_MMA_PROFILE_ERROR", None)
    assert decoder_adapter._try_mma_split_decode(
        query, key, value, block_table, cache_seqlens,
        softmax_scale=128**-0.5,
    ) is None


def test_mma_never_runs_bfloat16_kernel(monkeypatch):
    query = torch.randn(1, 1, 16, 128, dtype=torch.bfloat16)
    key = torch.randn(8, 16, 4, 128, dtype=torch.bfloat16)
    value = torch.randn_like(key)
    block_table = torch.zeros((1, 8), dtype=torch.int32)
    cache_seqlens = torch.tensor([128], dtype=torch.int32)
    monkeypatch.setenv("MXFA_MMA_DECODE", "1")
    monkeypatch.setattr(
        decoder_adapter,
        "_load_mma_extension",
        lambda build=None: pytest.fail(
            "bf16 must not load the fp16-only MMA extension"
        ),
    )

    assert decoder_adapter._try_mma_split_decode(
        query, key, value, block_table, cache_seqlens, softmax_scale=128**-0.5,
    ) is None


def test_mma_graph_capture_without_a_table_goes_to_the_vendor(monkeypatch):
    """A capture that cannot get a count sends the request to the vendor.

    A forced capture takes its count from the host-side routing table, and
    a table that is missing refuses the graph.  The refusal used to become a
    decode with one split, which is an order of magnitude slower than the
    vendor, so the refusal now goes to the vendor.
    """
    extension = FakeMmaExtension()
    query, key, value, block_table, cache_seqlens = make_mma_case()
    monkeypatch.setenv("MXFA_MMA_DECODE", "1")
    monkeypatch.setenv("MXFA_MMA_SPLITS", "8")
    monkeypatch.setattr(decoder_adapter, "_load_mma_extension", lambda build=None: extension)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: type("S", (), {"cuda_stream": 0})())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    result = decoder_adapter._try_mma_split_decode(
        query, key, value, block_table, cache_seqlens, softmax_scale=128**-0.5,
    )

    assert result is None
    assert extension.decode_splits == []
    assert extension.combine_splits == []


def test_mma_writes_into_the_output_buffer_of_the_caller(monkeypatch):
    """The kernel writes into the buffer the caller owns.

    A separate buffer needs a copy afterwards, and a device to device copy of
    a few kilobytes has a fixed cost of about ten microseconds on this card:
    the trace of a decode step shows one such copy per layer per step.
    """
    extension = FakeMmaExtension()
    query, key, value, block_table, cache_seqlens = make_mma_case()
    monkeypatch.setenv("MXFA_MMA_DECODE", "1")
    monkeypatch.setenv("MXFA_MMA_SPLITS", "4")
    monkeypatch.setattr(decoder_adapter, "_load_mma_extension", lambda build=None: extension)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: type("S", (), {"cuda_stream": 0})())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    out = torch.zeros((1, 16 * 128), dtype=torch.float16)
    result = decoder_adapter._try_mma_split_decode(
        query, key, value, block_table, cache_seqlens, softmax_scale=128**-0.5,
        out=out,
    )

    assert result.shape == (1, 16, 128)
    assert result.data_ptr() == out.data_ptr()
    assert extension.output_ptrs == [out.data_ptr()]


def test_mma_keeps_its_own_buffer_when_the_output_does_not_fit(monkeypatch):
    """A buffer of another type is not written into."""
    extension = FakeMmaExtension()
    query, key, value, block_table, cache_seqlens = make_mma_case()
    monkeypatch.setenv("MXFA_MMA_DECODE", "1")
    monkeypatch.setenv("MXFA_MMA_SPLITS", "4")
    monkeypatch.setattr(decoder_adapter, "_load_mma_extension", lambda build=None: extension)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: type("S", (), {"cuda_stream": 0})())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    out = torch.zeros((1, 16 * 128), dtype=torch.float32)
    result = decoder_adapter._try_mma_split_decode(
        query, key, value, block_table, cache_seqlens, softmax_scale=128**-0.5,
        out=out,
    )

    assert result.dtype == torch.float16
    assert result.data_ptr() != out.data_ptr()
    assert extension.output_ptrs != [out.data_ptr()]


def test_mma_direct_output_can_be_turned_off(monkeypatch):
    """The direct write is a switch, so the old path stays reachable."""
    extension = FakeMmaExtension()
    query, key, value, block_table, cache_seqlens = make_mma_case()
    monkeypatch.setenv("MXFA_MMA_DECODE", "1")
    monkeypatch.setenv("MXFA_MMA_SPLITS", "4")
    monkeypatch.setenv("MXFA_MMA_DIRECT_OUT", "0")
    monkeypatch.setattr(decoder_adapter, "_load_mma_extension", lambda build=None: extension)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: type("S", (), {"cuda_stream": 0})())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    out = torch.zeros((1, 16 * 128), dtype=torch.float16)
    result = decoder_adapter._try_mma_split_decode(
        query, key, value, block_table, cache_seqlens, softmax_scale=128**-0.5,
        out=out,
    )

    assert result.data_ptr() != out.data_ptr()
