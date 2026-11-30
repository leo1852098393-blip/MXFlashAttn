"""Small, explicit bridge for validated vLLM paged decoder metadata.

This adapter intentionally supports one-token decode only. It converts the
packed vLLM tensors and legacy 5D or MetaX 0.28 packed 4D KV cache layouts into
``flash_attn_with_kvcache``. Prefill, cascade attention, FP8, and
scheduler-specific metadata are rejected until they have dedicated tests.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

from mxflashattn import flash_attn_with_kvcache
from mxflashattn.mma_metadata import infer_mma_metadata
from mxflashattn.policy import WorkloadShape
from mxflashattn.profile import load_profile
from integrations.vllm.m1_config import choose_m1_launch, select_m1_split_function

# inspect_layout() reads query_start_loc / seq_lens back to the host, which is a
# device synchronisation. Inside vLLM this runs once per layer per decode step
# (28 layers x N steps x prompts), so it dominates end-to-end latency. The cheap
# shape/device/dtype checks always run; the host-syncing inspection is gated and
# enabled by the test suite via MXFLASHATTN_STRICT_LAYOUT=1.
STRICT_LAYOUT = os.getenv("MXFLASHATTN_STRICT_LAYOUT", "0") == "1"
def _transparent_enabled() -> bool:
    # Resolve at call time so vLLM workers and tests can configure the mode
    # after importing this module.
    return os.getenv("MXFLASHATTN_TRANSPARENT", "0") == "1"


_m1_extension = None


_mma_extension = None

# The builds that the routing table can name.  The warp count of the decode and
# the variant of the split merge are compile time properties of the shared
# object, so a shape class can be served by one build and another class by
# another one; the table names the build and the adapter loads it.
_MMA_EXTENSIONS: dict[str, object] = {}


_MMA_PROFILE = None
_MMA_PROFILE_PATH = None
_MMA_PROFILE_ERROR = None


def _mma_extension_path() -> Path:
    """Resolve the explicitly selected research build or the safe default."""
    configured = os.getenv("MXFA_MMA_SO", "").strip()
    default = Path(__file__).resolve().parents[2] / "csrc_native" / "mxmmadec.so"
    if not configured:
        return default
    candidate = Path(configured).expanduser()
    if not candidate.is_absolute():
        candidate = default.parent / candidate
    return candidate


def _mma_variant_from_name(name: str) -> str:
    return infer_mma_metadata(name)["mma_variant"]


def _runtime_mma_variant() -> str:
    explicit = os.getenv("MXFA_MMA_VARIANT", "").strip().casefold()
    if explicit:
        return explicit
    explicit_nwarp = os.getenv("MXFA_MMA_NWARP", "").strip()
    if explicit_nwarp.isdigit() and int(explicit_nwarp) > 0:
        return f"nwarp{int(explicit_nwarp)}"
    return _mma_variant_from_name(_mma_extension_path().name)


def _runtime_mma_so() -> str:
    return _mma_extension_path().name


@lru_cache(maxsize=8)
def _sha256_file(path_value: str) -> str | None:
    path = Path(path_value)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _runtime_mma_so_sha256() -> str | None:
    return _sha256_file(str(_mma_extension_path().resolve()))


def _import_mma_extension(path: Path):
    """Import one shared object under its own module name."""
    # The binding's PYBIND11_MODULE name follows TORCH_EXTENSION_NAME.
    # Research builds therefore export e.g. PyInit_mxmmadec_w4 rather
    # than the default PyInit_mxmmadec symbol.
    module_name = path.stem
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load MMA extension from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_mma_extension(build: str | None = None):
    """Load the tensor-core (MACA 16x16x16 MMA) decode extension.

    With no build the extension selected by MXFA_MMA_SO is loaded.  With a
    build name the routing table decides which shared object serves the shape,
    because the warp count of the decode and the variant of the split merge
    are compile time properties.
    """
    global _mma_extension
    if build:
        module = _MMA_EXTENSIONS.get(build)
        if module is None:
            module = _import_mma_extension(_mma_extension_path_for_build(build))
            _MMA_EXTENSIONS[build] = module
        return module
    if _mma_extension is None:
        _mma_extension = _import_mma_extension(_mma_extension_path())
    return _mma_extension


def _load_m1_extension():
    global _m1_extension
    if _m1_extension is None:
        path = Path(__file__).resolve().parents[2] / "csrc_native" / "mxmmain.so"
        spec = importlib.util.spec_from_file_location("mxmmain", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load M1 extension from {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _m1_extension = module
    return _m1_extension


_MMA_SPLIT_SCRATCH = {}


def _mma_mode() -> str:
    value = os.getenv("MXFA_MMA_DECODE", "0").strip().casefold()
    if value in {"1", "true", "on", "force"}:
        return "force"
    if value == "auto":
        return "auto"
    return "off"


def _cuda_graph_capturing() -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except (AttributeError, RuntimeError):
        return False


_GRAPH_PROFILE = None
_GRAPH_PROFILE_PATH = None
_GRAPH_PROFILE_ERROR = None
_GRAPH_PROFILE_BUILDS: dict[str, str] = {}


def _mma_extension_path_for_build(build: str) -> Path:
    """The shared object of a build that the routing table names.

    The table maps a build name to a file name next to the selected research
    build.  A name that the table does not know falls back to the selected
    build, so a table without builds keeps working.  A table that carries a
    fingerprint names the file and the hash of the artifact that was
    measured, and the hash is checked by the caller.
    """
    default = _mma_extension_path()
    entry = _GRAPH_PROFILE_BUILDS.get(build)
    if not entry:
        return default
    so_name = entry.get("file") if isinstance(entry, dict) else entry
    if not so_name:
        return default
    candidate = default.parent / str(so_name)
    if candidate.is_file():
        return candidate
    return default


def _build_fingerprint_mismatch(build: str | None) -> str | None:
    """The reason the named build is not the build that was measured.

    A shared object is rebuilt, and the hash of a rebuilt file moves even
    when the code is identical, so the hash of the artifact is the only thing
    that ties a deployed file to a measurement.  When the table carries the
    hash and the deployed file does not match it, the build is not the
    measured one and the request has to go to the vendor.
    """
    if not build:
        return None
    entry = _GRAPH_PROFILE_BUILDS.get(build)
    if not isinstance(entry, dict):
        return None
    expected = str(entry.get("sha256") or "").strip().lower()
    if not expected:
        return None
    path = _mma_extension_path_for_build(build)
    try:
        actual = _sha256_file(str(path.resolve()))
    except OSError:
        actual = None
    if actual is None:
        return None
    if actual != expected:
        return ("graph_profile_build_sha_mismatch:expected=%s,actual=%s"
                % (expected, actual))
    return None


def _load_graph_profile():
    """The host-side routing table used while a CUDA graph is captured.

    The dispatch profile routes by an exact shape match, and the exact match
    needs the KV length - a device value, so reading it is a device-to-host
    synchronisation, which is illegal during a capture.  A captured graph is
    worse than that: the decision is baked at capture time while the KV
    length keeps growing, so a decision that depends on the KV length cannot
    be evaluated at all.

    The table is keyed by the shape class (batch, gqa, head_dim) and keeps a
    class only when the MMA backend wins by the routing gate at every swept
    KV length of that class, so the baked decision cannot fall out of the
    gate while the graph replays.  Nothing in it touches the device.
    """
    global _GRAPH_PROFILE, _GRAPH_PROFILE_PATH, _GRAPH_PROFILE_ERROR
    global _GRAPH_PROFILE_BUILDS
    path = os.getenv("MXFA_MMA_GRAPH_PROFILE", "").strip()
    if not path:
        _GRAPH_PROFILE = None
        _GRAPH_PROFILE_PATH = None
        _GRAPH_PROFILE_ERROR = None
        _GRAPH_PROFILE_BUILDS = {}
        return None
    if path == _GRAPH_PROFILE_PATH:
        return _GRAPH_PROFILE
    _GRAPH_PROFILE_PATH = path
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        table = {}
        for entry in payload.get("classes", []):
            key = (
                int(entry["batch"]),
                int(entry["gqa"]),
                int(entry["head_dim"]),
            )
            table[key] = entry
        _GRAPH_PROFILE = table
        # A build is either a file name or a record with the file name and
        # the fingerprint of the artifact that was measured.  The record has
        # to survive the load as a record, or the fingerprint is lost.
        builds = {}
        for name, value in (payload.get("builds") or {}).items():
            if isinstance(value, dict):
                builds[str(name)] = {
                    "file": str(value.get("file") or ""),
                    "sha256": str(value.get("sha256") or "").strip().lower(),
                    "recipe": value.get("recipe"),
                }
            else:
                builds[str(name)] = str(value)
        _GRAPH_PROFILE_BUILDS = builds
        _GRAPH_PROFILE_ERROR = None
    except Exception as exc:
        _GRAPH_PROFILE = None
        _GRAPH_PROFILE_ERROR = f"{type(exc).__name__}:{exc}"
    return _GRAPH_PROFILE


def _graph_class(query, key_cache):
    """The routing-table entry of a shape, or None."""
    table = _load_graph_profile()
    if not table:
        return None
    kv_heads = int(key_cache.shape[2])
    q_heads = int(query.shape[2])
    gqa = q_heads // kv_heads if kv_heads else 0
    key = (int(query.shape[0]), gqa, int(query.shape[3]))
    return table.get(key)


def _graph_kv_extent(key_cache, block_table):
    """The KV length the captured graph can serve, in tokens.

    The block table of a capture is padded to the KV extent of the graph, and
    every block holds a page of the KV cache, so the extent is the width of
    the block table times the page size.  The number of splits is baked into
    the graph, so this extent is the range over which the baked decision has
    to hold.
    """
    if block_table is None or getattr(block_table, "ndim", 0) != 2:
        return None
    page = int(key_cache.shape[1])
    return int(block_table.shape[1]) * page


def _graph_kv_floor(entry):
    """The lower end of the KV range the class of a table was proven over.

    A table is a claim about a KV range, and the claim has two ends.  The
    upper end is what the graph may serve past, the lower end is what the arm
    is already slower than the vendor below.  A table that was published
    before the lower end was a field of its own still carries it in the range
    it names, so both are read.
    """
    floor = entry.get("min_kv_len")
    if floor is None:
        span = entry.get("kv_range")
        if isinstance(span, (list, tuple)) and span:
            floor = span[0]
    return int(floor) if floor else None


def _graph_mma_selection(query, key_cache, block_table=None):
    """The capture-time decision: host-side, no device synchronisation.

    It returns the split count, the reason and the build that serves the
    shape.  The build is part of the decision because the warp count of the
    decode and the variant of the split merge are compile time properties of
    the shared object.
    """
    override = int(os.getenv("MXFA_GRAPH_SPLITS", "0") or 0)
    entry = _graph_class(query, key_cache)
    build = entry.get("build") if entry else None
    if override > 0:
        # An explicit override of the split count, for the measurements that
        # compare split counts inside a captured graph.
        return override, "graph_splits_override", build
    if _load_graph_profile() is None:
        if _GRAPH_PROFILE_ERROR:
            return None, f"graph_profile_error:{_GRAPH_PROFILE_ERROR}", None
        return None, "graph_profile_unavailable", None
    if entry is None:
        return None, "graph_profile_no_class", None
    if entry.get("route") != "mma":
        return None, "graph_profile_vendor_selected", None
    splits = entry.get("splits")
    if not splits or int(splits) < 1:
        return None, "graph_profile_no_splits", None
    mismatch = _build_fingerprint_mismatch(build)
    if mismatch:
        # The build that the table names is not the artifact that was
        # measured, so the measurement behind the table does not describe it.
        return None, mismatch, None
    limit = entry.get("max_kv_len")
    extent = _graph_kv_extent(key_cache, block_table)
    if limit and extent is not None and extent > int(limit):
        # The table was proven over a KV range that the graph can serve
        # past, and the decision of the graph cannot be taken back at
        # replay time, so the graph falls back to the vendor.
        return (
            None,
            "graph_profile_kv_extent_beyond_the_table:%d>%d"
            % (extent, int(limit)),
            None,
        )
    floor = _graph_kv_floor(entry)
    if floor and extent is not None and extent < int(floor):
        # The whole context window of the engine is below the range the table
        # was proven over, so not one request it can serve is inside the
        # envelope of the table.  The baked decision falls back to the vendor.
        return (
            None,
            "graph_profile_kv_extent_below_the_table:%d<%d"
            % (extent, int(floor)),
            None,
        )
    return int(splits), "graph_profile_class_match", build


def _warm_graph_scratch(query, key_cache):
    """Pre-allocate the scratch that a captured graph will need.

    The capture uses the split count of the routing table, which is not
    necessarily the split count the eager path uses, and a capture may not
    allocate.  Allocating it outside the capture keeps the capture free of
    both a synchronisation and an allocation.
    """
    entry = _graph_class(query, key_cache)
    override = int(os.getenv("MXFA_GRAPH_SPLITS", "0") or 0)
    if override > 0:
        splits = override
    else:
        if not entry:
            return
        splits = entry.get("splits")
    if not splits:
        return
    kv_heads = int(key_cache.shape[2])
    q_heads = int(query.shape[2])
    gqa = q_heads // kv_heads if kv_heads else 0
    _mma_output_buffer(
        int(query.shape[0]), q_heads, int(query.shape[3]),
        query.dtype, query.device,
    )
    _mma_split_scratch(
        int(splits), int(query.shape[0]), kv_heads, gqa,
        int(query.shape[3]), query.device,
    )


_MMA_OUTPUT_BUFFERS = {}


def _mma_output_buffer(batch, q_heads, head_dim, dtype, device):
    """The buffer the tensor-core kernel writes its attention output into.

    A plain allocation is fine in eager mode, but a CUDA graph capture may
    not hand out memory from the general pool: the block would belong to the
    graph's private pool and the tensor would be released as soon as the call
    returns, which leaves the captured kernel writing into a block that the
    next allocation may reuse.  A buffer that is allocated once, outside the
    capture, and reused keeps the pointer stable for every replay.
    """
    if os.getenv("MXFA_MMA_STATIC_OUT", "0") != "1":
        return torch.empty((batch, q_heads, head_dim), dtype=dtype, device=device)
    key = (batch, q_heads, head_dim, str(dtype), str(device))
    buffer = _MMA_OUTPUT_BUFFERS.get(key)
    if buffer is None:
        buffer = torch.empty((batch, q_heads, head_dim), dtype=dtype, device=device)
        _MMA_OUTPUT_BUFFERS[key] = buffer
    return buffer


def _mma_output_target(out, batch, q_heads, head_dim, dtype, device):
    """The buffer the kernel writes into, the caller's own when it fits.

    The caller of the attention owns the output buffer, and the kernel can
    write into it.  A separate buffer needs a copy afterwards, and a device to
    device copy of a few kilobytes has a fixed cost of about ten microseconds
    on this card: the trace of a decode step shows one such copy per layer per
    step, which is a fifth of the time the attention itself takes.  The
    vendor attention cannot avoid it, because the interface of the vendor
    kernel returns a new tensor instead of writing into a buffer of the
    caller.
    """
    if out is None or os.getenv("MXFA_MMA_DIRECT_OUT", "1") != "1":
        return _mma_output_buffer(batch, q_heads, head_dim, dtype, device)
    target = out[:batch]
    if (
        target.dtype != dtype
        or target.device != device
        or not target.is_contiguous()
        or target.numel() != batch * q_heads * head_dim
    ):
        return _mma_output_buffer(batch, q_heads, head_dim, dtype, device)
    return target.view(batch, q_heads, head_dim)


def _load_mma_profile():
    global _MMA_PROFILE, _MMA_PROFILE_PATH, _MMA_PROFILE_ERROR
    path = os.getenv("MXFA_MMA_PROFILE", "").strip()
    if not path:
        _MMA_PROFILE = None
        _MMA_PROFILE_PATH = None
        _MMA_PROFILE_ERROR = None
        return None
    if path == _MMA_PROFILE_PATH:
        return _MMA_PROFILE
    _MMA_PROFILE_PATH = path
    try:
        _MMA_PROFILE = load_profile(path)
        _MMA_PROFILE_ERROR = None
    except Exception as exc:
        _MMA_PROFILE = None
        _MMA_PROFILE_ERROR = f"{type(exc).__name__}:{exc}"
    return _MMA_PROFILE


def _profile_mma_compatibility_reason(profile, query, key_cache) -> str | None:
    """Reject calibrated data from a different compiled/runtime variant."""
    environment = profile.environment
    profile_variant = environment.get("mma_variant", "").strip().casefold()
    if profile_variant and profile_variant not in {"unknown", "mixed"}:
        runtime_variant = _runtime_mma_variant()
        if profile_variant != runtime_variant:
            return (
                f"profile_variant_mismatch:profile={profile_variant},"
                f"runtime={runtime_variant}"
            )

    expected_so_sha256 = environment.get("mma_so_sha256", "").strip().casefold()
    if expected_so_sha256:
        runtime_so_sha256 = _runtime_mma_so_sha256()
        if expected_so_sha256 != runtime_so_sha256:
            return (
                f"profile_so_sha256_mismatch:profile={expected_so_sha256},"
                f"runtime={runtime_so_sha256 or 'unavailable'}"
            )

    expected_kv_heads = environment.get("kv_heads", "").strip()
    if expected_kv_heads and expected_kv_heads != "unknown":
        if expected_kv_heads != str(int(key_cache.shape[2])):
            return (
                f"profile_kv_heads_mismatch:profile={expected_kv_heads},"
                f"runtime={int(key_cache.shape[2])}"
            )

    expected_page_size = environment.get("page_size", "").strip()
    if expected_page_size and expected_page_size != "unknown":
        if expected_page_size != str(int(key_cache.shape[1])):
            return (
                f"profile_page_size_mismatch:profile={expected_page_size},"
                f"runtime={int(key_cache.shape[1])}"
            )
    return None


def _host_max_seq(attn_metadata) -> int | None:
    """The longest KV length of the batch, read on the host.

    vLLM keeps the maximum of the lengths of the sequences on the host:  the
    attention metadata carries it, and vLLM itself hands that number to the
    kernel as the maximum key length of the call.  Reading it from the device
    instead is a synchronisation, and the eager path used to pay one per
    layer per token:  the host waits for the device to drain before it can
    dispatch the next layer, so the pipeline of the thirty six layers is
    broken and the time of a token becomes the sum of the layers instead of
    their maximum.
    """
    if attn_metadata is None:
        return None
    value = getattr(attn_metadata, "max_seq_len", None)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _device_kv_state(attn_metadata, cache_seqlens):
    """The maximum and the uniformity of the lengths of the batch.

    Reading them from the device is a synchronisation, and the answer is the
    same for every layer of a step, so they are read once per step and kept
    on the metadata, which vLLM builds once per step.  The host side maximum
    is part of the key of that cache:  every sequence of a decode step grows
    by one token, so a maximum that did not move is a step that did not
    happen.

    The maximum is the one of the rows and not the host side one:  the
    profile is keyed by an exact length, and the rows of a mixed batch are
    shorter than the longest request of the batch.
    """
    if attn_metadata is None:
        return None, None
    host_max = _host_max_seq(attn_metadata)
    if host_max is None:
        return None, None
    cached = getattr(attn_metadata, "_mxfa_device_kv", None)
    if cached is not None and cached[0] == host_max:
        return cached[1], cached[2]
    count = int(cache_seqlens.numel())
    if count == 0:
        return host_max, True
    if count == 1:
        # one row:  its length is the maximum, and the host knows it
        return host_max, True
    device_max = int(cache_seqlens.max().item())
    if count <= 1:
        uniform = True
    else:
        uniform = bool(torch.all(cache_seqlens == device_max).item())
    try:
        attn_metadata._mxfa_device_kv = (host_max, device_max, uniform)
    except (AttributeError, TypeError):
        pass
    return device_max, uniform


def _profile_mma_selection(query, key_cache, cache_seqlens, *, max_seq=None,
                           uniform=None):
    profile = _load_mma_profile()
    if profile is None:
        return None, "profile_unavailable"
    compatibility_reason = _profile_mma_compatibility_reason(
        profile, query, key_cache
    )
    if compatibility_reason is not None:
        return None, compatibility_reason
    if max_seq is None:
        max_seq = int(cache_seqlens.max().item())
    if uniform is None:
        uniform = True
        if cache_seqlens.numel():
            uniform = bool(torch.all(cache_seqlens == max_seq).item())
    if not uniform:
        return None, "profile_requires_uniform_kv_len"
    kv_heads = int(key_cache.shape[2])
    q_heads = int(query.shape[2])
    gqa = q_heads // kv_heads if kv_heads else 0
    shape = WorkloadShape(
        phase="decode",
        batch_size=int(query.shape[0]),
        query_len=1,
        kv_len=max_seq,
        head_dim=int(query.shape[3]),
        gqa_ratio=gqa,
    )
    point = profile.best_point(
        shape,
        minimum_improvement_pct=5.0,
        mma_variant=_runtime_mma_variant(),
        mma_so=_runtime_mma_so(),
    )
    if point is None:
        return None, "profile_no_exact_match"
    if point.backend != "mma_split_kv" or point.mma_splits is None:
        return None, "profile_vendor_selected"
    return int(point.mma_splits), "profile_exact_shape_match"


def _mma_split_count(batch, kv_heads, cache_seqlens, *, max_seq=None):
    """How many key slices one sequence is cut into.

    The tensor-core prototype gets its parallelism from the CTA count, so a
    single sequence is cut into ``splits`` slices that are merged afterwards.
    The operator opts in with MXFA_MMA_SPLITS; 0 or 1 keeps the old
    single-slice path.
    """
    limit = int(os.getenv("MXFA_MMA_SPLITS", "0") or 0)
    if limit <= 1:
        return 1
    if max_seq is None:
        max_seq = int(cache_seqlens.max().item())
    tiles = max(1, (max_seq + 15) // 16)
    return max(1, min(limit, tiles))


def _mma_split_scratch(splits, batch, kv_heads, gqa, head_dim, device):
    """Reusable scratch for the per-slice partial results."""
    key = (splits, batch, kv_heads, gqa, head_dim, str(device))
    cached = _MMA_SPLIT_SCRATCH.get(key)
    if cached is None:
        if _cuda_graph_capturing():
            return None
        o_scratch = torch.zeros((splits, batch, kv_heads, gqa, head_dim),
                                dtype=torch.float32, device=device)
        lse_scratch = torch.zeros((splits, batch, kv_heads, gqa, 4),
                                  dtype=torch.float32, device=device)
        cached = (o_scratch, lse_scratch)
        _MMA_SPLIT_SCRATCH[key] = cached
    return cached[0].data_ptr(), cached[1].data_ptr()


def _null_attention(query, batch: int, heads: int, head_dim: int):
    """An attention call that computes nothing.

    The end to end record and the operator level record of this project
    disagreed about the cost of the decode operator, and the difference was
    about 4 us per layer.  A differential measurement settles it: with the
    operator removed from the graph, the step time that is left is the model
    without the attention, and the difference between that and a step that
    runs an operator is the price of the operator in the conditions a worker
    really runs in.  The output is zeros, so the generated text is garbage;
    the step count, the KV length and the memory traffic of everything else
    are the ones of a real request.
    """
    out = torch.zeros((batch, heads * head_dim), dtype=query.dtype,
                      device=query.device)
    try:
        from mxflashattn.dispatch import set_last_dispatch_info

        set_last_dispatch_info("null_attention", "null_attention")
    except Exception:
        pass
    return out


def _try_mma_split_decode(
       query: torch.Tensor,
       key_cache: torch.Tensor,
       value_cache: torch.Tensor,
       block_table: torch.Tensor,
       cache_seqlens: torch.Tensor,
       *,
       softmax_scale: float,
       out: torch.Tensor | None = None,
       attn_metadata: Any = None,
):
    """Use the C500 tensor-core decode kernel when enabled and applicable."""
    debug_path = os.getenv("MXFLASHATTN_M1_DEBUG_LOG")

    def skip(reason: str):
        if debug_path:
            try:
                with open(debug_path, "a", encoding="utf-8") as stream:
                    stream.write(
                        f"mma_skip shape={tuple(query.shape)} reason={reason}\n")
            except OSError:
                pass
        return None

    def note(message: str):
        if debug_path:
            try:
                with open(debug_path, "a", encoding="utf-8") as stream:
                    stream.write(message + "\n")
            except OSError:
                pass

    mode = _mma_mode()
    if mode == "off":
        return skip("flag_off")
    if query.ndim != 4 or query.shape[1] != 1:
        return skip(f"query_contract:{tuple(query.shape)}")
    if key_cache.ndim != 4 or value_cache.shape != key_cache.shape:
        return skip(
            f"cache_contract:{tuple(key_cache.shape)}/{tuple(value_cache.shape)}")
    if (
        query.dtype != torch.float16
        or key_cache.dtype != torch.float16
        or value_cache.dtype != torch.float16
    ):
        return skip(
            f"dtype_contract:query={query.dtype},key={key_cache.dtype},value={value_cache.dtype}"
        )
    batch, _, q_heads, head_dim = query.shape
    kv_heads = key_cache.shape[2]
    gqa = q_heads // kv_heads if kv_heads else 0
    if head_dim not in (64, 128) or gqa not in (1, 2, 4, 8):
        return skip(f"shape_contract:q_heads={q_heads},kv_heads={kv_heads},d={head_dim}")
    if cache_seqlens.numel() != batch or block_table.shape[0] != batch:
        return skip(
            f"metadata_contract:batch={batch},seq={cache_seqlens.numel()}")
    try:
        capturing = _cuda_graph_capturing()
        selection = "forced"
        build = None
        if mode == "auto":
            if capturing:
                # A capture may not synchronize with the device and bakes its
                # decision, so the host-side routing table decides.
                splits, selection, build = _graph_mma_selection(
                    query, key_cache, block_table
                )
                if splits is None:
                    return skip(selection)
            else:
                _warm_graph_scratch(query, key_cache)
                # The length of the KV and the uniformity of the batch are
                # read once per step:  a device to host copy is a
                # synchronisation, and the eager path used to pay one per
                # layer per token.
                max_seq, uniform = _device_kv_state(
                    attn_metadata, cache_seqlens)
                splits, selection = _profile_mma_selection(
                    query, key_cache, cache_seqlens,
                    max_seq=max_seq, uniform=uniform,
                )
                if splits is None:
                    if _MMA_PROFILE_ERROR:
                        return skip(f"{selection}:{_MMA_PROFILE_ERROR}")
                    return skip(selection)
        elif capturing and int(os.getenv("MXFA_MMA_SPLITS", "0") or 0) > 1:
            # A graph replay cannot grow the Python-side scratch cache, so the
            # split count has to come from the host-side routing table.  The
            # operator's limit still applies.
            limit = int(os.getenv("MXFA_MMA_SPLITS", "0") or 0)
            graph_splits, reason, build = _graph_mma_selection(
                query, key_cache, block_table
            )
            if graph_splits:
                splits = max(1, min(limit, graph_splits))
                selection = "forced_graph_profile"
            else:
                # A refusal of the table is a refusal:  the request goes to
                # the vendor.  A decode with one split is an order of
                # magnitude slower than the vendor, so a refusal must never
                # become one.
                return skip(f"forced_graph_refused:{reason}")
        else:
            splits = _mma_split_count(
                batch, kv_heads, cache_seqlens,
                max_seq=_host_max_seq(attn_metadata),
            )

        extension = _load_mma_extension(build)
        stream = torch.cuda.current_stream().cuda_stream
        output = _mma_output_target(
            out, batch, q_heads, head_dim, query.dtype, query.device)
        o_scratch = lse_scratch = 0
        if splits > 1:
            scratch = _mma_split_scratch(
                splits, batch, kv_heads, gqa, head_dim, query.device)
            if scratch is None:
                return skip("graph_scratch_not_preallocated")
            o_scratch, lse_scratch = scratch
        extension.decode(
            query.data_ptr(), key_cache.data_ptr(), value_cache.data_ptr(),
            output.data_ptr(), batch,
            int(key_cache.shape[0]) * int(key_cache.shape[1]),
            q_heads, kv_heads, head_dim, gqa, float(softmax_scale), 5,
            block_table.data_ptr(), cache_seqlens.data_ptr(),
            int(key_cache.shape[1]), int(block_table.stride(0)),
            0, splits, o_scratch, lse_scratch, stream,
        )
        if splits > 1:
            extension.combine(o_scratch, lse_scratch, output.data_ptr(),
                              batch, kv_heads, gqa, head_dim, splits, stream)
        if debug_path:
            try:
                detail = (
                    f"mma_hit q={tuple(query.shape)} "
                    f"k={tuple(key_cache.shape)}/{tuple(key_cache.stride())} "
                    f"v={tuple(value_cache.shape)} "
                    f"contig={key_cache.is_contiguous()} "
                    f"splits={splits} capturing={capturing} "
                    f"page={int(key_cache.shape[1])} "
                    f"bt_stride={int(block_table.stride(0))} "
                    f"o_ptr={output.data_ptr()} "
                )
                if not capturing:
                    detail += (
                        f"seqlens={cache_seqlens.reshape(-1)[:8].tolist()} "
                        f"bt0={block_table.reshape(-1)[:8].tolist()}"
                    )
                note(detail)
            except Exception:
                pass
        if os.getenv("MXFA_MMA_VERIFY", "0") == "1" and not capturing:
            # A runtime self-check: the same inputs through the vendor path
            # must give the same attention output.  It only runs eagerly,
            # because reading the reference back to the host is illegal while
            # a CUDA graph is captured.
            try:
                from mxflashattn import flash_attn_with_kvcache as _reference

                reference = _reference(
                    query, key_cache, value_cache,
                    cache_seqlens=cache_seqlens, block_table=block_table,
                    softmax_scale=softmax_scale, causal=True,
                )
                got = output.reshape(reference.shape).float()
                error = float((reference.float() - got).abs().max().item())
                note(f"mma_verify err={error} ref={tuple(reference.shape)}")
            except Exception as exc:
                note(f"mma_verify_failed {type(exc).__name__}: {exc}")
        from integrations.vllm.backend import _record_event
        _record_event({
            "path": "mma_split_decode",
            "operation": "mma_decode_paged",
            "fallback": "false",
            "kv_splits": splits,
            "selection": selection,
        })
        from mxflashattn.dispatch import set_last_dispatch_info
        set_last_dispatch_info("mma_split_decode", "mma_decode_paged")
        return output
    except Exception as exc:
        return skip(f"mma_failed:{type(exc).__name__}:{exc}")


def _try_m1_split_decode(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    *,
    softmax_scale: float,
):
    """Use the C500 M1 kernel only when explicitly enabled and fully supported."""
    debug_path = os.getenv("MXFLASHATTN_M1_DEBUG_LOG")

    def skip(reason: str):
        if debug_path:
            try:
                with open(debug_path, "a", encoding="utf-8") as stream:
                    stream.write(f"m1_skip shape={tuple(query.shape)} reason={reason}\n")
            except OSError:
                pass
        return None

    if os.getenv("MXFA_M1_DECODE", "0") != "1":
        return skip("flag_off")
    if query.ndim != 4 or query.shape[1] != 1:
        return skip(f"query_contract:{tuple(query.shape)}")
    if key_cache.ndim != 4 or value_cache.shape != key_cache.shape:
        return skip(f"cache_contract:{tuple(key_cache.shape)}/{tuple(value_cache.shape)}")
    if query.dtype not in (torch.float16, torch.bfloat16) or key_cache.dtype != query.dtype:
        return skip(f"dtype_contract:{query.dtype}/{key_cache.dtype}")
    cache_contiguous = key_cache.is_contiguous() and value_cache.is_contiguous()
    if not cache_contiguous and (
        key_cache.stride(3) != 1 or value_cache.stride(3) != 1
    ):
        return skip(f"unsupported_kv_strides:{key_cache.stride()}/{value_cache.stride()}")
    batch, _, q_heads, head_dim = query.shape
    kv_heads = key_cache.shape[2]
    gqa = q_heads // kv_heads if kv_heads else 0
    if head_dim not in (64, 128) or gqa not in (2, 4, 8):
        return skip(f"shape_contract:q_heads={q_heads},kv_heads={kv_heads},d={head_dim}")
    if cache_seqlens.numel() != batch or block_table.shape[0] != batch:
        return skip(
            f"metadata_contract:batch={batch},seq={cache_seqlens.numel()},bt={block_table.shape[0]}"
        )
    try:
        extension = _load_m1_extension()
        max_seq = int(block_table.shape[1]) * int(key_cache.shape[1])
        base = batch * kv_heads
        rows_block = 32 if gqa == 8 else 16
        nparts, chunk_len = choose_m1_launch(base, max_seq, rows_block)
        stream = torch.cuda.current_stream().cuda_stream
        split_fn, operation = select_m1_split_function(
            extension,
            cache_contiguous=cache_contiguous,
            unrolled_combine=os.getenv("MXFA_M1_UNROLLED_COMBINE", "0") == "1",
        )
        result = split_fn(
            query.contiguous(),
            key_cache,
            value_cache,
            block_table.to(dtype=torch.int32),
            cache_seqlens.to(dtype=torch.int32),
            softmax_scale,
            stream,
            nparts,
            chunk_len,
        )
        path_name = (
            "m1_split_decode_unrolled"
            if operation == "paged_decode_split_unrolled"
            else "m1_split_decode"
        )
        from integrations.vllm.backend import _record_event
        _record_event({
            "path": path_name,
            "operation": operation,
            "fallback": "false",
            "nparts": str(nparts),
        })
        # The M1 kernel is reached through the native extension, not through
        # the mxflashattn public API, so the package level dispatch evidence
        # has to be published here.  Without it the vLLM bridge sees no
        # dispatch info and fails the EngineCore closed.
        from mxflashattn.dispatch import set_last_dispatch_info
        set_last_dispatch_info(path_name, operation)
        return result
    except Exception as exc:
        # This is an opt-in accelerator path. Unsupported or unavailable
        # native execution must preserve the existing vendor fallback.
        debug_path = os.getenv("MXFLASHATTN_M1_DEBUG_LOG")
        if debug_path:
            try:
                with open(debug_path, "a", encoding="utf-8") as stream:
                    stream.write(f"m1_skip shape={tuple(query.shape)} reason={exc!r}\n")
            except OSError:
                pass
        return None


@dataclass(frozen=True, slots=True)
class DecoderLayout:
    num_actual_tokens: int
    batch_size: int
    query_lens: tuple[int, ...]
    max_query_len: int
    seq_lens: tuple[int, ...]
    query_start_loc: tuple[int, ...]
    block_table_shape: tuple[int, int]
    kv_cache_shape: tuple[int, ...]
    scheduler_metadata_present: bool


class DecoderAdapterBlocked(RuntimeError):
    """Raised when vLLM metadata is outside the verified adapter contract."""


def inspect_layout(query: torch.Tensor, kv_cache: torch.Tensor, attn_metadata: Any) -> DecoderLayout:
    """Validate and record the vLLM 0.17 decoder tensor layout."""
    required = (
        "num_actual_tokens", "max_query_len", "query_start_loc", "max_seq_len",
        "seq_lens", "block_table", "scheduler_metadata", "causal", "use_cascade",
    )
    missing = [name for name in required if not hasattr(attn_metadata, name)]
    if missing:
        raise DecoderAdapterBlocked(f"metadata_missing_fields:{','.join(missing)}")
    if query.ndim != 3:
        raise DecoderAdapterBlocked(f"query_rank:{query.ndim},expected:3")
    if not _is_supported_kv_cache_shape(query, kv_cache):
        raise DecoderAdapterBlocked(
            f"kv_cache_shape:{tuple(kv_cache.shape)},expected:[2,blocks,block_size,kv_heads,head_dim] "
            "or [blocks,kv_heads,block_size,2*head_dim]"
        )
    starts = tuple(int(x) for x in attn_metadata.query_start_loc.detach().cpu().tolist())
    seq_lens = tuple(int(x) for x in attn_metadata.seq_lens.detach().cpu().tolist())
    if len(starts) != len(seq_lens) + 1 or starts[0] != 0 or starts[-1] != int(attn_metadata.num_actual_tokens):
        raise DecoderAdapterBlocked("query_start_loc_does_not_cover_num_actual_tokens")
    query_lens = tuple(right - left for left, right in zip(starts, starts[1:]))
    block_table = attn_metadata.block_table
    if block_table.ndim != 2 or block_table.shape[0] != len(seq_lens):
        raise DecoderAdapterBlocked("block_table_rows_do_not_match_batch")
    return DecoderLayout(
        num_actual_tokens=int(attn_metadata.num_actual_tokens),
        batch_size=len(seq_lens),
        query_lens=query_lens,
        max_query_len=int(attn_metadata.max_query_len),
        seq_lens=seq_lens,
        query_start_loc=starts,
        block_table_shape=(int(block_table.shape[0]), int(block_table.shape[1])),
        kv_cache_shape=tuple(int(x) for x in kv_cache.shape),
        scheduler_metadata_present=attn_metadata.scheduler_metadata is not None,
    )


def fast_layout(query: torch.Tensor, kv_cache: torch.Tensor, attn_metadata: Any) -> DecoderLayout:
    """Cheap layout capture that performs no device-to-host synchronisation."""
    required = (
        "num_actual_tokens", "max_query_len", "query_start_loc", "max_seq_len",
        "seq_lens", "block_table", "scheduler_metadata", "causal", "use_cascade",
    )
    missing = [name for name in required if not hasattr(attn_metadata, name)]
    if missing:
        raise DecoderAdapterBlocked(f"metadata_missing_fields:{','.join(missing)}")
    if query.ndim != 3:
        raise DecoderAdapterBlocked(f"query_rank:{query.ndim},expected:3")
    if not _is_supported_kv_cache_shape(query, kv_cache):
        raise DecoderAdapterBlocked(
            f"kv_cache_shape:{tuple(kv_cache.shape)},expected:[2,blocks,block_size,kv_heads,head_dim] "
            "or [blocks,kv_heads,block_size,2*head_dim]"
        )
    block_table = attn_metadata.block_table
    if block_table.ndim != 2:
        raise DecoderAdapterBlocked("block_table_rows_do_not_match_batch")
    batch = int(block_table.shape[0])
    max_query_len = int(attn_metadata.max_query_len)
    return DecoderLayout(
        num_actual_tokens=int(attn_metadata.num_actual_tokens),
        batch_size=batch,
        query_lens=tuple([max_query_len] * batch),
        max_query_len=max_query_len,
        seq_lens=(),
        query_start_loc=(),
        block_table_shape=(batch, int(block_table.shape[1])),
        kv_cache_shape=tuple(int(x) for x in kv_cache.shape),
        scheduler_metadata_present=attn_metadata.scheduler_metadata is not None,
    )


def _is_supported_kv_cache_shape(query: torch.Tensor, kv_cache: torch.Tensor) -> bool:
    """Recognize the legacy 5D cache and MetaX/vLLM 0.28 packed 4D cache."""
    if kv_cache.ndim == 5:
        return kv_cache.shape[0] == 2
    return (
        kv_cache.ndim == 4
        and query.ndim == 3
        and kv_cache.shape[-1] == 2 * query.shape[-1]
        and kv_cache.shape[1] > 0
        and kv_cache.shape[2] > 0
    )


def _unpack_kv_cache(query: torch.Tensor, kv_cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the kernel's [blocks, block_size, kv_heads, head_dim] views."""
    if kv_cache.ndim == 5:
        return kv_cache.unbind(0)
    key_cache, value_cache = kv_cache.transpose(1, 2).split(query.shape[-1], dim=-1)
    return key_cache, value_cache


def decode_forward(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    attn_metadata: Any,
    *,
    softmax_scale: float,
    causal: bool = True,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, DecoderLayout]:
    """Run the verified one-token paged decode path through MXFlashAttn.

    vLLM updates the cache before calling attention. Consequently ``k`` and
    ``v`` are omitted here and ``seq_lens`` describes the already populated
    cache. This is stricter than vLLM's general FlashAttention implementation
    so an unsupported prefill path cannot silently delegate.
    """
    if os.getenv("MXFLASHATTN_GRAPH_DECODE", "0") == "1":
        # Graph-safe path is decoder-only. Prefill may have a static padded
        # query shape, but its metadata is not one cache sequence per query
        # row; sending it to the paged KV decoder corrupts outputs.
        # In full CUDA-graph mode vLLM pads q to a capture size while keeping
        # one metadata row per logical request. A singleton seq_lens/block row
        # therefore identifies a padded one-token decode, even when
        # max_query_len contains the capture/prefill value (for example 15).
        num_prefill_tokens = int(
            getattr(attn_metadata, "num_prefill_tokens", 0) or 0)
        if num_prefill_tokens > 0:
            # A prefill carries many query tokens for one request, which is
            # indistinguishable from the padded decode heuristic below: one
            # metadata row and fewer rows than query tokens.  Sending it to
            # the paged decoder computes the attention of a single token
            # instead of the whole prompt, and the first generated token is
            # already wrong.  The reason keeps the "single_token_decode"
            # marker, so the bridge falls back to the vendor implementation.
            raise DecoderAdapterBlocked(
                "only_single_token_decode_supported:"
                f"num_prefill_tokens={num_prefill_tokens}"
            )
        has_padded_decode = (
            attn_metadata.seq_lens.ndim == 1
            and attn_metadata.block_table.ndim == 2
            and attn_metadata.seq_lens.numel() == attn_metadata.block_table.shape[0]
            and attn_metadata.seq_lens.numel() < query.shape[0]
        )
        has_split_decode = (
            int(getattr(attn_metadata, "num_decode_tokens", 0) or 0) > 0
            and int(getattr(attn_metadata, "num_decodes", 0) or 0) > 0
            and getattr(attn_metadata, "decode_seq_lens", None) is not None
            and getattr(attn_metadata, "decode_block_table", None) is not None
        )
        if int(getattr(attn_metadata, "max_query_len", 0)) != 1 and not has_padded_decode and not has_split_decode:
            raise DecoderAdapterBlocked(
                f"only_single_token_decode_supported:max_query_len={int(getattr(attn_metadata, 'max_query_len', 0))}"
            )
        return _decode_forward_graph(query, kv_cache, attn_metadata,
                                     softmax_scale=softmax_scale, causal=causal,
                                     out=out)
    if _transparent_enabled():
        # Transparent mode still only owns the verified one-token decoder
        # contract. Prefill has one seq_lens entry but many query tokens, so
        # forwarding it to the paged KV API produces a batch-size mismatch;
        # let vLLM's native implementation handle that path.
        if int(attn_metadata.max_query_len) != 1:
            raise DecoderAdapterBlocked(
                f"only_single_token_decode_supported:max_query_len={int(attn_metadata.max_query_len)}"
            )
        key_cache, value_cache = _unpack_kv_cache(query, kv_cache)
        n = int(attn_metadata.num_actual_tokens)
        q = query[:n].reshape(n, 1, query.shape[1], query.shape[2])
        # vLLM capture/replay metadata may expose seq_lens as a singleton
        # leading-dimension view (for example [1, batch]).  The public
        # flash-attn contract is strictly one-dimensional, so normalize the
        # view without reading it back to the host.
        seq_lens = attn_metadata.seq_lens.reshape(-1)
        cache_seqlens = (
            seq_lens
            if (seq_lens.device == query.device and seq_lens.dtype == torch.int32)
            else seq_lens.to(device=query.device, dtype=torch.int32)
        )
        bt_raw = attn_metadata.block_table
        block_table = bt_raw if (bt_raw.device == query.device and bt_raw.dtype == torch.int32) else bt_raw.to(device=query.device, dtype=torch.int32)
        result = flash_attn_with_kvcache(q, key_cache, value_cache, cache_seqlens=cache_seqlens, block_table=block_table, softmax_scale=softmax_scale, causal=causal)
        return result.reshape(n, -1), None
    layout = inspect_layout(query, kv_cache, attn_metadata) if STRICT_LAYOUT else fast_layout(query, kv_cache, attn_metadata)
    if not bool(attn_metadata.causal) and causal:
        raise DecoderAdapterBlocked("metadata_causal_flag_is_false")
    if bool(attn_metadata.use_cascade):
        raise DecoderAdapterBlocked("cascade_attention_not_supported_by_adapter")
    if layout.max_query_len != 1:
        import os as _os
        if _os.getenv("MXFLASHATTN_GRAPH_PROBE") == "1":
            try:
                with open("/tmp/graph_probe.log", "a") as _lf:
                    _lf.write(
                        f"max_query_len={layout.max_query_len} "
                        f"query_shape={tuple(query.shape)} "
                        f"n_actual={int(attn_metadata.num_actual_tokens)} "
                        f"meta_type={type(attn_metadata).__name__} "
                        f"has_capture_meta={hasattr(attn_metadata,'attention_metadata_for_capture')} "
                        f"q_start_loc_present={hasattr(attn_metadata,'query_start_loc')} "
                        f"seq_lens_shape={tuple(getattr(attn_metadata,'seq_lens',__import__('torch').empty(0)).shape) if hasattr(attn_metadata,'seq_lens') else 'NA'}\n"
                    )
            except Exception:
                pass
        raise DecoderAdapterBlocked(
            f"only_single_token_decode_supported:max_query_len={layout.max_query_len}"
        )
    if kv_cache.dtype not in (torch.float16, torch.bfloat16):
        raise DecoderAdapterBlocked(f"kv_cache_dtype_not_supported:{kv_cache.dtype}")
    key_cache, value_cache = _unpack_kv_cache(query, kv_cache)
    kv_heads = key_cache.shape[2]
    if query.shape[1] % kv_heads:
        raise DecoderAdapterBlocked("query_and_kv_head_counts_are_not_gqa_compatible")
    batch = layout.batch_size
    q = query[: layout.num_actual_tokens].reshape(batch, 1, query.shape[1], query.shape[2])
    # vLLM 0.17 already keeps these on the device in int32. Calling .to()
    # unconditionally costs a Python/dispatch round trip per layer per step, and
    # .clone() cost even more. Only convert when the contract is actually broken.
    seq_lens = attn_metadata.seq_lens
    cache_seqlens = (
        seq_lens if seq_lens.device == query.device and seq_lens.dtype == torch.int32
        else seq_lens.to(device=query.device, dtype=torch.int32)
    )
    block_table_raw = attn_metadata.block_table
    block_table = (
        block_table_raw
        if block_table_raw.device == query.device and block_table_raw.dtype == torch.int32
        else block_table_raw.to(device=query.device, dtype=torch.int32)
    )
    if os.getenv("MXFA_NULL_ATTN") == "1":
        return _null_attention(query, layout.num_actual_tokens,
                               query.shape[1], query.shape[2]), layout
    result = _try_mma_split_decode(
        q, key_cache, value_cache, block_table, cache_seqlens,
        softmax_scale=softmax_scale, out=out, attn_metadata=attn_metadata,
    )
    if result is None:
        result = _try_m1_split_decode(
            q, key_cache, value_cache, block_table, cache_seqlens,
            softmax_scale=softmax_scale,
        )
    if result is None:
        result = flash_attn_with_kvcache(
            q, key_cache, value_cache, cache_seqlens=cache_seqlens,
            block_table=block_table, softmax_scale=softmax_scale, causal=causal,
        )
    if os.getenv("MXFA_OPBENCH") and not _cuda_graph_capturing():
        # A diagnostic: compare every candidate operator on the tensors of the
        # live request.  It runs once and it never runs inside a capture.
        try:
            from integrations.vllm.opbench import maybe_run_opbench

            bench_splits = (
                int(os.getenv("MXFA_OPBENCH_SPLITS", "0") or 0)
                or _mma_split_count(batch, kv_heads, cache_seqlens,
                                    max_seq=_host_max_seq(attn_metadata))
            )
            maybe_run_opbench(
                q, key_cache, value_cache, block_table, cache_seqlens,
                softmax_scale=softmax_scale, causal=causal,
                splits=bench_splits,
            )
        except Exception:
            pass
    return result.reshape(layout.num_actual_tokens, -1), layout


def _decode_forward_graph(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    attn_metadata: Any,
    *,
    softmax_scale: float,
    causal: bool = True,
    out: torch.Tensor | None = None,
):
    """Run the static-shape graph decode using MetaX's split decode metadata.

    vLLM/MetaX keeps padded prefill metadata in ``seq_lens``/``block_table``
    and exposes the actual decode subset separately.  Using the former and
    broadcasting it to ``query.shape[0]`` makes a graph-shaped call execute
    with the wrong KV pages.
    """
    key_cache, value_cache = _unpack_kv_cache(query, kv_cache)
    decode_n = int(getattr(attn_metadata, "num_decode_tokens", 0) or 0)
    decode_batch = int(getattr(attn_metadata, "num_decodes", 0) or 0)
    decode_seq = getattr(attn_metadata, "decode_seq_lens", None)
    decode_bt = getattr(attn_metadata, "decode_block_table", None)
    if decode_n > 0 and decode_batch > 0 and decode_seq is not None and decode_bt is not None:
        q_tokens = query[:decode_n]
        if decode_n % decode_batch:
            raise DecoderAdapterBlocked("decode_tokens_not_divisible_by_num_decodes")
        q = q_tokens.reshape(decode_batch, decode_n // decode_batch, query.shape[1], query.shape[2]).contiguous()
        cache_seqlens = decode_seq.reshape(-1)
        block_table = decode_bt
        batch = decode_batch
    else:
        raw_seq = attn_metadata.seq_lens.reshape(-1)
        raw_bt = attn_metadata.block_table
        # Capture padding belongs to the graph buffer, not to the logical
        # attention batch. Use one q row per metadata row and leave padded q
        # rows out of the vendor call.
        batch = int(raw_seq.numel()) if raw_seq.numel() < query.shape[0] else query.shape[0]
        q = query[:batch].reshape(batch, 1, query.shape[1], query.shape[2]).contiguous()
        cache_seqlens = raw_seq
        block_table = raw_bt
    if cache_seqlens.device != query.device or cache_seqlens.dtype != torch.int32:
        cache_seqlens = cache_seqlens.to(device=query.device, dtype=torch.int32)
    if block_table.device != query.device or block_table.dtype != torch.int32:
        block_table = block_table.to(device=query.device, dtype=torch.int32)
    if cache_seqlens.numel() != batch or block_table.shape[0] != batch:
        raise DecoderAdapterBlocked("decode_metadata_batch_mismatch")
    cache_seqlens = cache_seqlens.contiguous()
    block_table = block_table.contiguous()
    if os.getenv("MXFA_NULL_ATTN") == "1":
        return _null_attention(query, q.shape[0] * q.shape[1], q.shape[2],
                               q.shape[3]), None
    result = _try_mma_split_decode(
        q, key_cache, value_cache, block_table, cache_seqlens,
        softmax_scale=softmax_scale, out=out, attn_metadata=attn_metadata,
    )
    if result is None:
        result = _try_m1_split_decode(
            q, key_cache, value_cache, block_table, cache_seqlens,
            softmax_scale=softmax_scale,
        )
    if result is None:
        result = flash_attn_with_kvcache(
            q, key_cache, value_cache, cache_seqlens=cache_seqlens,
            block_table=block_table, softmax_scale=softmax_scale, causal=causal,
        )
    return result.reshape(q.shape[0] * q.shape[1], -1), None
