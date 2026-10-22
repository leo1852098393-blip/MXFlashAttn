"""C500 M1 launch configuration shared by the vLLM adapter and plugin."""

from __future__ import annotations

import os


def select_m1_split_function(
    extension,
    *,
    cache_contiguous: bool,
    unrolled_combine: bool = False,
):
    """Select a supported split binding and report the operation actually used."""
    if not cache_contiguous:
        return extension.paged_decode_split_strided, "paged_decode_split_strided"
    if unrolled_combine:
        unrolled = getattr(extension, "paged_decode_split_unrolled", None)
        if unrolled is not None:
            return unrolled, "paged_decode_split_unrolled"
    return extension.paged_decode_split, "paged_decode_split"


def _positive_int(name: str) -> int | None:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def choose_m1_launch(base: int, max_seq: int, rows_block: int) -> tuple[int, int]:
    """Return (split parts, chunk length), using an uncalibrated heuristic.

    The overrides are intentionally opt-in and are meant for C500 profile
    sweeps. They do not change the default launch policy used by v1.4/v1.5.
    """
    if base <= 0 or max_seq <= 0 or rows_block <= 0:
        raise ValueError("base, max_seq and rows_block must be positive")

    forced_np = _positive_int("MXFA_M1_NP")
    if forced_np is None:
        nparts = 1
        while nparts < 64 and base * nparts < 2048:
            nparts *= 2
    else:
        if forced_np > 64 or forced_np & (forced_np - 1):
            raise ValueError("MXFA_M1_NP must be a power of two in [1, 64]")
        nparts = forced_np

    forced_chunk = _positive_int("MXFA_M1_CHUNK_LEN")
    if forced_chunk is None:
        chunk_len = (max_seq + nparts - 1) // nparts
        chunk_len = ((chunk_len + rows_block - 1) // rows_block) * rows_block
    else:
        chunk_len = forced_chunk
        if nparts * chunk_len < max_seq:
            raise ValueError("MXFA_M1_CHUNK_LEN does not cover the cache capacity")
    return nparts, chunk_len
