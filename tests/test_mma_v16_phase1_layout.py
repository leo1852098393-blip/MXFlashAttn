from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
KERNEL = ROOT / "csrc_native" / "mma_decode_kernel.cpp"
PROBE = ROOT / "csrc_native" / "mma_resource_probe.cpp"
BUILD = ROOT / "csrc_native" / "build_mma_v16_phase1_layouts.sh"
WARP_BUILD = ROOT / "csrc_native" / "build_mma_v16_phase1_warps.sh"


def test_layout_switches_default_to_frozen_candidate_behavior():
    source = KERNEL.read_text(encoding="utf-8")

    assert "#define MXFA_Q_IN_K_BUFFER 0" in source
    assert "#define MXFA_STRIDE_PAD 16" in source
    assert "constexpr int STRIDE = D + MXFA_STRIDE_PAD;" in source
    assert "constexpr int Q_ROWS = MXFA_Q_IN_K_BUFFER ? 0 : 16;" in source
    assert "STAGING_SMEM > REDUCTION_SMEM" in source


def test_q_reuse_has_a_block_barrier_before_k_overwrites_storage():
    source = KERNEL.read_text(encoding="utf-8")
    q_fragment = source.index("qfrag[dt] =")
    reuse_barrier = source.index(
        "#if MXFA_Q_IN_K_BUFFER\n  /*",
        q_fragment,
    )
    first_k_store = source.index("*(V2U *)(cK + row * STRIDE + col)", q_fragment)

    assert q_fragment < reuse_barrier < first_k_store
    assert "__syncthreads();" in source[reuse_barrier:first_k_store]


def test_resource_probe_uses_the_same_layout_formula():
    source = PROBE.read_text(encoding="utf-8")

    assert "constexpr int STRIDE = D + MXFA_STRIDE_PAD;" in source
    assert "constexpr int Q_ROWS = MXFA_Q_IN_K_BUFFER ? 0 : 16;" in source
    assert "STAGING_SHARED_BYTES > REDUCTION_SHARED_BYTES" in source
    assert "values[kQInKBuffer]" in source
    assert "values[kStridePad]" in source


def test_phase1_builds_are_uniquely_named_and_do_not_replace_frozen_so():
    source = BUILD.read_text(encoding="utf-8")

    assert "build_decode _w4sbwbnh_qreuse" in source
    assert "build_decode _w4sbwbnh_stride0" in source
    assert "build_decode _w4sbwbnh_qreuse_stride0" in source
    assert "build_decode _w4sbwbnh " not in source


def test_phase1_warp_controls_do_not_rebuild_frozen_w4_candidate():
    source = WARP_BUILD.read_text(encoding="utf-8")

    assert "for nwarp in 1 2 3" in source
    assert 'suffix="_w${nwarp}sbwbnh"' in source
    assert "for nwarp in 1 2 3 4" not in source
    assert "build_mma_v16_candidate.sh" not in source
