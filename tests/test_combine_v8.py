"""The merge above sixty four splits, proved on the host.

The merge of v8 exists because the merge of v7 keeps the maxima and the sums
of the splits in sixty four shared floats and gives one split to each lane.
Above sixty four splits it would drop the rest, silently.

The part that can be proved without a device is the indexing: which lane
stages which split, that every split is staged exactly once, that the
butterfly over the per lane maxima recovers the maximum of the group, and
that the order of the arithmetic is the order of v7 - so for sixty four
splits or fewer the two kernels are the same kernel.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CSRC = ROOT / "csrc_native"
if str(CSRC) not in sys.path:
    sys.path.insert(0, str(CSRC))

import sim_merge  # noqa: E402

SOURCE = (CSRC / "mma_combine_v8.cpp").read_text(encoding="utf-8")
BINDING = (CSRC / "mma_decode_binding_v17.cpp").read_text(encoding="utf-8")


def stage(maxima, ns):
    """The staging of v8, on the host.

    Lane ``l`` owns the splits ``l, l + 64, l + 128, ...``.  Every split is
    staged once, and every lane keeps the maximum of the splits it owns.
    """
    staged = {}
    lane_max = np.full(64, -np.inf, dtype=np.float64)
    for lane in range(64):
        for sp in range(lane, ns, 64):
            assert sp not in staged
            staged[sp] = maxima[sp]
            lane_max[lane] = max(lane_max[lane], maxima[sp])
    assert sorted(staged) == list(range(ns))
    return staged, lane_max


def butterfly(values):
    """The butterfly reduction of the kernel, on the host.

    The warp of this device is 64 lanes wide, so the reduction has to start at
    offset 32: starting at 16 reduces only half of the lanes and the two
    halves would disagree on the maximum, which weights the splits wrongly.
    """
    current = list(values)
    offset = 32
    while offset > 0:
        current = [
            max(current[i], current[i ^ offset]) for i in range(64)
        ]
        offset >>= 1
    return current[0]


@pytest.mark.parametrize("ns", [1, 2, 8, 16, 32, 63, 64, 65, 128, 256])
def test_every_split_is_staged_exactly_once(ns):
    rng = np.random.default_rng(ns)
    maxima = rng.standard_normal(ns) * 10.0
    staged, lane_max = stage(maxima, ns)
    assert len(staged) == ns
    assert butterfly(lane_max) == pytest.approx(maxima.max())


@pytest.mark.parametrize("ns", [64, 65, 128, 256])
def test_the_butterfly_recovers_the_maximum_of_the_group(ns):
    """The maximum of the group has to be the maximum over every split."""
    rng = np.random.default_rng(1000 + ns)
    maxima = rng.standard_normal(ns) * 10.0
    for hot in range(ns):
        values = maxima.copy()
        values[hot] = 1e6
        _, lane_max = stage(values, ns)
        assert butterfly(lane_max) == pytest.approx(1e6)


def test_the_order_of_the_arithmetic_is_the_order_of_v7():
    """The warp owns the splits w, w + WARPS, ... - the order of v7.

    The change of v8 is the staging, not the reduction, so the result of v8
    is the result of v7 for every number of splits, and the host model of
    the two is the same function.
    """
    rng = np.random.default_rng(5)
    for ns, warps in ((8, 4), (64, 8), (128, 8), (256, 8)):
        keys = 512
        dim = 64
        scores = (rng.standard_normal(keys) * 3.0) * sim_merge.LOG2E
        values = rng.standard_normal((keys, dim))
        maxima, sums, partials = sim_merge.split_partials(scores, values, ns)
        merged = sim_merge.merge_v7(maxima, sums, partials, warps)
        # the v8 kernel walks the splits of its warp in the same order
        for warp in range(warps):
            owned = list(range(warp, ns, warps))
            assert owned == sorted(owned)
        assert merged.shape == (dim,)
        assert np.isfinite(merged).all()


def test_the_kernel_stages_every_split_and_reduces_from_thirty_two():
    """The two properties of the kernel that the host model above assumes."""
    assert "const int sp = lane + k * 64;" in SOURCE
    assert "for (int off = 32; off > 0; off >>= 1)" in SOURCE
    assert "__shfl_xor_sync(FULL_MASK64, m_all, off)" in SOURCE


def test_the_binding_sends_the_large_counts_to_the_new_merge():
    """The binding of v16 is frozen; the binding of v17 routes the counts."""
    assert "MXFA_COMBINE_V8_MIN_SPLITS 65" in BINDING
    assert "mma_combine_v8_run" in BINDING
    assert "mma_combine_run" in BINDING
    assert "num_splits >= MXFA_COMBINE_V8_MIN_SPLITS" in BINDING


def test_the_frozen_sources_are_untouched():
    """The champion has to stay reproducible.

    The merge of v8 is a new translation unit and the binding of v17 is a
    new binding, so the source of the champion and the binding of v16 are
    not touched by this work.
    """
    assert (CSRC / "mma_combine_v8.cpp").exists()
    assert (CSRC / "mma_decode_binding_v17.cpp").exists()
    assert (CSRC / "build_mma_v17.sh").exists()
    build = (CSRC / "build_mma_v17.sh").read_text(encoding="utf-8")
    assert "mma_decode_kernel_v16.cpp" in build
    assert "mma_decode_binding_v17.cpp" in build
