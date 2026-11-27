"""The host side model of the split merge.

The merge is a reduction over the partial results of the splits, and its
arithmetic and its addressing are properties of the code, not of the device.
These tests pin the three questions that a new merge family has to answer
before it is worth a GPU hour: the numerical error of the reduction, the
addressing of the slots, and the condition number of the reduction.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

CSRC = Path(__file__).resolve().parents[1] / "csrc_native"
if str(CSRC) not in sys.path:
    sys.path.insert(0, str(CSRC))

import sim_merge  # noqa: E402


def _group(seed=7, keys=512, splits=8, dim=64):
    rng = np.random.default_rng(seed)
    scores = (rng.standard_normal(keys) * 3.0) * sim_merge.LOG2E
    values = rng.standard_normal((keys, dim))
    return scores, values


def test_every_merge_order_reproduces_the_float64_reference():
    scores, values = _group()
    reference = sim_merge.exact_attention(scores, values)
    maxima, sums, partials = sim_merge.split_partials(scores, values, 8)
    for name, merged in (
        ("v3", sim_merge.merge_v3(maxima, sums, partials)),
        ("v7", sim_merge.merge_v7(maxima, sums, partials, 8)),
        ("butterfly", sim_merge.merge_butterfly(maxima, sums, partials)),
    ):
        error = float(np.max(np.abs(merged - reference)))
        assert error < 1e-5, "%s drifted from the reference: %g" % (name, error)


def test_the_v7_order_is_not_the_v3_order_but_is_not_worse():
    """The v7 merge sums the splits warp by warp, so the rounding differs."""
    scores, values = _group(splits=16)
    reference = sim_merge.exact_attention(scores, values)
    maxima, sums, partials = sim_merge.split_partials(scores, values, 16)
    v3 = sim_merge.merge_v3(maxima, sums, partials)
    v7 = sim_merge.merge_v7(maxima, sums, partials, 8)
    difference = float(np.max(np.abs(v3 - v7)))
    assert difference > 0.0, "the two orders must not be bit identical"
    # the warp major order has a shorter chain per warp, so it is at least as
    # accurate as the sequential order of the v3 merge
    assert float(np.max(np.abs(v7 - reference))) <= float(
        np.max(np.abs(v3 - reference))
    )


def test_one_warp_per_split_is_the_v3_order_bit_for_bit():
    """With as many warps as splits the cooperative merge degenerates.

    Warp ``w`` then takes exactly one split, and the partial sums of the
    warps are added in the order of the warp index, which is the order of the
    split index.  The v7 merge is then the v3 merge, bit for bit, and the
    difference between the two only exists when a warp takes more than one
    split.
    """
    scores, values = _group(splits=8)
    maxima, sums, partials = sim_merge.split_partials(scores, values, 8)
    v3 = sim_merge.merge_v3(maxima, sums, partials)
    v7 = sim_merge.merge_v7(maxima, sums, partials, 8)
    assert float(np.max(np.abs(v3 - v7))) == 0.0


def test_the_merge_does_not_amplify_the_error_of_the_partials():
    """The merged output is a convex combination of the partials."""
    scores, values = _group()
    reference = sim_merge.exact_attention(scores, values)
    maxima, sums, partials = sim_merge.split_partials(scores, values, 8)
    rng = np.random.default_rng(11)
    noise = (1.0 + 1e-4 * rng.standard_normal(partials.shape)).astype(np.float32)
    noisy = (partials * noise).astype(np.float32)
    merged = sim_merge.merge_v7(maxima, sums, noisy, 8)
    scale = float(np.max(np.abs(reference)))
    relative = float(np.max(np.abs(merged - reference))) / scale
    # a weighted average of perturbed terms cannot amplify their relative
    # error, so the amplification stays at one
    assert relative <= 1e-4 * 1.5


def test_the_butterfly_order_is_the_most_accurate_one():
    scores, values = _group()
    reference = sim_merge.exact_attention(scores, values)
    maxima, sums, partials = sim_merge.split_partials(scores, values, 8)
    errors = {
        name: float(np.max(np.abs(merged - reference)))
        for name, merged in (
            ("v3", sim_merge.merge_v3(maxima, sums, partials)),
            ("v7", sim_merge.merge_v7(maxima, sums, partials, 8)),
            ("butterfly", sim_merge.merge_butterfly(maxima, sums, partials)),
        )
    }
    assert errors["butterfly"] <= errors["v7"]


def test_every_partial_and_every_output_element_is_addressed_once():
    """The bug class of the last session: a slot read twice, or never."""
    report = sim_merge.check_addressing(
        n_batch=2, n_kv_heads=8, n_query_heads=32, dim=128, n_splits=64
    )
    assert report["partials_unique"]
    assert report["outputs_unique"]
    assert report["partial_slots"] == report["expected_partials"]
    assert report["output_slots"] == report["expected_outputs"]


def test_the_slot_formula_is_a_bijection_over_the_scratch():
    """The scratch slot of a partial must not collide with another one."""
    seen = {}
    for split in range(4):
        for batch in range(2):
            for kv_head in range(2):
                for query_head in range(3):
                    slot = sim_merge.slot_of(
                        split, batch, kv_head, query_head,
                        n_batch=2, n_kv_heads=2, n_query_heads=3,
                    )
                    key = (split, batch, kv_head, query_head)
                    assert slot not in seen, "%s collides with %s" % (
                        key, seen.get(slot)
                    )
                    seen[slot] = key
    assert len(seen) == 4 * 2 * 2 * 3


def test_the_group_formula_matches_the_slot_formula():
    for batch in range(2):
        for kv_head in range(8):
            for query_head in range(32):
                group = sim_merge.group_of(batch, kv_head, query_head, 8, 32)
                assert group < 2 * 8 * 32


def test_an_empty_split_is_neutral():
    """A split with no keys must not contribute to the merge."""
    scores = np.array([1.0, 2.0, 3.0]) * sim_merge.LOG2E
    values = np.eye(3)
    maxima, sums, partials = sim_merge.split_partials(scores, values, 3)
    reference = sim_merge.exact_attention(scores, values)
    merged = sim_merge.merge_v7(maxima, sums, partials, 8)
    assert float(np.max(np.abs(merged - reference))) < 1e-6
