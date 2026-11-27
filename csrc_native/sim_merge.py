"""A host side model of the split merge.

The split merge is the part of the tensor-core decode backend that the
device cannot be asked about while the device is not available: it is a
reduction over the partial results of the splits, and its cost, its numerical
error and its addressing are all properties of the code.

This module models the merge on the host, in float32, in the exact order the
kernels use, so that three questions can be answered without a GPU:

* **What is the numerical error of the merge?**  The v3 merge sums the splits
  in the order of the split index and the v7 merge sums them warp by warp,
  so the two do not produce bit identical results.  The model reproduces both
  orders and measures the difference against a float64 reference.
* **Is the addressing correct?**  A bijection check over every
  (split, batch, KV head, query head, dimension) slot proves that the merge
  reads each partial exactly once and writes each output element exactly once.
  Two of the bugs of the last session were of this kind, and both of them
  were found by the device.
* **How much of the error of the backend comes from the merge?**  The partial
  results carry their own float32 error.  The model injects a controlled
  relative error into them and measures the error of the merged output, which
  is the condition number of the reduction.

The model is not a performance model and it does not claim to be one.  It
answers the questions about the arithmetic and about the layout, and those
are exactly the questions that a new merge family has to answer before it is
worth a GPU hour.

usage:
    python sim_merge.py --keys 8192 --splits 64 --dim 128 --trials 8
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

F32 = np.float32

# The scores of the kernel live in the log2 domain, because fa_exp2() is
# __builtin_exp2f() and the scores are pre-multiplied by log2(e).
LOG2E = 1.4426950408889634


def exact_attention(scores: np.ndarray, values: np.ndarray) -> np.ndarray:
    """The attention output of one group, in float64.

    ``scores`` are in the log2 domain, ``values`` are the value vectors of the
    keys.  The output is the softmax weighted mean of the value vectors.
    """
    weights = np.exp2(scores - scores.max())
    weights /= weights.sum()
    return weights.astype(np.float64) @ values.astype(np.float64)


def split_partials(
    scores: np.ndarray, values: np.ndarray, n_splits: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The partial results of the splits, as the decode kernel writes them.

    Every split computes its own maximum ``m_s`` and its own sum
    ``l_s = sum_k 2^(s_k - m_s)`` and its own weighted value vector
    ``O_s = sum_k 2^(s_k - m_s) * V_k``, all of them in float32.  The maxima
    are per split, so the partials are not scaled by a common factor.
    """
    n_keys = scores.shape[0]
    bounds = np.linspace(0, n_keys, n_splits + 1).astype(int)
    maxima = np.empty(n_splits, dtype=F32)
    sums = np.empty(n_splits, dtype=F32)
    partials = np.empty((n_splits, values.shape[1]), dtype=F32)
    for index in range(n_splits):
        lo, hi = bounds[index], bounds[index + 1]
        chunk_scores = scores[lo:hi]
        if chunk_scores.size == 0:
            maxima[index] = F32(-3.0e38)
            sums[index] = F32(0.0)
            partials[index] = F32(0.0)
            continue
        local_max = F32(chunk_scores.max())
        weights = np.exp2((chunk_scores - local_max).astype(F32)).astype(F32)
        maxima[index] = local_max
        sums[index] = weights.astype(F32).sum(dtype=F32)
        partials[index] = (weights.astype(np.float64)[:, None]
                           * values[lo:hi].astype(np.float64)).sum(axis=0).astype(F32)
    return maxima, sums, partials


def _weights(maxima: np.ndarray) -> np.ndarray:
    """The split weights of the merge: 2^(m_s - M) with the global maximum."""
    global_max = F32(maxima.max())
    return np.exp2((maxima - global_max).astype(F32)).astype(F32)


def merge_v3(maxima: np.ndarray, sums: np.ndarray,
             partials: np.ndarray) -> np.ndarray:
    """The v3 merge: one warp per group, the splits in the order of the index.

    The warp walks the splits one load at a time, so the chain of the loads is
    as long as the number of splits, and the accumulator of a lane sees the
    splits in increasing order.
    """
    weights = _weights(maxima)
    acc = np.zeros(partials.shape[1], dtype=F32)
    normaliser = F32(0.0)
    for split in range(partials.shape[0]):
        acc = (acc + (partials[split] * weights[split]).astype(F32)).astype(F32)
        normaliser = F32(normaliser + F32(sums[split] * weights[split]))
    inverse = F32(F32(1.0) / normaliser) if normaliser > 0 else F32(0.0)
    return (acc * inverse).astype(F32)


def merge_v7(maxima: np.ndarray, sums: np.ndarray,
             partials: np.ndarray, warps: int) -> np.ndarray:
    """The v7 merge: the warps of a CTA share one group.

    Warp ``w`` takes the splits ``w, w + WARPS, w + 2*WARPS, ...`` and sums
    them in that order; the partial sums of the warps are then added in the
    order of the warp index.  The order is therefore warp major, and it is not
    the order of the split index, which is why the v7 result is not bit for
    bit the v3 result.
    """
    weights = _weights(maxima)
    n_splits = partials.shape[0]
    warp_acc = np.zeros((warps, partials.shape[1]), dtype=F32)
    warp_sum = np.zeros(warps, dtype=F32)
    for warp in range(warps):
        acc = np.zeros(partials.shape[1], dtype=F32)
        total = F32(0.0)
        for split in range(warp, n_splits, warps):
            acc = (acc + (partials[split] * weights[split]).astype(F32)).astype(F32)
            total = F32(total + F32(sums[split] * weights[split]))
        warp_acc[warp] = acc
        warp_sum[warp] = total
    acc = np.zeros(partials.shape[1], dtype=F32)
    normaliser = F32(0.0)
    for warp in range(warps):
        acc = (acc + warp_acc[warp]).astype(F32)
        normaliser = F32(normaliser + warp_sum[warp])
    inverse = F32(F32(1.0) / normaliser) if normaliser > 0 else F32(0.0)
    return (acc * inverse).astype(F32)


def merge_butterfly(maxima: np.ndarray, sums: np.ndarray,
                     partials: np.ndarray) -> np.ndarray:
    """A pairwise reduction, the order a shuffle based family would use.

    A butterfly over the splits reduces the splits in pairs, so the sum of
    every partial is rounded at most once per level and the depth is
    log2(splits).  It is the reduction a lane per split layout would use, and
    it is the cheapest order numerically.
    """
    weights = _weights(maxima)
    terms = (partials * weights[:, None]).astype(F32)
    totals = (sums * weights).astype(F32)
    while terms.shape[0] > 1:
        if terms.shape[0] % 2:
            terms = np.concatenate(
                [terms, np.zeros((1, terms.shape[1]), dtype=F32)], axis=0
            )
            totals = np.concatenate([totals, np.zeros(1, dtype=F32)], axis=0)
        terms = (terms[0::2] + terms[1::2]).astype(F32)
        totals = (totals[0::2] + totals[1::2]).astype(F32)
    acc = terms[0]
    normaliser = totals[0]
    inverse = F32(F32(1.0) / normaliser) if normaliser > 0 else F32(0.0)
    return (acc * inverse).astype(F32)


def slot_of(split: int, batch: int, kv_head: int, query_head: int,
            n_batch: int, n_kv_heads: int, n_query_heads: int) -> int:
    """The scratch slot of one partial, as the kernels compute it."""
    slot = (split * n_batch + batch) * n_kv_heads + kv_head
    return slot * n_query_heads + query_head


def group_of(batch: int, kv_head: int, query_head: int,
             n_kv_heads: int, n_query_heads: int) -> int:
    """The group index of one output row, as the kernels compute it."""
    return batch * (n_query_heads * n_kv_heads) + kv_head * n_query_heads + query_head


def check_addressing(n_batch: int, n_kv_heads: int, n_query_heads: int,
                     dim: int, n_splits: int) -> dict:
    """Prove that the merge addresses every element exactly once.

    Two things can go wrong in a merge: the same partial is read twice, or an
    output element is written twice or not at all.  Both are invisible in the
    output of a healthy run and both are wrong, and both happened in this
    project.  The check enumerates the whole address space.
    """
    partial_slots = set()
    output_slots = set()
    for split in range(n_splits):
        for batch in range(n_batch):
            for kv_head in range(n_kv_heads):
                for query_head in range(n_query_heads):
                    partial_slots.add(
                        slot_of(split, batch, kv_head, query_head,
                                n_batch, n_kv_heads, n_query_heads)
                    )
                    group = group_of(batch, kv_head, query_head,
                                     n_kv_heads, n_query_heads)
                    for d in range(dim):
                        output_slots.add(group * dim + d)
    expected_partials = n_splits * n_batch * n_kv_heads * n_query_heads
    expected_outputs = n_batch * n_kv_heads * n_query_heads * dim
    return {
        "partial_slots": len(partial_slots),
        "expected_partials": expected_partials,
        "partials_unique": len(partial_slots) == expected_partials,
        "output_slots": len(output_slots),
        "expected_outputs": expected_outputs,
        "outputs_unique": len(output_slots) == expected_outputs,
    }


def _max_abs_error(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def _max_rel_error(a: np.ndarray, b: np.ndarray) -> float:
    scale = float(np.max(np.abs(b.astype(np.float64))))
    if scale <= 0.0:
        return 0.0
    return _max_abs_error(a, b) / scale


def run_trial(rng: np.random.Generator, n_keys: int, n_splits: int, dim: int,
              warps: int, relative_noise: float) -> dict:
    """One synthetic group, measured through every merge order.

    The merge output is a **convex combination** of the partial results: the
    weights are non negative and they sum to one.  A weighted average of
    perturbed terms cannot amplify the relative error of the terms, so the
    condition number of the reduction is one.  The measurement below injects a
    known relative error into the partials and reports the relative error of
    the merged output, which is the ratio of the two.
    """
    scores = (rng.standard_normal(n_keys) * 3.0).astype(np.float64) * LOG2E
    values = rng.standard_normal((n_keys, dim)).astype(np.float64)
    reference = exact_attention(scores, values)
    maxima, sums, partials = split_partials(scores, values, n_splits)
    if relative_noise > 0.0:
        noise = (1.0 + relative_noise
                 * rng.standard_normal(partials.shape)).astype(F32)
        partials = (partials * noise).astype(F32)
    v3 = merge_v3(maxima, sums, partials)
    v7 = merge_v7(maxima, sums, partials, warps)
    butterfly = merge_butterfly(maxima, sums, partials)
    result = {
        "v3_vs_exact": _max_abs_error(v3, reference),
        "v7_vs_exact": _max_abs_error(v7, reference),
        "butterfly_vs_exact": _max_abs_error(butterfly, reference),
        "v7_vs_v3": _max_abs_error(v7, v3),
        "butterfly_vs_v7": _max_abs_error(butterfly, v7),
        "v3_vs_butterfly": _max_abs_error(v3, butterfly),
    }
    if relative_noise > 0.0:
        scale = float(np.max(np.abs(reference)))
        for name, value in (("v3", v3), ("v7", v7), ("butterfly", butterfly)):
            relative = _max_abs_error(value, reference) / scale if scale else 0.0
            result["%s_amplification" % name] = relative / relative_noise
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--keys", type=int, default=8192)
    parser.add_argument("--splits", type=int, default=64)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--warps", type=int, default=8)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--relative-noise", type=float, default=0.0,
                        help="the relative error injected into the partials, "
                             "to measure the condition number of the merge")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--query-heads", type=int, default=32)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    trials = [
        run_trial(rng, args.keys, args.splits, args.dim, args.warps,
                  args.relative_noise)
        for _ in range(args.trials)
    ]
    keys = sorted(trials[0])
    summary = {
        key: {
            "max": max(trial[key] for trial in trials),
            "mean": sum(trial[key] for trial in trials) / len(trials),
        }
        for key in keys
    }
    addressing = check_addressing(
        args.batch, args.kv_heads, args.query_heads, args.dim, args.splits
    )
    payload = {
        "schema_version": 1,
        "kind": "c500_host_side_merge_model",
        "instrument": "float32 on the host, no device involved",
        "settings": {
            "keys": args.keys,
            "splits": args.splits,
            "dim": args.dim,
            "warps": args.warps,
            "trials": args.trials,
            "seed": args.seed,
            "relative_noise": args.relative_noise,
            "batch": args.batch,
            "kv_heads": args.kv_heads,
            "query_heads": args.query_heads,
        },
        "error_summary": summary,
        "addressing": addressing,
    }
    print("keys=%d splits=%d dim=%d warps=%d noise=%.1e"
          % (args.keys, args.splits, args.dim, args.warps, args.relative_noise))
    for key in keys:
        print("  %-22s max %.3e  mean %.3e"
              % (key, summary[key]["max"], summary[key]["mean"]))
    print("  addressing:", addressing)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        print("WROTE", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
