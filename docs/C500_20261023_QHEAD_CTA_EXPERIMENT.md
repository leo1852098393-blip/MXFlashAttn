# C500 Query-Head CTA Experiment

Date: 2026-10-23

## Conclusion

The query-head CTA mapping is numerically correct in the tested C500 cases.
It is not a general replacement for the existing grouped-query M1 kernel:
one CTA per query head duplicates K/V traffic for every query head in a GQA
group, and the direct (unsplit) path lost to MetaX vendor attention in all 18
tested shapes.

Combining query-head CTAs with split-KV produced one repeatable, narrow
kernel-level crossover: batch 1, context 128, GQA 8, FP16, head dimension 128,
page size 16, and NP=4. Across 100 randomized timing rounds, its median was
26.436 us versus 29.961 us for vendor attention, a 1.133x latency ratio
(11.8% lower median latency). The existing grouped split path at NP=4 measured
39.014 us in the same run.

Keep this as an opt-in research path only. Do not enable automatic dispatch,
claim a general speedup, or infer an end-to-end serving benefit from this
single kernel shape. No vLLM generation, TTFT, or request-throughput A/B was
run for this path.

## Environment

- Device: MetaX C500, 64 GiB.
- Driver: 3.8.30.
- MACA: 3.5.3.20.
- PyTorch: `2.8.0+metax3.5.3.9`.
- vLLM: 0.17.0.
- CUDA-compatible device runtime: available; one device visible.
- GPU was idle before and after the experiments; post-run usage was 826 MiB
  and 0% utilization.

The build and benchmark ran from an isolated `/tmp/mxfa_qhead_exp` directory.
No model was loaded and no vLLM engine was started.

## Implementation

The existing M1 CTA maps `blockIdx.y` to a KV head and `threadIdx.y` across
the GQA query heads associated with that KV head. Experimental mode 12 instead
maps `blockIdx.y` directly to a query head and derives its KV head as
`query_head / (HQ / HKV)`.

The native extension also exposes `paged_decode_split_qhead`, which uses the
same query-head mapping with split-KV partial states and the existing combine
kernel. Both entry points are diagnostic only. The default dispatcher and
existing split APIs do not select them. The experimental launchers use
bucketed unified-max mode 2; the existing `MXFA_M1_UM` setting does not alter
these diagnostic paths.

Changed source files:

- `csrc_native/m1_kernel.cpp`
- `csrc_native/m1_binding.cpp`
- `csrc_native/bench_c500_qhead_cta.py`
- `csrc_native/test_c500_qhead_split.py`

## Measurement Protocol

All measured inputs used `HQ=16`, `head_dim=128`, FP16, page size 16, and a
random physical page permutation. The benchmark interleaved arms in randomized
order and timed CUDA events. The independent reference gathered pages through
the block table and computed attention in FP32.

The direct-CTA scan covered batch `{1,2}`, context `{128,256,512}`, and GQA
`{2,4,8}`: 18 shapes. It compared MetaX vendor, existing grouped direct M1
(mode 11), query-head direct M1 (mode 12), and split M1 with NP `{2,4,8}`.
Each arm used 3 warmups and 7 randomized rounds of 10 calls.

The split-CTA scan covered batch `{1,2}`, context `{128,256}`, and GQA
`{2,4,8}`: 12 shapes. It added query-head split M1 at NP `{2,4,8}`.

An 8-shape refinement used GQA `{4,8}`, 10 warmups, and 25 randomized rounds
of 20 calls. The selected `B=1/S=128/GQA=8/NP=4` case was then repeated for
100 rounds of 30 calls after 15 warmups.

## Results

### Direct Query-Head CTA

- Correctness: all 18 cases were finite and passed the `2e-2` FP32 error
  threshold; the largest observed maximum absolute error was
  `1.22e-4`.
- Performance: query-head direct was slower than vendor in all 18 cases.
- Interpretation: increasing CTA count helped relative to the existing
  grouped direct kernel, but did not overcome the vendor kernel's advantage.
  The gap grew with context length.

### Split Query-Head CTA

Selected results from the 25-round refinement:

| Batch | Context | GQA | Vendor median | Best grouped split | Best query-head split |
|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 4 | 30.13 us | NP=8, 26.83 us | NP=4, 27.00 us |
| 1 | 128 | 8 | 30.81 us | NP=4, 39.59 us | NP=4, 27.17 us |
| 1 | 256 | 8 | 30.91 us | NP=8, 41.50 us | NP=4, 32.63 us |
| 2 | 128 | 8 | 30.98 us | NP=4, 41.25 us | NP=2, 33.20 us |
| 2 | 256 | 8 | 31.19 us | NP=8, 42.89 us | NP=4, 40.99 us |

The 100-round repeat at `B=1/S=128/GQA=8` measured:

| Path | Median | 95th percentile of round means |
|---|---:|---:|
| MetaX vendor | 29.961 us | 32.631 us |
| Grouped direct M1 | 90.180 us | 90.377 us |
| Query-head direct M1 | 36.117 us | 36.292 us |
| Grouped split M1, NP=4 | 39.014 us | 39.322 us |
| Query-head split M1, NP=4 | 26.436 us | 26.735 us |

The vendor run contained one timing outlier above 1 ms; its median and
95th-percentile round mean remained close. The query-head split result was
stable across the 100 randomized rounds. Even so, it is one shape and one
device/software configuration, not a dispatch rule.

### Variable-Length Correctness

The experimental split path was checked with a randomized physical page map,
GQA 8, and request lengths `[17, 53]`, using FP16 and BF16:

| Dtype | Max error vs FP32 | Max error vs vendor | Finite |
|---|---:|---:|:---:|
| FP16 | `1.22e-4` | `4.88e-4` | yes |
| BF16 | `2.44e-4` | `3.91e-3` | yes |

This is a small ragged correctness check, not broad stress coverage.

## Research Interpretation

FlashAttention-2 motivates measuring work partitioning and parallelism rather
than assuming one CTA layout is optimal. This experiment tested that idea for
GQA by exposing one CTA per query head. It is not a reproduction of the
paper's algorithms or a claim that its results transfer to C500.

The measurements show the expected tradeoff in this implementation:
query-head CTAs expose more grid parallelism but repeat K/V reads within each
GQA group. Split-KV can offset that cost for a narrow low-batch shape, but the
result does not generalize to higher batch or longer context.

## Decision and Follow-Up

- Keep mode 12 and `paged_decode_split_qhead` out of automatic dispatch.
- Do not add a vLLM integration branch for this result.
- Do not expand this CTA direction to larger contexts: the direct path loses
  broadly, and the split path's single measured crossover is already
  sufficiently characterized for a research prototype.
- If revisited, first require a same-process serving A/B with verified
  qhead-split dispatch, matching prompts, repeated requests, and TTFT plus
  throughput metrics. The 128-token kernel-only result is not evidence of
  serving improvement.

## Raw Evidence

All raw evidence is local and ignored by Git under `artifacts/c500_20261023/`:

- `qhead_cta_matrix.json`
- `qhead_split_matrix.json`
- `qhead_split_refine.json`
- `qhead_gqa8_repeat.json`
- `qhead_smoke.json`
- `qhead_ragged_correctness.log`
- `mxfa_qhead_build.log`
- `mxfa_qhead_build2.log`
