# C500 Split/Combine Profiling and Unrolled Combine

Date: 2026-10-23

## Decision

The split kernel is not the only cost in short-context split-KV decode. The
existing runtime-loop combine takes about 8-22 us in the profiled cases. A
compile-time-unrolled combine reduced that kernel time by 24%-60% in the
measured shapes while leaving split-kernel time effectively unchanged.

Across 34 tested dense FP16 shape/NP combinations, the unrolled path returned
bit-identical outputs to the existing split path. CUDA-event medians improved
in all measured combinations, from approximately 0.04% to 15.1%; the smallest
change is effectively parity and may be within measurement noise. The largest
gains occurred at batch 16 and short context, where combine is a larger share
of total kernel time. At long context, the overall gain was generally below
2.3%.

Keep `paged_decode_split_unrolled` as an opt-in research entry point. Do not
change the default dispatcher or make a serving-speed claim: no vLLM generation,
TTFT, or request-throughput A/B was run for this path.

## Environment

- Device: MetaX C500, 64 GiB.
- Driver: 3.8.30.
- MACA: 3.5.3.20.
- PyTorch: `2.8.0+metax3.5.3.9`.
- vLLM: 0.17.0 installed; not used in this operator-only experiment.
- No model was loaded. The extension was rebuilt in `/tmp/mxfa_qhead_exp`.
- GPU was idle after the experiment: 826 MiB reported and 0% utilization.

## Method

The baseline combine kernel receives `NP` at runtime and iterates through the
partial states. The experiment adds a separate launcher that dispatches
compile-time-specialized combine kernels for power-of-two `NP` values from 1
through 64. The online-softmax merge order and equations are unchanged. The
existing `paged_decode_split` API continues to use the original kernel;
`paged_decode_split_unrolled` is a separate experimental binding.

Inputs used 16 query heads, GQA 8, head dimension 128, page size 16, FP16,
randomized physical page mappings, and unified-max mode 2. The primary matrix
covered batch `{1,16}`, context `{128,512,2048,8192}`, and NP `{1,4,16}` where
NP did not exceed the number of pages: 22 combinations. Each arm was measured
in randomized interleaved order with 35 rounds of 10 calls.

A second matrix covered batch `{1,16}`, context `{2048,8192}`, and NP
`{16,32,64}`: 12 combinations. These used 25 rounds of 10 calls. Four NP=16
cases overlap the primary matrix, resulting in 30 unique shape/NP combinations
and 34 measured records across the two runs.

The PyTorch profiler measured split and combine device kernel events separately
for every primary-matrix case with context at most 512. It recorded seven
calls per arm. CUDA-event measurements around the public experimental call
include both kernel launches and their device work.

## End-to-End Kernel Call Results

Representative CUDA-event median latency:

| Batch | Context | NP | Existing | Unrolled | Ratio |
|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 4 | 40.038 us | 37.274 us | 1.074x |
| 16 | 128 | 4 | 74.138 us | 64.410 us | 1.151x |
| 1 | 512 | 16 | 45.440 us | 42.240 us | 1.076x |
| 16 | 512 | 16 | 161.357 us | 151.501 us | 1.065x |
| 1 | 2048 | 32 | 72.166 us | 68.762 us | 1.050x |
| 16 | 2048 | 64 | 587.955 us | 576.333 us | 1.020x |
| 1 | 8192 | 64 | 210.432 us | 206.438 us | 1.019x |
| 16 | 8192 | 64 | 1757.722 us | 1745.818 us | 1.007x |

The ratio is existing latency divided by unrolled latency. Every dense FP16
case had maximum absolute output difference `0` versus the existing path.

## Kernel Attribution

Profiler median device time for selected cases:

| Batch | Context | NP | Split, existing/unrolled | Combine, existing | Combine, unrolled |
|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 4 | 27.648 / 27.904 us | 9.984 us | 6.912 us |
| 1 | 512 | 16 | 28.160 / 28.160 us | 15.104 us | 11.520 us |
| 16 | 128 | 1 | 85.504 / 85.504 us | 15.360 us | 6.144 us |
| 16 | 128 | 4 | 54.528 / 54.528 us | 16.384 us | 7.168 us |
| 16 | 512 | 4 | 170.240 / 170.240 us | 16.128 us | 7.680 us |
| 16 | 512 | 16 | 136.448 / 136.192 us | 22.016 us | 12.544 us |

The split kernel stayed within profiler measurement variation. The combine
kernel fell by about 24%-60% in these examples. This supports the intended
attribution, but it does not imply the same proportionate reduction in a
serving workload.

## Correctness

- All 34 dense FP16 baseline/unrolled comparisons were finite and bit-identical.
- Ragged lengths `[17,53]`, randomized physical pages, GQA 8: FP16 and BF16
  matched the existing split path exactly for NP `{1,2,4}`.
- The existing query-head split regression against independent FP32 and vendor
  references passed after rebuilding the extension: FP16 maximum error
  `4.88e-4`; BF16 maximum error `3.91e-3`.
- Local Python suite: 145 passed, 10 skipped. Skips were C500 hardware tests and
  vLLM-dependent tests unavailable on the local Windows environment.

## Scope and Follow-Up

- The unrolled variant is not selected by default. The vLLM adapter now exposes
  it only through the explicit `MXFA_M1_UNROLLED_COMBINE=1` opt-in; strided
  packed KV caches intentionally stay on the legacy strided binding.
- Results cover one C500 software stack, one head dimension, one dtype for the
  dense matrix, and GQA 8. The ragged dtype check only establishes parity with
  the existing implementation for the tested inputs.
- The benchmark includes the split and combine launches, but not vLLM
  scheduling, KV-cache management, prefill, tokenization, or sampling.
- Before any dispatcher rule is considered, run same-process vLLM A/B with
  verified dispatch, identical prompts and output tokens, repeated TTFT and
  throughput measurements, and supported-shape correctness coverage.

## vLLM Opt-In Wiring

The serving adapter can select the experimental binding only when all of the
following are true:

```bash
export MXFA_NATIVE_DECODE=1
export MXFA_M1_DECODE=1
export MXFA_M1_UNROLLED_COMBINE=1
```

The selection is recorded as
`m1_split_decode_unrolled` /
`paged_decode_split_unrolled`. With the flag unset, the existing
`paged_decode_split` binding remains unchanged. Non-contiguous packed KV views
continue to use `paged_decode_split_strided`, because there is no strided
unrolled binding.

The streaming validation harness also provides
`--disable-async-scheduling`. On the 2026-10-23 C500 vLLM 0.17.0 container,
the default asynchronous scheduler loaded the model but did not advance a
submitted request; the same one-request probe completed when async scheduling
was disabled. This is a harness/runtime condition, not evidence for changing
the project library default.

## Raw Evidence

Raw JSON is retained locally under the ignored `artifacts/c500_20261023/`
directory:

- `split_combine_profile.json`
- `unrolled_combine_profiled.json`
- `unrolled_combine_high_np.json`

The remote build, benchmark, and correctness artifacts remain in the isolated
`/tmp/mxfa_qhead_exp` directory on the C500 instance.
