# C500 Stage B Report - 2026-10-22

## Executive summary

The new 64 GiB C500 container is usable. The PyPI package smoke test, native M1
build, supported-shape correctness checks, and a small vLLM vendor-baseline
generation all ran on the device.

The main performance result is negative but actionable: on this container's
MACA 3.8.2 / PyTorch 2.10 stack, the vendor FlashAttention path was faster than
the current M1 kernel on nearly every realistic tested shape. M1 correctness
passed on supported FP16/BF16 cases, but the data does not justify enabling M1
by default or claiming an advantage over the vendor kernel.

The local v1.5 integration originally targeted vLLM 0.17.0. This container has
vLLM 0.28.0. A vendor-only baseline and a separate candidate smoke probe are
recorded below; neither establishes M1 end-to-end acceleration on this stack.

## Environment

- Device: one available MetaX C500, 65536 MiB.
- Driver: 3.9.35.
- MACA: 3.8.2.6.
- PyTorch: `2.10.0+metax3.8.2.2`.
- vLLM: `0.28.0`; `vllm-metax 0.28.0`.
- flash-attn: `2.6.3+metax3.8.2.2torch2.10`.
- Python: Conda base, Python 3.12.11.
- Model available locally: Qwen3 0.6B, `/mnt/moark-models/IndexTTS-2/qwen0.6bemo4-merge`.
- C500 preflight: MACA Runtime count 1; PyTorch device count 1; CUDA tensor operation passed.

The software stack differs from the previously validated vLLM 0.17 / MACA 3.5
container. Results must not be merged into those old measurements as if they
were a same-environment rerun.

## vLLM 0.28 packed-KV M1 validation

The initial candidate runs below predate the stride-aware native path and
correctly showed no M1 dispatch. Subsequent work added a strided split-KV API
for MetaX's packed cache views and validated it on this C500.

Native correctness compared packed, non-contiguous K/V views against
contiguous copies for FP16 and BF16. Strided and contiguous M1 outputs matched
exactly; maximum error against the vendor reference was `2.44e-4` (FP16) and
`1.95e-3` (BF16). Both outputs were finite. Evidence:
`artifacts/c500_20261022/m1_strided_correctness.json`.

A fresh-process vLLM 0.28 run with Qwen3-0.6B used the same prompt, greedy
sampling and 16-token limit for the vendor-only baseline and M1 candidate.
Both generated 16 tokens with identical text:

> Grouped-query attention is a technique used in neural networks to process large amounts of

The candidate worker recorded 420 `m1_split_decode` calls (`np=64`) and 448
`vendor_direct` official split calls, with no native exception/fallback in the
run logs. The vendor baseline emitted no project dispatch events. The event
count is per attention invocation, not per generated token: vLLM performs
attention across multiple layers and decode steps.

Evidence files on the C500:

- `artifacts/c500_20261022/vllm028_m1_stride_v1.json` and matching
  `.dispatch.jsonl` and `.plugin.log`: initial one-token stride-aware smoke.
- `artifacts/c500_20261022/vllm028_m1_ab_baseline.json`: 16-token vendor run.
- `artifacts/c500_20261022/vllm028_m1_ab_candidate.json` and matching
  `.dispatch.jsonl` and `.plugin.log`: 16-token candidate run.

This establishes a successful vLLM 0.28 C500 packed-KV M1 dispatch and a
short-generation output match for this model/configuration. It does not
establish broad model coverage, long-context stability, graph-mode support,
TTFT/throughput improvement, or production readiness. M1 stays opt-in; the
vendor path remains the default.

## PyPI package smoke

Installed `mxflashattn==1.4.1` into the existing Conda base environment with
dependencies untouched. A C500 `flash_attn_func` call returned shape
`(2, 64, 4, 64)`, all finite values, and dispatch evidence
`vendor_direct`. This confirms the published Python API can use the installed
MetaX vendor wheel on this stack. It does not validate the local v1.5
integration or M1.

## Native M1 validation and performance

The local `csrc_native` sources were copied to an isolated directory on the
instance and built with the installed `mxcc` against PyTorch 2.10 headers.
Both `mxmmain.so` (M1) and `mxfadecode.so` (v7 reference) compiled.

The full `test_m1.py` matrix completed after the test harness was changed to
record unsupported GQA ratios as expected rejections instead of aborting the
entire suite.

| Case | Vendor | Best tested M1 | M1 / vendor | Result |
| --- | ---: | ---: | ---: | --- |
| FP16, B=96, context 1 | 0.0278 ms | 0.0509 ms, non-split | 1.83x slower | correct |
| FP16, B=96, context 16 | 0.0455 ms | 0.0520 ms, non-split | 1.14x slower | correct |
| FP16, B=96, context 128 | 0.0617 ms | 0.1805 ms, UM | 2.92x slower | correct |
| FP16, B=32, context 512 | 0.0749 ms | 0.2200 ms, split NP=2 | 2.94x slower | correct |
| FP16, B=96, context 1024 | 0.3044 ms | 1.1470 ms, split NP=2 | 3.77x slower | correct |
| FP16, B=96, context 2048 | 0.5945 ms | 2.2335 ms, split NP=2 | 3.76x slower | correct |
| FP16, B=8, context 4096 | 0.0674 ms | 0.1348 ms, split NP=32 | 2.00x slower | correct |
| FP16, B=16, context 8192 | 0.1282 ms | 0.4132 ms, split NP=16 | 3.22x slower | correct |
| BF16, B=96, context 512 | 0.1599 ms | 0.3468 ms, split NP=2 | 2.17x slower | correct |
| Synthetic overflow, B=8, context 512 | 0.0566 ms | 0.0420 ms, split NP=16 | 0.74x vendor latency | UM1 failed; UM2 correct |

“Synthetic overflow” multiplies Q by 400 to force extreme logits; it is a
numerical stress case, not a representative serving workload and not a
performance claim. UM1 produced NaN on that stress case; UM2 and split outputs
matched the reference within the test's `2e-2` threshold.

The tested unsupported GQA ratios 3, 5, 6, and 7 were rejected with the
expected kernel guard. v7 was skipped at context 8192 because the historical
reference kernel has a 4096-token tested limit. The exact full matrix output is
in `artifacts/c500_20261022/test_m1_full_patched.log`.

### Performance interpretation

1. Current M1 is numerically viable for its supported shapes, but vendor
   attention wins almost every tested realistic case in this software stack.
2. NP tuning alone does not close the gap. For example, the best 8192-token
   split point was NP=16, yet remained 3.22x slower than vendor.
3. The streaming/data-path-only variants at 1024 tokens were themselves
   slightly slower than the vendor end-to-end call, suggesting that the next
   work must identify memory traffic, launch count, occupancy, and reduction
   costs separately before changing softmax arithmetic.
4. Keep M1 opt-in and retain vendor dispatch as the default on this stack until
   shape-matched measurements show a repeatable win.

## vLLM real-generation baseline

After setting `MACA_PATH=/opt/maca` and `MACA_HOME=/opt/maca`, vLLM 0.28 loaded
the local Qwen3 0.6B model and generated output with the vendor FlashAttention
backend. Engine/model initialization took about 36.6 seconds.

- Prompt 1: 10 prompt tokens; model emitted EOS after 1 generated token.
- Prompt 2: 11 prompt tokens; 24 tokens generated in about 0.397 seconds.
- vLLM selected MetaX `FLASH_ATTN`.
- `enforce_eager=True` was used, so CUDA Graphs and compilation were disabled.
- The run did not install the local v1.5 source into the worker or register the
  MXFlashAttn plugin; it is a genuine vLLM/C500 baseline only.

The first request's immediate EOS makes it unsuitable for throughput claims.
The run proves that the container's local Qwen3 model and vLLM 0.28 vendor path
can execute real generation. Raw evidence:
`artifacts/c500_20261022/vllm028_vendor_baseline.json` and
`artifacts/c500_20261022/vllm028_vendor_baseline_guarded.log`.

## Conda and vLLM 0.28 candidate verification

Non-interactive SSH does not automatically activate Conda. The existing
environment is `/opt/conda` base; use:

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate base
export MACA_PATH=/opt/maca MACA_HOME=/opt/maca
```

The v2 probe generated eight tokens but recorded zero dispatch events and no
implementation construction. It is not a successful candidate integration
test. The remote deployment was missing the tracked `sitecustomize.py` worker
registration hook. After copying it and exposing the project on `PYTHONPATH`,
the v3 fresh-process probe recorded:

- 28 implementation constructions in the engine worker.
- Eight generated tokens: ` GQA is a method for generating high`.
- 224 dispatch events: 196 `vendor_direct` decode calls and 28
  `vendor_prefill_or_blocked` calls.
- No `m1_split_decode` execution; M1 remains opt-in.

The packed cache adapter accepts `[blocks, kv_heads, block_size, 2*head_dim]`
and returns zero-copy `[blocks, block_size, kv_heads, head_dim]` K/V views.
M1 explicitly skips non-contiguous views. Review also corrected a KV-head
axis check and the unit-test fixture so block size cannot stand in for head
count. The final local suite passed with 131 tests, 10 environment-dependent
skips, and one expected CPU-reference warning.

This is a short eager-mode compatibility smoke test. It does not establish
long-context numerical parity, CUDA Graph support, TTFT percentiles, or a
performance advantage. The per-layer diagnostic logging also makes these
wall-clock times unsuitable for performance comparisons.

The final-code v4 fresh-process rerun also generated the same eight-token text
and recorded 196 decode plus 28 prefill events. Thus the corrected head-axis
check has a device smoke result as well as local tests.

Raw v2/v3/v4 JSON, plugin, dispatch and runtime logs are retained under
`artifacts/c500_20261022/`.

## Kernel-only crossover and paged-cache study

Added `csrc_native/bench_c500_decode_crossover.py` to compare vendor,
non-split M1 and split M1 in one process using CUDA events. Each case records
per-round timings, NP/chunk length, maximum and mean absolute error, and
finite-output checks. The broad scan used FP16, head_dim=128, Q heads=16,
KV heads=4 (GQA=4), page_size=16, B={1,2,4,8,16}, S={512,2048,8192,16384},
NP={1,4,16,64}. A second pass used a randomized physical page permutation
and B={1,2,4}, S={128,256,512,2048,8192,16384}.

The broad scan's best M1 split was slower than vendor in all B>=2 cases at
S>=2048. The largest contexts were especially unfavorable: at B=16/S=16384,
vendor was 0.416 ms and the best M1 split was 2.869 ms. M1 direct was much
slower across this grid, so increasing NP is essential for long contexts but
does not close the gap.

The first scan showed an apparent B=1/S=512 win that did not consistently
repeat. We therefore added `bench_c500_decode_paired.py`, which randomizes
vendor and M1 arms within each timing round. The 15-round paired results
support a narrow short-context crossover:

| Batch / context | Vendor median | Best M1 split | M1 / vendor speedup |
| --- | ---: | ---: | ---: |
| B=1 / S=128 | 35.3 us | NP=8, 25.7 us | 1.375x |
| B=1 / S=256 | 35.0 us | NP=16, 29.5 us | 1.189x |
| B=1 / S=512 | 35.7 us | NP=16, 35.4 us | 1.010x |
| B=2 / S=128 | 35.4 us | NP=8, 27.0 us | 1.310x |
| B=2 / S=256 | 35.6 us | NP=8, 33.3 us | 1.067x |
| B=2 / S=512 | 35.5 us | NP=8, 44.7 us | 0.794x |
| B=4 / S=128 | 35.5 us | NP=4, 35.1 us | 1.013x |
| B=4 / S=256 | 35.3 us | NP=4, 46.4 us | 0.761x |
| B=4 / S=512 | 35.9 us | NP=16, 62.3 us | 0.577x |

All measured M1 arms in the paired set produced finite outputs; worst max
absolute error was 2.44e-4 against the vendor result. Some rounds contain
timing outliers, so the medians, not minimums, are used. This is a kernel-only
crossover, not an end-to-end serving win. MetaX 0.28's packed cache exposes
non-contiguous K/V views, which current native kernels do not support. The
narrow crossover cannot be enabled in vLLM until a stride-safe kernel/layout
path is implemented and then remeasured end to end.

Raw sweep logs and machine-readable results are retained under
`artifacts/c500_20261022/crossover/` and
`artifacts/c500_20261022/crossover_refine/`.

## Correctness audit after disabling the unsafe register path

The earlier direct-mode audit exposed a real correctness defect in the
experimental register-pipeline kernel: mode 0 produced errors up to about
0.7 for GQA=2/4 on randomized paged inputs, while GQA=8 happened to pass
because that shape selected a different fallback path. Mode 0 is now routed
to the validated BSM implementation; the register kernel remains compiled
but is not selected by the public mode-0 dispatch.

After rebuilding `mxmmain.so` on the 64 GiB C500 Conda environment, the fixed
audit covered B={1,16}, GQA={2,4,8}, and contexts {128,512,2048}. All 54
direct-mode results and all split results were finite, with maximum absolute
error `2.44e-4`. The randomized paged and ragged audit covered equal-length,
mixed-length, and long-context batches. Direct and split paths all passed the
`2e-2` threshold; the largest observed error was `4.88e-4`.

The evidence is retained in:

- `artifacts/c500_20261022/direct_gqa_modes_fixed.json`
- `artifacts/c500_20261022/ragged_decode_fixed.json`
- `artifacts/c500_20261022/ragged_decode_fixed_v2.json` (strict rerun)

The ragged probe now fails on either direct or split numerical error, rather
than checking only split output. This closes a gap in the test harness; it
does not make the register kernel serving-ready or establish a vLLM M1
performance gain.

## Streaming TTFT and native-layout safety

Ran the same eight prompts, batch limit 4, max model length 512 and 24-token
generation against fresh vLLM 0.28 engines. All 8 requests in both runs
generated 24 tokens, and generated texts matched request by request.

| Path | TTFT P50 | TTFT P95 | Finish P50 | Median per-request tok/s |
| --- | ---: | ---: | ---: | ---: |
| Vendor baseline | 324.8 ms | 529.9 ms | 683.6 ms | 38.0 |
| MXFlashAttn integration candidate | 397.2 ms | 680.3 ms | 892.8 ms | 29.4 |

The candidate dispatch sample was `vendor_direct`, not M1. With only eight
requests per run and candidate wrappers active, this is diagnostic, not a
stable performance claim; it shows no measured TTFT benefit from the current
candidate plumbing.

Tracing this path found that the official MetaX split converts packed cache
storage to non-contiguous K/V views, while the native wrapper had no stride
check. Added an early fallback before native extension dispatch and a
regression test. The updated bridge tests passed on C500 Conda (5 passed).
This keeps native decode disabled for this cache layout rather than risk
incorrect pointer arithmetic.

Streaming outputs and logs are in `artifacts/c500_20261022/streaming/`.

## Academic work mapped to this kernel

- FlashAttention-2 (Dao, 2023, arXiv:2307.08691) identifies work partitioning,
  per-head parallelism and reduced inter-warp communication as core levers.
  Measure active CTAs and work per CTA before tuning arithmetic.
- FlashDecoding++ (Hong et al., 2023, arXiv:2311.01282) studies unified-max
  asynchronous partial softmax and double-buffered flat GEMM. M1 already has
  unified-max variants, so investigate C500 synchronization/merge cost rather
  than merely adding another variant with the same name.
- Lean Attention (Sanovar et al., 2024, arXiv:2405.10480) uses the associative
  online-softmax reduction with Stream-K-style partitioning for decode. This
  motivates testing a single-kernel or lower-launch-count reduction path,
  particularly since M1 split is competitive only at tiny contexts.
- FlashInfer (Ye et al., 2025, arXiv:2501.01005) emphasizes heterogeneous
  paged-KV layouts, load-balanced scheduling and graph-compatible serving.
  Cache-stride support was a prerequisite to exposing M1 through vLLM 0.28
  and is now implemented for the tested packed layout.
- FlashAttention-3 (Shah et al., 2024, arXiv:2407.08608) focuses on Hopper
  TMA/Tensor Core asynchrony and FP8. Those hardware-specific mechanisms are
  not a direct C500 porting recipe; only the general overlap principle merits
  investigation if MACA exposes equivalent primitives.

These papers establish candidate design directions, not expected C500 gains.
Evidence suggests these prioritized next engineering steps:

1. Extend packed-KV correctness to more randomized page tables, ragged lengths,
   supported GQA ratios and longer multi-token generation.
2. Preserve vendor default except for an opt-in research path; only B<=2/S<=256
   currently warrants further crossover study.
3. Profile C500 occupancy, memory throughput, launch cost and partial-state
   merge. No profiler counter result is claimed in this report.
4. Test a one-kernel persistent/Stream-K reduction and fused partial-result
   merge. Measure launch count and actual bytes moved as well as latency.
5. Extend correctness to uneven sequence lengths and adversarial randomized
   page tables before treating M1 as serving-ready.
6. Repeat streaming A/B with more requests and alternating run order now that
   native dispatch is stride-safe and has nonzero event evidence.

## Follow-up gates

1. Expand numerical coverage for packed, ragged and longer decode cases.
2. Profile the best short-context crossover and worst long-context cases.
3. Prototype fused combine/one-kernel scheduling and compare with M1 and vendor.
4. Run a controlled, higher-sample streaming A/B with verified M1 dispatch;
   treat it as a new 0.28/MACA 3.8 result, separate from 0.17/MACA 3.5.
5. Preserve all current results; do not replace previous environment records.
