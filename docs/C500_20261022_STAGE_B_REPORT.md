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

## Academic work mapped to this kernel

- FlashAttention-2 (Dao, 2023, arXiv:2307.08691) motivates improving block/warp
  work partitioning and parallelizing long attention over more thread blocks.
- FlashDecoding++ (Hong et al., 2023/2024, arXiv:2311.01282) motivates
  asynchronous partial-softmax combination, double buffering, and
  shape-/hardware-aware dataflow.
- Lean Attention (Sanovar et al., 2024/2025, arXiv:2405.10480) treats online
  softmax as an associative reduction and uses Stream-K-style partitioning for
  long-context decode.
- FlashInfer (Ye et al., MLSys 2025, arXiv:2501.01005) emphasizes paged-KV
  layout flexibility, load-balanced scheduling, and graph-compatible serving
  integration.

These papers establish candidate design directions, not expected C500 gains.
The local M1 already has Split-KV and unified-max variants, so merely reusing
those labels is not a new optimization. The next experiments should isolate:

1. Kernel-only time versus launch/combine overhead across `B={1,2,4,8,16,32,64,96}`
   and context `{128,512,1024,2048,4096,8192}`.
2. Work partitioning (`rows_block`, CTA count, NP) against achieved occupancy
   and memory throughput, using the available MetaX profiler if supported.
3. A fused or tree-based partial-result reduction versus the current combine
   path, with exact output and overflow checks.
4. Cache-line and paged-KV access efficiency, especially when GQA reduces the
   number of independent KV heads.
5. A calibrated dispatcher only after per-shape kernel and end-to-end evidence
   agree. The current data argues for vendor selection in nearly all measured
   regions.

## Follow-up gates

1. Expand the successful short vLLM 0.28 candidate smoke into matched
   baseline/candidate correctness runs before claiming broad support.
2. Run a targeted low-batch/long-context M1 grid to see whether any
   non-synthetic crossover region exists.
3. Profile the best and worst M1 points, then change one kernel factor at a
   time.
4. Once a genuine M1-vendor crossover exists, run fresh-process vLLM A/B
   requests with matched prompts, outputs, and dispatch evidence.
5. Preserve all current results; do not replace previous environment records.
