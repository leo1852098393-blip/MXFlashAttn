# MXFlashAttn

> A FlashAttention-compatible adapter and observable paged-decode optimization
> project for **MetaX C500 / MXMACA**.

[中文说明](README.md) · English

[![CI](https://github.com/leo1852098393-blip/MXFlashAttn/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/leo1852098393-blip/MXFlashAttn/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyPI](https://img.shields.io/pypi/v/mxflashattn.svg)](https://pypi.org/project/mxflashattn/)

Attention optimization on an AI accelerator is more than one kernel. The
implementation must consume paged KV cache, run inside the actual inference
worker, reject unsupported inputs, leave dispatch evidence, and preserve a
safe fallback. MXFlashAttn addresses this full path with FlashAttention-style
forward APIs, an in-house M1 Split-KV decode kernel, an exact-shape profiled
MMA Split-KV path, and adapters for vLLM 0.17 and 0.28.

Focused on the MetaX C500 / MXMACA inference ecosystem, MXFlashAttn advances
in-house attention optimization from standalone kernels into a real vLLM
execution path: kernels run inside the worker, requests are routed by shape,
unsupported cases fall back to vendor, and every candidate dispatch leaves
evidence. This provides a **runnable, measurable, auditable, and continuously
evolving** C500 decode acceleration stack.

## Core Contributions

| Capability | Project implementation |
| --- | --- |
| In-house paged decode | M1 Split-KV kernel that consumes vLLM paged KV cache; FP16 / BF16, head dimensions 64 / 128, and GQA ratios 2 / 4 / 8 |
| Real engine integration | A vLLM general plugin loaded in the EngineCore worker; real dispatch recorded on C500 with vLLM 0.17.0 and 0.28.0 |
| Observable runtime | Candidate calls record backend, operation, fallback, and split metadata, preventing "registered but never executed" results |
| Guards and fallback | Unsupported dtype, shape, layout, profile, or native execution returns to the MetaX vendor path instead of silently using an experimental kernel |
| Exact profiling | MMA selection requires matching batch, KV length, GQA, head dimension, KV heads, page size, and compiled binary variant |
| Reproducible evidence | Benchmark scripts, chart data, measurement methods, and boundary reports are included; every performance claim is scoped to a device, stack, model, and baseline |

The project moves beyond “the kernel runs” to “the real worker selected it,
the result is attributable, and unsupported inputs have a defined destination.”
That end-to-end engineering contract is MXFlashAttn's primary contribution.

## Measured Results

All results below were collected on a MetaX C500 with 64 GiB of memory.
Measurements from different MACA, PyTorch, and vLLM stacks are reported
separately.

### Real vLLM 0.17 long decode

![vLLM 0.17 C500 end-to-end throughput comparison](docs/results/readme-vllm017-e2e-2026-10-23.png)

Environment: MACA 3.5.3.20, PyTorch `2.8.0+metax3.5.3.9`, and vLLM 0.17.0.
Each Qwen3-4B / 8B workload generated 1024 tokens with prefix caching disabled,
and every workload recorded `m1_split_decode`:

- M1 delivered **2.67–3.54x** the throughput of the project's v7 path.
- M1 reached **79.2%–86.5%** of MetaX vendor throughput and remained
  **13.5%–20.8% lower**.
- v7 is the project's historical in-house baseline, not the MetaX vendor
  baseline. All three paths are shown to avoid translating "faster than v7"
  into "faster than vendor."

The result shows that Split-KV moved the previously constrained in-house
decode path into a range much closer to vendor, while quantifying the remaining
kernel optimization gap.

Data and method: [vLLM 0.17 recheck](docs/V1_5_017_RECHECK.md) ·
[chart data](docs/results/readme-data-2026-10-24.json)

### Exact-shape C500 MMA result

![C500 MMA operator latency for one exact shape](docs/results/readme-mma-operator-2026-10-24.png)

For the actual Qwen3-4B configuration, using FP16, batch 1, KV length 128,
GQA 4, head dimension 128, split 4, and 100 operator-timing rounds:

- MetaX vendor median latency: `46.592 us`.
- MXFlashAttn MMA Split-KV median latency: `43.520 us`.
- MMA median latency was about **6.6% lower for this exact shape**.

The same profile produced 36 `mma_split_decode` events in a real vLLM request.
This validates the path from calibration to worker dispatch. It is an operator
result, not a claim that the full request became 6.6% faster.

Data and method: [MMA Split-KV notes](docs/V1_5_MMA_KV_SPLIT.md) ·
[closeout recheck](docs/V1_5_CLOSEOUT_20261024.md)

## Runtime Path

![MXFlashAttn vLLM C500 dispatch and fallback path](docs/results/readme-runtime-routing.png)

MXFlashAttn uses guarded, shape-aware routing for its in-house paths while
retaining MetaX vendor for the remaining requests:

1. The vLLM worker sends an attention request to the MXFlashAttn adapter.
2. The adapter checks phase, dtype, layout, shape, and profile metadata.
3. MMA may run on an exact profile match; M1 may run for an eligible shape
   when explicitly enabled.
4. Prefill, unprofiled shapes, unsupported inputs, and native failures return
   to MetaX vendor.
5. Candidate paths write dispatch evidence before their performance is
   attributed to MXFlashAttn.

This design allows continued kernel research while preserving a usable vLLM
workflow.

## Support Scope

| Area | Current capability |
| --- | --- |
| Python API | `flash_attn_func`, `flash_attn_varlen_func`, `flash_attn_with_kvcache` |
| M1 decode dtype | FP16 / BF16 |
| M1 shapes | Head dimensions 64 / 128; GQA ratios 2 / 4 / 8 |
| vLLM | C500 worker integration and dispatch verified on 0.17.0 and 0.28.0 |
| MMA decode | FP16 single-token decode; enabled only for exact calibrated shapes |
| Prefill | Production requests use MetaX vendor; chunked prefill in the repository is a correctness research prototype |
| Backward | MetaX backward provider can be selected explicitly; it is not an in-house backward kernel |
| Unsupported shapes | Do not enter an in-house kernel; they return to MetaX vendor or fail explicitly |

See the [support matrix](docs/support-matrix.md) and
[API guide](docs/API.md) for the full dtype, shape, stack, and fallback
contract.

## Performance Boundaries

### vLLM 0.28 shape matrix

![vLLM 0.28 C500 throughput delta versus MetaX vendor](docs/results/readme-vllm028-delta-2026-10-23.png)

This matrix uses a separate stack: MACA 3.8.2.6, PyTorch 2.10.0, vLLM 0.28.0,
and Qwen3-8B. It exposes the current M1 boundary:

- Short-KV measurements vary materially, with differences comparable to
  run-to-run variance.
- Medium-KV, large-batch samples are about 15%–19% below vendor.
- Long-KV samples at batch 16 or larger are about 28%–46% below vendor.
- The `+22.7%` batch-4 long-KV point is one observation, not a general
  crossover.

An additional NP sweep brought one batch-16, sequence-capacity-1024 workload
to `-2.2%` versus vendor, while all measured NP values at batch 128 remained
17.6%–24.2% behind. Shape calibration can remove scheduling loss, but
large-batch scaling still requires kernel-level improvements to memory
staging, softmax / reduction, and split / combine.

See the [vLLM 0.28 measurement report](docs/V1_5_028_MATRIX.md) for the full
matrix and measurement-artifact fixes.

## Quick Start

### Python API

```bash
python -m pip install mxflashattn
```

```python
import os
import torch

from mxflashattn import flash_attn_func, get_last_dispatch_info

# Reference execution must be explicitly enabled when no native provider exists.
os.environ["MXFLASHATTN_ALLOW_FALLBACK"] = "1"

q = torch.randn(1, 32, 8, 64, dtype=torch.float16)
k = torch.randn(1, 128, 2, 64, dtype=q.dtype)
v = torch.randn_like(k)

out = flash_attn_func(q, k, v, causal=True)
print(out.shape)
print(get_last_dispatch_info())
```

The reference fallback is for API debugging and correctness comparison, not
for C500 performance.

### C500 / vLLM

Native extensions must be compiled in a C500 environment that matches the
target MetaX PyTorch and MACA stack:

```bash
git clone https://github.com/leo1852098393-blip/MXFlashAttn.git
cd MXFlashAttn
python -m pip install --no-build-isolation -e .

export MACA_PATH=/opt/maca
bash csrc_native/build_m1.sh

export MXFA_M1_DECODE=1
export MXFLASHATTN_DISPATCH_SAMPLE=1
python integrations/vllm/smoke_generate.py \
  --model /path/to/Qwen3-4B \
  --suite --prompt-count 4 --max-tokens 16 \
  --candidate --output artifacts/m1-smoke.json
```

Validate both the result JSON and its `dispatch.jsonl`. Throughput or latency
may be attributed to an in-house MXFlashAttn path only when a successful
`m1_split_decode` or `mma_split_decode` event is present.

See the [API guide](docs/API.md) for MMA build, profile, and exact-match
configuration.

## Repository Layout

```text
mxflashattn/       Python API, validation, reference, dispatch, and profiles
csrc_native/       M1, v7, and MMA device kernels plus build/test/benchmark tools
csrc/mxmac/        ATen bring-up and correctness path, not a fused optimized kernel
integrations/vllm/ vLLM backend, worker registration, layout adapter, and dispatch logs
benchmarks/        fixed-workload benchmark and reporting tools
scripts/           profiling, summaries, release audit, and README chart generation
tests/             CPU/reference regression and environment-conditional C500 tests
docs/results/      sanitized results, charts, and chart data
docs/              support boundaries, experiment methods, and technical records
```

## Reproduction and Audit

- README charts are generated by
  [`scripts/plot_readme_results.py`](scripts/plot_readme_results.py)
  from
  [`docs/results/readme-data-2026-10-24.json`](docs/results/readme-data-2026-10-24.json).
- Every published number links to a report recording the device, software
  stack, model, workload, baseline, and limitations.
- vLLM 0.17 and 0.28 use different software stacks and are interpreted
  independently.
- Model weights, rented-instance logs, and credentials are not committed.
  Public summaries retain reproduction settings and auditable conclusions.

## Roadmap

### 1. Joint M1 kernel and dispatch optimization

- Build reproducible `(batch, KV length, GQA, head_dim)` profiles to replace
  the uncalibrated heuristic.
- Improve KV staging, softmax / reduction, and split / combine overhead.
- Require identical inputs, isolated processes, verified dispatch, repeated
  measurements, and a vendor control before adopting a change.

### 2. Expand effective MMA coverage

- Add BF16, long-KV, more real-model shapes, and numerical stress tests.
- Resolve scratch lifetime and capture constraints under CUDA Graph.
- Expand automatic dispatch only after stable end-to-end gains are measured in
  real requests.

### 3. Prefill and serving metrics

- Research a fused C500-specific prefill kernel instead of treating the Python
  reference prototype as a production implementation.
- Establish attributable TTFT P50 / P95 / P99, throughput, and memory
  measurements.
- Report prefill, decode, and scheduling overhead separately.

### 4. Ecosystem expansion

- Continue validating new vLLM / MACA combinations.
- Evaluate FP8 KV cache, multi-card execution, and SGLang under the same
  evidence gates.
- Turn reusable profiles, test protocols, and dispatch records into C500
  attention optimization infrastructure.

See the [research-to-experiment notes](docs/V1_5_RESEARCH_20261024.md).

## Contributing

Issues and pull requests should include a minimal reproduction, device and
software-stack versions, input shapes, and dispatch evidence. See
[CONTRIBUTING.md](CONTRIBUTING.md).

## License

MXFlashAttn is licensed under the [Apache License 2.0](LICENSE). MXMACA,
MetaX vendor wheels, vLLM, model weights, and datasets remain subject to their
respective licenses.
