# MXFlashAttn

> A FlashAttention-compatible adapter and observable paged-decode optimization
> project for **MetaX C500 / MXMACA**.

[中文说明](README.md) · English

[![CI](https://github.com/leo1852098393-blip/MXFlashAttn/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/leo1852098393-blip/MXFlashAttn/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyPI](https://img.shields.io/badge/pypi-v1.6.1-blue.svg)](https://pypi.org/project/mxflashattn/)

**Version**: v1.6.1 · **Device**: MetaX C500 64 GiB ·
**Verified engines**: vLLM 0.17.0 / 0.28.0 · **License**: Apache-2.0

MXFlashAttn brings in-house Attention optimization into a real C500 inference
path. It consumes vLLM paged KV cache, registers inside the EngineCore worker,
selects M1 or MMA Split-KV decode by request shape, and records auditable
evidence for every candidate dispatch. Requests outside the contract retain
the MetaX vendor path.

## Verified Results

| Result | Measured scope | Evidence |
| --- | --- | --- |
| The in-house MMA path is **+9.47%** end to end on a real request (batch 1, an 8128-token prompt plus 64 generated tokens, first instance) and **+9.88%** with the refreshed table on a **second instance**, and within **1.3%** of vendor at batch 8/16/32 | vLLM 0.17.0, Qwen3-4B, same-session control | [Ceiling document](docs/C500_CEILING_STAGING_PATH_20261127.md) · [Refresh record](docs/results/e2e_b1_8128.json) |
| The shipped routing table was measured again on a **second C500 instance**: both classes carry a measured worst case (**+20.61%** and **+12.26%**), the split count is **48**, and the KV range reaches **128..12288**; the old table and the new one deliver the same end to end result on that card (**+10.14%** against **+9.88%**) | Frozen manifest, independent audit, three rotated arms | [Sweep audit](docs/results/mma_sweep_audit_v1_6_1.json) · [Shipped table](docs/results/graph_profile_v1_6_1.json) |
| Both memory-bound lines of a decode step sit at the card's read roofline: **1433 GB/s** for attention and **1408 GB/s** for the weight GEMV (read peak 1611 GB/s) | One C500, operator-level measurement plus a per-step parse of a real decode trace | [Section 4.29](docs/C500_CEILING_STAGING_PATH_20261127.md) |
| M1 delivers **2.67-3.54x** project-v7 throughput and reaches **79.2%-86.5%** of MetaX vendor throughput | vLLM 0.17.0, Qwen3-4B/8B, four long-decode workloads | [Recheck report](docs/V1_5_017_RECHECK.md) |
| MMA median latency is `43.520 us` versus vendor `46.592 us`, about **6.6% lower at this exact shape** | FP16, batch=1, KV=128, 32 Q heads / 8 KV heads, GQA=4, head_dim=128, split=4 | [Release validation](docs/V1_5_RELEASE_VALIDATION.md) |
| In-house paths execute inside the real EngineCore worker, with distinct candidate, fallback, and unprofiled records | C500 instances with vLLM 0.17.0 / 0.28.0 | [Evidence index](docs/EVIDENCE.md) |

Project v7 is an in-house historical kernel, not the MetaX vendor baseline.
The 6.6% MMA result covers one exact operator shape and is not an end-to-end
request-speedup claim. The end-to-end request-level results are **+9.47%**
(first instance, the table of v1.6.0) and **+9.88%** (second instance, the
table refreshed by v1.6.1), and they hold in the single-request regime only.

**12288 tokens is the coverage limit of the routing table (the range is 128 to
12288), not the context of that measurement.** The measured request was an 8128-token prompt that
generated 64 tokens; the routing table decides by shape class and KV range,
covers up to 12288 tokens, and everything above that range is served by the
MetaX vendor.

| What you need | Start here |
| --- | --- |
| Install and run on C500 | [Quick Start](#quick-start) |
| Evaluate the technical work | [Engineering Challenges and Evolution](#engineering-challenges-and-evolution) |
| Audit a performance number | [Measured Results](#measured-results) · [Evidence index](docs/EVIDENCE.md) |
| Check support and fallback boundaries | [Support and Performance Boundaries](#support-and-performance-boundaries) |

## Why This Engineering Matters

Attention optimization on an AI accelerator does not end when an isolated
kernel compiles. A production inference path must also handle:

1. vLLM paged-KV-cache layout and lifetime;
2. backend registration across the launcher and EngineCore worker;
3. dtype, GQA, head-dimension, KV-head, and page-size guards;
4. reliable fallback for prefill, unprofiled shapes, and native failures;
5. the evidence gap between "registration succeeded" and "the kernel ran";
6. attribution boundaries among operator latency, end-to-end throughput, and
   TTFT.

MXFlashAttn is built around that complete path. Its goal is not a one-time
kernel demonstration, but a **runnable, measurable, auditable, and extensible**
C500 Attention engineering base.

## Core Contributions

| Capability | Project implementation |
| --- | --- |
| In-house paged decode | M1 Split-KV kernel that consumes vLLM paged KV cache; FP16 / BF16, head dimensions 64 / 128, and GQA ratios 2 / 4 / 8 |
| Tensor-core path | In-house MMA Split-KV decode with a fragment mapping recovered through device probes; routed by shape class and KV range, and returned to the vendor outside that range |
| Shape-level routing table | A host-side table selects the split count and the build per (batch, GQA, head_dim) and KV range, and binds the SHA-256 of the measured binary into the table; every request the table refuses goes back to the vendor |
| Real engine integration | A vLLM general plugin loaded in the EngineCore worker; real dispatch recorded on C500 with vLLM 0.17.0 and 0.28.0 |
| Observable runtime | Candidate calls record backend, operation, selection, fallback, and split metadata |
| Guards and fallback | Unsupported dtype, shape, layout, profile, or native execution returns to MetaX vendor instead of entering an unknown experimental path |
| Reproducible evidence | Benchmark scripts, sanitized data, chart generation, measurement methods, and negative results are published with the repository |

## Engineering Challenges and Evolution

### 1. Recovering the MMA fragment contract with device probes

The project could not rely on a complete fragment-layout contract for
`__builtin_mxc_mma_16x16x16f16`. Per-thread write/readback probes with NumPy
references established the observed 64-thread C500 execution group and the
accumulator mapping used by the kernel. An incorrect mapping can return finite
but wrong values instead of crashing, so the probe is also a correctness gate.

### 2. Diagnosing a nondeterministic Split-KV out-of-bounds write

An early MMA Split-KV implementation damaged different scratch slots across
identical runs. A slot-by-slot scan exposed the `m=0, l=256` fingerprint and
traced it to a publication guard using `lane < 16` instead of `lane < GQ`.
Invalid query lanes wrote into the next slot and raced with its legitimate
CTA. After the fix:

| Check | Before | After |
| --- | ---: | ---: |
| Correct per-split `(m, l)` slots | 4 / 8 | 8 / 8 |
| Combined-output max error vs FP32 reference | `2.99e-2` | `6.81e-5` |

### 3. Registering the backend in the process that executes it

vLLM may create EngineCore in a separate interpreter. Launcher-only
registration can therefore print `registered=true` while the worker continues
to use vendor. MXFlashAttn publishes a `vllm.general_plugins` entry point, repeats
registration in every process, and verifies the resolved implementation class
before reporting success.

### 4. Evolving from the historical v7 path to shape-level routing

The project began with v7 as its historical baseline, then added M1 Split-KV
paged decode, real-worker integration, and dispatch records, followed by the
MMA tensor-core path. v1.6.0 replaces the exact-shape match with a
**routing table over shape classes and KV ranges**: the table is measured
out of a sweep, selects the split count and the build per
(batch, GQA, head_dim) and KV range, and binds the SHA-256 of the measured
binary into itself. v1.6.1 measured that table again on a second C500
instance, so the table now ships with its own numbers instead of with the
numbers of another build.

A mismatch still returns to the vendor: a mismatch in batch, KV range, GQA,
head dimension, KV heads, page size, binary variant, or shared-object
identity makes the table refuse. **A refusal is a hand-off to the vendor**,
never a slow in-house decode.

See [Technical Highlights](docs/TECHNICAL_HIGHLIGHTS.md) for implementation
details.

## Measured Results

All results below were collected on a MetaX C500 with 64 GiB of memory.
Measurements from different MACA, PyTorch, and vLLM stacks are reported
separately.

### Real vLLM 0.17 long decode

![vLLM 0.17 C500 end-to-end throughput comparison](docs/results/readme-vllm017-e2e-2026-10-23.png)

Environment: MACA 3.5.3.20, PyTorch `2.8.0+metax3.5.3.9`, and vLLM 0.17.0.
Each Qwen3-4B / 8B workload generated 1024 tokens with prefix caching disabled,
and every workload recorded `m1_split_decode`:

- M1 delivered **2.67-3.54x** the throughput of the project-v7 path.
- M1 reached **79.2%-86.5%** of MetaX vendor throughput.
- M1 remained **13.5%-20.8% below vendor**.

The result shows that M1 materially improved the project's own decode path
while quantifying the remaining vendor gap.

Data and method: [vLLM 0.17 recheck](docs/V1_5_017_RECHECK.md) ·
[chart data](docs/results/readme-data-2026-10-24.json)

### Exact-shape C500 MMA result

![C500 MMA operator latency for one exact shape](docs/results/readme-mma-operator-2026-10-24.png)

For the actual Qwen3-4B configuration, using FP16, batch=1, KV=128,
32 Q heads, 8 KV heads, GQA=4, head_dim=128, page_size=16, split=4, and
100 operator-timing rounds:

- MetaX vendor median latency: `46.592 us`.
- MXFlashAttn MMA Split-KV median latency: `43.520 us`.
- MMA median latency was about **6.6% lower for this exact shape**.

The same profile produced 36 `mma_split_decode` events in a real vLLM request
containing 396 attention events. This validates the path from operator
calibration to an exact profile and real-worker dispatch. It is not a claim
that the full request became 6.6% faster.

Data and method: [MMA Split-KV notes](docs/V1_5_MMA_KV_SPLIT.md) ·
[release validation](docs/V1_5_RELEASE_VALIDATION.md) ·
[public profile](docs/results/c500-mma-profile-qwen3-4b-hkv8-2026-10-24.json)

## Runtime Path

![MXFlashAttn vLLM C500 dispatch and fallback path](docs/results/readme-runtime-routing.png)

1. The vLLM worker sends an Attention request to the MXFlashAttn adapter.
2. The adapter checks phase, dtype, layout, shape, and profile metadata.
3. On a routing-table match whose KV extent is inside the covered range, the
   split count and the build named by the table are used; M1 may run for an
   eligible shape when explicitly enabled.
4. Shapes the table does not cover, captures outside its range, prefill, and
   native failures all return to MetaX vendor: a refusal is a hand-off to the
   vendor, never a slow in-house decode.
5. Candidate paths write dispatch evidence before their performance is
   attributed to MXFlashAttn.

## Quick Start

### Python API

```bash
python -m pip install mxflashattn==1.6.1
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
`m1_split_decode` or `mma_split_decode` event is present. See the
[API guide](docs/API.md) for MMA build, profile, and exact-match configuration.

### C500 routing table deployment (the main path of v1.6.1)

The main path of v1.6.1 is a **shape-level routing table**: it selects the
split count and the build per (batch, GQA, head_dim) shape class and KV
range, and the requests outside the table are served by the MetaX vendor.

```bash
export MACA_PATH=/opt/maca

# 1) compile the champion build with the page-boundary rule
#    the suffix carries the underscore: the build script appends it to the
#    version and the extension name is compiled into the object, so the file
#    the deployment and the fingerprint name is mxmmadecv21_swz.so
bash csrc_native/build_mma_v21.sh 21 _swz     # -> csrc_native/mxmmadecv21_swz.so

# 2) point the runtime at that build and at the shipped routing table
export MXFA_MMA_SO=csrc_native/mxmmadecv21_swz.so
export MXFA_MMA_GRAPH_PROFILE=docs/results/graph_profile_v1_6_1.json

# 3) declare the binary that is actually deployed (--force replaces the hash of
#    the campaign artifact with the hash of the file you deploy)
python scripts/pin_build_fingerprint.py \
  --table "$MXFA_MMA_GRAPH_PROFILE" --build v21 \
  --so csrc_native/mxmmadecv21_swz.so --force
```

The shipped table
[`docs/results/graph_profile_v1_6_1.json`](docs/results/graph_profile_v1_6_1.json)
is the table that v1.6.1 refreshed: two shape classes at batch one (GQA 4 and
GQA 8), split count 48, build v21, a KV range of **128 to 12288** tokens. Both
classes carry a measured worst case (**+20.61%** and **+12.26%**).  The table
was measured on a second C500 instance, with the binary the deployment really
installs, under a frozen manifest (the [sweep](docs/results/mma_sweep_v1_6_1.json),
the [independent audit](docs/results/mma_sweep_audit_v1_6_1.json) and the
[frozen plan](benchmarks/configs/v1_6_1_refresh.json)).

The table carries the SHA-256 of **the binary that was measured**.  A rebuild on
the same toolchain is byte for byte identical and a rebuild on another one is
not, so the fingerprint is not a formality: when it does not match, the runtime
treats both shape classes as "not the build that was measured" and hands them
to the vendor, which is the designed safe behaviour.  Step 3 replaces the hash
of the table with the hash of the file you deploy; the command prints both
hashes, and what it changes is the binding, not the decision of the table.

## Support and Performance Boundaries

| Area | Current capability |
| --- | --- |
| Python API | `flash_attn_func`, `flash_attn_varlen_func`, `flash_attn_with_kvcache` |
| M1 decode dtype | FP16 / BF16 |
| M1 shapes | Head dimensions 64 / 128; GQA ratios 2 / 4 / 8 |
| vLLM | C500 worker integration and dispatch verified on 0.17.0 and 0.28.0 |
| MMA decode | FP16 single-token decode; routed by shape class and KV range, with the shipped table reaching 128..12288 tokens and everything outside it handed back to the vendor |
| Prefill | Production requests use MetaX vendor; chunked prefill is a correctness research prototype |
| Backward | An explicit MetaX backward provider can be selected; there is no in-house backward kernel |
| Unsupported shapes | Do not enter an in-house kernel; they return to MetaX vendor or fail explicitly |

See the [support matrix](docs/support-matrix.md) and
[API guide](docs/API.md) for the full dtype, shape, stack, and fallback
contract.

### vLLM 0.28 shape matrix

![vLLM 0.28 C500 throughput delta versus MetaX vendor](docs/results/readme-vllm028-delta-2026-10-23.png)

This matrix uses a separate stack: MACA 3.8.2.6, PyTorch 2.10.0, vLLM 0.28.0,
and Qwen3-8B. It exposes the current M1 boundary:

- Three short-KV batch points exceeded vendor, with a maximum of `+15.2%`, but
  those differences remain within repeated-run variance and are not treated as
  a performance conclusion.
- Medium-KV, large-batch samples are about 15%-19% below vendor.
- Long-KV samples at batch 16 or larger are about 28%-46% below vendor.
- The `+22.7%` batch-4 long-KV point is one observation, not a general
  crossover.

An additional NP sweep brought one batch-16, sequence-capacity-1024 workload
to `-2.2%` versus vendor, while all measured NP values at batch 128 remained
17.6%-24.2% behind. Shape calibration can remove scheduling loss, but
large-batch scaling still requires kernel-level improvements to memory
staging, softmax / reduction, and split / combine.

See the [vLLM 0.28 measurement report](docs/V1_5_028_MATRIX.md) for the full
matrix and measurement-artifact fixes.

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

The project's own kernel implementations under `csrc_native/` were written by
AI coding agents. The project owner set the project goals, verification rules,
and release boundary, and made the final accept-or-reject decisions for code
changes and public claims.

- **Attribution**: a performance number counts for this project only when the
  dispatch log contains a successful `m1_split_decode` or `mma_split_decode`
  event. Registration alone is not evidence.
- **Claim threshold**: favorable measurements do not automatically become
  performance claims. The short-KV `+15.2%` difference was the same order as
  repeated-run variance; the long-KV `+22.7%` result was a single observation
  and does not establish a general crossover. Neither is used for a general
  performance claim.
- **Reproduction first**: a defect is not fixed until a stable failing case
  exists, that case turns green, and the optimized path is still being
  dispatched.
- README charts are generated by
  [`scripts/plot_readme_results.py`](scripts/plot_readme_results.py)
  from
  [`docs/results/readme-data-2026-10-24.json`](docs/results/readme-data-2026-10-24.json).
- The [evidence index](docs/EVIDENCE.md) maps each headline claim to its
  device, software stack, model, workload, baseline, public data, and limit.
- vLLM 0.17 and 0.28 use different software stacks and are interpreted
  independently.
- Model weights, rented-instance logs, and credentials are not committed.
  Public summaries retain reproduction settings and auditable conclusions.

## Roadmap

### 1. Joint M1 kernel and dispatch optimization

- Build reproducible `(batch, KV length, GQA, head_dim)` profiles.
- Improve KV staging, softmax / reduction, and split / combine overhead.
- Require identical inputs, isolated processes, verified dispatch, repeated
  measurements, and a vendor control before adopting a change.

### 2. Expand effective MMA coverage

- The CUDA Graph capture constraint is solved: the routing table decides by
  shape class and KV range, and a request outside the range goes back to the
  vendor, at no cost;
- The next axis is **a count that follows the call** (the split count lives on
  the device instead of being baked into the graph) and **int8 KV**: both need
  a new table and a new proof;
- A routing table is data bound to the state of the card. When that state
  drifts, the table has to be measured again and reissued, which is
  maintenance, not a release;
- Keep adding BF16, long-KV, more real-model shapes, and numerical stress
  tests;
- Expand automatic dispatch only after stable end-to-end gains are measured
  in real requests.

### 3. Prefill and serving metrics

- Research a fused C500-specific prefill kernel.
- Establish attributable TTFT P50 / P95 / P99, throughput, and memory
  measurements.
- Report prefill, decode, and scheduling overhead separately.

### 4. Ecosystem expansion

- Continue validating new vLLM / MACA combinations.
- Evaluate FP8 KV cache, multi-card execution, and SGLang under the same
  evidence gates.
- Turn profiles, test protocols, and dispatch records into C500 Attention
  optimization infrastructure.

See the [research-to-experiment notes](docs/V1_5_RESEARCH_20261024.md).

## Contributing

Issues and pull requests should include a minimal reproduction, device and
software-stack versions, input shapes, and dispatch evidence. See
[CONTRIBUTING.md](CONTRIBUTING.md).

## License

MXFlashAttn is licensed under the [Apache License 2.0](LICENSE). MXMACA,
MetaX vendor wheels, vLLM, model weights, and datasets remain subject to their
respective licenses.
