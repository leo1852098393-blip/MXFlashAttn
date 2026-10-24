# Support Matrix

This matrix describes capabilities verified in the current repository. Each
"verified" entry is tied to its recorded device, software stack, shape, and
workload so implemented coverage can be distinguished from planned expansion.

## Runtime Capabilities

| Area | Verified capability | Boundary |
|---|---|---|
| Python forward API | Dense, varlen, and KV-cache entry points with validation and explicit dispatch information | Not every API option is backed by an optimized device kernel |
| M1 paged decode | FP16 / BF16 on C500; head dimensions 64 / 128; GQA ratios 2 / 4 / 8 | Other shapes do not enter M1 |
| vLLM 0.17.0 | Real Qwen3-4B / 8B generation, M1 dispatch, fallback, and long-decode throughput evidence | Results are specific to MACA 3.5.3.20 and PyTorch `2.8.0+metax3.5.3.9` |
| vLLM 0.28.0 | EngineCore registration, packed/strided KV integration, real M1 dispatch, and a Qwen3-8B shape matrix | Results are specific to MACA 3.8.2.6 and PyTorch 2.10.0 |
| MMA Split-KV | FP16 single-token decode with exact-shape profile selection and real worker dispatch | The validated Qwen3-4B point is batch 1, KV 128, 32 Q heads, 8 KV heads, GQA 4, head dimension 128, page size 16, split 4 |
| Prefill | MetaX vendor path for production requests | `prefill_chunked_reference` is a correctness research prototype, not an optimized production kernel |
| Backward | Explicit MetaX provider integration for validated dense / varlen cases | No in-house backward kernel or training-performance claim |
| Reference fallback | Explicit opt-in through `MXFLASHATTN_ALLOW_FALLBACK=1` | Intended for correctness and debugging, not C500 performance |

## Dispatch Contract

- M1 runs only when `MXFA_M1_DECODE=1` and the dtype, layout, head dimension,
  and GQA contract is satisfied.
- MMA `auto` mode requires an exact calibrated profile point and matching
  `kv_heads`, page size, compiled MMA variant, and shared-object identity.
- Prefill, unsupported shapes, unavailable extensions, and native failures
  return to the MetaX vendor path.
- Dispatch records identify the path, native operation, fallback state, and
  split metadata. A benchmark result is not attributed to MXFlashAttn unless
  the intended kernel appears in those records.
- `MXFLASHATTN_ALLOW_FALLBACK=1` enables the PyTorch reference path explicitly;
  no optimized C500 performance is implied.

## Performance Evidence

### vLLM 0.17.0 long decode

The 2026-10-23 recheck used MetaX C500 64 GiB, MACA 3.5.3.20,
PyTorch `2.8.0+metax3.5.3.9`, and vLLM 0.17.0. Four Qwen3-4B / 8B
workloads generated 1024 tokens with prefix caching disabled and verified M1
dispatch.

- M1 was 2.67x-3.54x the project's v7 path.
- M1 reached 79.2%-86.5% of MetaX vendor throughput.
- M1 remained 13.5%-20.8% below MetaX vendor in those workloads.

See [V1_5_017_RECHECK.md](V1_5_017_RECHECK.md).

### vLLM 0.28.0 matrix

The 2026-10-23 Qwen3-8B matrix used a separate stack: MACA 3.8.2.6,
PyTorch 2.10.0, and vLLM 0.28.0. Short-KV results showed material variance.
Several medium/long-KV large-batch samples were below vendor, with the largest
recorded long-KV gap around 46%. One batch-4 long-KV sample was above vendor,
but a single observation does not establish a general crossover.

An NP sweep reduced one batch-16 workload to 2.2% below vendor. At batch 128,
all measured NP values remained 17.6%-24.2% below vendor, showing that launch
calibration alone does not resolve large-batch scaling.

See [V1_5_028_MATRIX.md](V1_5_028_MATRIX.md).

### Exact-shape MMA operator result

On 2026-10-24, one Qwen3-4B shape was measured for 100 rounds: FP16,
batch 1, KV 128, 32 Q heads, 8 KV heads, GQA 4, head dimension 128,
page size 16, split 4. MetaX vendor median latency was `0.046592 ms`; MMA
median latency was `0.043520 ms`, about 6.6% lower for that exact shape.

A short real vLLM request recorded 36 `mma_split_decode` events out of 396
attention events. This validates exact-profile dispatch, not a general or
end-to-end speedup.

See [V1_5_RELEASE_VALIDATION.md](V1_5_RELEASE_VALIDATION.md).

## Explicit Boundaries

- MXFlashAttn targets MetaX C500 / MXMACA. Other accelerators are not covered
  by the current evidence.
- M1 does not claim to outperform MetaX vendor across workloads.
- MMA performance is shape-specific and profile-gated.
- Prefill performance is provided by MetaX vendor in the production path.
- General TTFT/P95 improvement attributable to M1 has not been established.
- FP8, multi-card execution, SGLang, and additional vLLM/MACA combinations
  require their own validation before they become supported claims.
