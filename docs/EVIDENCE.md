# MXFlashAttn Evidence Index

Version: v1.5.0

Updated: 2026-10-24

This index maps every headline claim to its measurement scope, public data, and
explicit limitation. Results from different MACA, PyTorch, or vLLM stacks are
not combined.

## Baseline definitions

| Name | Meaning |
| --- | --- |
| MetaX vendor | The MetaX-provided FlashAttention path in the recorded software stack |
| Project v7 | MXFlashAttn's historical in-house decode implementation |
| M1 | MXFlashAttn's in-house scalar Split-KV paged-decode kernel |
| MMA | MXFlashAttn's tensor-core Split-KV decode path, selected by an exact profile |

`M1 / v7` and `M1 / vendor` answer different questions. A result relative to
project v7 is never presented as a result relative to MetaX vendor.

## Public claim map

| Claim | Scope | Public evidence | Limit |
| --- | --- | --- | --- |
| M1 reaches `2.67-3.54x` project v7 | Qwen3-4B/8B, vLLM 0.17.0, four 1024-token long-decode workloads | [`V1_5_017_RECHECK.md`](V1_5_017_RECHECK.md), [`results/readme-data-2026-10-24.json`](results/readme-data-2026-10-24.json) | v7 is an in-house historical baseline |
| M1 reaches `79.2%-86.5%` of vendor throughput | Same four vLLM 0.17.0 workloads | [`V1_5_017_RECHECK.md`](V1_5_017_RECHECK.md), [throughput chart](results/readme-vllm017-e2e-2026-10-23.png) | M1 remains `13.5%-20.8%` below vendor |
| MMA median latency is `43.520 us` vs vendor `46.592 us` | Qwen3-4B, FP16, batch 1, KV 128, 32 Q heads, 8 KV heads, GQA 4, head dimension 128, split 4, 100 rounds | [source sweep](results/c500-mma-qwen3-4b-hkv8-2026-10-24.json), [exact profile](results/c500-mma-profile-qwen3-4b-hkv8-2026-10-24.json), [`V1_5_RELEASE_VALIDATION.md`](V1_5_RELEASE_VALIDATION.md) | One exact operator shape; not an end-to-end speedup |
| The exact MMA profile reaches the real worker | vLLM 0.17.0, Qwen3-4B FP16, 127-token prompt, 6 generated tokens | [`V1_5_RELEASE_VALIDATION.md`](V1_5_RELEASE_VALIDATION.md), [`V1_5_MMA_KV_SPLIT.md`](V1_5_MMA_KV_SPLIT.md) | 36 of 396 attention events used MMA; other shapes fell back |
| vLLM 0.28 integration executes M1 in EngineCore | Qwen3-8B on the recorded vLLM 0.28.0 stack | [`V1_5_028_MATRIX.md`](V1_5_028_MATRIX.md), [runtime diagram](results/readme-runtime-routing.png) | Large-batch, long-KV samples remain below vendor |

## Reproduction assets

- Chart source data:
  [`results/readme-data-2026-10-24.json`](results/readme-data-2026-10-24.json)
- Chart generator:
  [`../scripts/plot_readme_results.py`](../scripts/plot_readme_results.py)
- vLLM harness:
  [`../integrations/vllm/smoke_generate.py`](../integrations/vllm/smoke_generate.py)
- M1 and MMA operator benchmarks:
  [`../csrc_native`](../csrc_native)
- Profile builder and merger:
  [`../scripts/build_mma_profile.py`](../scripts/build_mma_profile.py),
  [`../scripts/merge_mma_profiles.py`](../scripts/merge_mma_profiles.py)
- CPU/reference regression suite:
  [`../tests`](../tests)

## Publication boundary

The repository publishes sanitized numeric data, profiles, measurement
methods, and summaries needed to check the stated conclusions. Full rented
instance logs and model files are not committed because they may contain local
paths, runtime noise, or third-party assets. They are not required to interpret
the public claim tables above.

Performance conclusions remain bound to the recorded device, software stack,
model, workload, and dispatch path.
