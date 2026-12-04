# MXFlashAttn Evidence Index

Version: v1.6.1

Updated: 2026-12-03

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
| The in-house MMA path is `+9.47%` end to end on a single request | vLLM 0.17.0, Qwen3-4B, FP16, an 8128-token prompt with 64 generated tokens, batch 1, same-session control | [`C500_CEILING_STAGING_PATH_20261127.md`](C500_CEILING_STAGING_PATH_20261127.md), [`results/e2e_ab_session41_b1.json`](results/e2e_ab_session41_b1.json) | Single-request regime; the routing table that served it covers KV ranges up to `12288` tokens, and at batch 8/16/32 the same path is within `1.3%` of vendor, not ahead |
| The shipped routing table decides by shape class and KV range, and refuses what it cannot serve | Batch 1, GQA 4 and GQA 8, head dimension 128, split count 48, build `v21`, KV range `128` to `12288` tokens | [`results/graph_profile_v1_6_1.json`](results/graph_profile_v1_6_1.json), [`tests/test_kv_range_gate.py`](../tests/test_kv_range_gate.py) | The table carries the SHA-256 of the measured binary; a deployment declares the binary it deploys with [`scripts/pin_build_fingerprint.py`](../scripts/pin_build_fingerprint.py) |
| The attention decode kernel is at the read roofline of the card | FP16, Qwen3-4B, `1433 GB/s` against the `1611 GB/s` read peak of the C500, operator level | [`C500_CEILING_STAGING_PATH_20261127.md`](C500_CEILING_STAGING_PATH_20261127.md), [`results/ab_round30_operator_real.json`](results/ab_round30_operator_real.json) (`1432.9 GB/s`), [`results/c500-peak-bandwidth-2026-11-27.json`](results/c500-peak-bandwidth-2026-11-27.json) (read peak `1611.4 GB/s`) | Operator level; the roofline number is the measured read peak of one card |
| The weight GEMV of a decode step is at the read roofline of the card | FP16, Qwen3-4B, `1408 GB/s` for the `8.045 GB` a step reads, parsed from the trace of a running server | [`C500_CEILING_STAGING_PATH_20261127.md`](C500_CEILING_STAGING_PATH_20261127.md) (4.29), [`results/gemv_matrices_session45.txt`](results/gemv_matrices_session45.txt) (the step: `5715.1 us`, `8.045 GB`, `1407.6 GB/s`), [`results/gemv_step_session45.json`](results/gemv_step_session45.json) (the same 145 calls in isolation: `1304 GB/s`) | bf16 weights; eight-bit weights would move half the bytes |
| A routing table refuses a request it cannot serve and sends it to the vendor | CUDA-graph capture, KV extent against the proven range of the table | [`C500_CEILING_STAGING_PATH_20261127.md`](C500_CEILING_STAGING_PATH_20261127.md) (4.23, 4.28), [`tests/test_kv_range_gate.py`](../tests/test_kv_range_gate.py) | The table of the campaign covers 12288 tokens; above it the vendor serves the request |
| A page belongs to a sequence when its first key is inside it | One comparison, no division, no runtime bound of its own; the wide rows of a service | [`C500_CEILING_STAGING_PATH_20261127.md`](C500_CEILING_STAGING_PATH_20261127.md) (4.27), [`tests/test_kv_range_gate.py`](../tests/test_kv_range_gate.py) | The rule is about the page table, not about the sequence length |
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

## v1.6.1 refresh evidence

v1.6.1 is published: the tag `v1.6.1` on GitHub and on the GitLink mirror,
and the `mxflashattn==1.6.1` distribution on PyPI.  The refresh replaced the
routing table that was inherited with the one that was measured.

| Claim | Scope | Public evidence | Limit |
| --- | --- | --- | --- |
| Both classes of the shipped table carry a measured worst case | Batch 1, GQA 4 and GQA 8, head dimension 128, split count 48, build `v21`, KV 128 to 12288 tokens | [`results/graph_profile_v1_6_1.json`](results/graph_profile_v1_6_1.json) | Operator level; the worst case is over the swept KV lengths |
| The sweep was frozen before it ran and audited independently | 20 logical shapes, 140 split configurations, 109 accepted, 31 below the improvement gate, none non finite, none above the error gate | [`results/mma_sweep_v1_6_1.json`](results/mma_sweep_v1_6_1.json), [`results/mma_sweep_audit_v1_6_1.json`](results/mma_sweep_audit_v1_6_1.json), [`benchmarks/configs/v1_6_1_refresh.json`](../benchmarks/configs/v1_6_1_refresh.json) | One card, one stack |
| The result replicates on a second instance | 8128 token prompt, 64 generated tokens, Qwen3-4B, vLLM 0.17.0, three rotated arms | [`results/e2e_b1_8128.json`](results/e2e_b1_8128.json) | A single request per arm |
| The refreshed table and the table of v1.6.0 deliver the same end to end result | Second instance: the table of v1.6.0 +10.14 %, the refreshed table +9.88 %, the vendor arm spanning 1.6 points | [`results/e2e_b1_8128.json`](results/e2e_b1_8128.json) | The difference is inside the spread |
| The short context is served on the in-house path | 128 token prompt, class match in the dispatch record | [`results/e2e_b1_128.json`](results/e2e_b1_128.json) | Batch one, GQA 4 |

## v1.6.0 release evidence

v1.6.0 is published: the tag `v1.6.0` on GitHub and on the GitLink mirror,
and the `mxflashattn==1.6.0` distribution on PyPI.  The rows below map every
claim of the release line to its measurement scope, its public evidence and
its limit.  The end to end claim of the release is the +9.47 % of the
`v1.6.0` entry of the changelog; the rows here are the operator level and
campaign measurements it rests on.

| Claim | Scope | Public evidence | Limit |
| --- | --- | --- | --- |
| The W4 tensor-core candidate is correct across the full matrix | 70 logical shapes, 280 split configurations, FP16, `kv_heads=8`, head dimension 128, page size 16, query length 1 | [`V1_6_PHASE0_BASELINE_AUDIT_20261031.md`](V1_6_PHASE0_BASELINE_AUDIT_20261031.md), [`results/v16-phase0-three-way-audit-20261101.json`](results/v16-phase0-three-way-audit-20261101.json) | Operator level only |
| W4 has a reproducible advantage on 9 of 70 logical shapes | Two independent sweeps; `>=5%` latency reduction and `<=1e-3` error gates; best point `20.39%` below vendor | [`V1_6_PHASE0_BASELINE_AUDIT_20261031.md`](V1_6_PHASE0_BASELINE_AUDIT_20261031.md), [`results/v16-phase0-hd128-hkv8-matrix70-manifest-20261031.json`](results/v16-phase0-hd128-hkv8-matrix70-manifest-20261031.json) | Concentrated at short KV; long-KV and large-batch shapes stay slower than vendor |
| The v1.5 default M1 path met the 5% gate on 0 of 70 shapes | Same matrix, same timing contract | [`V1_6_PHASE0_BASELINE_AUDIT_20261031.md`](V1_6_PHASE0_BASELINE_AUDIT_20261031.md) | This is the default M1 path, not the whole v1.5.0 project |
| Single-buffer staging, native FP16 conversion and a warp-level staging barrier help | Controlled same-instance comparisons, 100 or 64 configurations per direction | [`V1_6_C500_VALIDATION_20261031.md`](V1_6_C500_VALIDATION_20261031.md) | The warp-level barrier is not a universal improvement |
| A calibrated profile is rejected when the candidate binary does not match | Digest recorded in the profile and checked at runtime | [`V1_6_C500_VALIDATION_20261031.md`](V1_6_C500_VALIDATION_20261031.md), [`../integrations/vllm/decoder_adapter.py`](../integrations/vllm/decoder_adapter.py) | Applies to the FP16 single-token decode path |
| Four exact Qwen3-4B operator shapes reach a 5.57%-9.69% latency reduction | 500-round independent recheck, FP16, GQA 4, `kv_heads` 8, head dimension 128, KV 128, split 1 | [`results/c500-mma-profile-qwen3-4b-hkv8-v16-candidate-2026-10-31.json`](results/c500-mma-profile-qwen3-4b-hkv8-v16-candidate-2026-10-31.json), [`results/c500-mma-v16-candidate-recheck-2026-10-31.json`](results/c500-mma-v16-candidate-recheck-2026-10-31.json) | Operator level; not an end-to-end speedup |
| The exact MMA profile reaches the real worker and falls back safely | vLLM 0.17.0, Qwen3-4B FP16, 127-token prompt, 3 generated tokens, eager execution | [`V1_6_C500_VALIDATION_20261031.md`](V1_6_C500_VALIDATION_20261031.md) | CUDA Graph capture was not validated |
| Layout and warp-count changes were rejected by measurement | 16-case diagnostic matrix, 100 rounds, randomized interleaving, 10 repeatability checks per variant | [`V1_6_PHASE1_LAYOUT_WARP_AUDIT_20261101.md`](V1_6_PHASE1_LAYOUT_WARP_AUDIT_20261101.md) | Negative results; none of these variants is in dispatch |
| W3 is the only remaining Phase 1 candidate | Relative to W4: median `+11.09%`, faster in 10 of 16 cases, slower than vendor in 16 of 16 | [`V1_6_PHASE1_LAYOUT_WARP_AUDIT_20261101.md`](V1_6_PHASE1_LAYOUT_WARP_AUDIT_20261101.md) | 16 diagnostic cases only; the 70-shape sweep has not been run |
| The technical ceiling of the current kernel family is 54 of 140 shapes | Five variants (`w2`/`w3`/`w4` at head dimension 128, `w3`/`w4` at head dimension 64), 70 logical shapes each, six split configurations per shape, 350 cases, zero failures, `>=5%` latency-reduction and `<=1e-3` error gates | [`V1_6_CEILING_PROBE_20261126.md`](V1_6_CEILING_PROBE_20261126.md), [`V1_6_PHASE_RESULTS_ZH_20261126.md`](V1_6_PHASE_RESULTS_ZH_20261126.md) | An ORACLE is a hindsight ceiling, not a dispatch policy; the head-dimension-64 region rests on a single sweep |
| The reachable region is head dimension 64, not 128 | ORACLE coverage 37/70 (52.9%) at head dimension 64 versus 17/70 (24.3%) at head dimension 128 | [`V1_6_CEILING_PROBE_20261126.md`](V1_6_CEILING_PROBE_20261126.md) | Operator level; the head-dimension-64 rows are new and not independently rechecked |
| `mxcc` is byte-level reproducible on this stack | W4 and W3 rebuilt on the instance produced digests identical to the frozen ones | [`V1_6_CEILING_PROBE_20261126.md`](V1_6_CEILING_PROBE_20261126.md) | Bound to MACA `3.5.3.20`, the recorded compiler flags and this source tree |
| Over-splitting beyond the page count is always slower | 70 of 70 compared shapes, 1.22x to 4.61x penalty | [`V1_6_CEILING_PROBE_20261126.md`](V1_6_CEILING_PROBE_20261126.md) | Operator level |

### Development evidence reproduction assets

- Frozen manifest generator, resumable sweep driver and independent audit:
  [`../scripts/prepare_mma_v16_manifest.py`](../scripts/prepare_mma_v16_manifest.py),
  [`../scripts/run_mma_v16_sweep.py`](../scripts/run_mma_v16_sweep.py),
  [`../scripts/audit_mma_v16_sweep.py`](../scripts/audit_mma_v16_sweep.py)
- Candidate identity audit:
  [`../scripts/audit_mma_candidate.py`](../scripts/audit_mma_candidate.py)
- Three-way comparison:
  [`../scripts/audit_v16_three_way_matrix.py`](../scripts/audit_v16_three_way_matrix.py),
  [`../csrc_native/bench_v16_three_way_matrix.py`](../csrc_native/bench_v16_three_way_matrix.py)
- Next C500 session plan:
  [`V1_6_C500_SESSION_PLAN_20261109.md`](V1_6_C500_SESSION_PLAN_20261109.md)

## Publication boundary

The repository publishes sanitized numeric data, profiles, measurement
methods, and summaries needed to check the stated conclusions. Full rented
instance logs and model files are not committed because they may contain local
paths, runtime noise, or third-party assets. They are not required to interpret
the public claim tables above.

Performance conclusions remain bound to the recorded device, software stack,
model, workload, and dispatch path.
