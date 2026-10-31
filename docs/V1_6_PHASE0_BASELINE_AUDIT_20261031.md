# MXFlashAttn v1.6.0 Phase 0 Baseline Audit

Status: **development validation / not released**

Audit completed: 2026-11-01

Branch: `dev/v1.6.0`

Local checkpoint before evidence integration: `6d662c9`

Published stable baseline: v1.5.0 tag / `main` at `1b8b143`

## Purpose

Phase 0 freezes the measurement identity and establishes the actual performance
boundary of the current C500 tensor-core decode candidate before any new
optimization is attempted.

This report is diagnostic evidence, not a release note. It does not authorize a
v1.6.0 push, tag, PyPI upload, GitHub Release, or change to the published v1.5.0
evidence.

## Phase 0 conclusion

Phase 0 is complete.

The frozen W4 candidate is correct on the full 70-shape matrix, but its
performance advantage is narrow:

- 70 logical shapes and 280 W4 split configurations completed with zero
  failures.
- The independent three-way run accepted 18 W4 configurations covering 9/70
  logical shapes at the `>=5%` latency-reduction and `<=1e-3` error gates.
- Comparing two independent sweeps leaves a robust intersection of
  **17 configurations covering 9/70 logical shapes**.
- The strongest rechecked W4 point reduced operator latency by 20.39% versus
  the vendor path.
- The maximum W4 absolute difference versus vendor was
  `2.44140625e-4`.
- The v1.5 default M1 path was faster than vendor on one shape by only 0.97%
  and met the 5% gate on **0/70** shapes.
- Long-KV and large-batch shapes remain materially slower than vendor. Phase 0
  does not establish a general crossover, end-to-end throughput gain, or TTFT
  gain.

The evidence supports Phase 1 experiments on shared-memory layout and resource
pressure. It does not support widening the runtime dispatch profile yet.

## Frozen candidate identity

| Field | Value |
| --- | --- |
| Shared object | `mxmmadec_w4sbwbnh.so` |
| SHA-256 | `09434a00da1d2f7e42d595055a2c01f9b7548a2849cbd43129f5be0b941c47fa` |
| NWARP | 4 |
| Buffering | single buffer |
| Synchronization | warp barrier |
| FP16 conversion | native conversion |
| V transpose | disabled |
| Device | MetaX C500, 64 GiB |
| MACA | 3.5.3.20 |
| PyTorch | `2.8.0+metax3.5.3.9` |
| vLLM worker environment | 0.17.0 |

The benchmark harness binds the candidate manifest to the exact shared-object
digest before timing. A rebuilt binary with a different digest must use a new
manifest and new output files.

## Frozen matrix and timing contract

The manifest is:

```text
docs/results/v16-phase0-hd128-hkv8-matrix70-manifest-20261031.json
```

Manifest SHA-256:

```text
1fedc94e364cf114f2448953620906de20fc487aad1a8a080db3e47d561fb0cc
```

The matrix is:

```text
batch       = [1, 2, 4, 8, 16, 32, 64]
KV length   = [128, 512, 2048, 4096, 8192]
GQ          = [4, 8]
splits      = [1, 2, 4, 8]
kv_heads    = 8
head_dim    = 128
page_size   = 16
dtype       = FP16
query_len   = 1
warmup      = 20
rounds      = 100
```

This produces 70 logical shapes and 280 W4 split configurations. Every timed
arm retains 100 raw CUDA-event samples. Candidate, v1.5 M1, and vendor use the
same inputs, stream, warmup policy, timing rounds, and randomized per-round
ordering.

The acceptance gates are:

```text
minimum latency reduction versus vendor: 5%
maximum absolute error versus vendor:     1e-3
```

## Three-way W4 / v1.5 M1 / vendor result

Primary evidence:

```text
artifacts/v16_phase0_20261031/three_way_matrix70_w4_m1_vendor_20261101.json
SHA-256 6ffc1e2e724b22ca14123164dd2b51422606d60fd8bfee2a312fa9a67b6e075c

docs/results/v16-phase0-three-way-audit-20261101.json
```

| Result | W4 candidate | v1.5 default M1 |
| --- | ---: | ---: |
| Logical shapes measured | 70/70 | 70/70 |
| Split configurations measured | 280 | not split-swept |
| Logical shapes faster than vendor | 10 | 1 |
| Logical shapes meeting the 5% gate | 9 | 0 |
| Accepted configurations | 18 | 0 |
| Best measured reduction versus vendor | 20.39% | 0.97% |
| Maximum absolute error versus vendor | `2.44140625e-4` | `2.44140625e-4` |

The 18 accepted W4 configurations are not all stable enough for a future
profile. The first sweep accepted 18 configurations over 10 shapes; the
independent three-way recheck accepted 18 configurations over 9 shapes.

The robust intersection is:

```text
17 configurations / 9 logical shapes
```

One marginal point from the first sweep,
`GQ=8, batch=1, KV=512, split=8`, moved from a 5.24% reduction to 3.88% and is
excluded. One recheck-only point,
`GQ=8, batch=2, KV=128, split=2`, is also excluded from the robust
intersection. A future exact-shape profile may only be derived from the
independent intersection after Phase 1 is complete.

## Performance boundary

The current W4 candidate is competitive only on a small short-KV region. The
accepted points are concentrated at KV=128, plus one GQ=4,
`batch=1, KV=512, split=8` point.

The same kernel loses increasingly badly as KV length and batch grow. The
three-way audit records a worst per-shape best-split reduction of
`-238.26%`, meaning the best W4 split for that shape was still more than three
times the vendor latency.

Therefore the valid Phase 0 statement is:

> The current tensor-core candidate has a reproducible operator-level advantage
> on 9/70 frozen short-KV logical shapes, while long-KV and large-batch
> workloads remain slower than vendor.

The following statements are not established:

- general W4-over-vendor parity;
- an end-to-end vLLM throughput or TTFT improvement;
- a broader production dispatch profile;
- a model-level improvement attributable to these operator points.

## Corrected component timing

Evidence:

```text
artifacts/v16_phase0_20261031/w4_components_v2_independent_timing_b1b16_s128s2048_20261101.json
SHA-256 afa5dafcc21175c5ad7983b7421a40fe4fa2922e27ec12f7cd53c2e151014986
```

The corrected harness times component decomposition, complete candidate total,
and vendor total as independent randomized arms. This removes the extra middle
event from the candidate total comparison.

Across the 16 selected diagnostic cases:

- all 16 correctness and bitwise-repeatability checks passed;
- decode median latency ranged from 46.85 to 533.25 us;
- combine median latency ranged from 18.05 to 66.82 us when launched;
- candidate total median latency ranged from 51.71 to 533.50 us;
- vendor median latency ranged from 48.64 to 145.54 us;
- all 16 selected candidate totals were slower than vendor;
- maximum absolute error versus vendor was `2.44140625e-4`.

These component cases are diagnostics selected across GQ, batch, sequence
length, and split. They are not the source of the 9/70 accepted-shape count.

## Strip-compute diagnostic

Evidence:

```text
artifacts/v16_phase0_20261031/strip_compute_v3_frozen_base_b1b16_s128s2048_20261101.json
SHA-256 8bcd0b6d5b5c0433cbd493ed958ea70ca1a8807b7cf91c6e0b625ac293f871d1
```

The final strip build is compared with the original frozen candidate, not a
newly rebuilt base. It retains real paged KV addressing, global loads,
register/shared-memory staging, synchronization, and a consumed checksum
sink, while omitting MMA, softmax, and output accumulation.

Results:

- 16/16 cases completed;
- strip/base-decode median ratio: 0.7632;
- ratio range: 0.5270 to 0.8459;
- every sink element was nonzero;
- all 10/10 repeated sinks matched bitwise;
- changing one real KV value changed the sink;
- restoring the KV value restored the sink;
- the normal output allocation remained untouched;
- maximum frozen-base error versus vendor was `2.44140625e-4`.

The strip ratio is **not a memory percentage**. The strip arm includes checksum
and readback work that is absent from the real kernel, and it deliberately
removes several compute stages. It only shows that the retained load/staging
path consumes a large fraction of decode time in these cases.

The failed first instrumentation attempt is intentionally retained under:

```text
artifacts/v16_phase0_20261031/strip_compute_iteration1/
```

## Compiler and runtime resources

Evidence:

```text
artifacts/v16_phase0_20261031/compiler_resource_w4.log
artifacts/v16_phase0_20261031/runtime_resource_probe_w4_20261101.json
```

For both GQ=4 and GQ=8 W4 specializations:

| Resource | Observed value |
| --- | ---: |
| Threads per block | 256 |
| Registers per thread | 182 |
| Dynamic shared memory | 41,472 B |
| Maximum dynamic shared memory | 65,536 B |
| Active blocks per runtime multiprocessor | 1 |
| Static shared memory | 0 B |

The compiler log reports zero static shared memory because the kernel uses
dynamic shared memory. That line must not be read as zero shared-memory use.

The one-block result justifies testing smaller shared-memory layouts, but it
does not prove that shared memory alone is the occupancy limiter. The 182
registers per thread may remain binding after shared-memory reduction. Every
Phase 1 build must therefore repeat the runtime occupancy query.

## SDK capability discovery

Evidence:

```text
artifacts/v16_phase0_20261031/sdk_capability_probe_20261031.txt
```

The installed SDK headers expose:

- `__builtin_mxc_mma_16x16x16bf16`;
- `__float2half_rn`;
- `cp.async` wrappers in bundled CUTE/FlashInfer headers;
- cooperative-groups headers and usage in bundled attention code;
- runtime occupancy APIs.

These are header-discovery results, not proof that a new kernel path compiles,
runs correctly, or improves performance on C500. BF16 and async-copy work
remain separate experiments and are not implied by Phase 0.

## Phase 1 decision

Phase 1 may proceed with isolated compile-time variants while leaving dispatch
and profiles untouched:

1. reuse the K shared-memory region for Q staging before K overwrites it;
2. test `STRIDE=D` instead of `STRIDE=D+16`;
3. test the combined Q-reuse and `STRIDE=D` layout;
4. query registers, dynamic shared memory, and active blocks for every variant;
5. compare base, each variant, and vendor in the corrected component harness;
6. only run the full 70-shape matrix for a variant that passes correctness and
   shows a stable bounded-screen improvement.

Expected W4 dynamic shared-memory allocations from the source layout are:

| Variant | Expected dynamic shared memory |
| --- | ---: |
| Frozen baseline | 41,472 B |
| Q reuse only | 36,864 B |
| `STRIDE=D` only | 36,864 B |
| Q reuse + `STRIDE=D` | 33,280 B |

The combined layout's K/V staging area is 32,768 B, but the W4 cross-warp
reduction needs 33,280 B. The launch allocation must use the larger value;
otherwise the reduction scratch writes 512 B past the allocation. These are
expected launch allocations, not measured occupancy improvements. The runtime
probe remains authoritative.

## Release boundary

Phase 0 by itself does not satisfy the v1.6.0 release-breakthrough gate. It
provides a complete, reproducible baseline against which Phase 1 can be judged.

Until a later phase demonstrates a material and independently rechecked
improvement, the project remains:

```text
development validation / not released
```

No push, tag, PyPI upload, GitHub Release, or v1.5.0 evidence modification is
authorized.
