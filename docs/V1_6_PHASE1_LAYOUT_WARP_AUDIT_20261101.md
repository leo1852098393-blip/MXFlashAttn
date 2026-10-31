# MXFlashAttn v1.6.0 Phase 1 Layout and Warp Audit

Status: **development validation / not released**

Audit date: 2026-11-01

Branch: `dev/v1.6.0`

Source checkpoint: `9d5fef6`

Published stable baseline: v1.5.0 tag / `main` at `1b8b143`

## Purpose

Phase 1 tested whether the narrow W4 advantage found in Phase 0 could be
expanded by:

1. reducing dynamic shared-memory use through Q-buffer reuse;
2. removing shared-memory stride padding;
3. changing the number of 64-thread MACA warps from W4 to W1, W2, or W3.

This report records positive, negative, and failed experiments. It does not
authorize a v1.6.0 push, tag, PyPI upload, GitHub Release, dispatch change, or
update to the published v1.5.0 evidence.

## Executive conclusion

No Phase 1 variant is ready for runtime integration.

- Q-buffer reuse reduced dynamic shared memory but produced no stable latency
  benefit.
- Removing stride padding was slower in all 16 diagnostic cases.
- W1 was substantially slower overall.
- W2 was mixed and regressed badly on long-KV, batch-one cases.
- W3 was the only promising variant: its median latency reduction versus W4
  was 11.09%, and it was faster than W4 in 10/16 diagnostic cases.
- W3 was nevertheless slower than vendor in all 16 selected cases.
- The planned W3 70-shape sweep was not started before the C500 instance was
  closed. Dispatch and the Phase 0 exact-shape profile remain unchanged.

The correct next action is one frozen W3 70-shape sweep followed by an
independent recheck only if W3 adds coverage beyond W4's robust 9/70 shapes.

## Preserved failure: undersized reduction scratch

The first combined Q-reuse plus unpadded-stride experiment launched with
32,768 bytes of dynamic shared memory. The W4 cross-warp reduction path
requires 33,280 bytes, so the kernel wrote 512 bytes beyond the allocation and
raised an illegal-address error.

The failure is preserved in:

```text
artifacts/v16_phase1_20261101/layout_components_b1b16_s128s2048_20261101.log
artifacts/v16_phase1_20261101/layout_components_b1b16_s128s2048_20261101.json
```

The launch allocation now uses the maximum of staging and reduction scratch:

```text
max(staging_smem, reduction_smem)
```

The earlier apparent 2-active-CTA result from the undersized allocation is
invalid and must never be cited. The corrected combined variant uses 33,280
bytes and still reports one active block per runtime multiprocessor.

## Corrected resource measurements

The resource probes use
`mcOccupancyMaxActiveBlocksPerMultiprocessor`. This report retains that API
terminology and does not rename it to an undocumented C500 execution unit.

| Variant | Threads | Registers/thread | Dynamic SMEM | Active blocks/MP |
| --- | ---: | ---: | ---: | ---: |
| W4 baseline | 256 | 182 | 41,472 B | 1 |
| W4 + Q reuse | 256 | 182 | 36,864 B | 1 |
| W4 + unpadded stride | 256 | 184 | 36,864 B | 1 |
| W4 + both changes | 256 | 184 | 33,280 B | 1 |
| W1 | 64 | 184 | 13,824 B | 4 |
| W2 | 128 | 184 | 23,040 B | 2 |
| W3 | 192 | 184 | 32,256 B | 2 |

Reducing shared memory did not by itself make the W4 layout variants admit a
second block. Warp-count reduction did change the occupancy API result, but
the timing data shows that occupancy alone does not predict performance.

## Layout experiment

Primary evidence:

```text
artifacts/v16_phase1_20261101/layout_components_v2_reduction_safe_b1b16_s128s2048_20261101.json
SHA-256 3f965c7d3789e21aa14d6ac591b9a31917b44517b6b0902d652963843baddf3c
```

The diagnostic matrix contains 16 cases:

```text
batch       = [1, 16]
KV length   = [128, 2048]
GQ          = [4, 8]
splits      = [1, 8]
kv_heads    = 8
head_dim    = 128
warmup      = 20
rounds      = 100
correctness = 10 repeats
```

Each timing arm was independently measured with randomized interleaving on
the same stream. All raw CUDA-event samples are retained in the JSON.

| Variant versus W4 | Median | Range | Faster cases |
| --- | ---: | ---: | ---: |
| Q reuse | -0.05% | -0.64% to +1.01% | 7/16 |
| Unpadded stride | -17.28% | -32.09% to -4.48% | 0/16 |
| Q reuse + unpadded stride | -17.26% | -32.19% to -4.04% | 0/16 |

All variants completed 10/10 bitwise repeatability checks. Maximum absolute
error versus vendor was `2.44140625e-4`.

Decision:

- do not integrate any layout variant;
- retain the allocation fix because it prevents an actual out-of-bounds
  launch;
- preserve the negative timing data.

## Warp-count experiment

Primary evidence:

```text
artifacts/v16_phase1_20261101/warp_components_w1_w2_w3_w4_b1b16_s128s2048_20261101.json
SHA-256 19ee975fd562741ae11176ff25642e8ef458fe310866bfee67019d74051acc7a
```

The matrix and timing contract match the corrected 16-case layout experiment.

| Variant versus W4 | Median | Range | Faster than W4 | Faster than vendor |
| --- | ---: | ---: | ---: | ---: |
| W1 | -36.44% | -203.99% to +52.72% | 5/16 | 0/16 |
| W2 | +1.85% | -68.08% to +38.49% | 10/16 | 0/16 |
| W3 | +11.09% | -22.56% to +33.66% | 10/16 | 0/16 |

All variants completed 10/10 bitwise repeatability checks. Maximum absolute
error versus vendor was `2.44140625e-4`.

W3 improved several large-batch cases by roughly 20% to 34% versus W4, but it
regressed batch-one long-KV cases. The selected matrix therefore supports a
full sweep, not integration.

Decision:

- stop W1 and W2;
- keep W3 as the only Phase 1 follow-up candidate;
- do not update dispatch, candidate manifests, or exact-shape profiles from
  this 16-case diagnostic run.

## Frozen binaries

The exact shared objects used by the experiments were copied from the C500
instance into the local ignored evidence directory.

| Binary | SHA-256 |
| --- | --- |
| `mxmmadec_w1sbwbnh.so` | `ae3c873b24cccd955d6821dddd89bc3341fe20b3dcc6dcf8f1aedd05b757ee60` |
| `mxmmadec_w2sbwbnh.so` | `c88999528d652332f9019e00a7db809a3605bb797179b56633fd0331181c4968` |
| `mxmmadec_w3sbwbnh.so` | `6af2d6fb9cfd3e39a8b15162e7ad6e949037edeb05601e39d7c2909af395b736` |
| `mxmmadec_w4sbwbnh.so` | `09434a00da1d2f7e42d595055a2c01f9b7548a2849cbd43129f5be0b941c47fa` |
| `mxmmadec_w4sbwbnh_qreuse.so` | `c8d40fff8168c66528daa5280591c34c7a2d600a2257c9b1aa10fe369304c2bb` |
| `mxmmadec_w4sbwbnh_stride0.so` | `0ae58794be75d80cb53efc34dfb9613fc3223996ba1c5d1e23de10efcab1dffc` |
| `mxmmadec_w4sbwbnh_qreuse_stride0.so` | `ce5f66c54f5c1a23925c6174177dd9de0ab0ba9a48f2ee1749b73cff7963422e` |

The complete remote handoff archive is retained outside the Git worktree:

```text
mx/mx/_cache/c500_handoff_20261101/mxfa_v16_phase1_handoff_20261101.tar.gz
SHA-256 2e097396f53c557e64fca85efd91d42b2c3a08cdaf9dce2f06d508522f621a4d
```

Its internal `SHA256SUMS` verified all 50 evidence and binary files with zero
mismatches after download.

## Remaining W3 decision gate

The next C500 session should create a new W3 manifest and run the existing
resumable 70-shape harness. The frozen identity is:

```text
binary:        mxmmadec_w3sbwbnh.so
SHA-256:       6af2d6fb9cfd3e39a8b15162e7ad6e949037edeb05601e39d7c2909af395b736
NWARP:         3
source commit: 9d5fef6db78862c45422746fa7fff6f69a5911ed
```

Pre-flight check performed without a C500, on 2026-11-01:

- `scripts/prepare_mma_v16_manifest.py` with the frozen W3 identity produces
  `logical_shape_count = 70` and `split_configuration_count = 280`, and
  `publish_allowed = false`.
- `scripts/run_mma_v16_sweep.py --dry-run` produces a plan with
  `expected_logical_shape_count = 70` and 70 planned commands, and carries the
  manifest SHA-256 and the candidate binary SHA-256 through unchanged.
- The two primary evidence hashes quoted in this report were re-verified
  against `SHA256SUMS.remote`; the two strings originally transcribed into
  this report had two digits transposed and are corrected here.  The archive
  and the local evidence files were never affected.

Decision rule:

1. If W3 does not exceed W4's robust 9/70 logical-shape coverage, record
   Phase 1 as negative and stop W3.
2. If W3 adds shapes, independently recheck only the new and marginal points.
3. Consider a mixed W3/W4 exact-shape profile only from the independent
   intersection.
4. A single W3 sweep is never sufficient to modify dispatch.

## Local validation

The development tree was revalidated after the C500 evidence was archived:

```text
python -m compileall -q mxflashattn integrations scripts tests csrc_native
PASS

PYTHONPATH=<repository-root> python -m pytest -q
257 passed, 10 skipped, 1 warning

git diff --check
PASS
```

The skipped tests comprise eight C500-only tests and two vLLM integration
tests unavailable in the local Windows environment. The warning confirms the
expected PyTorch reference fallback when no accelerator tensor is present.

## Claim boundary

Phase 1 establishes only operator-level diagnostic results.

It does not establish:

- general tensor-core parity with the vendor path;
- a wider production dispatch region;
- end-to-end vLLM throughput, TTFT, or latency improvement;
- model-level quality or performance improvement;
- a v1.6.0 release candidate.
