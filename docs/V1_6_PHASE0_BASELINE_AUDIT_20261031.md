# MXFlashAttn v1.6.0 Phase 0 Baseline Audit

Status: development only; not a release note

Date: 2026-10-31

Branch: `dev/v1.6.0`

HEAD at audit: `e049ebad186e4a5ce46611e57c24bd675e834c26`

Baseline: v1.5.0 tag / `main` at `1b8b143`

## Purpose

This document freezes the local evidence boundary before the next C500
experiments. It separates measurements that are comparable with the current
v1.6 candidate from historical measurements that use a different binary,
`kv_heads`, or workload.

No v1.6.0 release, tag, remote push, or package upload is authorized by this
document.

## Local verification

This Phase 0 documentation patch contains this new audit report, the frozen
matrix manifest, and a correction to the C500 runbook. It does not modify the
kernel, runtime dispatch, profile implementation, package version, or any
v1.5.0 evidence.

The following checks passed on Windows with the repository root on
`PYTHONPATH`:

```text
pytest: 238 passed, 10 skipped, 1 warning
compileall: PASS
candidate audit: PASS
70-shape runner dry-run: 70 planned commands, zero benchmark cases executed
git diff --check: PASS
```

The skipped tests include C500-only tests and vLLM bridge tests unavailable in
the local Python environment. The candidate audit passed its metadata, profile,
validation, and source-hash checks, but explicitly reported:

```text
candidate_binary_checked=false
rebuild_reproducibility_verified=false
publish_allowed=false
```

Therefore the local audit is not a release audit.

## Requirement-by-requirement status

The v1.6.0 execution objective defines eight Phase 0 requirements. Their
current status is:

| Requirement | Status | Authoritative evidence or missing evidence |
| --- | --- | --- |
| Read the current kernel, build scripts, profiles, JSON, and tests | Completed locally | `mma_decode_kernel.cpp`, candidate build scripts, checked-in candidate manifest/profile/recheck, raw C500 archive, and local tests were inspected |
| Confirm branch, worktree, and recent commits | Completed locally | `dev/v1.6.0` at `e049ebad`; v1.5.0 tag and `main` dereference to `1b8b143` |
| Freeze 70 HD=128 logical shapes and 280 split configurations | Completed locally | Frozen manifest and dry-run count below |
| Same-harness v1.5, vendor, and current W4 candidate measurements, including decode/combine/total/error/traffic | Incomplete; requires C500 | The 70-shape runner measures W4 total latency and vendor total latency. Existing component data is W2 only. No current W4 component matrix or same-round v1.5 path is attached |
| Strip-compute diagnostic with real KV loads consumed | Not completed; requires a diagnostic C500 build | No retained artifact satisfies the stated strip-compute definition |
| Real W4 compiler and launch-resource report | Incomplete; requires C500 | The retained compiler report is W2. The W4 dynamic shared-memory amount is currently only source-derived |
| SDK capability check for BF16 MMA, hardware FP16 conversion, async copy, and cooperative groups | Partially completed; requires C500 SDK inspection | `__float2half_rn` was found and measured. BF16 MMA, async copy, and cooperative-groups capability are not established |
| Correct FlashDecoding++ and LeanAttention references | Completed locally | Project notes use arXiv:2311.01282 and arXiv:2405.10480 |

Phase 0 as a whole is therefore **not complete**. The local audit and matrix
freeze are complete; the remaining requirements cross the C500 hardware and
SDK boundary.

## Current v1.6 candidate

The candidate recorded in
`docs/results/c500-mma-v16-candidate-manifest-2026-10-31.json` is:

| Field | Value |
| --- | --- |
| Variant | `mxmmadec_w4sbwbnh.so` |
| NWARP | 4 |
| Buffering | single-buffer |
| Staging | warp barrier |
| FP16 conversion | native conversion |
| V transpose | disabled |
| Device | MetaX C500, 64 GiB |
| MACA | 3.5.3.20 |
| PyTorch | `2.8.0+metax3.5.3.9` |
| vLLM worker | 0.17.0 |
| Profile MMA points | 4 |
| Profile shape | Qwen3-4B, GQA=4, `kv_heads=8`, `head_dim=128`, KV=128 |

The four recorded operator points are batch 1/2/4/8. Their independent
500-round recheck reports 5.57% to 9.69% lower median latency than the vendor
path, with maximum recorded output difference `2.44e-4`. The evidence is
operator-level only; it does not establish throughput or TTFT improvement.

## Existing evidence that is not comparable to the current 70-shape target

The historical HD=128 sweep has 70 logical shapes:

```text
batch = [1, 2, 4, 8, 16, 32, 64]
KV = [128, 512, 2048, 4096, 8192]
GQ = [4, 8]
splits = [1, 2, 4, 8]
```

However, the historical sweep uses `kv_heads=4` and an older `w2` binary. It
cannot be used as the current Qwen3-4B `kv_heads=8`, `w4` candidate result.
The historical result may be cited as background only.

The latest current-stack C500 split sweep uses `kv_heads=8`, `NWARP=2`,
`GQ=4`, and covers 25 logical shapes. It does not cover GQ=8 and is not the
70-shape target.

## Frozen current target matrix

The exact target manifest is stored at:

```text
docs/results/v16-phase0-hd128-hkv8-matrix70-manifest-20261031.json
```

Manifest SHA-256:

```text
1fedc94e364cf114f2448953620906de20fc487aad1a8a080db3e47d561fb0cc
```

The manifest declares:

```text
logical shapes: 70
split configurations: 280
dtype: FP16
query length: 1
kv_heads: 8
head_dim: 128
page size: 16
GQ: 4, 8
splits: 1, 2, 4, 8
warmup: 20
measurement rounds: 100
minimum profile improvement: 5%
maximum profile error: 1e-3
publish_allowed: false
```

This manifest is a contract for a future C500 run. It is not evidence that the
matrix has been measured.

The CPU-only runner dry-run loaded this exact manifest and produced 70 planned
single-shape commands, zero benchmark cases, and the same manifest and
candidate digests. This verifies command enumeration only; it does not execute
PyTorch, load the candidate `.so`, or create performance evidence.

## Phase 0 evidence status

The external C500 archive contains several diagnostics. They are useful, but
their exact binary and shape scope must remain visible:

| Item | Evidence status | Scope limitation |
| --- | --- | --- |
| Bandwidth probe | Completed | PyTorch clone/sum/fill/copy effective traffic; not an HBM peak claim |
| Component timing | Completed | `NWARP=2`, `kv_heads=8`, GQ=4, B=1/16, S=512/2048, split=8 |
| Compiler resource report | Completed | The retained report is for the `NWARP=2` build, not the final `NWARP=4` candidate |
| Native FP16 conversion search | Completed | C500 SDK exposes `__float2half_rn`; BF16 MMA builtin support is not established |
| Strip-compute comparison | Not found | Requires a dedicated candidate build and same-harness run |
| Current 70-shape sweep | Not run | The manifest is frozen, but no sweep is attached to it |
| Candidate byte-for-byte rebuild | Not verified locally | The C500 archive records a SHA-256; the `.so` is not in this repository |

The component evidence is diagnostically useful. At B=1/S=512, it records
`decode=57.856 us`, `combine=17.664 us`, `total=76.032 us`, versus vendor
`50.688 us`. At B=16/S=2048, it records `decode=802.816 us`,
`combine=40.064 us`, `total=842.752 us`, versus vendor `142.848 us`.
These are `NWARP=2` split=8 measurements and do not describe the final W4
candidate.

The next C500 run therefore does not need to repeat the generic bandwidth probe,
the W2 component probe, or the already completed Phase 1 direction screens. It
needs to close the scope gaps above, starting with strip-compute and a resource
report for the actual W4 candidate.

The existing source-level shared-memory calculation uses `STRIDE=D+16`,
includes the Q staging area in the launch allocation, and for
`D=128`, `NWARP=4`, single-buffer is approximately 41,472 bytes (40.5 KiB).
This is a source-derived estimate, not a compiler resource report.

The retained W2 compiler log prints `0 bytes shared mem` for the decode
specializations because the kernel uses dynamic shared memory. That field
must not be presented as proof that the launch consumes no shared memory.
For W4, the next run must retain the compiler register report, the exact launch
allocation calculation, and a runtime occupancy/resource observation.

The existing 70-shape runner provides:

- randomized, same-process interleaving of the W4 candidate split variants and
  the MetaX vendor path;
- identical inputs, stream, warmup count, timing rounds, and CUDA-event timing;
- raw timing samples, candidate and benchmark SHA-256 values, finite checks,
  and maximum output difference versus vendor;
- resumable execution one logical shape at a time.

It does **not** provide:

- separate W4 decode and combine timings;
- a v1.5 M1 arm in the same randomized timing round;
- strip-compute timing;
- W4 compiler/occupancy data;
- a measured byte-traffic counter.

Those omissions must be closed with separate Phase 0 artifacts. They cannot be
inferred from the total-latency sweep.

## Exact C500 boundary

The next C500 session is required for the following ordered work:

1. run environment preflight and rebuild
   `mxmmadec_w4sbwbnh.so`;
2. record the rebuilt file size and SHA-256 before any benchmark;
3. if the digest differs from
   `09434a00da1d2f7e42d595055a2c01f9b7548a2849cbd43129f5be0b941c47fa`,
   generate a new manifest and new output/work directories instead of
   resuming the old identity;
4. retain the W4 compiler resource log and record dynamic shared memory and
   occupancy/resource limits;
5. run the defined strip-compute diagnostic;
6. run a bounded W4 component comparison that records decode, combine, total,
   vendor, error, and the exact candidate digest;
7. run the frozen 70-shape/280-configuration sweep with the resumable runner;
8. audit the complete sweep before generating any exact-shape profile.

Do not start Phase 1 kernel optimization merely because these diagnostics have
been collected. The Phase 0 report must first show that the measured resource
or memory behavior supports a specific optimization direction.

## Decision boundary

Do not claim `9/70 -> 20/70`, dispatch hit-rate growth, vendor parity, or
end-to-end improvement until the frozen current target matrix is measured with
the current candidate and the same vendor timing harness.

The next C500 run should start with Phase 0 diagnostics. If the diagnostics do
not support an optimization direction, preserve the negative result and stop
that direction rather than forcing a kernel change.
