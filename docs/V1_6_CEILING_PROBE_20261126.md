# MXFlashAttn v1.6.0 C500 Technical Ceiling Probe

Status: **development validation record of the v1.6.0 release line**

Session date: 2026-11-27 00:32:49 - 00:42 (Asia/Shanghai)
Branch: `dev/v1.6.0`
Published stable baseline: v1.5.0 tag / `main` = `1b8b143`
Candidate source commit: `9d5fef6db78862c45422746fa7fff6f69a5911ed`

This report records the outcome of a single C500 session that measured the
**technical ceiling** of the in-house MMA Split-KV decode kernel: for every
logical shape, which variant and which split configuration is the best the
current kernel family can do, and how far that is from the MetaX vendor path.

It does not authorize a v1.6.0 push, tag, PyPI upload, GitHub Release, or any
change to the published v1.5.0 evidence. Every number below is operator level.
No end-to-end vLLM throughput, TTFT or model-level result is claimed.

---

## 0. Session facts

| Item | Value |
| --- | --- |
| Instance | one rented MetaX C500 node; credentials are kept in the local handoff document and are not part of this repository |
| Device | MetaX C500, 1 device, 64 GiB |
| MACA / driver | `3.5.3.20` / `3.5.3.20`, mcoplib `0.4.2`, GIT_COMMIT `e482051` |
| PyTorch | `2.8.0+metax3.5.3.9` |
| vLLM | `0.17.0` with `vllm_metax` |
| Compiler | `/opt/maca/mxgpu_llvm/bin/mxcc` |
| Variants | 5 |
| Logical shapes per variant | 70 |
| Split configurations per variant | 420 (splits 1/2/4/8/16/32) |
| Cases executed | 350 |
| Failures | 0 |
| Sweep wall clock | 483.1 s across 5 sweeps (8.1 min span) |

### Stage gates

| Stage | Check | Result | Source |
| --- | --- | --- | --- |
| T0 preflight | `cuda_available True`, `device_count 1`, `device MetaX C500`, `vllm 0.17.0`, `fa_utils_import ok` | all green | `logs/env.txt` |
| T1 frozen identity | 3 shared objects hashed locally after download | all MATCH | `repo/csrc_native/*.so` |
| T2 byte-level rebuild | W4 and W3 rebuilt from source on the instance | both equal to the frozen digest | `logs/rebuild_check.txt` |
| T3 sweep | 5 variants x 70 shapes | 350/350 ok, 0 failures | `artifacts/v16_ceiling_20261126/*_sweep.json` |
| Fetch verification | 44 files against the remote manifest | 44 OK, 0 missing, 0 mismatch | `SHA256SUMS` |

### T1 frozen binaries

Hashed locally from the downloaded copy, not from the remote console output:

```text
c88999528d652332f9019e00a7db809a3605bb797179b56633fd0331181c4968  mxmmadec_w2sbwbnh.so
6af2d6fb9cfd3e39a8b15162e7ad6e949037edeb05601e39d7c2909af395b736  mxmmadec_w3sbwbnh.so
09434a00da1d2f7e42d595055a2c01f9b7548a2849cbd43129f5be0b941c47fa  mxmmadec_w4sbwbnh.so
```

All three equal the digests frozen in Phase 1. The W4 digest is also the one
recorded in `docs/results/c500-mma-v16-candidate-manifest-2026-10-31.json`.

---

## 1. T2 verdict: mxcc is byte-reproducible

The Phase 1 build-path label was `v1.6.0-dev-aaf3e16-20261031` while the
documented W3 source commit is `9d5fef6db78862c45422746fa7fff6f69a5911ed`.
The two did not agree, which left the reproducibility of the candidate
undecided.

The instance rebuilt both binaries from the current source tree:

```text
W4 build rc=0
W3 build rc=0
09434a00da1d2f7e42d595055a2c01f9b7548a2849cbd43129f5be0b941c47fa  mxmmadec_w4sbwbnh.so
6af2d6fb9cfd3e39a8b15162e7ad6e949037edeb05601e39d7c2909af395b736  mxmmadec_w3sbwbnh.so
w4_rebuild=09434a00da1d2f7e42d595055a2c01f9b7548a2849cbd43129f5be0b941c47fa
w3_rebuild=6af2d6fb9cfd3e39a8b15162e7ad6e949037edeb05601e39d7c2909af395b736
```

**Verdict: mxcc is byte-level reproducible on this stack, and the rebuild
digests equal the frozen digests exactly.**

Therefore the earlier mismatch was a **build-path label inconsistency, not a
reproducibility failure**: the labelled build path and the recorded source
commit referred to the same source. This is the evidence required to close
**release gate 6** (C500 rebuild plus byte-level SHA-256 recheck).

The claim is bound to this stack only: MACA `3.5.3.20`, mxcc `1.0.0`
(`6477545d4d`), the recorded flags in `csrc_native/build_mma_decode.sh`, and
`-DMXFA_NWARP`, `-DMXFA_SINGLE_BUFFER`, `-DMXFA_V_TRANSPOSE`,
`-DMXFA_NATIVE_HALF_CONVERT`, `-DMXFA_WARP_BARRIER`, `-DMXFA_Q_IN_K_BUFFER`,
`-DMXFA_STRIDE_PAD` as used in this session. A different compiler version is
not covered by this result.

---

## 2. Measurement contract

Common to all five variants:

```text
batches       = [1, 2, 4, 8, 16, 32, 64]
KV lengths    = [128, 512, 2048, 4096, 8192]
GQ            = [4, 8]
splits        = [1, 2, 4, 8, 16, 32]
kv_heads      = 8
page_size     = 16
dtype         = FP16
query_len     = 1
warmup        = 20 rounds
measured      = 100 rounds
seed          = 20261130
reference     = vllm_metax flash_attn_with_kvcache
```

Acceptance gates, applied to both the latency ratio and the numerical error:

```text
minimum latency reduction versus vendor : 5%      (ratio <= 0.95)
maximum absolute error versus vendor    : 1e-3
```

Variants measured:

| Variant | head_dim | NWARP | Binary |
| --- | ---: | ---: | --- |
| `w3_hd128` | 128 | 3 | `mxmmadec_w3sbwbnh.so` |
| `w4_hd128` | 128 | 4 | `mxmmadec_w4sbwbnh.so` |
| `w2_hd128` | 128 | 2 | `mxmmadec_w2sbwbnh.so` |
| `w3_hd64` | 64 | 3 | `mxmmadec_w3sbwbnh.so` |
| `w4_hd64` | 64 | 4 | `mxmmadec_w4sbwbnh.so` |

The `ratio` is the candidate median latency divided by the vendor median
latency measured in the same process. `ratio < 1` means the candidate is
faster.

---

## 3. Ceiling result

### 3.1 Each variant on its own

Source: `artifacts/v16_ceiling_20261126/ceiling_report.json`, key `variants`.

| Variant | Passing shapes | Coverage | Best ratio | Max abs error |
| --- | ---: | ---: | ---: | ---: |
| `w3_hd128` | 11/70 | 15.7% | 0.3595 | `2.441406e-04` |
| `w4_hd128` | 12/70 | 17.1% | 0.5521 | `2.441406e-04` |
| `w2_hd128` | 12/70 | 17.1% | 0.5575 | `2.441406e-04` |
| `w3_hd64` | 34/70 | 48.6% | 0.5695 | `2.441406e-04` |
| `w4_hd64` | 34/70 | 48.6% | 0.5294 | `2.441406e-04` |

### 3.2 ORACLE: best variant x best split per shape

The ORACLE is the technical ceiling of the current kernel family. For each
logical shape it takes the best ratio over all five variants and all six split
configurations, then applies the same two gates.

Source: `ceiling_report.json`, key `oracle`.

```text
total_shapes        : 140   (70 shapes x 2 head dimensions)
passing_shapes      : 54
coverage            : 38.6%
best_ratio_overall  : 0.3595
max_abs_err_overall : 2.441406e-04
```

Split by head dimension:

| Head dimension | Passing | Coverage | Winning variants |
| --- | ---: | ---: | --- |
| `head_dim=64` | 37/70 | **52.9%** | `w4_hd64` 20, `w3_hd64` 17 |
| `head_dim=128` | 17/70 | **24.3%** | `w4_hd128` 7, `w2_hd128` 6, `w3_hd128` 4 |
| **total** | **54/140** | **38.6%** | |

**The main finding of this session: `head_dim=64` is the reachable region
(52.9%), `head_dim=128` is not (24.3%).** The kernel is not slower at
`head_dim=128` for an intrinsic reason; the arithmetic intensity of the
attention is halved at `head_dim=64` while the KV bytes read stay the same, so
the same kernel has less work to hide the memory traffic.

### 3.3 Comparison with the Phase 0 baseline

Phase 0 (2026-10-31, `docs/V1_6_PHASE0_BASELINE_AUDIT_20261031.md`) measured a
single variant, W4 at `head_dim=128` with splits `{1,2,4,8}`, and reported a
**two-sweep robust intersection of 9/70 logical shapes (12.9%)** with best
ratio `0.7990` and max error `2.441406e-04`.

Two independent checks were run against that baseline.

**Check A - environment reproduction.** A self-test artifact in this session,
`_selftest_phase0_w4.json`, re-measures the Phase 0 configuration (W4,
`head_dim=128`, splits `{1,2,4,8}`, 70 shapes):

```text
passing_shapes      : 10/70 = 14.3%
best_ratio_overall  : 0.7990314978141826
max_abs_err_overall : 0.000244140625
```

The best ratio is **bit-identical to Phase 0's recorded `0.7990`**. The
environment reproduces the Phase 0 optimum exactly.

**Check B - same-config recomputation.** Tonight's own `w4_hd128` sweep,
restricted to the Phase 0 split set `{1,2,4,8}`:

```text
w3_hd128   11/70   (all 6 splits: 11/70, +0)
w4_hd128   12/70   (all 6 splits: 12/70, +0)
w2_hd128   11/70   (all 6 splits: 12/70, +1)
w3_hd64    30/70   (all 6 splits: 34/70, +4)
w4_hd64    32/70   (all 6 splits: 34/70, +2)
```

`w4_hd128` is 12/70 tonight versus 10/70 in the self-test and 9/70 robust in
Phase 0. That difference is **not** an identity problem:

```text
comparable shapes                     : 70
relative ratio difference (median)   : -2.0%
shapes passing only in the self-test : 0
shapes passing only tonight          : 2
```

Tonight's run is systematically a little faster (median ratio 2% lower) and
**no shape passes only in the self-test**. The 2 extra shapes sit on the 5%
gate boundary, which is exactly the marginal-point behaviour Phase 0 already
documented when a `GQ=8, batch=1, KV=512, split=8` point moved from 5.24% to
3.88% between two sweeps.

**Scope of the comparison.** These three numbers are different measurements and
are not interchangeable:

| Number | Meaning |
| --- | --- |
| 9/70 (12.9%) | Phase 0 official, two-sweep robust intersection, one variant, `head_dim=128` |
| 10/70 (14.3%) | Tonight self-test, single sweep, same configuration, `head_dim=128` |
| 12/70 (17.1%) | Tonight `w4_hd128`, single sweep, same variant, `head_dim=128`, splits `{1,2,4,8}` |
| 17/70 (24.3%) | Tonight ORACLE restricted to `head_dim=128`, three variants |
| 54/140 (38.6%) | Tonight ORACLE over both head dimensions |

On the **same** `head_dim=128` axis, the ceiling is 17/70 against Phase 0's
robust 9/70 - a 1.9x coverage increase, and it comes from the variant
dimension plus the extra split choices, not from a faster kernel.

---

## 4. Crossover boundary

Source: `ceiling_report.json`, key `oracle.per_shape`; tables recomputed from
that record.

### 4.1 ORACLE over all 140 shapes

By KV length:

| KV length | Passing | Total | Rate |
| ---: | ---: | ---: | ---: |
| 128 | 25 | 28 | **89.3%** |
| 512 | 15 | 28 | 53.6% |
| 2048 | 7 | 28 | 25.0% |
| 4096 | 5 | 28 | 17.9% |
| 8192 | 2 | 28 | **7.1%** |

By batch:

| Batch | Passing | Total | Rate |
| ---: | ---: | ---: | ---: |
| 1 | 16 | 20 | 80.0% |
| 2 | 12 | 20 | 60.0% |
| 4 | 8 | 20 | 40.0% |
| 8 | 6 | 20 | 30.0% |
| 16 | 6 | 20 | 30.0% |
| 32 | 4 | 20 | 20.0% |
| 64 | 2 | 20 | 10.0% |

By GQ:

| GQ | Passing | Total | Rate |
| ---: | ---: | ---: | ---: |
| 4 | 27 | 70 | 38.6% |
| 8 | 27 | 70 | 38.6% |

By KV length x GQ:

| KV \ GQ | GQ 4 | GQ 8 |
| ---: | ---: | ---: |
| 128 | 12/14 (86%) | 13/14 (93%) |
| 512 | 7/14 (50%) | 8/14 (57%) |
| 2048 | 4/14 (29%) | 3/14 (21%) |
| 4096 | 3/14 (21%) | 2/14 (14%) |
| 8192 | 1/14 (7%) | 1/14 (7%) |

### 4.2 ORACLE restricted to `head_dim=128`

Comparable to Phase 0, same axis.

| KV length | Passing | Total | Rate | | Batch | Passing | Total | Rate |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 128 | 11 | 14 | 78.6% | | 1 | 6 | 10 | 60.0% |
| 512 | 4 | 14 | 28.6% | | 2 | 4 | 10 | 40.0% |
| 2048 | 1 | 14 | 7.1% | | 4 | 2 | 10 | 20.0% |
| 4096 | 1 | 14 | 7.1% | | 8 | 2 | 10 | 20.0% |
| 8192 | 0 | 14 | 0.0% | | 16 | 2 | 10 | 20.0% |
| | | | | | 32 | 1 | 10 | 10.0% |
| | | | | | 64 | 0 | 10 | 0.0% |

| KV \ GQ | GQ 4 | GQ 8 |
| ---: | ---: | ---: |
| 128 | 5/7 (71%) | 6/7 (86%) |
| 512 | 2/7 (29%) | 2/7 (29%) |
| 2048 | 1/7 (14%) | 0/7 (0%) |
| 4096 | 1/7 (14%) | 0/7 (0%) |
| 8192 | 0/7 (0%) | 0/7 (0%) |

### 4.3 ORACLE restricted to `head_dim=64`

| KV length | Passing | Total | Rate | | Batch | Passing | Total | Rate |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 128 | 14 | 14 | **100.0%** | | 1 | 10 | 10 | 100.0% |
| 512 | 11 | 14 | 78.6% | | 2 | 8 | 10 | 80.0% |
| 2048 | 6 | 14 | 42.9% | | 4 | 6 | 10 | 60.0% |
| 4096 | 4 | 14 | 28.6% | | 8 | 4 | 10 | 40.0% |
| 8192 | 2 | 14 | 14.3% | | 16 | 4 | 10 | 40.0% |
| | | | | | 32 | 3 | 10 | 30.0% |
| | | | | | 64 | 2 | 10 | 20.0% |

| KV \ GQ | GQ 4 | GQ 8 |
| ---: | ---: | ---: |
| 128 | 7/7 (100%) | 7/7 (100%) |
| 512 | 5/7 (71%) | 6/7 (86%) |
| 2048 | 3/7 (43%) | 3/7 (43%) |
| 4096 | 2/7 (29%) | 2/7 (29%) |
| 8192 | 1/7 (14%) | 1/7 (14%) |

### 4.4 Reading of the boundary

The reachable region is bounded by **KV length first, batch second**. GQA
grouping is nearly irrelevant: GQ 4 and GQ 8 pass at the same rate at every
KV length on the `head_dim=128` axis and within one shape on the
`head_dim=64` axis.

This is the direct input for a dispatch heuristic: the current kernel family
is competitive only in the short-KV, small-batch corner, and the two axes are
strongly ordered - KV 128 is 89.3% reachable overall while KV 8192 is 7.1%.

### 4.5 Per-variant breakdown

The ORACLE tables above answer "what is the ceiling". The tables below answer
"which variant wins where", which is the direct input for a per-shape dispatch
heuristic. Cell format is passing/total shapes.

By KV length:

| KV length | `w3_hd128` | `w4_hd128` | `w2_hd128` | `w3_hd64` | `w4_hd64` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 10/14 | 9/14 | 7/14 | **14/14** | **14/14** |
| 512 | 1/14 | 2/14 | 4/14 | 8/14 | **10/14** |
| 2048 | 0/14 | 1/14 | 0/14 | 6/14 | 4/14 |
| 4096 | 0/14 | 0/14 | 1/14 | 4/14 | 4/14 |
| 8192 | 0/14 | 0/14 | 0/14 | 2/14 | 2/14 |

By batch:

| Batch | `w3_hd128` | `w4_hd128` | `w2_hd128` | `w3_hd64` | `w4_hd64` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2/10 | **5/10** | **5/10** | **10/10** | **10/10** |
| 2 | 3/10 | 2/10 | 3/10 | 8/10 | 8/10 |
| 4 | 2/10 | 2/10 | 0/10 | 6/10 | 4/10 |
| 8 | 2/10 | 2/10 | 2/10 | 3/10 | 4/10 |
| 16 | 2/10 | 0/10 | 2/10 | 2/10 | 4/10 |
| 32 | 0/10 | 1/10 | 0/10 | 3/10 | 2/10 |
| 64 | 0/10 | 0/10 | 0/10 | 2/10 | 2/10 |

By GQ:

| GQ | `w3_hd128` | `w4_hd128` | `w2_hd128` | `w3_hd64` | `w4_hd64` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 6/35 | 6/35 | 7/35 | 16/35 | 17/35 |
| 8 | 5/35 | 6/35 | 5/35 | 18/35 | 17/35 |

Three observations that a dispatch heuristic has to respect:

1. **`head_dim=64` at KV 128 is 14/14 for both warp counts.** This is the only
   fully covered region in the whole matrix.
2. **`batch >= 32` is a hard wall for `head_dim=128`.** All five variants
   collapse to at most 1/10 there, while `head_dim=64` still holds 2-3/10.
   Note that this is the **opposite** of the end-to-end direction, where large
   batch decode is the workload that matters most. Operator-level coverage and
   end-to-end value therefore do not move together.
3. **The winning warp count is not stable.** `w4` leads at KV 512 and at batch
   1, `w3` leads at KV 2048 and 4096, and GQ 8 favours `w3` at `head_dim=64`
   while GQ 4 favours `w4`. A single-variant policy leaves coverage on the
   table.

---

## 5. Best-split histogram

Source: `ceiling_report.json`, key `oracle.split_histogram_on_passing_shapes`
for the passing subset; the full-shape counts were recomputed from
`oracle.per_shape`.

### Passing shapes only (54)

```text
split 1  : 28
split 4  :  6
split 8  : 11
split 16 :  5
split 32 :  4
```

### All 140 shapes, oracle winner

| Scope | split 1 | 2 | 4 | 8 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ORACLE all | 46 | 8 | 28 | 35 | 16 | 7 |
| ORACLE hd128 | 20 | 6 | 12 | 19 | 10 | 3 |
| ORACLE hd64 | 26 | 2 | 16 | 16 | 6 | 4 |

Per variant, over all 70 shapes:

| Variant | 1 | 2 | 4 | 8 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `w3_hd128` | 15 | 10 | 14 | 16 | 12 | 3 |
| `w4_hd128` | 26 | 10 | 12 | 17 | 5 | 0 |
| `w2_hd128` | 13 | 10 | 14 | 15 | 13 | 5 |
| `w3_hd64` | 22 | 4 | 17 | 15 | 6 | 6 |
| `w4_hd64` | 23 | 6 | 17 | 17 | 7 | 0 |

### Sensitivity of the ceiling to the allowed split set

| Allowed splits | ORACLE |
| --- | ---: |
| `{1,2,4,8}` (Phase 0 set) | 51/140 = 36.4% |
| `{1,2,4,8,16}` | **54/140 = 38.6%** |
| `{1,2,4,8,16,32}` | 54/140 = 38.6% |

Only **3 shapes** are reachable with `split >= 16`, and `split = 32` adds
nothing beyond `split = 16`. The practical split set for a dispatch profile is
therefore `{1,2,4,8,16}`.

`split = 2` never wins among the **passing** shapes (0 of 54), but it is still
the best choice for 8 of the 140 shapes overall. "Skip split=2" is therefore a
statement about the reachable region, not a global rule.

The best split moves with KV length: `split=1` dominates at KV 128, `split=4`
at KV 512, and `split=8` to `32` at KV 2048 and above. This is the concrete
reason the Phase 0 heuristic needed per-shape calibration rather than a single
rule.

---

## 6. Over-split penalty

Source: `ceiling_report.json`, key `oversplit`. A configuration is "over-split"
when its split count exceeds the page count of the shape (page size 16).

```text
compared_shapes        : 70
over_split_worse_count : 70
over_split_worse_rate  : 100.0%
```

The ratio of the best over-split configuration to the best eligible
configuration, over the 12 recorded samples:

```text
min 1.218   p50 2.248   max 4.613
```

Sample rows:

| Variant | Shape | Pages | Best eligible ratio | Best over-split ratio | Over is worse |
| --- | --- | ---: | ---: | ---: | --- |
| `w3_hd128` | `b1_kv128_gq4_hd128` | 8 | 0.7660 | 0.9362 | yes |
| `w3_hd128` | `b2_kv128_gq4_hd128` | 8 | 0.8155 | 0.9951 | yes |
| `w3_hd128` | `b4_kv128_gq4_hd128` | 8 | 0.9160 | 1.4908 | yes |
| `w3_hd128` | `b8_kv128_gq4_hd128` | 8 | 0.3595 | 0.8079 | yes |
| `w3_hd128` | `b16_kv128_gq4_hd128` | 8 | 0.8347 | 2.7903 | yes |
| `w3_hd128` | `b32_kv128_gq4_hd128` | 8 | 1.1821 | 4.3179 | yes |
| `w3_hd128` | `b64_kv128_gq4_hd128` | 8 | 1.3306 | 6.1388 | yes |

**In every one of the 70 compared shapes, splitting beyond the page count is
strictly slower than the best eligible split.** In the recorded samples the
penalty is between 1.22x and 4.61x, and it grows with batch size, reaching
6.14x at batch 64. A dispatch heuristic that does not clamp the split count to
the page count will produce severe regressions, not mild ones.

---

## 7. Numerical correctness

```text
max_abs_err, all five variants : 2.441406e-04
max_abs_err, ORACLE over 140   : 2.441406e-04
gate                            : 1e-3
```

The maximum absolute difference against the vendor output is identical across
all five variants and equals exactly `2^-12`. This is the FP16 representation
granularity at this magnitude, consistent with the Phase 0 and Phase 1
measurements, and it is two orders of magnitude below the acceptance gate.

The sweep produced 350 cases with 0 failures, 0 non-`ok` statuses and 0
non-finite values in either the raw sweep records or the aggregated report.

---

## 8. ORACLE best-ratio distribution

Over all 140 shapes:

```text
min  0.3595
p25  0.8053
p50  1.2199
p75  1.9435
max  2.5205
```

The median ratio is above 1, meaning **more than half of the reachable shape
space is still slower than the vendor path** even when the best variant and
the best split are chosen for it. The ceiling is not a general parity result.

---

## 9. What this session does and does not establish

Established:

- The technical ceiling of the current in-house MMA Split-KV kernel family is
  **54/140 = 38.6%** of the frozen shape matrix, against a Phase 0
  single-variant baseline of 9/70.
- `head_dim=64` is the reachable region (52.9%); `head_dim=128` is not
  (24.3%).
- The reachable region is bounded by KV length first and batch second; GQA
  grouping is nearly irrelevant.
- The optimal split count tracks KV length and must be clamped to the page
  count; over-splitting is worse in 70/70 shapes.
- `mxcc` is byte-level reproducible on this stack, and the rebuild digests
  equal the frozen digests. **Release gate 6 is closed by this evidence.**
- The environment reproduces the Phase 0 optimum bit-for-bit
  (`best_ratio = 0.7990314978141826`), so the numbers are comparable with
  Phase 0.

Not established:

- No general parity with the MetaX vendor path. The ORACLE median ratio is
  1.22, i.e. slower than vendor at the median shape.
- No end-to-end vLLM throughput, TTFT or latency claim. This is operator level
  only.
- No model-level quality or performance claim.
- The ORACLE is a **ceiling, not a dispatch policy**. It picks the best
  variant and split per shape with hindsight, which no runtime can do without
  a calibrated profile.
- `head_dim=64` results are new: Phase 0 only measured `head_dim=128`. They
  have not been independently rechecked by a second sweep.
- Nothing here is in dispatch. No runtime behaviour changed in this session.

---

## 10. Recommended next steps, in order

1. **Recheck the `head_dim=64` region independently.** It is the entire
   ceiling story, and it rests on a single sweep. A second sweep over
   `w3_hd64` and `w4_hd64` with a different seed is the single highest-value
   follow-up. Only the two-run intersection may enter a profile.
2. **Derive the dispatch heuristic from the crossover tables in section 4.**
   KV length is the primary axis, batch the secondary, split count is a
   function of KV length clamped to the page count.
3. **Decide whether `head_dim=64` is reachable at all in production.** It
   requires a vLLM/model path that actually produces `head_dim=64` decode
   shapes. If no target model does, the ceiling is not commercially relevant
   and that must be stated plainly rather than implied.
4. **Keep the `head_dim=128` profile at the Phase 0 intersection.** The extra
   2 shapes that pass only in a single sweep are marginal points and must not
   be promoted on one sweep.
5. **Do not touch the kernel on the strength of this session.** The variant
   ranking is `w4_hd64` 34/70, `w3_hd64` 34/70, `w4_hd128` 12/70,
   `w2_hd128` 12/70, `w3_hd128` 11/70 - a narrow spread, and Phase 1 already
   showed that layout and warp-count changes in this family mostly do not help.

---

## 11. Evidence index

All paths are relative to the repository root. The `artifacts/` tree is
git-ignored and stays local; the JSON files under `docs/results/` are the
sanitized copies intended for a future release.

| Artifact | Path |
| --- | --- |
| Aggregated ceiling report | `artifacts/v16_ceiling_20261126/ceiling_report.json` |
| Phase 0 self-test | `artifacts/v16_ceiling_20261126/_selftest_phase0_w4.json` |
| Per-variant manifests | `artifacts/v16_ceiling_20261126/{w2,w3,w4}_hd{64,128}_manifest.json` |
| Per-variant raw sweeps | `artifacts/v16_ceiling_20261126/artifacts/v16_ceiling_20261126/*_sweep.json` |
| Per-shape case records | `artifacts/v16_ceiling_20261126/artifacts/v16_ceiling_20261126/*_cases/gq{4,8}.json` |
| Preflight environment | `artifacts/v16_ceiling_20261126/logs/env.txt` |
| Byte-level rebuild log | `artifacts/v16_ceiling_20261126/logs/rebuild_check.txt` |
| Sweep driver logs | `artifacts/v16_ceiling_20261126/logs/*_sweep.log` |
| Frozen binaries | `artifacts/v16_ceiling_20261126/repo/csrc_native/*.so` |
| Remote file manifest | `artifacts/v16_ceiling_20261126/SHA256SUMS` |
| Manifest index | `artifacts/v16_ceiling_20261126/manifest_index.json` |
| Session tooling | `scripts/deploy_v16_ceiling_session.py`, `scripts/run_v16_ceiling_session.sh`, `scripts/fetch_v16_ceiling_session.py`, `scripts/analyze_v16_ceiling.py` |
| Phase 0 baseline (comparison) | `docs/V1_6_PHASE0_BASELINE_AUDIT_20261031.md`, `docs/results/v16-phase0-three-way-audit-20261101.json` |
| Phase 1 layout and warp audit (context) | `docs/V1_6_PHASE1_LAYOUT_WARP_AUDIT_20261101.md` |
