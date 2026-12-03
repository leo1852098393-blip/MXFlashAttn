# C500 decode ceiling — the staging path was the ceiling

**Date:** 2026-11-27
**Scope:** paged decode, operator level (not end to end), b64 / s8192 / gq8 / hd128 /
page16, MetaX C500 (104 PEU), fp16 KV.
**Status:** local research record.  Nothing in this file is released; the v1.6.0
line stays unpublished.

---

## 1. Headline

The decode ceiling was recalibrated twice in one session, and the second
recalibration moved the number by 60 %:

| what | before | after |
| --- | --- | --- |
| our champion, paged decode, operator level | 857 GB/s | **1433 GB/s** |
| gap to the vendor FA2 | 1.60x | **1.001x** |

The reason was not the memory system, not the tensor core and not the shared
memory.  It was a **per-element branch in the staging loop**, and after that
the **split merge**.

Two numbers travel with every measurement in this file, and they must not be
mixed.  The **operator level** is the decode kernel and the split merge, which
is what the library actually does.  The **harness level** additionally pays
for the benchmark's own `output.float().clone()`, about 68 us, 4.3 % of the
arm, paid by every arm that is checked for quality - including the vendor's.
On the harness level the same two arms read 1367.9 GB/s and 1373.3 GB/s
(1.004x).  Section 4.2 separates the two.

The single shape above is the shape where the two implementations are
closest.  Over the 140 shapes of the dispatch sweep the self written kernel
wins **136** and loses **4**, with a **median improvement of 19.3 %** and a
best case of **50.6 %**; 124 shapes clear the 5 % routing gate and those are
exactly the shapes the profile sends to the MMA backend (section 4.3).

---

## 2. What the previous session had measured, and what it had missed

The v9 champion (857 GB/s) was built on four ablations:

* the MMA work accounts for ~18 % of the kernel time,
* the shared-memory staging path accounts for the rest,
* the paged access pattern alone can reach 1595 GB/s,
* occupancy does not matter (6 warps/PEU reach the same bandwidth as 24).

All four were correct **for the kernel as it was written**, and together they
said "the staging path is the limit".  The missing step was to ask whether the
staging path could be written differently.  It could, and it was.

### 2.1 The staged-path probe (`csrc_native/probe_stage.cpp`)

A diagnostic that uses the decode kernel's own addressing - paged KV, block
table, 16-byte staging loads, the same lane-to-element mapping, the same
shared tile, the same barriers - and switches its stages on and off.  Each
mode is one measurement:

| mode | what it does | GB/s (split 4, nwarp 1) |
| --- | --- | --- |
| 0 | load into registers, consume | 1520.8 |
| 1 | + store the tile into shared memory | 1509.7 |
| 2 | + barrier + read the tile back | 1493.5 |
| 3 | the kernel's pipeline (next tile loaded before the current tile is read) | 1502.0 |
| 4 | + the kernel's real fragment reads | 1366.3 |
| 5 | + the PV products | 1509.2 |
| 6 | + the full arithmetic (QK products that cannot be hoisted, softmax) | 1509.6 |
| 7 | + the kernel's own staging function verbatim | 1509.6 |

**Reading:** the staging path costs 2 % (mode 0 -> mode 2), the fragment reads
cost 9 % (mode 3 -> mode 4), the arithmetic is free (mode 4 -> mode 6).  A
kernel with the same addressing and the same pipeline therefore has a ceiling
of ~1500 GB/s, while the champion measured 857.

### 2.2 The NWARP=1 ablation ladder (`docs/results/ab_round11_ladder.json`)

| build | GB/s (split 8) | what it removes |
| --- | --- | --- |
| v9 full | 856.3 | - |
| strip diagnostic | 902.6 | every MMA and the softmax |
| no QK products | 902.5 | the eight QK MMAs |
| no PV products | 902.8 | the eight PV MMAs |
| QK accumulator chain | 843.8 | the independent QK accumulators |
| no fragment hoist | 859.3 | the fragment hoist |
| Q fragment re-read per tile | 730.1 | the register-resident Q fragments |

**Reading:** the arithmetic is worth ~5 %, and the staging path carries the
other 40 % - while the probe does the same staging path at 1500 GB/s.

### 2.3 What was ruled out

| hypothesis | measurement | verdict |
| --- | --- | --- |
| the split-combine kernel is slow | 23-93 us, 1-4 % of the arm | ruled out |
| the per-element block-table lookup | scalar page table: 848 vs 857 GB/s | ruled out |
| the kernel is latency-bound in the MMA | strip diagnostic: 903 vs 857 | ruled out |
| the register pressure of the Q fragments | re-read per tile: 730 GB/s | ruled out (worse) |
| the shared memory round trip | probe mode 0 -> 2: -2 % | ruled out |

---

## 3. The bottleneck: a branch in the staging loop

The frozen staging helper guarded every staged element with the sequence
length and wrote an init value into the staging registers first:

```c
const int key = k0 + row;
kreg[j] = init;
vreg[j] = init;
if (key < seq_len) {          /* <-- per element, per tile */
  ... resolve the page, compute the address ...
  kreg[j] = *(const LD *)(kbase + off);
  vreg[j] = *(const LD *)(vbase + off);
}
```

`key` depends on the lane, so the guard is not uniform across the warp: the
compiler has to predicate the eight loads of a tile or branch around them.
In a kernel with this much live state around the staging path, that turns the
eight independent loads of a tile into a conditional block, and the tile's
loads lose the memory-level parallelism that the probe's unconditional loads
keep.

The fix (`MXFA_V10_NOPRED`, `csrc_native/mma_decode_kernel_v9.cpp`) replaces
the guard with an unconditional load:

```c
/* dense layout: clamp the key to the last valid key */
const int keyc = (key < seq_len) ? key : (seq_len - 1);
off = (size_t)keyc * Hkv * D + (size_t)col;

/* paged layout: address the cache with the two page ids of the tile */
int slot = rem + row;
int blk = blk0;
if (slot >= page_size) { slot -= page_size; blk = blk1; }
off = ((size_t)blk * page_size + slot) * Hkv * D + (size_t)col;
```

**Why the result cannot change:** the keys whose value changes are exactly the
ones the softmax masks out (`key < seq_len ? score : -3e38f`), their
probability is exactly zero, and the value that is loaded is finite, so their
contribution to the PV product is `0 * finite = 0`.  The address stays inside
the KV cache: the page ids of the tile are already in registers, and the tile
never crosses more than two pages - so the path needs a page size of at least
16 keys, and the binding rejects smaller pages instead of returning a wrong
result.

| build | GB/s (split 4) | GB/s (split 8) |
| --- | --- | --- |
| v9 (branch-guarded staging) | 855.9 | 856.3 |
| **v9 + `MXFA_V10_NOPRED=1`** | **1332.1** | 1330.7 |
| v9 + NOPRED + scalar page table | 1332.7 | 1330.6 |
| **v9 + NOPRED + `MXFA_V12_VFRAG_EARLY=1`** | **1358.8** | 1339.2 |
| MetaX FA2 (`flash_attn_with_kvcache`) | 1346.1 | 1374.0 |

**+58.8 %** over the old champion, and the quality check is unchanged
(`err = 3.05e-05`, the same value the reference arm reports).

`MXFA_V12_VFRAG_EARLY` is the last two per cent: the V fragments do not depend
on the softmax, but the frozen code read them after it, so their shared-memory
latency sat on the critical path between the QK and the PV products.  Reading
them at the top of the tile lets the loads overlap the QK products and the
softmax.

### 3.1 The split curve of the new champion

21 rounds, b64 / s8192 / gq8 / hd128 / page16
(`docs/results/ab_round17_final.json`):

| splits | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **v9 + NOPRED + VFRAG_EARLY, NWARP=1** | 1141.2 | 1249.6 | 1207.1 | **1358.8** | 1328.7 | 1339.2 | 1320.8 | 1306.9 |
| MetaX FA2 | 1155.8 | 1157.5 | - | 1346.1 | - | **1374.0** | - | 1331.4 |
| v9 + NOPRED, NWARP=2 | 1236.5 | 1234.1 | - | 1277.9 | - | 1238.4 | - | 1134.7 |
| v9 + NOPRED, NWARP=3 | 1214.8 | 1251.0 | - | 1230.6 | - | 1155.3 | - | 1004.4 |
| v9 + NOPRED, NWARP=4 | 1022.5 | 986.4 | - | 935.2 | - | 851.9 | - | 716.7 |

The champion is **NWARP=1 with splits 4-8**, and at split 4 it is faster than
the vendor (1358.8 vs 1346.1 GB/s).

---

## 4. The ceiling, recalibrated

| layer | GB/s | what it is |
| --- | --- | --- |
| hardware read peak | 1611 | the streaming peak of the C500 |
| same addressing, no shared memory, no MMA | 1521 | probe mode 0 |
| same addressing + staging + barrier + fragment reads | 1366 | probe mode 4 |
| **our champion, operator level** | **1433** | v9 + NOPRED + VFRAG_EARLY + warp-per-group merge, split 12 |
| **our champion, with the harness copy** | **1368** | the copy costs 4.3 % of the arm |
| MetaX FA2 decode, operator level | 1432 | `flash_attn_with_kvcache`, split 8 |
| MetaX FA2 decode, with the harness copy | 1373 | the copy costs the same 4.3 % |

The gap to the vendor is 1.001x at the operator level.  The champion is now
above the probe's fragment-read layer, because the probe never included the
split merge and the merge is now four times cheaper than it was.

## 4.1 Where the remaining time goes

The probe measured the ceiling in a separate, simplified kernel.  Removing the
fragment reads and the arithmetic from the champion itself locates the time in
the real kernel (21 rounds, split 4, all arms without the merge):

| build | GB/s | what it costs |
| --- | --- | --- |
| champion with the merge and with the harness copy | 1363.3 | - |
| champion with the merge, operator only | 1428.5 | the harness copy is 4.3 % |
| champion without the merge | 1451.9 | the merge is 1.6 % |
| V fragment read replaced by a constant | 1501.1 | the V fragment reads are 3.3 % |
| K fragment read replaced by a constant | 1485.7 | the K fragment reads are 2.3 % |
| no MMA and no softmax | 1586.0 | the arithmetic is 9.2 % |

Two things follow.  The transposed V layout - the last open idea for the
fragment reads - can win at most 3.3 %, and a register-shuffle transpose
would have to pay for its shuffles out of that, so the route is closed by
measurement.  And the split merge, at 6.5 %, was the only block big enough to
matter: it moved a few megabytes at 100 GB/s while the decode kernel reads
1360 GB/s, because every output element recomputed the split weights on its
own.  Giving every group one warp and computing the weights once took the
merge from 6.5 % to 3.5 % of the arm and the champion from 1360 to 1368 GB/s.

**Correction (section 4.2).**  The 6.5 % above is not the merge.  It was the
merge *and* the harness's own `output.float().clone()`, which had never been
separated: the merge is **1.6 %** of the arm (24 us at split 4, 42 us at split
12) and the copy is **4.3 %** (about 68 us), paid by every arm that is checked
for quality.  The one-warp merge is what took the merge from 6.5 % to 1.6 %;
the remaining difference to the earlier numbers is the copy, which is not part
of the operator.

Measured on its own, the new merge is 18.6 us at split 1 and 43.3 us at split
16 (`docs/results/split_parts_v3.json`), which is 1.0 % to 2.9 % of the arm.
The interleaved harness measures more, because the merge runs right after a
decode that filled the L2 with dirty scratch lines; the difference between the
two numbers is the price of the interleaving, not of the kernel.

| split | decode alone | merge | together |
| --- | --- | --- | --- |
| 1 | 1190.8 GB/s | 18.6 us | 1178.5 GB/s |
| 4 | 1452.4 GB/s | 23.9 us | 1428.5 GB/s |
| 12 | 1473.2 GB/s | 41.8 us | 1432.6 GB/s |

## 4.1.1 After the instance restart

The C500 instance was restarted after the measurements above.  The volume is
persistent, so nothing was lost: the champion binary is still
`47f532888dd538c7dbf067c8dcddb3053f0c9ce3e5f202a1ca55a62b6a1196a4`, the
artifacts are in place, and the runtime check still passes in all three
states - the champion with the profile selects the MMA backend and reports
errors of at most 2.44e-04 with finite outputs, a build whose digest does not
match is refused with `profile_so_sha256_mismatch`, and a missing profile is
refused with `profile_unavailable` (`docs/results/runtime_profile_check.json`).

The performance was measured again on the restarted instance
(`docs/results/ab_round27_after_restart.json`):

| arm | operator only | before the restart |
| --- | --- | --- |
| champion, split 12 | 1364.6 GB/s | 1368.9 GB/s |
| vendor FA2, split 8 | 1371.7 GB/s | 1374.4 GB/s |

Both arms are 0.2 % to 0.3 % lower, which is the run to run spread of the
machine, and the ratio between them is unchanged at 1.005x.

## 4.2 The merge is a launch cost, and it cannot be fused

Two attacks on the split merge were implemented and measured.  Both were
rejected, and together they close the direction.

**What the merge really costs.**  The interleaved harness times
`output.float().clone()` inside the timed region of every arm that is checked
for quality, and the arms that skip the merge also skip that copy, so the
difference between the two arms was the merge *and* the copy - and the two
had never been separated.  Two new benches separate them
(`csrc_native/bench_launch_gap.py`, `csrc_native/bench_merge_insitu.py`,
evidence in `docs/results/launch_gap.json` and
`docs/results/merge_insitu.json`):

| split | decode | second launch | merge, total | merge, work |
| --- | --- | --- | --- | --- |
| 4 | 1480.0 us | 3.1 us | 23.9 us | 20.8 us |
| 8 | 1478.3 us | 3.8 us | 31.0 us | 27.1 us |
| 12 | 1457.6 us | 4.1 us | 41.7 us | 37.6 us |

The merge is **1.6 % of the arm** and a second kernel launch costs **3 to
4 us**.  The rest of the 6.5 % that the earlier sessions charged to the merge
was the harness's own copy: **about 68 us, 4.3 % of the arm**, paid by every
arm that is checked for quality.  With the copy out of the timed region the
operator numbers are:

| arm | with the harness copy | operator only |
| --- | --- | --- |
| vendor FA2, split 8 | 1373.3 GB/s | 1431.9 GB/s |
| **champion, split 12** | 1367.9 GB/s | **1432.9 GB/s** |

**The merge does not wait for the partials.**  `MXFA_COMBINE_V4` reads the
split partials in chunks of sixteen instead of one load per iteration.  The
merged value is bit for bit the old value (524288 elements, maximum difference
0.0) and the arm is unchanged: 1359.6 GB/s at split 12 against 1368.2 GB/s for
the champion (`docs/results/ab_round24_mergechunk.json`).  So the merge is not
read-latency bound, and the load-latency direction is closed.

**The merge cannot be folded into the decode kernel.**  All splits of a group
already run in one launch, because the split index is the z dimension of the
grid, so the CTA that arrives last could merge the group itself.  The fused
build does that with an arrival counter in the unused third field of the
log-sum-exp slot of split 0, a release fence before the counter and an acquire
fence after it.  The result is correct - the error against the vendor stays at
3.05e-05 - and it is much slower:

| split | champion | fused merge | change |
| --- | --- | --- | --- |
| 4 | 1366.7 | 1249.4 | -8.6 % |
| 8 | 1364.3 | 1158.8 | -15.0 % |
| 12 | 1368.4 | 1085.8 | -20.6 % |
| 16 | 1340.9 | 1019.7 | -23.9 % |

The compiler resource report rules out spilling: 210 MTregisters against the
champion's 212, a zero byte stack frame, the same static maximum of 8 warps per
PEU.  Two diagnostic builds of the same branch (`MXFA_FUSED_MERGE_PROBE`,
`MXFA_FUSED_MERGE_NOMEMSET`) split the cost in two.  At split 12 the arrival
protocol alone - the fences, the counter, the broadcast and the clearing of
the counters - costs **276 us**, the clearing **22 us** of that, and the merge
work inside the kernel **124 us** more:

| build | split 12 | against the champion |
| --- | --- | --- |
| champion | 1568.5 us | - |
| fused, probe without the merge work | 1844.8 us | +276 us |
| fused, probe without the counter clearing | 1822.8 us | +254 us |
| fused, complete | 1978.5 us | +410 us |

The separate merge kernel does the same work in **42 us**, so the arrival
protocol alone costs more than the whole merge it replaces, and the merge
work inside the kernel costs three times what the separate kernel spends on
it.  The reason for the second number is the parallelism: the separate kernel
gives one 64-lane warp to every group - 4096 warps for this shape - while the
fused version gives the merge of eight groups to the single last CTA of each
(batch, kv head): 512 CTAs, 32768 threads, and 192 partials per lane.
(`docs/results/ab_round28_fusedprobe.json`,
`docs/results/ab_round29_fusedprobe_nomemset.json`.)

What is left of the merge is its launch, the ramp of the second grid and its
tail - none of which the kernel itself can remove.

---

## 4.3 The head to head over every swept shape

The comparison above is one shape, and it is the shape where the two
implementations are closest.  The interleaved sweep that the dispatch profile
is built from holds the timing samples of the candidate at every split count
and of the vendor, measured in the same process against the same tensors, for
140 logical shapes.  `scripts/summarize_head_to_head.py` turns that sweep into
the head to head table (`docs/results/head_to_head_v6.json`):

| | |
| --- | --- |
| shapes | 140 (70 at head_dim 128, 70 at head_dim 64) |
| candidate wins | **136** |
| candidate loses | 4 |
| shapes at or above the 5 % routing gate | **124** - exactly the shapes the profile routes to the MMA backend |
| median improvement | **+19.27 %** |
| mean improvement | +21.40 % |
| best improvement | +50.59 % (`b64_kv128_gq4_d128`, split 1) |
| worst | -2.45 % (`b32_kv2048_gq8_d128`, split 8) |
| maximum absolute error against the vendor | 2.44e-04 |
| shapes outside the error gate | 0 |
| non finite outputs | none |

| improvement band | shapes |
| --- | --- |
| >= 20 % | 68 |
| 10 % to 20 % | 40 |
| 5 % to 10 % | 16 |
| 0 % to 5 % | 12 |
| loss | 4 |

Broken down by the two axes the routing depends on:

| band | shapes | wins | median | mean | best | worst | over the 5 % gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gq = 4 | 70 | **70** | +20.55 % | +24.09 % | +50.59 % | +2.32 % | 68 |
| gq = 8 | 70 | 66 | +16.04 % | +18.72 % | +45.45 % | -2.45 % | 56 |
| head_dim 64 | 70 | **70** | +24.86 % | +25.99 % | +50.21 % | +7.73 % | **70** |
| head_dim 128 | 70 | 66 | +15.72 % | +16.82 % | +50.59 % | -2.45 % | 54 |

Every shape at head_dim 64 is won, and the worst of them still wins by 7.7 %.
At head_dim 128 the four losses are all at gq = 8 with a batch of 8 or more
and a KV of 2048 keys or more - the regime where the vendor's own split-KV
path is already at the bandwidth limit and there is nothing left to win.

The single shape that the ceiling session used for the whole story,
`b64_kv8192_gq8_d128`, is one of the twelve shapes inside the 0 % to 5 % band:
at 8192 keys and a batch of 64 the vendor's own split-KV path is already at
the bandwidth limit, so there is nothing left to win there.  The shapes where
the self written kernel wins are the ones with a short KV or a small batch,
where the vendor's fixed overhead dominates.

The sweep was measured against the champion digest
`47f532888dd538c7dbf067c8dcddb3053f0c9ce3e5f202a1ca55a62b6a1196a4`, so this
table is anchored to the same binary the dispatch profile is bound to.

## 4.4 The occupancy curve, and the last open route

The champion keeps 7 CTAs per PEU: the staging tiles take 9216 bytes of the
64 KiB shared budget, and the register file would allow 9.  The obvious
question is whether the shared footprint is the ceiling - a smaller footprint
buys more resident warps, and a resident warp is a warp that can hide the
latency of the fragment reads.

The question is answered by a throttle that changes nothing else.
`csrc_native/mma_decode_kernel_v16.cpp` is the champion source plus one
switch, `MXFA_SMEM_PAD_BYTES`, which adds unused dynamic shared memory to
the launch: the addresses, the staging, the fragments, the MMA and the
numerical order are the champion's, the output is the champion's output, and
the only variable is the number of resident CTAs
(`docs/results/ab_round31_occupancy.json`):

| resident CTAs per PEU | shared bytes | GB/s (operator, split 12) | against the champion |
| --- | --- | --- | --- |
| **7 (the champion)** | 9216 | **1433.0** | - |
| 5 | 12288 | 1297.9 | **-9.4 %** |
| 4 | 16384 | 1154.3 | **-19.4 %** |

The curve is flat above seven and falls off a cliff below it: seven resident
warps already saturate the memory system, and a missing warp costs about
4.7 %.  The shared-memory footprint is therefore **not** what the kernel is
short of.

That closes the last open direction of this file.  The register-level
transpose of V - the only untested route left for the fragment reads - was
worth trying precisely because it would take the V tile out of shared memory
and give the kernel more resident warps.  It would not: the warps are not
what the kernel is short of.  And it could not have paid for itself anyway.
The MMA wants four keys at one dimension, the cache holds one key with many
dimensions, and the staging register holds eight dimensions of one key, so a
transpose has to move a single half out of a register that holds eight of
them; the word index of that half depends on the lane, and every way of
fixing that costs more instructions than the 32 narrow loads it would
replace.

### 4.4.1 The eight-CTA configuration exists and does not pay

The only way to eight CTAs is a row stride of exactly 128, and that stride
puts the sixteen rows of the K fragment read on one bank: measured, it is
23.7 % slower than the champion.  The conflict is removable without changing
the footprint.  The element (row, col) can be stored at the column
`col ^ (8 * (row & 15))`, a permutation that only touches the bits above
the two that a four-half group needs, so the 16-byte staging stores, the
8-byte K fragment reads and the 2-byte V fragment reads all stay aligned
(`MXFA_SWIZZLE`, v16).  The swizzled build is correct - the error against
the vendor stays at 3.05e-05 - and it does remove the conflict
(`docs/results/ab_round35_swizzle.json`):

| build | CTAs per PEU | split 4 | split 8 | split 12 |
| --- | --- | --- | --- | --- |
| the champion, stride 144 | 7 | 1428.9 | 1424.2 | **1432.8** |
| swizzled, stride 128 | 8 | 1395.1 | **1437.6** | 1426.9 |
| unswizzled, stride 128 | 8 | 1085.5 | 1097.4 | 1093.5 |

The swizzle turns a 23.7 % loss into a 0.4 % loss at the champion's own
split count and into a 0.95 % win at split 8.  The extra resident warp is
worth about one per cent, and the swizzled layout pays for it: the padding
of the stride and the seventh CTA are the same decision, and the champion
already holds the better side of it.

**This is the last measurable lever of the decode kernel, and it is closed.**

## 4.5 Where the last 9.7 % goes

Three probes decompose the gap between the champion (1433.3 GB/s, operator
level, split 12) and the arithmetic-free bound of section 4.1 (1586.0 GB/s).
Every probe is a v16 build that changes one thing and is wrong by
construction; what is left is the cost of the thing that was removed
(`docs/results/ab_round34_probes.json`):

| build | GB/s (operator, split 12) | what the probe removes |
| --- | --- | --- |
| the champion | 1433.3 | - |
| the V fragment read as one 8-byte load per dim tile | 1441.6 | 24 of the 32 narrow loads: **+0.6 %** |
| the QK product replaced by a constant | 1442.4 | the eight QK MMAs and the softmax they feed: **+0.6 %** |
| the PV product replaced by a constant | 1435.5 | the eight PV MMAs: **+0.2 %** |

Two readings follow.  The **tensor core is nearly free**: sixteen MMAs per
key tile cost 0.8 % of the arm, and the softmax another 0.6 %.  And the
**fragment reads are not the instruction count**: replacing thirty-two
two-byte reads with eight 8-byte reads is worth 0.6 %, so the 9.2 % that
section 4.1 charged to the arithmetic was mostly the fragment reads that the
compiler deleted together with the dead MMAs.

What is left is the **latency** of the fragment reads.  The fragment read of
the key tile is issued at the top of the tile loop, and the QK products and
the softmax that would cover its latency cost almost no time; the single
shared staging buffer means that the next tile cannot be read before the
current tile's MMA has consumed the buffer.  The three ways out are all
closed by measurement: a second shared buffer costs the resident warps that
are worth 4.7 % each (section 4.4), a register-level transpose cannot move
a half out of a register that holds eight of them, and the MMA shape itself
cannot be changed.

## 4.6 The capture path: the measured advantage, made reachable

Everything above is the operator level.  On a real vLLM 0.17 worker the decode
phase runs inside a **captured CUDA graph**, and a capture may not synchronise
with the device.  The dispatch profile selects the backend by an *exact* shape
match, and an exact match needs the KV length - a device value.  So the
capture could not use the MMA backend at all: the decode phase of a captured
graph always ran on the vendor, and the advantage measured above never
reached the server.

`scripts/build_graph_profile.py` turns the sweep into a **host-side routing
table**.  A class is (batch, gqa, head_dim); a class is routed to the MMA
backend only when the chosen split count wins by the routing gate at
**every** swept KV length of that class, because the decision is baked at
capture time while the KV length keeps growing.  The table for the champion
(`docs/results/graph_profile_v6.json`, bound to the champion's sha256) has 28
classes: **19 go to the MMA backend, 9 stay on the vendor**.

During a capture the decision reads that table and touches nothing else on the
device.  The real worker confirms that it is taken: a Qwen3-4B run with
`cudagraph_capture_sizes=[1,2,4]` recorded **108 `mma_split_decode` events,
all of them `graph_profile_class_match`** - 36 layers x 3 capture sizes - and
the split counts were the ones in the table (32 for the one and the two
request captures, 16 for the four request capture).

### 4.6.1 The real worker found a defect the operator level could not see

The first run of that capture was **wrong**: the generated text differed from
the vendor baseline in the very first token.  The bisect:

| run | tokens identical to the vendor baseline |
| --- | --- |
| vendor, eager | the baseline |
| vendor, captured | yes |
| capture, MMA backend | **no** |
| capture, without the MMA backend | **no** |
| capture, split count 1 instead of 32 | **no** |

The last three rows localise the defect.  It is neither the tensor-core
kernel nor the split merge - the same kernel is correct in eager mode on the
same worker (max abs error 1.5e-05 against the reference) - it is the
**capture path of the bridge**.

The cause: the bridge classified a call as a padded decode when it had one
metadata row and fewer rows than query tokens.  A prefill has exactly that
shape.  The prefill was therefore sent to the paged decoder, which computed
the attention of a single token instead of the whole prompt, and the first
generated token was already wrong.

The fix rejects a call that carries prefill tokens before the padded-decode
heuristic runs; the bridge then falls back to the vendor implementation for
it.  After the fix the same run reproduces the vendor baseline **token for
token**, with and without the MMA backend in the capture, at a 256 token and
at an 8128 token prompt.

Evidence: `docs/results/vllm_worker_mma_capture_fixed.json` (identical to the
vendor), `docs/results/vllm_worker_mma_capture_prefill_bug.json` and
`docs/results/vllm_worker_nomma_capture_prefill_bug.json` (the defect),
`docs/results/vllm_worker_vendor_eager.json` (the baseline).

### 4.6.2 What the operator level is worth end to end

The same worker, the same model, the same capture, an 8128 token prompt and 64
decode tokens.  The decode throughput is the second pass over the same prompt,
which hits the prefix cache, so the prompt is not processed again and the
number is the decode part of the request:

| run | decode tokens per second | identical to the vendor |
| --- | --- | --- |
| vendor, captured (twice) | 101.45 / 100.21 | the baseline |
| tensor-core backend in the capture (twice) | 99.07 / 98.66 | yes |

**The captured tensor-core path is 1.9 % slower than the vendor**, even though
the operator level says the same shape is 16 % faster.  The arithmetic
explains it.  At 8192 keys the KV cache read of one decode step is 1.21 GB,
which is 0.84 ms at the measured operator bandwidth, while the step itself
takes 9.9 ms: the attention is **8.5 %** of a decode step.  A 16 % faster
attention is therefore worth **+1.4 %** end to end, and the measurement says
**-1.9 %**.  The missing 3.3 % is 0.33 ms per decode step, about 9 us per
layer.

9 us per layer is the size of the **split merge**: it moves the partial
results of 32 splits, so its cost grows with the split count and not with the
KV length.  That is the next measurement, and it is where the operator level
and the product level part ways:

* the merge is **1.6 %** of the operator arm at the champion's own shape
  (batch 64, split 12, section 4.2) and about **18 %** of the arm at the
  production shape (batch 1, split 32), because the merge's work does not
  shrink with the batch;
* the champion's merge has **no specialised template for 32 splits**
  (`MXFA_COMBINE_V3` specialises 1, 2, 4, 8 and 16 and falls back to the
  runtime-count kernel), so the production split count runs the generic
  loop.

Evidence: `docs/results/vllm_worker_tp_vendor_1.json`,
`docs/results/vllm_worker_tp_vendor_2.json`,
`docs/results/vllm_worker_tp_mma_1.json`,
`docs/results/vllm_worker_tp_mma_2.json`.

### 4.7 The product level ceiling: the KV envelope decides, and it says no

The routing table of section 4.6 was built from a sweep that stopped at 8192
keys.  The KV envelope is not a formality: the decision is baked at capture
time and the KV length keeps growing, so a class may only keep the MMA
backend if it wins at **every** KV length it can reach.  Extending the sweep
to 16384 and 32768 keys, for every batch the table routes, changes the table
completely:

| class (batch, gqa, head_dim) | worst case over KV 128..32768 | route |
| --- | --- | --- |
| (1, 4, 128) | **-23.65 %** | vendor |
| (1, 8, 128) | -23.81 % | vendor |
| (2, 4, 128) | +3.59 % | vendor, below the gate |
| (4, 4, 128) | +0.47 % | vendor, below the gate |
| (8, 4, 128) | -1.93 % | vendor |
| (16, 4, 128) | +2.28 % | vendor, below the gate |
| (32, 4, 128) | +1.82 % | vendor, below the gate |
| (64, 4, 128) | +2.50 % | vendor, below the gate |

**14 classes, 0 to the MMA backend, 14 to the vendor**
(`docs/results/graph_profile_v8.json`).

The reason is the shape of the two curves.  The MMA backend wins where the
decode is **latency** bound: a short KV with a small batch gives the vendor's
split-KV path little to work with, and the extra parallelism of 32 splits
wins (up to +37 % at KV 2048).  It loses where the decode is **bandwidth**
bound: at 32768 keys the vendor's kernel is already at the bandwidth limit,
and our split merge (11.3 us per layer at 32 splits, section 4.6.2) is pure
overhead on top of it.

The two ends of that curve are the two ends of the product:

* where the MMA backend wins - short KV, small batch - the attention is a
  **small** share of a decode step, so the win cannot become an end to end
  win.  Measured: **-1.9 %** at 8128 tokens (section 4.6.2);
* where the attention is a **large** share of a decode step - long KV, serving
  batch - the MMA backend is up to **24 % slower** than the vendor.

**So the product level ceiling of the tensor-core decode backend on the C500
is zero: there is no context length and no batch size at which it makes the
model faster.**  The operator level record of this project - 1433 GB/s, 1.001x
the vendor at the champion's own shape, a median of +19.3 % over 140 shapes,
+50 % at the best shape - is real, measured, and not a product win.  The
routing table is the artifact that makes that safe: with the complete KV
envelope it sends every measured class to the vendor, so a captured graph
serves exactly what the vendor would serve.

### 4.7.1 What the merge costs, and the attempt to remove it

At the production shape (batch 1, gqa 4, head_dim 128, 8192 keys) the merge is
**11.3 us per layer**, 14 % of the operator arm, and it is instruction bound
rather than bandwidth bound: it has one warp per group, so at batch 1 it runs
on 32 warps, 8 CTAs, 7.7 % of the GPU.

| build | decode alone | decode + merge | merge |
| --- | --- | --- | --- |
| the champion | 0.0696 ms | 0.0809 ms | 11.3 us |
| the merge specialised for 32 and 64 splits (`MXFA_COMBINE_V3_WIDE`, v16) | 0.0712 ms | 0.0837 ms | 12.5 us |

The specialised template turns the split count into a compile time constant,
so the three integer divisions and the exponential loop stop being runtime
work - and it is **3.5 % slower**, because the unrolled 32 iteration loop costs
more than the divisions it saves.  Rejected.

The protocol matters as well, and it is recorded so that the two numbers are
never mixed: the sweep times **one call per measurement**, while the A/B
harness by default times **twenty back to back calls**, which leaves the KV
cache in the L2.  At the production shape the vendor runs at 0.0878 ms with
the single call protocol and at 0.0605 ms with the warm one, while the MMA
backend runs at 0.0696 ms and 0.0608 ms.  A production decode step reads the
whole model between two attention calls, so the single call protocol is the
representative one.

Evidence: `docs/results/merge_cost_b1.json`,
`docs/results/cold_protocol_b1.json`, `docs/results/warm_protocol_b1.json`,
`docs/results/cw32_merge_ab.json`,
`docs/results/v7_long_kv_sweep.json`, `docs/results/v8_long_kv_sweep.json`.

### 4.7.2 The serving regime found a hard fault, and the guard for it costs a quarter of the kernel

The serving regime - sixty four concurrent requests of 4096 tokens - **crashed
the engine**: the MMA decode kernel took an illegal address inside
`mma_decode_kernel<128,4,5,1>` ("kernel causes atu address translation
error").  The cause is the capture itself: a CUDA graph capture runs the
kernel once with the **dummy metadata of the capture**, and that dummy block
table holds page ids that are outside the KV cache.  The kernel read them,
and a page id outside the cache is an illegal address, not a wrong number.

The guard is a page id clamp in the kernel (`MXFA_CLAMP_PAGE`, v16, off by
default): the page id is clamped to the cache, which a capture needs and a
replay never does.  It is numerically free - the error against the vendor is
unchanged at **3.05e-05** - and it is **not** free in time:

| build | batch 64, split 12 | batch 1, split 32 |
| --- | --- | --- |
| the champion | 1.5678 ms | 0.0822 ms |
| the clamp with a branch | 1.5693 ms (decode) / 1.5916 ms | - |
| the clamp without a branch | 2.0973 ms (**+34 %**) | 0.1042 ms (**+27 %**) |

The clamp puts a data dependency between the page id load and the address it
feeds, and the kernel is memory bound: the pipeline that issues the next
tiles' loads early cannot start before the clamped id is known.  The
branchless form is no better than the branch.

So the kernel that won 136 of 140 shapes at the operator level needs a
quarter of its speed to survive a CUDA graph capture, and the routing table
of section 4.7 says it should not be routed there anyway.

Evidence: `docs/results/vllm_worker_clamp_b64.json`,
`docs/results/vllm_worker_clamp_b1.json`,
`docs/results/vllm_worker_clamp_branchy_b64.json`,
`docs/results/vllm_worker_serve_mma_clamped.json`,
`docs/results/vllm_worker_serve_vendor_1.json`.

## 4.8 The end to end gap, closed

The end to end record said the tensor-core decode backend was 1.9 % **slower**
than the vendor in a real worker, while the operator level benchmark said it
was 8.4 % **faster**.  The gap was about 11 us per layer and nothing explained
it.  This section closes the gap, and it closes it against the operator level
record: **the operator level benchmark was the wrong instrument**, and the
difference between the two records is not a property of the kernel.

### 4.8.1 What an operator costs inside a worker

A worker runs the decode inside a captured graph.  The price of an operator
there is not the operator: it is the operator plus everything it displaces.
The difference measures that price directly.  `MXFA_NULL_ATTN=1` removes the
attention operator from the graph and writes zeros instead; the step time that
is left is the model without the attention, and the difference between that and
a step that runs an operator is the price of the operator in the conditions a
worker runs in.  The generated text is garbage in that mode, but the step count,
the KV length and the memory traffic of everything else are the ones of a real
request.

Qwen3-4B, 8128 prompt tokens, 64 decode steps, one request, CUDA graphs with
the capture sizes 1, 2 and 4:

| arm | tok/s | ms/step | the attention operator | per layer |
| --- | --- | --- | --- | --- |
| the MetaX vendor backend | 100.19 | 9.981 | 1.999 ms | 55.5 us |
| our backend, the vendor operator | 99.95 | 10.005 | 2.023 ms | 56.2 us |
| our backend, the tensor-core operator | 98.61 | 10.141 | 2.159 ms | 60.0 us |
| our backend, **no** attention operator | 125.27 | 7.982 | - | - |

Three things follow.  The **bridge is free**: our backend with the vendor
operator costs 0.24 % against the MetaX backend, so the adapter, the routing
table and the captured graph are not where the time went.  The **operator
costs 55 to 60 us per layer**, which is 20 to 22 % of a decode step at 8k, not
the 8.5 % the earlier estimate assumed.  And the tensor-core operator was
**4.5 us per layer more expensive** than the vendor's inside the same graph.

Evidence: `docs/results/e1_vendor_graph.json`,
`docs/results/e2_graph_nomma.json`, `docs/results/e3_graph_mma.json`,
`docs/results/e5_graph_null.json`, `docs/results/e6_eager_null.json`.

### 4.8.2 The measurement that was wrong

The operator level benchmark of this project times an operator like this:

```python
start.record()      # a CUDA event on the stream
fn()                # the operator, launched from the host
end.record()
torch.cuda.synchronize()
```

The window between the two events contains the host side launch latency of
the first kernel, because the device is idle when the event is processed and
has to wait for the launch to arrive.  That latency is not the same for every
arm: the tensor-core path goes through two extension calls with twenty
arguments each, the vendor path through one Python call.  The bias is
therefore different on the two sides of every comparison, and it is larger
than the effect being measured.

The fix is to measure the way the worker runs the operator: capture it into a
CUDA graph and replay it (`csrc_native/bench_prod_ab.py`, `--mode graph`).  The
replay carries no launch latency.  At the production shape - one request,
four query heads per KV head, eight KV heads, head dim 128, 8192 keys, page
size 16 - the two instruments disagree about the sign of the result:

| instrument | the tensor-core operator | the vendor operator | the difference |
| --- | --- | --- | --- |
| the eager window | 0.0822 ms | 0.0942 ms | **-12.8 %** |
| the graph replay | 0.0878 ms | 0.0893 ms | **-1.7 %** |

The graph replay also reproduces the order that the worker measures: the
tensor-core operator is 4.5 us per layer more expensive there, and the
difference between the two instruments is 11 us per operator, which is the
11 us per layer that the end to end record could not explain.

Evidence: `docs/results/prod_ab_merge.json`,
`docs/results/prod_ab_splits.json`.

### 4.8.3 What the split merge really costs

With the instrument fixed, the operator decomposes.  At the production shape,
in the graph replay, with the L2 flushed before every call:

| arm | ms | against the vendor |
| --- | --- | --- |
| the vendor operator | 0.0893 | - |
| the tensor-core operator, 32 splits | 0.0878 | -1.7 % |
| the tensor-core decode **without** the merge, 32 splits | 0.0794 | **-11.2 %** |
| the tensor-core operator, 64 splits | 0.0814 | -8.8 % |
| the tensor-core decode **without** the merge, 64 splits | 0.0681 | **-23.8 %** |

**The decode kernel is 12 to 24 % faster than the vendor's operator, and the
split merge takes all of it.**  The merge costs 8.7 us at 32 splits and
13.3 us at 64 splits, and the reason is structural: the merge gives one warp
to every (batch, KV head, query head) group, so the single request regime has
**32 warps** for it and the serving regime has 2048.  With 32 warps on a
device that holds hundreds, the merge is latency bound, and it is the only
part of the operator that is.

Two attacks on it were implemented and measured, both in the regime where the
earlier sessions had measured the serving regime:

* **the chunked merge** (`MXFA_COMBINE_V5`, v16): the split partials are read
  in chunks of 8, 16 or 32 so that several loads are in flight, with the
  accumulation order over the splits unchanged, so the result is bit for bit
  v3's.  It is **5 to 9 % slower** than v3 at the production shape.  The
  compiler report says why: the chunk needs 92 registers at 32 splits and 170
  at 64 splits, which leaves two resident warps per PEU, and the merge's block
  holds four warps - so half of them queue.
* **the merge block shape** (`MXFA_COMBINE_WARPS`, v16): one warp per block
  removes that queueing.  It is worth 1.2 % at 32 splits and nothing at 64.

The merge is therefore closed by measurement in both regimes, and the reason
it resists is now known: it is the parallelism of the *groups*, not the
parallelism of the loads.

Evidence: `docs/results/prod_ab_merge.json`,
`docs/results/prod_ab_v5merge.json`,
`docs/results/prod_ab_merge_shape_8192.json`.

### 4.8.4 The warp ladder in the single request regime

The champion is built with one warp per CTA, and that was measured in the
serving regime, where the kernel is bandwidth bound.  In the single request
regime it is not: the same kernel reaches 490 GB/s there against the
1433 GB/s it reaches with a batch of 64, and the limit is the number of warps.
More warps per CTA means more memory level parallelism per CTA at the same CTA
count.

| warps per CTA | 32 splits | 64 splits |
| --- | --- | --- |
| 1 (the champion) | 0.0904 ms (+1.2 %) | **0.0817 ms (-8.6 %)** |
| 2 | **0.0819 ms (-8.3 %)** | 0.0878 ms (-1.7 %) |
| 3 | 0.0980 ms (+9.7 %) | 0.1004 ms (+12.3 %) |
| 4 | 0.1060 ms (+18.6 %) | 0.1270 ms (+42.1 %) |
| 8 | does not fit: 73728 bytes of shared memory against the 65536 the device offers |

Two warps per CTA with 32 splits and one warp per CTA with 64 splits are the
same configuration by another route, and both are **8 to 9 % faster than the
vendor operator** at the production shape.  At 32768 keys the picture
changes: the best is two warps per CTA with 64 splits and no merge at
-2.7 %, and with the merge it is +6.6 %.  The long KV regime is still the
vendor's.

Evidence: `docs/results/prod_ab_nwarp_8192.json`,
`docs/results/prod_ab_nwarp_32768.json`.

### 4.8.5 The end to end record with the corrected instrument

Qwen3-4B, 8128 prompt tokens, 64 decode steps, one request, CUDA graphs, the
capture sizes 1, 2 and 4.  Three runs per arm, because every run allocates the
KV cache pool differently and the spread of a single run is about one per
cent:

| arm | runs | mean tok/s | against the vendor |
| --- | --- | --- | --- |
| the MetaX vendor backend | 100.26, 101.73, 102.00 | 101.33 | - |
| our backend, the champion, **32** splits | 98.93 (+ 99.07, 98.66 from the earlier session) | 98.89 | **-2.4 %** |
| our backend, the champion, **64** splits | 101.54, 100.92 | 101.23 | -0.1 % |
| our backend, **two warps per CTA**, 32 splits | 101.02, 101.38, 101.33 | 101.24 | -0.1 % |

The dispatch log has to be part of this record, because a run of the same
comparison can look like a win without the tensor-core operator ever being in
the graph.  The forced mode read the split count from the environment inside
the capture; the variable had not reached the worker, so the adapter took its
eager branch, which reads the KV length with a device to host
synchronisation, which is illegal inside a capture, and the call fell back to
the vendor.  The measurement was then the measurement of the bridge, which is
free - 99.95, 100.40, 100.59, 100.85 and 100.90 tok/s for five runs that all
measured the same thing.

**The 32 splits of the routing table were the 2.4 %.**  With the split count
the corrected instrument picks, the backend is at parity with the vendor at
the production shape, and it was 2.4 % behind before.

### 4.8.6 Why the operator level does not arrive

The operator is 6.7 % faster than the vendor's with **sequential** pages, and
2.4 % faster with **scattered** pages:

| arm | sequential pages | scattered pages |
| --- | --- | --- |
| the champion, 64 splits | -6.7 % | -2.4 % |
| two warps per CTA, 32 splits | -6.5 % | -2.4 % |
| the champion, 32 splits | +3.2 % | +8.5 % |

A real pool hands out the pages of one sequence scattered over the whole
cache, and the scatter costs the tensor-core kernel about four points of the
operator.  The operator is 20 % of a decode step, so 2.4 % of the operator is
0.5 % of the step - inside the run to run spread of the end to end
measurement, which is exactly what the end to end record shows.  The three
records agree:

| | the operator | the end to end step |
| --- | --- | --- |
| the champion, 32 splits | +8.5 % | +1.6 % (2.4 % behind) |
| the champion, 64 splits | -2.4 % | -0.1 % (parity) |

### 4.8.7 What this changes and what it does not

The product level record of section 4.7 stands: over the full KV range the
routing table sends every class to the vendor.  What changed is the reason.
The earlier record said the tensor-core operator lost at the long KV end and
could not win enough at the short end to matter.  The measurement now says
that at the production shape the tensor-core operator **is** faster than the
vendor's - by 6.7 % with sequential pages and by 2.4 % with the scattered
pages of a real pool - that the split merge is what takes most of that away,
that the split count of the routing table was 32 where the corrected
instrument says 64, and that the operator level record that was used to build
the routing table was measured with an instrument that put a host side launch
latency into the window - a latency that is different on the two sides of
every comparison it made.

**Two things follow, and they are the open items of section 5.1.**  The
routing table has to be rebuilt with the graph replay before it can be used to
decide anything, and the warp count has to become part of the routing
decision, because one warp per CTA is the right choice in the serving regime
and two warps per CTA is the right choice in the single request regime.

With the corrected split count the backend reaches **parity** with the vendor
at the production shape - 101.23 and 101.24 tok/s against the vendor's 101.33
- where it was 2.4 % behind.  The operator level advantage is real; the merge
is what stands between it and the end to end step.

Evidence: `docs/results/vllm_worker_opbench_b1.json`,
`docs/results/prod_ab_nwarp_8192.json`,
`docs/results/prod_ab_scatter_sequential.json`,
`docs/results/prod_ab_scatter_scatter.json`,
`docs/results/f1_vendor.json`, `docs/results/f2_s32.json`,
`docs/results/f4_nw2_s32.json`, `docs/results/g1_vendor.json`,
`docs/results/g1_nw2s32.json`, `docs/results/g1_nw1s64.json`,
`docs/results/g2_vendor.json`, `docs/results/g2_nw2s32.json`,
`docs/results/g2_nw1s64.json`.

### 4.9 The cooperative merge: a new kernel family for the split merge

Section 4.8 left one thing open.  The decode kernel wins 23.8 % at the
production shape and the split merge takes 12 to 13 us of it back, because in
the single request regime the merge has 32 groups, so the whole merge runs on
32 warps, and every one of those warps walks the splits one dependent load at
a time.  The merge moves one megabyte there, which is 0.7 us at the measured
1433 GB/s, so it is not bandwidth bound: it is **latency bound**, and the
latency is a chain of 64 loads.

v3 shortened that chain inside one warp and paid for it in registers.  This
section builds a new family instead.

#### 4.9.1 The design

**v7** splits the split dimension across the warps of a CTA.  Warp *w* of the
CTA takes the splits *w*, *w + WARPS*, *w + 2*WARPS*, ..., so the chain of a
warp is `ns / WARPS` loads long and the loads of one warp do not depend on
each other.  The warps of the CTA reduce their partial sums through the shared
memory at the end, and one CTA handles one group.  The maximum over the splits
is reduced inside every warp with a shuffle, so the weights need no barrier.

The arithmetic is the weighted sum of v1, but the splits are summed warp by
warp instead of in the order of the split index, so the result is not bit for
bit v1's.  The difference is the rounding of a float32 sum of at most 64
terms: at the production shape the worst element differs from the v3 merge by
**5.96e-08**, and the worst element of the whole output differs from the
vendor by 3.05e-05, the same as the v3 merge.  The error gate of the routing
table is 1e-3, so this is five orders of magnitude inside it.

The kernel is 30 registers and 2576 bytes of shared memory per CTA at
head dim 128, which is less than the decode kernel it follows.

#### 4.9.2 Two bugs that the measurement caught

Both of them are worth recording, because both of them are about what the
hardware does and not about what the algorithm does.

* **The warp of this kernel is 64 lanes wide.**  The first version of the
  maximum reduction used the five step butterfly `16, 8, 4, 2, 1`, which
  reduces 32 lanes, so the two halves of a group got different maxima and the
  two halves weighted the splits differently.  The error was 1.2e-3, small
  enough to look like rounding.  The champion decode kernel shows the right
  form: `__shfl_xor_sync(FULL_MASK64, x, 16)` and then `32`, with a 64 bit
  mask.  The full butterfly starts at 32.
* **A CTA of one warp has 64 threads and a head dimension of 128.**  The first
  version wrote the output with one element per thread, so half of the output
  was never written: 2048 of 4096 elements differed, and exactly the 64
  elements per group above the thread count were missing.

A third difference was not a bug but a build flag, and it is worth more than
the two bugs.  `MXFA_WARP_BARRIER` replaces the `__syncthreads()` of the
staging step with a `__syncwarp()`, which is correct when a CTA has one warp
and is 7 % faster there.  The first v7 builds did not carry it, and the
decode looked 7 % slower than the champion's.  The control that settled it
was the same source with the v7 merge switched off: its decode was exactly as
slow as the v7 builds', so the difference was the flag and not the merge.

#### 4.9.3 The measurement at the production shape

Batch 1, 8192 keys, 4 query heads per KV head, 8 KV heads, head dim 128,
page size 16, scattered pages, CUDA graph replay, L2 flushed before every
timed call, 21 rounds.  The merge cost is the difference between the arm with
the merge and the arm without it, both measured the same way.

| arm | operator | against the vendor | the merge costs |
| --- | --- | --- | --- |
| the MetaX vendor backend | 82.4 us | - | - |
| our decode, the v3 merge, 64 splits | 81.2 us | -1.55 % | 12.6 us |
| our decode, the **v7 merge**, 2 warps | 81.7 us | -0.93 % | not measured |
| our decode, the **v7 merge**, 4 warps | 77.3 us | **-6.21 %** | 9.2 us |
| our decode, the **v7 merge**, 8 warps | 75.8 us | **-8.07 %** | 7.2 us |
| our decode, no merge at all | 68.6 us | -16.77 % | - |

The merge is 43 % cheaper with eight warps, and the operator crosses the 5 %
routing gate for the first time in the production shape.  Two warps are not
enough: the chain is still 32 loads long, and the barrier and the shared
memory traffic of the second warp cost more than the shorter chain saves.

#### 4.9.4 Where the cooperative merge loses

The merge is latency bound when there are few groups and bandwidth bound when
there are many, and the cooperative merge is the wrong shape for the second
regime: eight warps of a CTA read eight different splits at the same time,
and a memory system that is already saturated prefers one stream.

| shape | the vendor | the v3 merge, 64 splits | the v7 merge, 8 warps |
| --- | --- | --- | --- |
| batch 1, 8192 keys | 82.4 us | 81.2 us (-1.6 %) | **75.8 us (-8.1 %)** |
| batch 1, 32768 keys | 152.3 us | 170.0 us (+11.6 %) | 164.1 us (+7.7 %) |
| batch 64, 8192 keys | 1494.3 us | 1595.4 us (+6.8 %) | 1632.5 us (+9.3 %) |

At batch 64 the best arm is 32 splits with the v3 merge (+0.9 %), and the
cooperative merge is 1.6 % behind it.  The two regimes want different
builds, so the kernel now takes the number of groups into account: above
`MXFA_COMBINE_V7_MAX_GROUPS` the cooperative merge falls back to v3.  The
decision is a host side one on the batch and the head counts, so it is baked
into a captured graph without touching the device.

The crossover is a group count, and it is measured.  Batch 1 to 64 at 8192
keys, 64 splits, the same instrument:

| batch | groups | the vendor | the v3 merge | the v7 merge | the v7 merge against the v3 merge |
| --- | --- | --- | --- | --- | --- |
| 1 | 32 | 84.2 us | 81.9 us | 76.8 us | **-6.25 %** |
| 2 | 64 | 99.1 us | 109.3 us | 103.4 us | **-5.39 %** |
| 4 | 128 | 143.1 us | 159.7 us | 155.6 us | **-2.56 %** |
| 8 | 256 | 229.9 us | 256.8 us | 253.2 us | **-1.40 %** |
| 16 | 512 | 409.6 us | 446.7 us | 452.4 us | +1.26 % |
| 32 | 1024 | 778.0 us | 838.4 us | 854.0 us | +1.86 % |
| 64 | 2048 | 1494.0 us | 1594.9 us | 1634.0 us | +2.46 % |

The cooperative merge wins up to 256 groups and loses above it, so
`MXFA_COMBINE_V7_MAX_GROUPS` is 256 and the adaptive build is
`mxmmadecv16_v7b8g256.so`.  The table of the batch sizes is also where the
split count of the routing table shows its value: at batch 2, 4 and 8 with
64 splits both of our kernels are behind the vendor, and the split count has
to come from the sweep of section 4.10 rather than from a rule.

At 32768 keys the decode alone is 3 % behind the vendor, so the shape is lost
before the merge is reached.  That is the long KV end of the envelope, and
the routing table of section 4.6 sends it to the vendor for the same reason.

#### 4.9.6 The end to end record

Qwen3-4B, 8128 prompt tokens, 64 decode tokens, one request, CUDA graphs with
the capture sizes 1, 2 and 4, the same worker and the same model for every
arm, three runs per arm because the spread of the serving measurement is about
two per cent.  The split count of the capture is set with
`MXFA_GRAPH_SPLITS=64`, and the dispatch log has to show it: every arm
recorded **108 `mma_split_decode` events, all of them `graph_splits_override`
with 64 splits**, which is 36 layers times 3 capture sizes.

| arm | the runs | mean tok/s | against the vendor |
| --- | --- | --- | --- |
| the MetaX vendor backend | 99.06, 101.99, 101.73 | 100.93 | - |
| our backend, the v3 merge, 64 splits | 101.09, 101.39, 101.15 | 101.21 | +0.28 % |
| our backend, the **v7 merge**, 64 splits | 103.06, 102.88, 102.92 | **102.95** | **+2.00 %** |

The cooperative merge is **+1.72 % over the v3 merge** (1.95 %, 1.47 % and
1.75 % in the three repeats, so the sign does not depend on the run), and it
turns the backend from parity into a win: **+2.00 % against the MetaX vendor
end to end**.  This is the first product level win of the tensor-core decode
backend, and it is 5.4 us per layer of the merge, which is exactly what the
operator level measured (12.6 us down to 7.2 us).

**One methodology note, because the first attempt produced a number that looks
like a result.**  The first version of this measurement used `--mma-mode
force`, and in that mode the worker does not see the split limit, so the
capture fell back to a single slice: the decode ran on eight CTAs and the arm
measured 81.73 tok/s.  The dispatch log shows it - the capture reported
`selection=forced, kv_splits=1` - but the number looks like a slow backend
rather than like a broken setup.  The mode is `auto` and the split count comes
from `MXFA_GRAPH_SPLITS` now, and the dispatch log has to show
`graph_splits_override` before a run counts.

Evidence: `docs/results/v8_1_vendor.json`, `docs/results/v8_1_v3s64.json`,
`docs/results/v8_1_v7b8s64.json`, `docs/results/v8_2_vendor.json`,
`docs/results/v8_2_v3s64.json`, `docs/results/v8_2_v7b8s64.json`,
`docs/results/v8_3_vendor.json`, `docs/results/v8_3_v3s64.json`,
`docs/results/v8_3_v7b8s64.json`.

#### 4.9.7 What it changes for the routing table

The routing table of section 4.6 has to name a **build** and not only a split
count, because the variant of the merge and the warp count of the decode are
compile time properties of the shared object.  The sweep of section 4.10
measures the candidates, the table keeps the best one per shape class, and
the adapter loads the shared object that the class names.  A table without
builds keeps working: the adapter falls back to the selected build.

Evidence: `docs/results/v7_merge_b1_8k.json`,
`docs/results/v7_merge_b1_32k.json`,
`docs/results/v7_merge_b64_8k.json`,
`docs/results/v7b_b1_8k.json`,
`docs/results/v7b_b1_32k.json`,
`docs/results/v7b_b64_8k.json`,
`docs/results/v7_crossover_b1.json`, `docs/results/v7_crossover_b2.json`,
`docs/results/v7_crossover_b4.json`, `docs/results/v7_crossover_b8.json`,
`docs/results/v7_crossover_b16.json`, `docs/results/v7_crossover_b32.json`,
`docs/results/v7_crossover_b64.json`,
`docs/results/v8_1_vendor.json`, `docs/results/v8_1_v3s64.json`,
`docs/results/v8_1_v7b8s64.json`, `docs/results/v8_2_vendor.json`,
`docs/results/v8_2_v3s64.json`, `docs/results/v8_2_v7b8s64.json`,
`docs/results/v8_3_vendor.json`, `docs/results/v8_3_v3s64.json`,
`docs/results/v8_3_v7b8s64.json`.

### 4.10 The routing table, and the request it has to serve

Section 4.9 left the routing table with nothing to route.  The table of
section 4.6 asks a shape class to win by the gate at **every** swept KV length,
and over the full range of 128 to 32768 keys no class does: the production
class wins between 1024 and 12288 keys and loses at both ends.  That is a
statement about the rule, not about the kernel.

#### 4.10.1 The rule was stronger than the request

A captured graph bakes one decision, and the decision has to stay valid while
the KV length grows.  "Win at every swept KV length" is a **sufficient**
condition for that, not a necessary one, and it is stricter than the served
request needs.

A request runs one decode step at each KV length from `P+1` to `P+T`, where
`P` is the prompt length and `T` the number of generated tokens.  The steps at
the short end of that trajectory are a few of many, and they are also the
cheapest ones, so they carry a small part of the time of the request.  What the
request experiences is the **time weighted** improvement of the decision over the
whole trajectory, and that is what the table now asks.

The rule is a property of the deployment, not of the measurement, so the
prompt length and the generated length are arguments of the rule
(`--mode lifetime --request P:T`, repeatable).  The score of an arm is its
**worst profile**, because one baked decision serves every request of the
deployment.  The time of a KV length that was not swept is interpolated
linearly between the swept ones: the decode time grows linearly with the KV
length, and where the real curve is convex the chord understates the true
time, which understates the speedup of the candidate arm.

#### 4.10.2 The measurement that made the model possible

The model needs the swept KV lengths to cover the trajectory, so the grid was
extended.  The first attempt measured the six intermediate lengths in a
separate sweep, and that sweep was **discarded**: on eleven of the twelve
lengths the two sweeps agreed within 3 %, and on the twelfth - 12288 keys -
the vendor baseline was 0.1075 ms against 0.0975 ms, 10.3 % apart.  The whole
grid was therefore re-measured in **one single run of fifteen rounds**, and the
table is built only from that run.

The instrument of that run is the faithful one of section 4.8.2: CUDA graph
replay, an L2 flush before every timed call, scattered pages, and the arms
timed in an interleaved order inside every round, so that a drift of the clock
hits the vendor and the candidates alike.

Batch 1, 4 query heads per KV head, 8 KV heads, head dim 128, the best arm at
every length, against the vendor:

| keys | 128 | 512 | 1024 | 1536 | 2048 | 3072 | 4096 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| the best arm | +6.98 % (8) | +10.53 % (32) | +17.81 % (32) | +19.75 % (32) | +13.33 % (32) | +14.50 % (64) | +11.96 % (64) |

| keys | 6144 | 8192 | 12288 | 16384 | 24576 | 32768 |
| --- | --- | --- | --- | --- | --- | --- |
| the best arm | +10.70 % (64) | +7.45 % (64) | +6.56 % (64) | -0.73 % (64) | -6.46 % (64) | -9.18 % (64) |

The winning window of the single request shape is **1024 to 12288 keys**.  The
split count inside it moves once, from 32 to 64 splits, at about 2500 keys, and
that is the reason no single split count wins over the whole range.

#### 4.10.3 The table that comes out

Both rules are in the builder now, and they agree on the production shape.

The envelope rule, with the KV window of the deployment as an argument
(`--min-kv-len`, `--max-kv-len`):

| the KV window of the deployment | classes on the MMA backend |
| --- | --- |
| 128 to 32768 keys | 0 of 14 |
| 512 to 12288 keys | 0 of 14 |
| 1024 to 12288 keys | 1 of 14 - batch 1, gqa 4, 64 splits, the v7b8 build, worst case +6.56 % |
| 1024 to 8192 keys | 2 of 14 - the same class at +7.45 % and gqa 8 at +8.25 % |

The lifetime rule, with the four request profiles of a chat deployment
(512 prompt and 256 generated tokens, 1024 and 512, 2048 and 512, 4096 and
1024):

| class | decision | the worst profile | the 2048/512 profile |
| --- | --- | --- | --- |
| batch 1, gqa 4 | 64 splits, the v7b8 build | **+6.60 %** | +12.74 % |
| batch 1, gqa 8 | 32 splits, the v7b8 build | **+5.60 %** | +11.34 % |
| every class with batch 2 or more | the vendor | -1.43 % to -22.54 % | - |

**This is the first routing table that routes anything.**  The production shape
of a single request - batch 1, gqa 4 - is routed to the tensor-core backend
with 64 splits and the v7b8 build, and both rules choose the same decision for
it.  What stays on the vendor is unchanged and explainable: every class with
two or more concurrent requests, and the long KV end above 12288 keys.

#### 4.10.4 The end to end run with the table driving the capture

The end to end run of section 4.9 set the split count of the capture with
`MXFA_GRAPH_SPLITS=64`.  That measures the kernel, and it does not measure the
product: the decision came from an environment variable, not from the table.
This run removes the variable.  The table is the only thing that decides, and
the dispatch log has to say so.

Qwen3-4B, 8128 prompt tokens, 64 decode tokens, one request, CUDA graphs with
the capture sizes 1, 2 and 4, the same worker and the same model for every
arm, three runs per arm, the vendor and the table alternating inside every
repeat.  The capture arm runs with `--mma-mode auto --mma-so
mxmmadecv16_v7b8.so --graph-profile graph_profile_v10.json` and **no**
`MXFA_GRAPH_SPLITS`.

| arm | the runs | mean tok/s | against the vendor |
| --- | --- | --- | --- |
| the MetaX vendor backend | 101.886, 101.378, 101.305 | 101.52 | - |
| our backend, **the routing table deciding** | 103.178, 102.814, 102.861 | **102.95** | **+1.41 %** |

The three repeats give +1.27 %, +1.42 % and +1.54 %, so the sign does not
depend on the run.

**The dispatch log is the evidence that the table decided.**  Every capture arm
recorded **36 `mma_split_decode` events, all of them `graph_profile_class_match`
with 64 splits**, and the capture report lists the class
`[64, 'graph_profile_class_match']`.  36 is 36 layers times the one capture
size that the table routes: the table has no class for batch 2 and batch 4, so
those captures stay on the vendor, which is the correct answer and not a
miss.  The output of every run matches the vendor's token for token
(`cached_pass_matches`), and the error of the merged output against the vendor
is unchanged at 3.05e-05.

This is the same +2 % that the section 4.9 run measured with the environment
variable, reached through the shipped table, and it is the first time that the
product path - a table, an adapter and a capture - is the thing under test.

Evidence: `docs/results/v10_vendor_1.json`, `docs/results/v10_vendor_2.json`,
`docs/results/v10_vendor_3.json`, `docs/results/v10_table_1.json`,
`docs/results/v10_table_2.json`, `docs/results/v10_table_3.json`,
`docs/results/graph_profile_v10.json`.

#### 4.10.5 What it changes

The table of section 4.6 was never empty because the kernel was slow.  It was
empty because the rule asked the decision to win at every KV length of the
full range, and no kernel wins at 128 keys and at 32768 keys at the same time.
Judged the way a served request experiences it, the single request shape wins
by 6.6 % in the worst profile of the deployment and by 12.7 % in the profile
that a 2048 token prompt produces.

Three things follow, and they are open:

* **The deployment assumption is now part of the table.**  The lifetime table
  names the request profiles it was built for, and it is only valid for a
  deployment that serves those profiles.  A deployment that also serves very
  short prompts has to be measured again with a profile set that includes
  them, and the answer is known: with a 128 token prompt in the set, no class
  clears the gate, because a 128 token request is too short to pay for the
  split merge.
* **The gate is still a product decision.**  The 5 % of the routing table is
  the number this session used; the lifetime rule makes it a statement about
  the request instead of about the worst case of a range, which is a better
  place to put it, and the number itself is still the caller's.
* **The multi request classes need a different merge, not a different
  decision.**  They lose because the merge is bandwidth bound there, and the
  v7 merge is the wrong shape for a saturated memory system (section 4.9.4).
  The routing table now says so per class instead of hiding it in a single
  envelope.

### 4.11 What can be advanced without a device

The device of this session is rented out, so this section is the record of
what was still possible, what was produced, and what is still missing.  The
boundary is narrow and it is worth writing down exactly, because the
difference between a claim and a measurement is the whole point of this
document.

| can be done without a device | cannot be done without a device |
| --- | --- |
| compile a candidate and read its resource usage | time anything |
| prove the arithmetic and the addressing of a kernel on the host | claim that a change is faster |
| hash the artifacts that a measurement refers to | rebuild a routing table from a new sweep |
| decide what the next session has to measure first | say anything about the long KV end or the serving regime |

#### 4.11.1 The static screen: a candidate is filtered before it costs a GPU hour

The cooperative merge of section 4.9 had one knob left, the warp count, and
section 4.9 measured it: eight warps is the optimum and sixteen is slower.
**The compiler can say why, without a device.**  `mxcc -resource-usage`
reports the registers, the shared memory, the stack frame and the static warp
limit of every kernel a build instantiates, and those are properties of the
code and not of the device.

The cooperative merge at head dim 128, over the eight instantiations of the
split count:

| the build | registers | shared memory | stack frame |
| --- | --- | --- | --- |
| four warps | 30 to 46 | 2576 bytes | 0 |
| **eight warps** | **24 to 34** | **4640 bytes** | 0 |
| sixteen warps | 34 to 36 | 8768 bytes | 0 |

Two things are settled by the compiler alone.  **No variant spills a
register**: the stack frame is zero everywhere, so the merge is not losing
anything to the register file.  And the sixteen warp build is **worse on both
resources** - it doubles the shared memory of the cross warp reduction and it
uses more registers than the eight warp build, in exchange for a load chain
that is only half as long.  The extra parallelism is not free.

What the static report cannot say is whether a CTA of 1024 threads is
co-resident: the compiler reports the same limit of eight warps per PEU for
every variant, so the question stays open, and it is the occupancy probe of
section 4.4, which needs the device.

`csrc_native/static_build_ledger.py` turns this into a pipeline: it compiles
a list of candidates, records for every one of them the source hash, the
flags, the compiler version, the recipe hash and the resource table of every
kernel, and it **refuses a flag that the build does not know**, because a
ledger that quietly measured a different build is worse than no ledger.  The
first version of the ledger did exactly that - it ignored the overrides
because the names did not match - and the five builds it measured came out
with the same recipe hash.  The guard is the fix and it has a test.

#### 4.11.2 The identity of a build, and the hole it closes

Section 4.9 produced an accident that is worth keeping: the shipped
`mxmmadecv16_v7b8.so` and a rebuild from **the same source and the same
flags**, `mxmmadecv16_v7b8c.so`, have **different hashes** and **the same
behaviour** - 0.076544 ms flushed, the same 3.05e-05 error, bit for bit the
same output.

The hash of a file is therefore not the identity of a build, and the routing
table of section 4.10 named a build by **file name**.  A deployment that
rebuilt that file would have kept the routing decision and lost the
measurement behind it, silently.

Two things fix it, and both of them work without a device:

* **The recipe hash is the stable identity.**  It is the hash of the source
  content, the ordered list of the flags and the compiler version.  It is the
  same across rebuilds and it changes when the code or the flags change.
  The ledger computes it for every candidate.
* **The hash of the artifact is the link to the measurement.**  The routing
  table now carries the hash of the shared object that was measured next to
  its file name, and the adapter **checks it while the graph is captured** -
  a host side check, so it is legal during a capture.  A file that does not
  match makes the class fall back to the vendor with the reason
  `graph_profile_build_sha_mismatch`, because the measurement behind the
  table does not describe that file.  A table without a hash keeps working,
  so the old tables are unaffected.

Evidence: `docs/results/static_ledger.json`,
`docs/results/graph_profile_v10.json`, `docs/results/v7b8_repro.json`.

#### 4.11.3 The merge on the host: the arithmetic and the addressing, proved

`csrc_native/sim_merge.py` models the merge in float32 on the host, in the
exact order the kernels use - the weights are `2^(m_s - M)` with the global
maximum over the splits, the normaliser is the sum of the weighted split
sums, and the output is `a * (1/l)` rather than `a / l`, because that is what
the kernel writes.  It answers three questions that a new merge family has to
answer before it is worth a GPU hour.

**What error does the merge itself add?**  Against a float64 reference, with
8192 keys and 64 splits:

| the order | the worst element, against the float64 reference |
| --- | --- |
| the v3 order, the splits in the order of the index | 3.0e-07 |
| the v7 order, the splits warp by warp | **1.5e-07** |
| a butterfly order, the order a shuffle based family would use | 8.7e-08 |

The order that the cooperative merge introduced is **more accurate** than the
one it replaced, not less: a warp that sums eight splits has a shorter chain
than a warp that sums sixty four.  The whole contribution of the merge to the
error of the backend is around 1e-7, which is **two orders below** the
3.05e-05 that the partial results of the decode already carry and **four
orders below** the 1e-3 gate of the routing table.

There is also a sharp property here: **with as many warps as splits the
cooperative merge degenerates into the v3 merge bit for bit.**  Warp *w* then
takes exactly one split, and the partial sums of the warps are added in the
order of the warp index, which is the order of the split index.  The two
merges differ only when a warp takes more than one split, which is the
production case of eight warps and sixty four splits.

**Can the merge amplify the error of the partials?**  No, and it cannot:
the merged output is a **convex combination** of the partial results, the
weights are non negative and they sum to one, so a weighted average of
perturbed terms cannot amplify their relative error.  The model injects a
known relative error into the partials and measures the relative error of the
merged output, and the amplification is one.  The condition number of the
reduction is one, which means **the next merge family is free to restructure
the layout and the reduction order**: the numerics do not constrain it.

**Is the addressing correct?**  The model enumerates the whole address space
of the scratch and proves that every partial is addressed exactly once and
that every output element is written exactly once.  Two of the bugs of the
last session were of this kind - the 32 lane butterfly and the one warp
variant that wrote half of the output - and both of them were found by the
device, because nothing else was looking.

#### 4.11.4 What still needs the device

The static work removes the guesswork and it does not remove the work:

* **The cost of the merge.**  It is 7.2 us against a floor of about 1 us, and
  the static report says the next knob in that direction is the wrong one.
  The next family has to change the data layout, and only the device can say
  whether it is faster.
* **The long KV end** (16384 keys and above) and **the serving regime**
  (two or more concurrent requests) are losses that no static argument can
  turn into wins.
* **The routing table** has to be rebuilt from a new sweep whenever the
  kernel changes, and a sweep needs the device.
* **The recipe hash of the measured builds** is known for the champion of the
  cooperative merge family, and the other builds need their recipes
  confirmed the same way.

`scripts/run_ceiling_campaign.sh` is the answer to the last point and to the
quota: it runs the whole chain - the builds, the static screen, the sweep,
the table and the end to end run - in one command, in the order of the cost,
so that the next device hour is spent on measurement and not on preparation.

Evidence: `docs/results/static_ledger.json`,
`docs/results/graph_profile_v10.json`, `docs/results/v7b8_repro.json`,
`docs/results/v7b16_prod.json`.

### 4.12 The cost model of the decode: what the fixed cost is, and the splits the sweep never probed

The traffic model of section 4.11 left one term unexplained: the cost that
does not grow with the length of the KV cache.  The fit of that term said
that our fixed cost grows with the batch while the vendor's does not, and it
did not say why.  `scripts/decode_cost_model.py` answers it from the same
sweeps, with no device.

The instrument is a least squares fit over the whole sweep at once.  Inside
one (batch, gqa, splits, variant) series the compulsory traffic is the only
thing that changes with the length of the KV cache, so the intercept is the
fixed cost of that shape and the slope is the bandwidth.  The split partial
traffic is constant over the length of the KV cache and therefore collinear
with the intercept inside one series, but it changes with the batch and with
the number of splits across the sweep, so the whole sweep can separate it.

#### 4.12.1 The vendor's decode is a line

| fit over 110 shapes | value |
|---|---|
| fixed cost | 53.08 us |
| bandwidth | 1488 GB/s |
| R2 | 0.99997 |
| residual rms | 5.49 us |

The vendor pays the same fixed cost and reaches the same bandwidth at one
request and at sixty four.  That is the target: a flat line, with no term
that grows with the batch.

#### 4.12.2 Our excess over the vendor is the traffic of the split partials

The decode kernel writes, for every (split, batch, kv head, query head), a
vector of `D` floats and four floats of log-sum-exp, and the merge reads them
back.  Those bytes are

    partial = 2 * (B * Hkv * GQ * splits * (D * 4 + 4 * 4))

and they are constant over the length of the KV cache.  Regressing the
excess of our fixed cost over the vendor's on those bytes gives

    excess = -1.88 us + partial / 657 GB/s      R2 0.954, t = 48

The intercept is zero within its error and the term is decisive.  The fixed
cost that grows with the batch is the round trip of the partials through
DRAM, and nothing else in the model is left to explain it.

#### 4.12.3 The bandwidth is a function of the number of CTAs

The decode kernel has one CTA per (batch, kv head, split), and the bandwidth
of the measurement depends on that number and on nothing else:

| CTAs | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 |
|---|---|---|---|---|---|---|---|---|---|---|
| GB/s | 202 | 391 | 764 | 1144 | 1338 | 1475 | 1514 | 1559 | 1573 | 1576 |

Two shapes that reach the same number of CTAs in different ways reach the
same bandwidth: one request with 64 splits and eight requests with 8 splits
are both 512 CTAs, and they measure 1133 and 1162 GB/s.  One request with 16
splits and two requests with 8 splits are both 128 CTAs, and they measure
393 and 391 GB/s.  The vendor's 1488 GB/s needs about 2048 CTAs, which is
what a batch of 256 requests, or one request with 256 splits, would give.

#### 4.12.4 The model chooses the number of splits, and it says the sweep stopped short

With the bandwidth curve and the fixed cost of a shape as a quadratic in the
number of splits, the time of every shape is a function of the number of
splits, and the minimum is computable.  Where the number of splits was
measured, the model picks the measured one and predicts its time to within
two percent.  Where it was not measured, it says:

| shape | model | measured best | gain over the same build |
|---|---|---|---|
| b64 gq4 KV 128 | 2 splits | 8 | +15.5 % |
| b64 gq8 KV 128 | 1 split | 8 | +12.8 % |
| b32 gq8 KV 128 | 2 splits | 8 | +7.2 % |
| b64 gq4 KV 512 | 4 splits | 8 | +5.1 % |
| b64 gq8 KV 512 | 2 splits | 8 | +4.2 % |
| b16 gq4 KV 128 | 4 splits | 8 | +4.3 % |
| b1 gq4 KV 32768 | 128 splits | 64 | +4.1 % |

**The gain of the first six rows is against another arm of the same build,
and that is not the comparison the table makes.**  The table routes a shape
to the vendor when this implementation is slower than the vendor, so the
comparison that matters is against the vendor.  At the shape of the first
row the best arm of every build is 100.4 us and the vendor is 76.8 us: we
are 31 % slower there, and the model says that two splits would bring the
same build to about 78 us, which is parity with the vendor and not a win.
Section 4.12.8 is the honest version, under the rule of the table.

The last row is above the range of the sweep, and it needed a merge that did
not exist: the merge of v7 keeps the maxima and the sums of the splits in
sixty four shared floats and gives one split to each lane, so a hundred and
twenty eight splits would silently drop the rest.  The merge of v8 answers
it, and section 4.12.7 is about that merge.

#### 4.12.5 The arms do not order the same way everywhere

At one request the eight warp merge of v7 is the champion, and at sixty four
requests with a short KV it is not: the measured time of the 128 key shape
is 123.1 us for v7b8 and 100.4 us for the one warp merge of v3.  The routing
table has to name an arm per shape, not per family.  The table of section
4.10 routes two classes to MMA today, both of them at one request, so this
does not change the shipped table; it changes what the table can say once
the batched classes are measured.

#### 4.12.6 What this changes in the campaign

`scripts/run_ceiling_campaign.sh` now runs the batched sweep with the
number of splits that was never probed, the sweep with the counts above
sixty four, and the model over both sweeps, so the campaign produces the
next list of probes instead of only the numbers.

#### 4.12.7 The merge above sixty four splits

The law of the CTA count asks for a hundred and twenty eight splits at one
request and a long KV, and the merge of v7 cannot take them: it keeps the
maxima and the sums of the splits in sixty four shared floats and gives one
split to each lane, so the splits it cannot stage are dropped and the result
is wrong with a time attached to it.

The merge of v8 gives every lane the splits `{lane, lane + 64, ...}` and
stages every split, indexed by the split, in the same shared arrays that the
reduction already reads.  The change is the staging loop and the size of the
two arrays; the order of the arithmetic is the order of v7, so for sixty four
splits or fewer the two are bit for bit the same kernel.

| what | value |
|---|---|
| shared memory, 64 splits, D=128 | 4640 B (the merge of v7: the same kernel) |
| shared memory, 128 splits, D=128 | 5152 B |
| shared memory, 256 splits, D=128 | 6176 B |
| shared memory, 256 splits, D=256 | 10272 B |
| register spills | none (the stack frame is 0) |

The shared memory grows slowly with the number of splits, because the array
of the partial sums of the warps is the larger part of it.  At 256 splits and
D=128 the merge of v8 uses 6176 B against the 4640 B of the merge of v7,
which is ten CTAs per PEU against fourteen.  The price is paid only where
the merge is used: above sixty four splits, which is one request and a long
KV.

The build is `mxmmadecv17`: the decode kernel of the champion compiled from
the source of the champion, unchanged, plus the merge of v8 in a new
translation unit, plus a new binding that sends the counts above sixty four
to the new merge.  Nothing that is frozen is touched, so the champion stays
reproducible, and the evidence of the champion keeps its identity.

What can be proved without a device is proved: every split is staged exactly
once, the butterfly over the per lane maxima recovers the maximum of the
group for every count up to 256, and the order of the arithmetic is the
order of v7.  What needs the device is the time.

Evidence: `docs/results/static_ledger_v8.json`,
`tests/test_combine_v8.py`.

The built objects, so the campaign measures the same bytes:

| shared object | sha256 |
|---|---|
| `mxmmadecv16_v7b8.so` (the champion, unchanged) | `660426a0c85f1dde23e3b836d770213ae13a53f12f0ff9f83108f7a951c50e0e` |
| `mxmmadecv17_v7b8.so` (the champion plus the merge of v8) | `199876e1697f6182fbf2618fa5719b2bbc3211ad421e14e2e485f563f8c757d5` |

#### 4.12.8 The rule of the table, and the price of its class key

The routing table does not compare an arm with another arm of this
implementation.  It compares an arm with the vendor, and it scores an arm
over the whole trajectory of a served request: a request with a prompt of P
and T generated tokens runs one decode step at every KV length from P+1 to
P+T, the steps are weighted by their time, and the score of the class is its
worst profile over the profiles of the deployment.

Scored that way, the model and the measurement agree where it matters, and
the levers of section 4.12.4 mostly disappear:

| class | measured arm | model arm | ceiling of a KV aware table | route |
|---|---|---|---|---|
| b1 gq4 | v7b8/64 +6.60 % | v7b8/32 +7.67 % | +10.24 % | mma |
| b1 gq8 | v7b8/32 +5.60 % | v7b8/32 +7.39 % | +8.77 % | mma |
| b2 gq4 | v7b8/32 -0.41 % | v7b8/32 +0.43 % | +0.43 % | vendor |
| b4 gq4 | v7b8/32 -8.41 % | v7b8/32 -9.01 % | -8.21 % | vendor |
| b16 gq4 | v3/8 -10.62 % | v3/8 -10.83 % | -10.03 % | vendor |
| b32 gq4 | v3/8 -13.62 % | v3/4 -14.12 % | -14.12 % | vendor |
| b64 gq4 | v3/8 -12.71 % | v3/4 -6.13 % | -6.13 % | vendor |

Three things come out of it.

**The lever of the large batch is worth nothing under the rule of the
table.**  A served request at sixty four requests spends its time at the
long end of the KV range, where this implementation is at parity with the
vendor, and the class stays with the vendor.  The ceiling of a table that
could follow the KV length does not reach it either: -6.13 %.  The "+15.5 %"
of section 4.12.4 was against another arm of the same build and never
reached the decision.

**The class key has a price, and it is worth measuring.**  The class is keyed
by (batch, gqa, head dim, kv heads, page size) and not by the length of the
KV cache, because the number of splits is baked into the captured graph.
The optimum of the number of splits moves with the length of the KV cache,
so a table that re-captures the graph when the KV length crosses a band does
not have that restriction.  Scored the same way, with the bands at the swept
KV lengths and only the arms that were measured:

| class | table of today | banded table | the price of the class key |
|---|---|---|---|
| b1 gq4 | v7b8/64 +6.60 % | **+11.62 %** | **5.02 points** |
| b1 gq8 | v7b8/32 +5.60 % | **+10.06 %** | **4.46 points** |
| b2 gq4 | vendor | vendor | 0 |
| b16 gq4 | vendor | vendor | 0 |
| b64 gq4 | vendor | vendor | 0 |

Five points of the operator against the 6.60 % that the table already wins:
the class key costs three quarters of the win, and it costs it at exactly the
two classes that are on the MMA backend.  With the arms of the model as well
the banded table reaches +12.56 % at b1/gq4, so the number of splits that
was never measured is worth about one point more.

The batches above one gain nothing from it, which is the same conclusion as
the row above: the lever of the large batch is worth nothing under the rule
of the table.

This is an architecture question and not a kernel question: the graph has to
be captured again when the KV length crosses a band, and the table has to
carry a band in its key.  Against the 28 % that the attention operator is of
a decode step, five points of the operator are about 1.4 % of the end to
end, which is the size of the win that the table already has.

**The model publishes its own error.**  Over the 112 measured arms of the
sweep the model is 2.72 points from the measurement on average and 22.4 at
the worst, and it picks the measured arm in 9 of the 14 classes.  Its
ranking inside the b1 class is wrong - it says 32 splits where the
measurement says 64 - so the model is a source of probes and not a source of
decisions.  The decision stays with the table, and the table stays with the
measurement.

One more thing falls out of the rule: the table depends on the request
profile of the deployment, and the profile is a product property.  With a
clamped deployment - a prompt of 256 and 64 generated tokens - the class
b2/gq4 becomes a class on the MMA backend at +8.88 %, and it needs no new
measurement, only a different table.

Evidence: `docs/results/decode_cost_model.json`,
`tests/test_decode_cost_model.py`.

Evidence: `docs/results/decode_cost_model.json`,
`docs/results/decode_traffic_model.json`,
`docs/results/route_table_d128.json`, `docs/results/route_table_b1_full.json`.

### 4.13 The instance and the repository had drifted, and the digest proved it

The instance of the ceiling session was destroyed for want of a renewal, and
the inventory of what came back with it turned up a file that is not the file
the repository holds.  The copy of `mma_decode_kernel_v16.cpp` on the
instance hashes to `c82484102422…` and the file in the repository hashes to
`81a1a17d99bf…`.  The two differ in one place: the code that
`MXFA_COMBINE_V7_MAX_GROUPS` compiles in.  The group limit was added to the
source at 16:40 on the 27th, in the commit that introduced the cooperative
merge, and the copy the instance had on disk was an earlier revision of the
same file.

**What that moves is the identity of a build, not a number.**  The recipe id
of the static screen is a hash of the source, the flags and the compiler, so
the recipe ids that the published ledger carries cannot be produced from the
repository:

| build | recipe in the published ledger | recipe from the source of the repository |
|---|---|---|
| `v3merge` | `068f4ae180d1f103` | `f3f817bc6611d051` |
| `v7b4` | `d70f53ad68f91679` | not screened |
| `v7b8` | `723ac97c06c0fe57` | `d726e964938ba613` |
| `v7b16` | `028eb933f82db018` | not screened |
| `v7b8g256` | `50ad05328bad5481` | `fd796be82ba63aaa` |

**The binary did not move.**  The group limit is compiled out when the limit
is zero, so the code of the champion is the same in both files, and the
objects that carry the measurements rebuild byte for byte on a fresh instance
with the same compiler, `mxcc 1.0.0 (6477545d4d)`:

| object | digest of the measured object | digest of the rebuild |
|---|---|---|
| `mxmmadecv16_nw1.so` | `5acd0a97…1f63` | `5acd0a97…1f63` |
| `mxmmadecv16_v7b8.so` | `660426a0…c50e0e` | `660426a0…c50e0e` |
| `mxmmadecv17_v7b8.so` | `199876e1…757d5` | `199876e1…757d5` |

The guard of the adapter compares the digest of the shared object and not the
recipe id, so a rebuilt champion passes the guard of the published table and
no measurement is affected.  The merge of v8 was never in that state: its
source hashes to `cfdc97655ccf…` in both places, and its ledger is the same
file in both places.

**The object with the group limit was never what its name says.**  The object
`mxmmadecv16_v7b8g256.so` of the old instance is the build of the source
*without* the group limit, under the name of the build with it.  Rebuilding
it from that source, with the same flags and the same name, reproduces
`a63b7e1e…879d4` byte for byte; the same source under the name of the
champion reproduces `660426a0…c50e0e` byte for byte, and the two objects
differ by forty bytes, which is the module name that is compiled in.  So the
adaptive behaviour - the cooperative merge above the limit, the merge of v3
below it - was designed and committed, and **was never compiled into an object
that was measured**.  The published table names two objects, the control arm
and the champion, and the sweeps and the end to end run used those two, so no
published number is wrong.  What was wrong is the sentence that says the
adaptive build is that object.

**What is done about it.**

* The campaign of the next instance builds the object with the group limit
  and records its digest, but gates only the two objects that carry a
  measurement: a gate on an object that nothing measures is a way to stop a
  run for no reason.
* That object goes into the batched sweep as a third arm, so the fallback is
  measured for the first time and the table can name it.
* The static screen of the source of the repository is published next to the
  one that was screened on the instance, so both are on the record:
  `docs/results/static_ledger_repo_source.json`.
* The rebuilds of the three objects that carry a measurement, and the digests
  of all four, are on the record in `docs/results/build_sha256.txt`.

### 4.14 The end to end run, and the arm the table named

The first campaign on the new instance (`session12`) reproduced the three
laws on the new die and then lost the end to end run by 1.6 percent.  The
loss was not noise and it was not the kernel: the table named the wrong arm
for the request that was served.  Finding that is worth more than the
number, because it says exactly what a routing table has to carry.

**The laws hold on the new die.**  The bandwidth probe of the first step
read 1611.2, 1437.4 and 1517.5 GB/s against the 1611.4, 1436.4 and 1516.2
GB/s of the card before the restart: the same die, to within 0.1 percent,
so the three laws carry over without a new calibration.

**The question of more than 64 splits is answered.**  The sweep over 64,
128 and 256 splits ran the new merge (v17) over the shapes of the served
request, and 64 splits won everywhere: the best arm of every shape is
`mma_s64_v17b8`, and neither 128 nor 256 splits ever won.  The gain of the
64 split arm over the vendor is +8.00 percent at 8192 tokens of a group
ratio of 4 and +7.29 percent at a group ratio of 8, and the vendor wins
from 24576 tokens on.  The adaptive build enters the batched sweep as a
third arm for the first time, and it does not change the answer.

**The new route table.**  Ten classes, two of them on our backend: one
request with a group ratio of 4 and one with a group ratio of 8, both with
32 splits of the champion.  The cost model of the vendor is reproduced on
the new sweep with an R2 of 0.99952, a fixed cost of 53.53 us and a
bandwidth of 1487 GB/s, against the 53.08 us and 1488 GB/s of the old
sweep, and the bandwidth as a function of the number of CTAs is the same
curve.

**The end to end run of the first campaign lost.**  Three rounds of the
vendor against the table, at the request of 8128 prompt tokens and 64
generated ones, so the KV length of the decode runs from 8129 to 8192:

| round | vendor tok/s | table tok/s | gain |
| --- | --- | --- | --- |
| 1 | 98.860 | 99.679 | +0.83 % |
| 2 | 102.368 | 99.634 | -2.67 % |
| 3 | 102.243 | 99.407 | -2.77 % |

The table was slower in two rounds of three.  The sweep says why, and the
sweep is right: at 8192 tokens the 32 split arm of the champion is 5.31
percent *slower* than the vendor, and the 64 split arm is 6.87 percent
faster.  The table named 32 splits because the lifetime rule scored the
arms over the request profiles of the campaign, and those profiles stop at
a KV length of 5120, where 32 splits really is the better arm.  The
profile of the request that was actually served was not among them.

**The design of the comparison was wrong as well.**  The campaign ran the
vendor first in every round, and the vendor was 3.5 percent slower on its
first run than on the two that followed it, while the table was stable to
0.3 percent.  A design that always puts one arm in the first position
cannot tell a real difference from the position.

**The balanced comparison.**  `scripts/run_e2e_ab.py` rotates the arms: with
three arms and three rounds every arm sits in every position exactly once.
The three arms are the vendor, the table of the first campaign (32 splits)
and the table of the workload (64 splits, built with the profile of the
request that is served and with the KV range of the deployment):

| arm | round 1 | round 2 | round 3 | mean | spread |
| --- | --- | --- | --- | --- | --- |
| vendor | 100.345 | 102.408 | 100.525 | 101.093 | 2.06 % |
| table, 32 splits | 100.000 | 100.005 | 99.726 | 99.910 | 0.28 % |
| table, 64 splits | 103.814 | 104.061 | 103.368 | 103.748 | 0.67 % |

The 64 split table wins every round: +3.45, +1.61 and +2.83 percent over
the vendor of the same round, and +2.63 percent over the mean of the
vendor.  The 32 split table loses every round.  The whole difference
between the two tables is one number in the table, and it is the number the
sweep measured.

**What a table has to carry.**  The number of splits is baked into a
captured graph, and the graph serves any KV length up to the extent it was
captured at, so a routing table is a claim about a KV range and not only a
claim about a shape.  The builder now publishes the range over which the
chosen arm is not slower than the vendor (`max_kv_len`), and the capture
refuses a graph that can serve past the range of the table
(`graph_profile_kv_extent_beyond_the_table`) and falls back to the vendor.
The extent of a capture is the width of its block table times the page
size, which is the maximum context of the engine: 16384 tokens at the
context of the first campaign, 8192 at the context of the third.

At a context of 8192 tokens the 32 split table is refused - its range ends
at 6144 - and the 64 split table is served, because its range ends at
12288.  The dispatch log of the refused arm has no `mma_split_decode` event
in it at all, which is the gate proving itself on the device.

A third campaign ran the three arms at a context of 8192 tokens, with the
gate in place:

| arm | round 1 | round 2 | round 3 | mean | median |
| --- | --- | --- | --- | --- | --- |
| vendor | 99.640 | 100.050 | 101.848 | 100.513 | 100.050 |
| table, 32 splits (refused) | 98.862 | 100.769 | 100.957 | 100.196 | 100.769 |
| table, 64 splits (served) | 104.055 | 103.090 | 104.153 | 103.766 | 104.055 |

The refused arm has no `mma_split_decode` event in any of its three rounds
and the served arm has 36 of them in every round.  The served table is
+4.43, +3.04 and +2.26 percent over the vendor of the same round, and +3.24
percent over the mean of the vendor: this is the configuration that can be
deployed, because the graph of its capture cannot serve past the range of
the table.

**The gain is a function of the context length.**  The operator sweep says the
MMA path wins by +18.67 percent at 1536 tokens of KV and by +6.87 percent at
8192, so the end to end gain could have been expected to shrink as the
context grows.  It does not, because the attention operator is a growing
share of a decode step.  The same three arms, at three contexts:

| context | vendor tok/s | our table tok/s | gain |
| --- | --- | --- | --- |
| 1536 | 113.671 | 114.982 | +1.15 % |
| 4096 | 107.177 | 110.886 | +3.46 % |
| 8192 | 100.513 | 103.766 | +3.24 % |

The path pays off from about four thousand tokens of context on, and the
table of the workload names 64 splits over the whole range.

**The model had to be fixed to say any of this.**  The fit of the fixed
cost is a quadratic in the number of splits, and past the point where it
turns over it predicts a cost that shrinks as the number of splits grows:
the model extrapolated to 256 splits and published a time of -2672 us and a
gain of 3841 percent, and the class ceiling of that model was a gain of
441 percent where the measurement says a loss of between 7 and 14 percent.
The model now says which number of splits it is allowed to talk about - the
range over which the fit still grows and stays positive - and every caller
goes through that range.

Two defects of the same kind were found in the same week.  The campaign's
model step lost the profiles of the served request, so the class
trajectories were empty and the KV segmented table was never computed.  And
two sweeps of the same shape replaced each other instead of merging their
arms, so the 64 splits of the champion were never seen next to the 128 and
256 splits of the new build - which is the comparison that the campaign of
the first instance was about.

**What the reproducibility comparison says.**  The two sweeps of the same
shapes, on the old card and on the new one, drift by a median of -0.53
percent over 234 arms.  Our own 208 arms drift by a median of -0.52 percent
and at most +0.43 percent.  The 26 arms of the vendor drift by a median of
-0.81 percent and at most +12.43 percent, and six of them drift by more
than 2 percent.  The uncertainty of the comparison against the vendor is
mostly the uncertainty of the vendor.

Evidence: `docs/results/route_table_session12.json`,
`docs/results/route_table_batched_session12.json`,
`docs/results/route_table_ns256_session12.json`,
`docs/results/route_table_repro_session12.json`,
`docs/results/decode_cost_model_session12.json`,
`docs/results/graph_profile_session12.json`,
`docs/results/graph_profile_session12_s32.json`,
`docs/results/graph_profile_session12_s64.json`,
`docs/results/session12_vendor_*.json`,
`docs/results/session12_table_*.json`,
`docs/results/e2e_ab_session13.json`,
`docs/results/e2e_ab_session14.json`,
`docs/results/e2e_ab_session15_k1536.json`,
`docs/results/e2e_ab_session15_k4096.json`,
`docs/results/session1*_*.json`.

### 4.15 The mechanism of the end to end gain, and the gate that had one end only

The end to end gain of the campaign and the operator level gain of the same
arm never matched one to one, and the two numbers disagreed in the wrong
direction at the long end of the range.  That is the question the campaign
could not answer, so the last runs of the instance were spent on it.

**Three runs closed it.**

| context | vendor tok/s | the table tok/s | gain | the sweep says |
| --- | --- | --- | --- | --- |
| 8192 (session14) | 100.513 | 103.766 | +3.24 % | the arm is 6.87 % faster |
| 12288 (session16) | 98.137 | 98.300 | +0.19 % | the arm is 1.66 % faster |
| 16384 (session16, experiment table) | 93.640 | 92.767 | -0.93 % | the arm is 0.74 % slower |
| 128 (session17) | 119.702 | 118.214 | -1.24 % | the arm is 5.29 % slower |

The sign of the end to end result follows the sign of the operator level
result at every context length, and at the two ends the magnitudes are close
as well.  The gain of the campaign is therefore **the difference of the
attention kernel, and nothing else**: there is no fixed overhead per layer
that our path saves and the vendor does not.  At 8192 tokens the arm saves
5.63 us per layer, which is 203 us per token over 36 layers, and the run
saves 323 us per token, the rest being the 1.2 times the engine pays over
the sweep because it reads the KV through a block table.  At 128 tokens the
attention does almost nothing and the table loses, which is what a pure
kernel difference has to do.

**The gate had one end only.**  A routing table names a KV range, and the
capture has to hold the baked decision to both ends of it.  The capture
checked the upper end and not the lower one, so an engine whose whole
context window was 256 tokens took the baked decision of a table that was
proven over 512 to 12288 tokens, and the table itself says the arm is 5.29
percent slower at 128.  The capture now checks the lower end too, and a
graph whose whole window is below the range of the table falls back to the
vendor.  The builder publishes the lower end as a field of its own, and the
capture reads it from the field or from the range of a table that was
published before the field existed.

**How much of the decode step is left.**  The null attention run of the
earlier session, where the attention returns zeros and the rest of the model
runs as it is, read 125.275 tok/s against the 100.396 tok/s of the vendor at
the same context.  The decode step of 9960 us is therefore about 7982 us of
model forward, which no attention work can change, and about 1978 us of
attention, which is 19.9 percent of the step.  At 8192 tokens the KV of one
layer is 33.55 MB, and reading it at the 1611 GB/s of the machine would take
750 us for the 36 layers, so the attention alone can still give about
+14 percent of the end to end throughput at that context.  The campaign has
taken 3.24 of it.  These two numbers come from the older session and are not
yet repeated on the new instance; the trace that would replace them is the
first thing the next instance has to run.

### 4.16 The trace of a real decode step, and the price of the split combine

The floor run of the earlier session said that a decode step of this model is
mostly the forward of the weights, but it was a run of another instance and it
did not say what the attention is made of.  The trace of the two arms of the
campaign says it exactly, kernel by kernel.

**The trace.**  `scripts/trace_e2e_worker.py` runs the engine of the campaign
with the multiprocessing of the engine off, so the profiler of the framework
sees the worker, and it profiles the cached pass, which is the part of the
request that is only decode.  The Chrome trace of the device kernels of the
vendor arm and of our arm are `trace_vendor.json` and `trace_mma_graph.json`,
and `scripts/analyze_trace.py` reads them.  Both runs carry 2268 calls of the
kernels of a layer, which is 63 decode steps times 36 layers.

**The floor, on this instance.**  The null attention run, where the attention
returns zeros and the rest of the model runs as it is, reads 125.745 tok/s,
so the forward of the weights is 7952.6 us of a token.  The run of the
earlier instance read 125.275 tok/s and 7982 us, so the two instances agree
to half a percent and the floor is a property of the model, not of the card.

**What the attention of a layer is made of.**

| per layer per step | the vendor | ours |
| --- | --- | --- |
| the kernel that reads the KV | `flash_fwd_splitkv_kernel` 39.49 us | `mma_decode_kernel` 40.55 us |
| the kernel that joins the splits | `flash_fwd_splitkv_combine_kernel` 21.23 us | `mma_combine_v7_kernel` 7.80 us |
| the whole attention | 60.72 us | 48.35 us |

**The gain of the campaign is the combine.**  Our kernel that reads the KV is
1.06 us *slower* than the vendor's, and the whole of the 12.37 us we save per
layer comes from a combine kernel that is 2.7 times cheaper than the vendor's.
The vendor's combine moves about a megabyte and should take 0.7 us at the
bandwidth of the machine; it takes 21.23 us, which is thirty times the roof,
and it is pure overhead that costs the vendor 764 us of every token, 7.8
percent of the step.

**The read rate is the next prize, and it is not ours yet.**  The KV of one
layer at 8192 tokens is 33.4 MB, so the vendor reads it at 1331 GB/s and we
read it at 1123 GB/s.  The bandwidth of the machine as a function of the
number of CTAs is the curve of the cost model, and 1150 GB/s is what 512 CTAs
can do: our grid is the batch times the KV heads times the splits, so at one
request and 64 splits it is 512 CTAs.  The vendor has more CTAs at the same
KV length, and that is the whole difference.

**But more splits do not pay.**  The sweep of the ns256 table says why: at
8192 tokens the 64 split arm is 76.54 us, the 128 split arm is 81.92 us and
the 256 split arm is 97.79 us, while the vendor is 83.20 us.  More splits buy
more CTAs and a faster read, and they pay for it in a combine that grows with
the number of splits.  The trace says the same thing: the read of our kernel
did not get faster when the split count doubled, the combine ate it.

**The ceiling of the attention, two ways.**

* The floor and the roofline: the step is 7952.6 us of model forward and
  1997 us of attention, and the KV of the 36 layers is 1.203 GB, which is
  747 us at the 1611 GB/s of the machine.  A step of 8700 us is 114.9 tok/s,
  which is **+14.4 percent over the vendor and +10.8 percent over the table
  of the campaign**.
* The trace: the attention of the vendor is 60.72 us per layer and the
  roofline of the same layer is 20.8 us, so the attention can still give
  1437 us of a token, which is the same 14 percent.

**What the fixed cost of the sweep really was.**  The cost model puts the
fixed cost of our arm at 45.37 us per layer and the bandwidth at 1123 GB/s.
The trace says the whole kernel takes 40.55 us, of which the read is 29.8 us,
so the real cost of a call is about 10.7 us and the other 35 us of the sweep
was the harness: the graph replay and the flush of the L2 that every sweep
pay.  The model was never wrong about the ranking of the arms, but its fixed
cost was about four times the truth, and a ceiling that is priced against it
would have been priced against a number that is not there.

### 4.17 The count was chosen on four values, and the output was copied for nothing

**The split count of the table was chosen on a grid of four.**  The sweep that
built the table of the campaign looked at 8, 16, 32 and 64 splits.  The grid of
the decode is the batch times the KV heads times the splits, so at one request
and eight KV heads 64 splits is 512 CTAs on a card with 104 SMs: 4.9 CTAs per
SM, which is not a whole number of waves.  A count that lands on a whole number
of waves need not be a power of two, and the sweep never looked.  Section 4.16
had already seen the shape of the prize: at 8192 tokens the 64 split arm was
76.54 us against 83.20 us for the vendor, and every count above 64 was worse,
because the read got faster and the combine ate it.  A count that is not a
power of two was not in that sweep at all, and the fine sweep below finds one
that beats the 64 by 5.2 points of the operator.

**The fine sweep.**  The v17 build was swept over 25 counts (8 to 256) at 13 KV
lengths (128 to 32768) for two group counts, and the v16 build was swept over
the 13 counts it can serve, as the control.  The two builds share the decode
kernel and differ in the merge, so every count they share has to give the same
answer.  They do: the difference between the two runs of an arm tracks the run
to run drift of the vendor baseline, which moved by -4.35 % to +4.24 % between
the two runs, and the drift moves the arms with it.  **No arm of the 384 fails
the quality gate of 1e-3**, so the counts that win are also the counts that
are right.

**What the count wins at.**  The table of the campaign is for one group count,
the other one is here because it was measured in the same run.

| KV tokens | 128 | 512 | 1024 | 1536 | 2048 | 3072 | 4096 | 6144 | 8192 | 12288 | 16384 | 24576 | 32768 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| the best count | 8 | 40 | 32 | 48 | 48 | 56 | 52 | 80 | 88 | 88 | 88 | 92 | 92 |
| against the vendor | +6.4 % | +9.4 % | +17.3 % | +22.6 % | +13.7 % | +17.4 % | +15.6 % | +13.6 % | +12.7 % | +10.9 % | +7.1 % | +8.4 % | +6.8 % |

**The count that wins grows with the context.**  It is 8 at 128 tokens and 92 at
32768, and at the context of the campaign it is 88, which beats the 64 of the
published table by 5.2 points of the operator.  The table takes one count for a
class, so the count of a table is a compromise, and the compromise depends on
the request the deployment serves: a table that keeps the five profiles of the
campaign takes 52, a table that drops the short request takes 88, and a table
of the served request alone takes 88.

**The tables.**  Three tables came out of the sweep, and the class of the second
group count moves from the vendor to the tensor-core backend, which the
published table could not do: at 8192 tokens the best count of that class wins
by 14.2 % against the vendor, and the published table routed it to the vendor
because its best count was 0.5 % slower.

**The copy that the output did not need.**  The trace of section 4.16 has one
more thing in it that the breakdown of the kernels did not show: between the
merge of a layer and the first kernel of the next layer there is a device to
device copy of eight kilobytes.  It is there once per layer per step, 2267
times in the run of the trace, it takes 11.84 us, and it is 4.5 % of the device
time of the whole step.  Eight kilobytes at the bandwidth of the machine is
five nanoseconds, so the cost is not the copy but the launch of it: a copy that
small has a fixed cost of about ten microseconds on this card, which is a fifth
of the time the attention itself takes.

The copy exists because the kernel wrote into a buffer of its own and the
result was copied into the buffer of the caller.  The kernel can write into the
buffer of the caller directly, and it does now.  The vendor attention cannot
avoid its copy: the interface of the vendor kernel returns a new tensor, so the
comparison stays fair.

**What the copy was worth.**  The end to end run of the round before the copy
was removed and the round after it, three arms and three rounds each, the arms
in a rotated order so that every arm sits in every position once:

| arm | the round before | the round after | against the vendor of its round |
| --- | --- | --- | --- |
| the vendor | 100.25 tok/s | 100.20 tok/s | - |
| 64 splits (the published table) | +3.79 % | +7.03 % | +7.03 % |
| the mixed table, 52 splits | +4.86 % | - | - |
| 88 splits (the new table) | - | +8.55 % | +8.55 % |

The vendor arm is the same code in both rounds, and it moved by 0.05 %, which
is the run to run spread of the instrument.  The 64 split arm moved by 3.2
points, and that difference is the copy: it was 11.84 us per layer per step of
device time that no longer exists.  The new table is worth another 1.5 points
on top of it.

**The trace at the new operating point.**  The same trace, at 88 splits and
with the copy gone:

| | before (64 splits) | after (88 splits) |
| --- | --- | --- |
| the decode kernel | 40.55 us | **35.58 us** |
| the split merge | 7.80 us | 8.16 us |
| the copy of the output | 11.84 us | **0** |
| the attention of one layer | 60.19 us | **43.74 us** (-27.3 %) |
| the device to device copies of the run | 2304 (27.5 ms) | **36 (0.71 ms)** |
| the device time of the run | 662 ms | **563 ms** |

The 36 copies that are left are one per step and are not ours.  The merge is
now the second largest thing we own: 8.16 us against 35.58 us of decode, 18.7 %
of the attention of a layer.

**The merge of the long context ran the loop of the runtime.**  The trace names
the kernel that did the merge: `mma_combine_v8_kernel<0, 8, 128>`.  The zero is
the split count of the template, and a zero means the runtime loop.  The merge
of v8 has a template for every power of two - 1, 2, 4, 8, 16, 32, 64, 128,
256 - and every other count falls back to the loop that reads the splits one
at a time.  The counts that win at a long context are 52, 88 and 92, and none
of them is a power of two, so **the count that the fine sweep found was
paying for the slow path of the merge**.  The merge of v9 has a template for
every count of the sweep and splits the dimensions of a group over more CTAs,
which is the other half of the story: the merge of v8 gives one CTA to one
group, and a group is one (batch, KV head, query head), so the grid of the
merge is 32 CTAs on a card with 104 SMs.

**The ceiling of the attention, corrected.**  Section 4.16 put the ceiling at
+14.4 % of the end to end, and that number was the memory roof of the KV
cache.  It is not the binding constraint, and the trace says why: our kernel
that reads the KV takes 35.58 us and the vendor's takes 39.49 us, so both of
them stand against the same wall.  The wall is not the scatter of the pages of
the KV cache: the sweep with the pages in order instead of scattered gives
71.7 us against 71.9 us for the scattered one, so the pages make no difference
to our kernel, and the vendor arm of the same two sweeps moved by 7 % between
them, which is the run to run noise of the instrument.

So the ceiling of the attention is not the memory roof but the wall the vendor
stands against, and the prizes that are left in it are the merge and the
copy.  The copy is gone.  The merge is not: it is a fifth of the attention of
a layer, it runs the loop of the runtime at the counts that win, and it can
only use 32 of the 104 SMs of the card.

**The merge of v9: both of the routes are closed by measurement.**  Five arms in
one sweep, interleaved, over four cases and five counts: the merge of v17
against the merge of v9 with one CTA per group, with two, with four, and with
sixteen warps.  Every arm passes the quality gate (2e-05 to 3e-05 against the
vendor, and the gate is 1e-3), so the merge of v9 is right; it is not faster.

| arm | 88 splits, gq 4, 8192 tokens | against the merge of v17 |
| --- | --- | --- |
| v8, one CTA per group | 0.0724 ms | - |
| v9, one CTA per group, and a template for every count | 0.0722 ms | **-0.35 %** |
| v9, two CTAs per group | 0.0737 ms | +1.77 % |
| v9, four CTAs per group | 0.0794 ms | +9.54 % |
| v9, one CTA per group, sixteen warps | 0.0753 ms | +3.89 % |

The first row of that table is the answer.  Giving the merge a template for
every count that the table uses changes nothing, so **the count was not what
the merge was paying for**: the split count of the table running the runtime
loop of the merge is a true observation and it does not cost anything.  The
second and the third rows are the other way round: **the merge is not bound by
the number of groups**, because giving a group more CTAs costs more than it
saves - the dimensions of a head are then read in narrower pieces, and every
CTA repeats the reduction.

So the merge of v9 is not a faster merge, and section 4.2 was right: **the
merge is a launch cost and not an arithmetic cost**.  The arithmetic of the
merge is already free; what is left of it is the price of launching a kernel
that moves a megabyte.  The two ways to take that price away are to fuse the
merge into the decode, which was measured in v15 and rejected because the
merge loses its parallelism, and to overlap the merge with something else,
which has nothing to run next to it: the merge of a layer is followed by the
projection that consumes its result.


**The warp count of the decode, at the counts of the table.**  Section 4.8.4
says that the warp count is part of the routing decision: one warp per CTA is
the right choice in the serving regime and two warps per CTA is the right
choice in the single request regime.  The regime of the campaign is the single
request one, so the build of the table was the one with one warp - and that
was worth measuring again at the counts of the fine sweep, which are counts
that no earlier measurement had used.  Three builds, one sweep, eight counts,
four cases:

| build | its best count | 8192 tokens, gq 4 | against the vendor |
| --- | --- | --- | --- |
| one warp per CTA (the champion) | 88 | 0.0719 ms | **-13.3 %** |
| two warps per CTA | 24 | 0.0778 ms | -6.2 % |
| four warps per CTA | 24 | 0.0919 ms | +10.8 % |

Two warps per CTA is much better than one warp per CTA *at the same count*:
0.0804 ms against 0.1042 ms at 22 splits, because a CTA of two warps covers
the same keys with half the CTAs and the wave is filled with the same number
of warps.  It does not reach the champion, and the reason is the shared
memory: a CTA of two warps needs twice as much of it, the card has 64 KiB of
it per AP, and the wave therefore holds six warps per AP instead of seven.
The four warp build does not fill the wave at all.

So the decode is at its configuration: one warp per CTA, and the count that
the fine sweep found.


### 4.18 The eighth CTA per AP, and the count that comes with it

**The count and the layout are the same question.**  The grid of the decode is
the batch times the KV heads times the count, and at one request with eight KV
heads the count is also the number of waves.  The champion keeps seven CTAs per
AP alive, so one wave is 728 CTAs and the count that fills it is 88.  The
counts around it fall off a cliff: 104 counts is 832 CTAs, which needs a
second wave of 104 CTAs on 104 SMs, and the arm at 104 is the worst arm of the
whole sweep (0.0822 ms against 0.0724 ms at 88).

**The eighth CTA per AP.**  The champion keeps seven CTAs per AP alive because
the shared stride of 128 puts four lanes on every bank of the K fragment read.
The swizzled layout stores the element (row, col) at the column
`col ^ (8 * (row & 15))`: the permutation only touches the bits above the two
that a four-half group needs, so the 16-byte staging stores and the narrow
fragment reads stay aligned, and the sixteen rows of the K read land on
sixteen different banks.  The build is the champion with one switch changed
(`MXFA_SWIZZLE=1`), the frozen source is not touched, and the shared memory of
a CTA falls from 9216 bytes to 8192.

In the serving regime that build was measured and rejected: the kernel is
bandwidth bound there and the extra CTA is worth about one percent.  **The
single request regime is not bandwidth bound**, and that is the regime of the
campaign, so the build was measured again here, at the counts that fill the
new wave:

| case | the champion | the swizzled build | against the vendor |
| --- | --- | --- | --- |
| 8192 tokens, gq 4 | 88 counts, 0.0719 ms | **104 counts, 0.0701 ms** | -13.0 % -> **-15.2 %** |
| 12288 tokens, gq 4 | 88 counts, 0.0840 ms | **96 counts, 0.0817 ms** | -9.9 % -> **-12.4 %** |
| 8192 tokens, gq 8 | 52 counts, 0.0755 ms | **52 counts, 0.0737 ms** | -10.1 % -> **-12.2 %** |
| 12288 tokens, gq 8 | 88 counts, 0.0876 ms | **88 counts, 0.0860 ms** | -8.1 % -> **-9.7 %** |

**The cliff is gone.**  At 8192 tokens the swizzled build is 0.0714 ms at 52
counts, 0.0712 ms at 88 and 0.0701 ms at 104, where the champion is 0.0727 ms
at 52, 0.0719 ms at 88 and 0.0814 ms at 104 - the count of 104 is the worst
arm of the whole sweep of the champion and the best arm of the swizzled build.
The count of a table is a compromise between the lengths of a class, and a
build whose best count is a plateau is a better building block for a table
than a build with a single sharp count.

**The warps and the layout cannot be had at the same time.**  A CTA of two
warps needs twice the shared memory, so the swizzled build with two warps
keeps three CTAs per AP alive and is 11 % slower than the champion at every
count.  The card has 64 KiB of shared memory per AP and the decode needs 9216
bytes of it per warp, which is the whole of the arithmetic of this section:
the count of a wave is the product of the CTAs per AP and the count per CTA,
and at one request the only free variable is the number of CTAs per AP.

### 4.19 The end to end run of the four arms, and the count that the served request wants

**The operator sweep and the served request do not order the counts the same
way.**  The sweep of section 4.18 says that at 8192 tokens and four query heads
per key head the swizzled build is fastest at 104 counts: 0.0701 ms against
0.0712 ms at 88 and 0.0717 ms at 52.  The end to end run says the opposite.
Four arms, four repeats, and every arm sits in every position exactly once, so
the position cancels out of the comparison:

| arm | the table it names | median tok/s | against the vendor |
| --- | --- | --- | --- |
| vendor | none | 101.473 | - |
| s88v17 | the table of the long context, the champion build, 88 counts | 108.729 | +7.15 % |
| **swz52** | **the swizzled build, 52 counts** | **109.586** | **+8.00 %** |
| swz104 | the swizzled build, 104 counts | 108.688 | +7.11 % |

The spread of every arm is in the result file, and it is 0.4 % to 1.1 %, so the
0.79 % between the two swizzled arms is outside the noise of the arms
themselves.  The table of 52 counts wins.

**Why the two orders differ.**  The sweep times one attention call with the KV
cache cold and the pages scattered; the end to end run times a served request
of thirty six layers, and the merge of the splits is paid once per layer.  The
merge reads the partials of every split, so its cost grows with the count:
the trace of section 4.17 measured 8.16 us at 88 counts.  A count of 104 asks
the merge for twice the partials of a count of 52, and in the served request
that price is paid thirty six times per step, while the decode saving of the
higher count is paid once.  **The count that the operator wants is not the
count that the served request wants**, and the second one is the number that
ships.

**The explanation of this paragraph was wrong, and section 4.21 says
why.**  The merge of the splits is 0.0927 us per count for the thirty six
layers of one token and not for one layer, so it is 0.06 per cent of the
time of a token and it cannot pay for a difference of the size that was
observed.  What decides the count is the parallelism of the splits, and the
count axis of session 35 measured it end to end: at the served profile the
end to end number does not tell 48, 52 and 104 counts apart, and the count
that is too small is the one that shows.

**What this does to the tables.**  The table of the long context names the
champion build at 88 counts and is worth +7.15 % end to end.  The table of the
swizzled build at 52 counts is worth +8.00 %, and it is the table that covers
the KV lengths 128 to 12288 with a worst case of +13.89 % (section 4.18).
The table of the swizzled build at 104 counts covers 512 to 12288 with a worst
case of +15.42 %, and it is the worse table end to end.  **A table with the
better worst case is the worse table**: the worst case is a property of the
class, and the served request is a property of the request.

**The count of the table is a deployment decision, not a kernel decision.**
Every count that the table may name has to be measured end to end, and the
measurement is not the sweep.  That is the open direction this campaign
leaves behind, and it is a direction with a device and an hour in it, not a
direction with a new kernel in it.

**Where the gain comes from, and it is not only the kernel.**  The operator
sweep says that the swizzled build at 8192 tokens is 13.7 per cent faster
than the vendor in the time of one attention call, and the decode and the
merge of the splits are 17.64 per cent of the device time of a token, so the
sweep alone predicts about 2.4 per cent of the time of a token.  The end to
end run shows a token that is 7.7 per cent shorter, which is 8.3 per cent
more tokens per second, and the difference is not noise.  It is the copy.

The trace of section 4.17 shows that the vendor attention returns a new
tensor, that the caller has to copy it into its own buffer, and that this copy
is 11.84 us per layer per step.  The output of one layer is 8 KB at a batch of
one, so this copy is latency and not bandwidth, and its launch is on the host,
where the device waits for it.  The backend of this campaign writes into the
buffer of the caller, and the copy is zero.

The trace of the table of the campaign itself - the swizzled build at 52
counts - says what a layer of the attention costs in the service: 37.61 us of
decode and 6.33 us of merge for the arm, against the 40.55 us and 7.80 us that
the trace of section 4.17 measured for the vendor, and the copy of the vendor
on top of that.

| what an arm saves, per layer per step | the time |
| --- | --- |
| the attention call itself, in the service | 4.41 us |
| the copy of the output, on the device | 11.84 us |
| the launch of the copy, on the host | about 4.9 us |
| the total | about 21.1 us |

Thirty six layers of that are 0.76 ms of a token of 9.93 ms, and the end to
end run of the count axis measured 109.100 tokens per second against 100.738
of the vendor, which is the same 0.76 ms said the other way round.

**More than half of the gain of this campaign is a copy that the campaign did
not know it was removing.**  The rest is the attention kernel, and the two do
not scale the same way.

The copy is paid per layer per step whatever the length of the context is,
while the attention call grows with the length of the KV cache.  The copy is
therefore the larger half of the gain at a short context and the smaller half
at a long one, and the gain itself should grow a little with the context,
because the part that grows faster than the time of a token is the part that
the kernel wins.  The end to end run at 16384 tokens is the measurement of
that.

The copy does not scale with the batch in the way that the attention does.
One copy serves the whole batch, and its 11.84 us is latency, so at a batch of
sixty four it is paid once per layer per step for sixty four requests and it
is a sixty fourth of the cost per request.  The attention call reads the KV of
every request on every step, so it grows with the batch.  **The advantage of
this campaign should therefore be larger in a batch than it is in a single
request**, and the next session measures it.
### 4.20 The first run of a session, and the four numbers that a table is

Two facts came out of reading the run of section 4.19 again, and both of them
belong to the instrument rather than to the operator.

**The first run of a session pays for the clocks of the machine.**  The
vendor ran in the first position of the first round and measured 100.395
tok/s, against 101.600, 101.659 and 101.345 in the three rounds after it: the
first run of the session is 1.19 % below the median of the other three.  The
three other arms sat in the second, the third and the fourth position of that
first round, and every one of them stayed inside its own spread, so the cost
is paid once, by the run that opens the session, and not by the position of
an arm inside a round.  The baseline paid it and the arms did not, so the
number of section 4.19 is 0.14 points too high: against the median of the
three warm runs of the vendor the table of 52 counts is +7.86 %, and against
their mean it is +7.93 %.  Nothing in the run is wrong because of this - the
order was rotated and every arm sat in every position exactly once - it is
the reading of the number that has to carry it.  **The first run of a
session is not a measurement**, and the count axis of the next session opens
with a warm up run that is thrown away.

**A routing table is four numbers and a fingerprint.**  The loader of the
table keeps the classes of the payload, and for a class the runtime reads the
route, the count, the build and the two ends of the KV range; the fingerprint
of the build has to match the file on the disk.  Nothing else is read at
runtime: not the improvement of the class, not the improvement by KV length,
not the request profiles, not the gating block.  Two things follow.  The
first is that the improvement numbers of a table are a claim about a build
and a count, so a table that names another count does not carry them: the
copies that the count axis uses have them taken out, and they are marked as
measurement tables.  The second is that an arm that was quietly replaced by
the vendor cannot be told from its throughput; it can only be told from the
dispatch log, which is why the guard of the count axis reads the count that
the runtime really used out of every run of every arm.

**The count of a table is a decision, and the runtime can be told to
disagree with it.**  The adapter honours `MXFA_GRAPH_SPLITS`, an override of
the count of the class, and it honours it before it checks anything else.
The harness of the end to end run removes that variable from the environment
of every arm on purpose, so that a variable left over from an earlier
experiment cannot make an arm measure something other than its table says.
The override is the instrument for the measurements that compare counts
inside one captured graph; the count axis is the other way of doing the same
thing, one table per count, so that the table and the run cannot disagree.

### 4.21 The count that a served request wants, and the law behind it

The operator sweep of section 4.18 swept the counts 52, 88, 96, 104 and 112
at every KV length of the range, and it says that at 8192 tokens and four
query heads per key head the swizzled build is fastest at 104 counts.  The
end to end run of section 4.19 says the opposite: the table that names 52
counts is the fastest one.  Both numbers are right and they are about
different things, and the count that a table names had never been measured
end to end.  This section is that measurement: nine arms, six rounds, the
order rotated, a warm up run thrown away, and a guard that has to pass
before any of the numbers is read.

**What the guard is for.**  A table whose fingerprint does not match the
shared object on the disk does not fail: the runtime reads the fingerprint,
finds another artifact, and serves the vendor.  An arm that was quietly
replaced by the vendor measures the vendor, and the comparison becomes a
comparison of the vendor with itself, and it looks like a result.  The guard
reads the count that the runtime really used out of the dispatch log of
every run of every arm, and it checks the token by token match with the
vendor.  A run that fails the guard is not a result.

**The law, and the law that was wrong.**  The trace of session 24 measured the
merge of the splits at 8.16 us at 88 counts, and the merge grows with the
count at 0.0927 us per count.  That number is the whole cost of the merge,
per token, for the thirty six layers of the model: a table that moves from 52
counts to 112 counts pays 5.6 us more of merge per token, which is 0.06 per
cent of the 9855 us that a token costs.  **The merge is not what decides the
count.**  The campaign had believed otherwise, and it had built a model of the
count on the merge - the cost of a layer is the decode of the sweep plus
0.0927 us per count - and that model says that more counts are always worse,
and that a table should name the smallest count that covers the range.  The
model was wrong, and the sweep of section 4.18 is what says so.

**What decides the count is the parallelism of the splits.**  Between 52
counts and the count that wins, the slope of the time of a layer of the
swizzled build is:

| KV length | the count that wins | the slope per count | what 52 counts costs against the winner |
| --- | --- | --- | --- |
| 4096 | 52 | - | 0 % |
| 6144 | 96 | -0.018 us | +1.2 % |
| 8192 | 104 | -0.025 us | +1.8 % |
| 12288 | 96 | -0.099 us | +5.1 % |
| 16384 | 104 | -0.163 us | +8.5 % |
| 24576 | 104 | -0.261 us | +10.8 % |
| 32768 | 104 | -0.364 us | +12.3 % |

The sign of the slope is the whole of it.  Below 6144 tokens a split has too
little work to pay for itself, so more splits are slower; above it, the
decode of a long context is exactly what the splits buy, and the slope turns
negative and keeps turning.  **The count that a request wants is the count
that buys enough parallelism to cover the KV cache, and that count grows with
the context.**  The merge was never the price of that parallelism; it is a
tenth of a per cent of it.

**The law says 104 counts at the served profile of the campaign, and the run
of section 4.19 says 52.**  The law and the run disagree at the one point
where both of them have a measurement, and the difference between them is
what this section has to settle.  What it cannot be is the merge, because the
merge cannot pay for a difference of the size of the one that is observed.

**The sweep says the same thing at every length, and for every build.**
The improvement of every arm of the swizzled build against the vendor, at
four query heads per key head:

| KV length | 52 counts | 88 counts | 96 counts | 104 counts | 112 counts |
| --- | --- | --- | --- | --- | --- |
| 1024 | **+15.5 %** | +9.6 % | +7.8 % | +7.8 % | +0.5 % |
| 2048 | **+13.7 %** | +9.4 % | +8.6 % | +7.7 % | +1.3 % |
| 8192 | +13.6 % | +13.9 % | +12.4 % | **+15.2 %** | +14.6 % |
| 12288 | +7.7 % | +11.5 % | **+12.4 %** | +11.8 % | -3.8 % |
| 16384 | +4.9 % | +10.2 % | +11.0 % | **+12.9 %** | +12.2 % |
| 32768 | -1.9 % | +7.1 % | +7.0 % | **+10.7 %** | -15.1 % |

The best count walks from 52 at a thousand tokens to 104 at thirty two
thousand, and the count that is best at one end is not even valid at the
other: at 32768 tokens a count of 52 is slower than the vendor and a count
of 112 is slower by fifteen per cent.  The same walk is there for the
champion build and at eight query heads per key head.

**A count that is invalid at one end of a range is invalid for the whole
table.**  The gate of the lifetime rule is a worst case rule over the range
that the table covers, and that is why the class of eight query heads per
key head of the table with the long coverage belongs to the champion build
and not to the swizzled one: at 1024 tokens the champion is 0.4 per cent
ahead of the swizzled build at the count that survives the long end, and at
the short end the count that wins is one that is negative at 32768 tokens.
**The count of a table is a compromise of a range, and the compromise of one
range is not the compromise of another.**

**The cliff behind the walk is not the same cliff for the two builds.**  A
count of 112 costs the swizzled build 8 to 28 per cent at the short lengths
and only 1 per cent at the long ones, and it costs the champion build 6 to
14 per cent at the short lengths and 14 to 20 per cent at the long ones.  The
swizzled build can carry more counts than the champion build can at a long
context, and it is the champion build that falls off at 88 counts, which is
why the table with the long coverage names that count for the class of eight
query heads.  **The limit of a count is a property of the build and of the
length together, and not a number that can be quoted alone.**  What causes
the fall is not established here: the segment of the KV cache that a split
owns is shorter when the count is larger, and the layout of the swizzled
build wants sixteen rows of a tile, and a segment that does not fill a tile
pays the whole cost of one for a part of it.  That is a hypothesis that the
sweep supports and does not prove.

**So the count is not a number of the kernel, it is a number of the
request.**  It is the count that buys enough parallelism for the length of
the context that the request has, and a table names one count for a whole
range of lengths, so the count of a table is a compromise of a deployment
and not a property of a build.  The next section is where that compromise
bites hardest.

### 4.22 The coverage of the table was a choice, not a limit

The table of the campaign covers the KV lengths 128 to 12288.  It was built
with `--max-kv-len 12288`, and the sweep of section 4.18 measured the
swizzled build at 16384, 24576 and 32768 tokens as well.  That sweep says
that the kernel is still ahead of the vendor at the top of the context
window of the model:

| KV length | the vendor | the best arm of the swizzled build | the gain |
| --- | --- | --- | --- |
| 8192 | 0.0827 ms | 104 counts | +15.2 % |
| 12288 | 0.0932 ms | 96 counts | +12.4 % |
| 16384 | 0.1050 ms | 104 counts | +12.9 % |
| 24576 | 0.1267 ms | 104 counts | +11.1 % |
| 32768 | 0.1508 ms | 104 counts | +10.7 % |

**The coverage of the table is therefore not a property of the kernel: it is
the number that was given to the builder.**  The gate of the runtime is
what turns it into a cliff rather than a slope.  A table names the two ends
of the KV range it was proven over, and a graph whose extent is past the
upper end falls back to the vendor, because the decision of a captured
graph cannot be taken back at replay time:

    extent  8192   -> splits=52    graph_profile_class_match
    extent 12288   -> splits=52    graph_profile_class_match
    extent 16384   -> splits=None  graph_profile_kv_extent_beyond_the_table:16384>12288
    extent 24576   -> splits=None  graph_profile_kv_extent_beyond_the_table:24576>12288
    extent 32768   -> splits=None  graph_profile_kv_extent_beyond_the_table:32768>12288

A deployment that serves a context above 12288 tokens is served by the
vendor, while the kernel is ten per cent ahead of it there.  **The cliff of
the table costs the whole advantage above it, and it is not a limit of the
work.**

The table with the long coverage, built with the recipe of the table of the
campaign and with one request profile more, covers the KV lengths 512 to
32768: the whole context window of the model.  Its improvement curve holds
all the way up - +15.4 % at 8192, +12.5 % at 12288, +12.3 % at 16384,
+11.6 % at 24576 and +10.2 % at 32768 - and the lifetime rule names 104
counts for the class of the served request.  The two classes of that table
are not the same, and the difference is the shape of the model: the class of
four query heads per key head is the swizzled build at 104 counts over 512 to
32768, and the class of eight is the champion build at 88 counts over 1024 to
32768, because the champion is ahead of the swizzled build at the short end
of the range and the rule is a worst case rule.  The worst cases of the two
classes are +8.13 % and +5.48 %, and both of them are below the +13.89 % of
the table of the campaign: **the long table is the table of a long context,
and it is the worse table at the short end, which is why there are two of
them and not one.**  The lengths from 128 to 511 are served by the table of
the campaign alone: the long table is -10.98 % at 128 tokens and even at 512
it is exactly level with the vendor.

The count of the long table is not the count of the table of the campaign,
and the reason is the one of the section above: the score of the lifetime
rule is the worst profile, and the profile of 16384 tokens changes the
score.  The count of a table is a compromise, and the compromise of a
deployment that serves long contexts is a different one from the compromise
of a deployment that serves short ones.

There is a third constraint that the table does not show, because it lives in
the loader rather than in the builder.  The table is flattened into a
dictionary whose key is the shape class -- the batch, the group of the query
heads and the head dimension -- and the KV length is not a part of that key
(`integrations/vllm/decoder_adapter.py`, the loader of the profile).  Two
entries of the same shape class therefore cannot both live in one table: the
second one replaces the first.  The KV length of a table is the range it was
proven over, not a dimension it routes on.

And the gate reads the extent of the graph, not the length of the request.
The extent is the width of the captured block table times the page size, so
it is fixed when the graph is captured and it is the longest context the
graph can ever serve.  The upper gate therefore compares the longest context
the engine may ever run against the range of the table, and the choice
between the two tables of this campaign is made by the `max_model_len` of the
engine, not by the request that happens to arrive:

    max_model_len  8192 -> the table of the campaign, 52 counts
    max_model_len 12288 -> the table of the campaign, 52 counts
    max_model_len 16384 -> the long table, 104 counts
    max_model_len 32768 -> the long table, 104 counts

This is the reason the cliff is a cliff and not a slope.  It is also the
reason the two tables cannot be merged by writing a wider class: the loader
holds one entry per shape, so a table that named a different count for each
KV range would have to change the shape of the table itself.  That change is
small, it is in the table and in the adapter and not in the kernel, and it is
the next thing to build.

### 4.23 The batch axis: the grid is the resource, and the count is how it is divided

The end to end number of section 4.19 is a number about a single request,
and the table of the campaign says so itself: every class of batch eight and
above is routed to the vendor, because the backend was slower than the
vendor from batch eight upwards in the sweep of session twelve, which was
made with the builds of that day.  Two things were never measured there:
the swizzled build, and the counts that a batch wants.

**The grid is the resource.**  The grid of the decode is (batch, kv heads,
splits), and the card holds a wave of CTAs.  At batch one and 52 counts the
grid is 416 CTAs, and all of the parallelism of the attention comes from the
splits, because the batch offers none.  At batch sixty four and one count
the grid is 512 CTAs, and all of the parallelism comes from the batch,
because the splits are not needed to fill the card.  **The count of the
splits is not a number of the kernel: it is how the parallelism of the grid
is divided between the batch and the splits.**  The sweep of session twelve
shows that division moving.  The count that wins is between 4 and 32 at
batch eight and between 1 and 16 at batch sixty four, and it falls as the
batch rises, which is what the grid says it has to do.

**And the vendor has the same blind spot, in the other direction.**  The
heuristic of the vendor fills the card with the splits: the count is chosen
so that the batch times the heads times the splits covers the streaming
multiprocessors, and when the batch and the heads already cover them, the
heuristic asks for one split and no splitting at all.  **That heuristic does
not read the length of the context.**  The sweep of section 4.18 says that
the count that is right at 32768 tokens is 104 and the count that is right at
1024 tokens is 52, and the heuristic of the vendor names one count for both,
so it is either overpaying the merge at the short end or short of parallelism
at the long one.  **The campaign is ahead of the vendor by ten to fifteen per
cent at every length of the range, and part of that is the vendor leaving
the card idle where this campaign does not.**

**And the backend loses where the batch is.**  Against the vendor at batch
eight and above, the best arm of the builds of session twelve is between
-12 % and +0 %, and only the tiny KV lengths stay positive.  Two mechanisms
were possible, and the sweep of session thirty seven was made to tell them
apart: the merge of the splits, which reads a partial per split and a
partial per request, so its cost grows with the batch while the saving of
the decode comes from the bandwidth of the KV and does not; and the grid,
which at a batch of sixty four is already full of parallelism and cannot pay
for the splits that the count asks for.  **The sweep answers it with the
counts, because the two mechanisms do not predict the same counts.**  And a
third answer is in the sentence above: a vendor whose heuristic asks for one
split at a batch of sixty four is not losing to a kernel that is slower, it
is losing to a kernel that was measured.

**The count axis of section 4.21 and this section are the same law.**  The
count is how the parallelism of the grid is divided between the batch and
the splits, and the count that a request wants is the count that buys
exactly the parallelism that the batch does not provide.  A batch provides
more of it than a single request does, so the count that a batch wants is
smaller.  **This is why a table of the campaign names one count for one
shape: the count is a compromise of a shape and of a deployment, and the
shape has two axes, the length of the context and the size of the batch.**


**The reason for the route has changed, and the route has not.**  The batch
axis was routed to the vendor because a sweep of session twelve said that the
backend was slower there, and because the fault of section 4.26 made every
measurement of it end in a crash instead of a number.  The fault is fixed in
section 4.27, and the end to end measurement of the batch axis with the fix
is in that section as well.  It says that the two halves of the gain still
cancel in a batch:  the copy that the batch saves does not grow with the
batch, and the attention that the batch loses does.  **The tables of the
campaign route every class of a batch above one to the vendor, and the reason
for that is now a measurement and not a crash.**
### 4.24 What ships

Three rows leave this session, and they are three classes of deployment and
not three versions of one thing.

| the shape | the table | the build | the count | the coverage | the worst case |
| --- | --- | --- | --- | --- | --- |
| one request, contexts up to 12288 | the table of the campaign | swz | 52 | 128 to 12288 | +13.89 % |
| one request, contexts above 12288 | the table with the long coverage | swz | 104 | 512 to 32768 | +8.13 % |
| the same, at eight query heads per key head | the table with the long coverage | v17 | 88 | 1024 to 32768 | +5.48 % |
| batches of eight and above | the table of the batch axis | v21 | 48 at eight, 16 at sixteen and thirty two | 4096 to 8128 tokens | -1.24 % |

The first row is the table of the campaign: the swizzled build at 52 counts,
the best of the counts at the context of the campaign, and the table that
the end to end run of section 4.19 measured.

The second row is the one that is new.  A deployment that serves a long
context gets nothing out of this work today, because the table of the
campaign refuses the graphs whose extent is above 12288 tokens, and the
kernel is still ten per cent ahead of the vendor there.  The table with the
long coverage covers the whole context window of the model.

The third row is the limit of the work, and it is written into the table
rather than hidden: at a batch of eight and above the attention call of the
backend is slower than the attention call of the vendor, the copy of the
output of the vendor that the backend does not make does not grow with the
batch, the two cancel, and the table says so and routes those classes to the
vendor.  **The crash that stood in the way of this measurement is fixed in
section 4.27, and the row above is a measurement and not a failure to
measure.**  **The number of the campaign is a number about a single request,
and it is quoted as one.**

**The count of a table is a compromise of a shape.**  The count that a
request wants is a function of the length of its context and of the size of
its batch, and a table names one count for one shape, because the count is
baked into the captured graph and the decision of a captured graph cannot
be taken back at replay time.  The two tables are two compromises, and which
one a deployment wants is a question about the contexts that it serves.

### 4.25 The next ceiling: a count that is decided per call, not per capture

The law of section 4.21 says that the count a request wants is the count that
buys enough parallelism to cover the KV cache, and that this count walks to
the right as the context grows: 52 counts at a thousand tokens, 104 counts at
thirty two thousand.  The table cannot walk, because a captured graph has one
count in it and the decision of a captured graph cannot be taken back at
replay time.  **The compromise of the table is the price of that decision,
and the price is measurable.**

The sweep of section 4.18 measures it, because it measured every count at
every length:

| KV length | the count that wins | the count a long table has to name | what the wrong count costs |
| --- | --- | --- | --- |
| 1024 | 52 | 104 | 9.1 % |
| 8192 | 104 | 104 | 0.0 % |
| 32768 | 104 | 52 | 14.0 % |

The two ends are where the money is.  A table that names 104 counts for a
deployment whose contexts are short gives every split too little work to pay
for itself, and a table that names 52 counts for a deployment whose contexts
are long does not have enough parallelism to read the KV cache at all.  In
the device budget of the campaign, where the decode and the merge of the
splits are 17.64 per cent of the time of a token, this is **1.6 to 2.5 per
cent of the end to end number**, and it is the last of that budget that is
ours.

**There is a second reason, and it is sharper.**  The count of the swizzled
build does not degrade gracefully when it is too large.  At 32768 tokens the
swizzled build at 112 counts is 28.9 per cent slower than the same build at
104 counts, while the champion build at 112 counts is only 19.2 per cent
slower than its own best:

| build | the best count | 112 counts | what 112 costs |
| --- | --- | --- | --- |
| swz | 104 | 0.1736 ms | +28.9 % |
| v17 | 88 | 0.1700 ms | +19.2 % |

The walk of the best count has a cliff behind it, and the cliff of the
swizzled build is nearer.  A table that names one count for a whole range
cannot be certain that it names a count on the safe side of that cliff at
every length of the range, and the campaign has the evidence of one that was
not: at 32768 tokens a count of 52 is slower than the vendor by 1.9 per cent,
and a count of 112 is slower by 15.1 per cent, while the count between them is
10.7 per cent ahead.

**What the campaign had believed about this, and what the source says.**  The
campaign had believed that the count was a compile time constant of the
shared object, and that closing the gap needed a kernel that owns its work:
a fixed number of CTAs that claim their slice of the KV cache from an atomic
counter.  **That belief was wrong, and it was wrong in the direction that
makes the work cheaper.**  The decode kernel divides the key tiles of a
sequence by the count at runtime -
`tiles_per_split = (ntiles + num_splits - 1) / num_splits`, where `ntiles`
comes from the sequence length that the call actually has - and the merge
takes the count of the splits at runtime as well,
`ns = (STATIC_SPLITS > 0) ? STATIC_SPLITS : num_splits`.  The count is a
parameter of the launch, not a property of the binary, and the atomic
claiming was never needed: the slices are already divided at runtime, and the
count only says how many of them there are.

And the runtime already has two paths, and the difference between them is the
whole of the problem.  In the graph path the count comes from the routing
table and is baked into the graph:
`splits = max(1, min(limit, graph_splits))`, with the selection
`forced_graph_profile`.  In the eager path the count is
`max(1, min(limit, tiles))`, where `tiles` is the number of key tiles of the
sequence the call actually has - **so the eager path already lets the count
follow the length of the context, up to its ceiling.**  What it does not do is
choose the count that the law of section 4.21 says is the right one: it holds
the ceiling for every length above the point where the tiles reach it.

**So the ceiling is three lines of an adapter and one measurement.**  The
eager path exists, it is reachable with a flag on the harness
(`enforce_eager`), and its count is already a function of the length of the
call: `_mma_split_count` returns `max(1, min(limit, tiles))`, where the tiles
are the key tiles of the sequence the call has.  What it needs to become the
decision the law asks for is a rule that maps the length of the call to the
count that the law names, and that is a lookup in the adapter and not a
kernel.  **The profile cannot carry that lookup**, and the reason is worth
stating because it looks like it should: a profile matches an exact shape,
`kv_len == shape.kv_len`, on purpose, so that a measurement is never silently
extrapolated.  The length of a decode grows by one token per step, so no
profile of a few lengths can serve it, and the rule has to live in the
adapter instead.  Keeping the graph and making the count follow the
call is the harder version: the count would have to move into a scalar in
device memory, with the grid launched at the ceiling of the build and every
CTA leaving if its own split is beyond the count of the call.  That is a new
shared object in the v18 family and it does not touch the frozen sources, and
it is the version that pays for the atomic counter the campaign had thought
was needed in the first place - except that it does not, because the slices
are divided at runtime anyway.

**And the rule is already written down by the sweep.**  The count that wins,
for the swizzled build:

| KV length | 128 | 512 | 1024 | 2048 | 4096 | 6144 | 8192 | 12288 | 16384 | 24576 | 32768 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| at four query heads per key head | 52 | 52 | 52 | 52 | 52 | 96 | 104 | 96 | 104 | 104 | 104 |
| at eight query heads per key head | 52 | 52 | 52 | 52 | 52 | 52 | 52 | 88 | 104 | 104 | 104 |

That table is what the eager path would need, and it is the sweep of section
4.18 written down.  A count of 52 is the right answer for everything below
6144 tokens, and above it the answer is between 88 and 104.  The two groups
are not the same, and that is the same reason the long table names the
champion build for the class of eight query heads per key head: the group of
eight has more parallelism of its own to give, so it wants fewer counts.

**The industry has the same knob and the same blind spot.**  The vendor of
the card exposes the count of the splits as a parameter of every call, and
its heuristic fills the card with it: the number of splits is chosen so that
the batch times the heads times the splits covers the streaming
multiprocessors, and when the batch and the heads already cover them, the
heuristic asks for one split and no splitting at all.  **That heuristic does
not read the length of the context**, and the length of the context is
exactly what the count of this campaign is a function of.  What to do when
the cache is configured for the longest context and the request is much
shorter than that is an open question in the upstream repository
(`flash-attention`, issue 841), and the answer that this campaign has is a
table that names one count for a range, with the cost of the compromise
written down in section 4.21.

**And that is the difference between the vendor and this campaign, in one
line.**  The vendor recomputes the count at every launch, so it has no
cliff: a short request gets the count it wants, because the count was never
baked into anything.  This campaign bakes its count into a CUDA graph, and
that is the whole of the compromise of the table.  **The eager path of this
runtime bakes nothing, so it has the property of the vendor, and the
session that prices the graph says what that property costs.**

**And the price of both of them is one number that has never been
measured.**  The eager path gives up the CUDA graph, and the graph is worth
the launch overhead it removes - the campaign has an idle share of 9.3 per
cent in the device time of a token, of which the part that belongs to the
attention is a fraction, against a gain of 1.6 to 2.5 per cent for a count
that moves.  **The price has to be measured before the work, not after it,**
and it is measured by running the same arms with the flag on and off.
**Section 4.28 measures it:  sixty per cent of the tokens, and not the two
points that the idle share of the device predicted.**

**What it is worth.**  About two points of the end to end number, and it is
the last two points that belong to the attention.  The larger levers are
elsewhere: the GEMV of the weights is 60 per cent of the time of a token and
its own bandwidth efficiency is worth five to eight points, and that is a
different discipline and a different campaign.  **This is the next ceiling of
the attention, and it is worth about a tenth of the one that was just found
outside it.  It is also, unlike that one, a matter of a rule and of a
measurement rather than of a kernel.**
### 4.26 The batch axis of the end to end decode

**Every end to end number of this campaign is a single request.**  One request
reads the whole weight file for every token it produces, so the weights are
60 per cent of the time of a token and the attention is 17.64 per cent of it,
and the advantage of the tensor core decode is diluted by everything else that
the token does.  A server does not work that way.  The weight file is read once
for the whole batch, and the KV of every request is read on every step, so the
attention grows with the batch and the weights do not.

**The trace says what that does to the gain.**  The decomposition of section
4.19 gives the time of a step of the vendor at a batch of N as

| the part of a step | the time at a batch of N |
| --- | --- |
| the weights | 5.913 ms, and it does not grow |
| the attention and its merge | 1.738 ms at a batch of one, and it grows with N |
| the rest - the sampling kernels, the write of the KV cache, the empty time | 1.778 ms, and it is held constant |
| the copy of the vendor output | 0.426 ms, and it does not grow |

The copy is 11.84 us per layer per step for the whole batch, and the output of
one layer is 8 KB at a batch of one, so that copy is latency and not bandwidth.
The backend of this campaign writes into the buffer of the caller and the copy
is zero.  So the gain of the arm, against the vendor, is

    (the attention of N requests that the kernel wins) + (the copy of the vendor)

over the time of the step of the vendor.  With the operator level improvement
of 13.7 per cent at 8192 tokens, the model of the trace gives

| the batch | the gain of the model |
| --- | --- |
| 1 | 6.7 % |
| 8 | 10.6 % |
| 16 | 11.8 % |
| 32 | 12.6 % |

**The model says that the advantage of this campaign is larger in a batch than
it is in a single request, and that it nearly doubles at a batch of eight.**
Two effects push it up and one holds it down.  The attention grows with the
batch and the kernel wins on the attention, and the copy is paid once for the
whole batch instead of once per request.  What holds it down is that the
weights do not grow, so the attention can only ever be a part of the step.

The model holds the rest constant, which is conservative: the empty time of
the device is smaller in a batch than it is in a single request, because the
device is not waiting for the host between the steps.

**And the tables of the campaign route every batch above one to the vendor.**
Both published tables send batch eight and above to the vendor, and the reason
is in the record: the only measurement of the batch axis of this campaign was
session twelve, it was made with the builds of that day, and it said that the
backend is slower than the vendor from batch eight upwards.  That measurement
never swept the count of the splits, and the grid of the decode is (batch, key
heads, splits), so the parallelism of the batch replaces the parallelism of
the splits: the counts that win at batch one are far too many at batch sixty
four.

**Session thirty seven re-measured the batch axis with the swizzled build and
with the counts that a batch wants, and it confirmed the record.**  The sweep
is the operator level, so it does not see the copy of the output of the
vendor, but it does say how much slower the attention call of this campaign is
than the attention call of the vendor at a batch above one, at the count that
the sweep chose for that batch:

| the batch | the count that the sweep chose | the build | the attention call against the vendor |
| --- | --- | --- | --- |
| 8 | 48 | swz | -5.60 % |
| 16 | 16 | swz | -3.00 % |
| 32 | 16 | swz | -0.33 % |
| 64 | 16 | g256 | +0.38 % |

So the attention call of this campaign is slower than the vendor's from a
batch of eight upwards, and the copy of the output of the vendor is worth
11.84 us per layer per step and does not grow with the batch.  **The two
halves of the gain of this campaign do not scale the same way, and they are of
the same size at a batch of eight: the copy that the batch saves is worth
0.445 ms per step and the attention that the batch loses is worth 0.46 ms per
step.**  The prediction above and the account below say the same thing from
two sides, and they were both written before the end to end run of the batch.

**The prediction of the model was wrong, and the account of the sweep was
right.**  The model of the trace said that the gain would grow to 10.6 per cent
at a batch of eight.  The end to end run of the batch says that the two halves
cancel: the copy that the batch saves is worth 0.445 ms per step and the
attention that the batch loses is worth 0.488 ms per step, so the net is
negative.  The model of the trace held the attention of the batch constant in
its share of the step, and that is the one thing that does not hold: the
attention is a much larger part of a step in a batch, and the copy is a much
smaller part of it.  **The number of the campaign is the number of the single
request, and the batch does not multiply it.**

**And the end to end run of the batch found a fault in our own kernel.**  The
arm of the tensor core decode did not finish at a batch of eight, of sixteen or
of thirty two: the run returned an illegal memory access in the decode kernel,
while the vendor arm of the same tier did finish.  The service of this campaign
had never run the tensor core decode at a batch above one before, because both
tables of the campaign route every class of a batch above one to the vendor, so
this is the first time that the path of this campaign met a batch above one.
The bisection of the operator level that reproduced the fault is below, and it
says that the fault is in the decode kernel and not in the swizzle.

The section below is the end to end measurement of it.

| the batch | the requests | the context | the count | the build | the vendor | the arm | the gain | the operator level | the gap of a step | the copy of a step | the account |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| b1 | 1 | 8128 tokens | 52 | swz | 101.476 tok/s | 111.077 tok/s | +9.46 % | - | - | 0.445 ms | - |
| b8 | 8 | 8128 tokens | 32 | swz | 455.256 tok/s | **the run did not finish** | - | -5.94 % | +0.488 ms | 0.445 ms | -0.25 % |
| b16 | 16 | 8128 tokens | 16 | swz | 635.091 tok/s | **the run did not finish** | - | -3.00 % | +0.442 ms | 0.445 ms | +0.01 % |
| b32 | 32 | 4096 tokens | 8 | g256 | 1217.718 tok/s | **the run did not finish** | - | -6.75 % | +0.553 ms | 0.445 ms | -0.41 % |

**What happened at a batch above one.**  The arm of the tensor core decode did not finish at a batch of 8, 16, 32: the run returned an illegal memory access in the decode kernel, and the vendor arm of the same tier did finish.  The service of this campaign had never run the tensor core decode at a batch above one before, because both tables of the campaign route every class of a batch above one to the vendor.

**The fault is in our own kernel, and it is now pinned down.**  The bisection of the operator level that reproduced the fault calls the same kernel with the same numbers and changes one argument at a time:

| the argument | the result |
| --- | --- |
| a batch of one, the rows of the block table as long as the sequence needs | it runs |
| a batch of eight, the rows of the block table as long as the sequence needs | it runs |
| a batch of eight, the rows as long as the pool allows, zeros in the slots the sequence does not use | it runs |
| a batch of eight, the rows as long as the pool allows, the page ids of a dead request in the slots the sequence does not use | **it faults** |
| the same, with one split instead of many | it runs |
| the same, with the build of the champion instead of the build of the swizzle | **it faults** |

So the fault needs three things at once: a split count above one, rows of the block table that are longer than the sequence needs, and page ids in the tail of those rows that no pool holds.  The kernel of this campaign reads the page id of a tile without a bound on it, so a page id of a dead request becomes an address far outside the cache, and the read faults.  The build of the champion faults the same way, so the fault is in the decode kernel and not in the swizzle that the champion of the campaign adds to it.

**Why the service reached it and the operator bench did not.**  The bench of the operator level builds a block table whose rows are exactly as long as the sequence needs, so the tail of a row is never read.  The service hands the kernel a block table whose rows are as long as the pool allows, and the slots that the sequence does not use hold the page ids of the requests that used the row before.  The trace of the service shows the rows: eight requests, five hundred and twelve pages wide, at eight thousand tokens of context.

**What this says about the tables.**  The two tables of the campaign route every class of a batch above one to the vendor, and this fault is the reason that they were right to.  It is not a reason to keep them that way: the fault is in one line of one kernel, and the fix is to bound the page id of a tile, which the kernel already does for the other builds of the campaign.  **The fix, and the end to end number that it unlocks, are in section 4.27.**

**The single request is the number of the campaign.**  At a batch of one the gain is +9.46 per cent, and that is the number that the tables of the campaign are built on.

**And the two halves of the gain cancel in a batch.**  The operator level says that the attention call of the arm is slower than the attention call of the vendor by -6.75 per cent at a batch of 32, and the trace says that the copy of the output of the vendor is 12.37 us per layer per step and that the backend of this campaign does not copy at all, so the copy is worth 0.445 ms per step of the whole model and it does not grow with the batch.  The two are of the same size, so they cancel: the attention is a much larger part of a step in a batch, and the copy is a much smaller part of it.
### 4.27 The rule that a service needs, and the recipe that a build needs

Section 4.26 measured the batch axis of the end to end decode and found a
fault: at a batch of eight the arm of the tensor core decode returned an
illegal memory access in the decode kernel, in the first pass of the replay
of the graph, while the vendor arm of the same tier finished.  The bisection
of that fault was made at the operator level, with a probe that calls the
same kernel with the same numbers and changes one argument at a time.

**The fault needs three things at once.**  A split count above one, rows of
the block table that are longer than the sequence needs, and page ids in the
tail of those rows that no pool holds.  The build of the champion faults the
same way, so the fault is in the decode kernel and not in the swizzle.

| variant | the arguments | the champion | the v21 decode |
| --- | --- | --- | --- |
| A | one request, the tight rows of the bench | runs | runs |
| B | eight requests, the tight rows of the bench | runs | runs |
| C | eight requests, the wide rows of a service, zeros in the tail | runs | runs |
| D | eight requests, the wide rows, the page ids of a dead request in the tail | **faults** | runs |
| E | the same, the lengths ragged | **faults** | runs |
| F | the same, the lengths uniform | **faults** | runs |
| G | the same, one split instead of 48 | runs | runs |
| H | the same as D, the build of v17 of the campaign | **faults** | - |

**The mechanism is a bound that is on the wrong side.**  The helper that
reads the page ids of a tile bounds the *index* of the page id with the
stride of the row of the block table, and it does not bound the *value* at
all.  A service hands the decode rows that are as long as the pool allows,
and only the first pages of a row belong to the request that owns it, so the
slots of a row that the request does not use hold the page ids of the
requests that used the row before.  A split count above one cuts a sequence
into slices that do not divide it, so the last slices start past the end of
the sequence:  with 508 tiles and 48 splits the last split starts at tile
517.  The prologue of such a split reads the page ids of the tile it stages
before it knows whether the split has a tile at all, and the page id it
reads there belongs to a request that is gone.  The address it turns into is
outside the cache, and the read faults:  **the engine dies, not the
request.**  The bench never met it because the bench builds the rows of its
block table exactly as long as the sequence needs, so the tail of a row is
never read.

**The rule that fixes it asks a question that needs nothing new.**  A page
belongs to a sequence when its first key is inside the sequence, so the page
id of a tile may be read exactly when the tile has a key inside the
sequence, that is when the first key of the tile is below the length of the
sequence.  The kernel already holds the first key of the tile (it is the
argument of the helper) and the length of the sequence (it is what the mask
of the softmax uses), so the check costs one comparison and no value that the
decode does not already hold:  no division, no running time bound of its
own, and no dependency that the decode did not already have.  A tile whose
first key is at or above the length of the sequence has no key to attend to,
its page id is not read, and the keys of that tile are masked out of the
softmax anyway.

The **v21 decode** is the champion with that one rule.  The v16 source is
frozen, so the v21 source is written out of it by
`csrc_native/make_v21_source.py`, and the difference is forty one lines:
thirty added and eleven removed.  Two siblings of the rule were written from
the same base as controls.  The **v20 decode** bounds the page id with the
number of pages the sequence needs instead, which needs a division that the
rule does not need, and the **v22 decode** is the v20 bound with that
division replaced by a shift.  All three are in the tree, the v20 and the
v21 both pass the eight variants of the probe above, and all three are
within three per cent of the champion.

The numbers of the two geometries have to be the same, because the pages of a
request are the first pages of its row in both, and the probe that runs the
same tensors twice says they are:  **the wide rows of a service give the
numbers of the tight rows of the bench, bit for bit, at a batch of eight
with ragged and with uniform lengths, and at a batch of sixteen and of
thirty two with ragged lengths, while the champion faults on the same
tensors.**

**The rule is free.**  The gate that measured it put the champion and the
three builds in one sweep, of forty shapes, with the recipe of the champion
on all of them, so that the sweep itself is the control:

| the build | the worst case against the champion | the error against the champion |
| --- | --- | --- |
| v20 | +2.08 % | 3.05e-05 |
| v21 | +2.79 % | 3.05e-05 |
| v22 | +1.57 % | 3.05e-05 |

Every arm is finite and the difference of the numbers is at the level of the
precision of the reduction.  **A bound on the page id is not a cost; it is a
rule that a service needs and that the campaign did not have.**

**The first gate of the rule was wrong, and what it was wrong about is worth
more than the rule.**  The gate said that the bounded builds are three to
eighteen per cent slower than the champion.  The rule is not the cause:  the
recipe of the champion carries `-DMXFA_WARP_BARRIER=1`, which turns the
barrier of the CTA into the barrier of the warp, and the build script of the
champion does not carry it by default.  **Every build that the script makes
without it is seventeen per cent slower, whether its source is the source of
the champion or the source of the rule.**  The recipe is the one of session
twenty nine:

```
MXFA_V10_NOPRED=1 MXFA_V12_VFRAG_EARLY=1 MXFA_SWIZZLE=1 MXFA_NWARP=1 \
  bash build_mma_v19.sh _swz -DMXFA_WARP_BARRIER=1
```

and it rebuilds the shared object of the campaign **byte for byte**
(sha256 `06fb67d410d912e5446940de6767cd4bb91d317e69d3a0e4e89f55da3ad231ed`).
Two builds of the same source with the same names in the same directory are
byte for byte the same object as well, so the build is reproducible and the
flag was the only difference.  The new build scripts of this session,
`csrc_native/build_mma_v20.sh` and `csrc_native/build_mma_v21.sh`, carry the
flag by default, so a rebuild of the rule is a rebuild of the champion's
recipe and not of a slower neighbour.

The campaign had already paid for this flag and written it down:  the
negative records hold the line "the first v7 builds, without the champion's
warp barrier, the decode 74.2 us against 68.6 us for the champion".  What
that line did not say is that **the build script of the champion does not
carry the flag either**, so that every rebuild of the champion from the
script is a build without it.  A recipe that lives in the session that
built the artifact and not in the build that rebuilds it is a recipe that
loses.

**And the instrument has a rule of its own.**  The state of the card drifts
between the sweeps:  the shared object of the campaign measured 0.0724 ms at
nineteen twenty five and 0.0850 ms at nineteen thirty one, with the file
unchanged, and four sweeps of the same file back to back measured 0.0850,
0.0855, 0.0860 and 0.0847 ms, which is six tenths of a per cent.  **A
comparison across two sweeps is not a comparison.**  The sweep of the
benchmark measures every arm of a case in one round and repeats the round,
so the arms of a case share the state of the card, and the tables of the
campaign, which are built from one sweep each, are sound.  The end to end
numbers of two different sessions are not comparable for the same reason:
the +8.30 per cent of the count axis and the +9.46 per cent of the batch
axis were measured in two sessions, and the state of the card is part of
the difference between them.

**And the fix turns the batch axis into a number.**  The end to end run of
session forty one repeats the tiers of session forty in one session, with the
v21 decode in the table, and it adds the swizzled build as a third arm of the
single request tier, so that the cost of the bound is measured against the
build that carries no bound, on the same machine and in the same session.

| the tier | the requests | the context | the count | the vendor | the swz | the v21 | the gain | the cost of the bound |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| b1 | 1 | 8128 tokens | 52 | 101.587 tok/s | 111.088 tok/s | 111.208 tok/s | +9.47 % | +0.11 % |
| b8 | 8 | 8128 tokens | 48 | 456.831 tok/s | - | 451.167 tok/s | -1.24 % | - |
| b16 | 16 | 8128 tokens | 16 | 635.843 tok/s | - | 636.907 tok/s | +0.17 % | - |
| b32 | 32 | 4096 tokens | 16 | 1227.224 tok/s | - | 1232.588 tok/s | +0.44 % | - |

**Every tier finishes.**  The arm of the tensor core decode ran at a batch of
eight, of sixteen and of thirty two, which is the first time that it has run
there at all, and the guard of the session passed:  the vendor arm never
reached the tensor core decode, every arm that names it did, and the tokens
of every arm are the tokens of the vendor, one for one.  The single request
tier gives +9.47 per cent here against the +9.46 per cent of session forty,
so the two sessions agree at the end to end even though the operator level of
the card drifts between them.

**And the bound is free end to end.**  The swz arm of the single request tier
is the champion, which carries no bound, and the v21 arm is the champion with
the rule:  111.088 tok/s against 111.208 tok/s, which is +0.11 per cent.
**The rule that a service needs costs a tenth of a per cent of the tokens of
a service, and it is the rule that makes the service run.**

**And the gain of the campaign does not grow with the batch.**  It is +9.47
per cent at a batch of one, and it is -1.24, +0.17 and +0.44 per cent at a
batch of eight, of sixteen and of thirty two.  **The number of the campaign
is the number of the single request, and now it is a measured number and not
a limit of the measurement.**  The account of section 4.26 named this before
the fix was in:  the copy that the batch saves is worth 0.445 ms per step and
does not grow with the batch, and the attention that the batch loses is worth
0.488 ms per step at a batch of eight and does grow with it.  The account put
the batch axis at -0.25, +0.01 and -0.41 per cent, and the measurement says
-1.24, +0.17 and +0.44.  **All three are inside a point and a half of zero,
which is the cancellation and not a gain, and that is what the account said
would happen.**

### 4.28 The price of the graph

Section 4.25 named the last unknown of the campaign:  the price of giving up
the captured graph, which is the price of a count that is decided per call
instead of per capture.  The campaign had estimated that price at about two
points of the end to end number, on the strength of the idle share of the
device, and it had never measured it.  **This section measures it, and the
estimate was a measurement of the device mistaken for a measurement of the
runtime.**

| the count | the captured graph | the eager path | the price of the eager path |
| --- | --- | --- | --- |
| 52 | 109.765 tok/s | 41.410 tok/s | -62.27 % |
| 104 | 108.428 tok/s | 43.471 tok/s | -59.91 % |

**Both arms ran the count they name.**  The guard of the session reads the
count out of the dispatch log of every run of every arm, and it fails if an
arm did not run the count it names, or if the tokens of the arm are not the
tokens of the vendor, one for one.  The graph arm ran the count of the
routing table and the eager arm ran the count of the operator, and the
tokens of both arms are the tokens of the vendor.  The two arms differ in
one thing:  the engine captures a CUDA graph in one of them and does not in
the other.  The spread of the eager arm at 52 counts is 9.94 per cent over
its two rounds, which is the noise of a path that waits for the device, and
the two counts agree on the price to two points.

**And the price is not the launch overhead of the device.**  The estimate of
section 4.25 came from the idle share of the device, 9.3 per cent of the time
of a token.  The measured price is more than six times that, and the reason
is in the runtime and not in the capture.  **The eager path reads the length
of the KV from the device, once per layer per token, with
`cache_seqlens.max().item()`, and a device to host copy is a
synchronisation**:  the host waits for the device to drain before it can
dispatch the next layer, so the pipeline of the thirty six layers is broken
and the time of a token becomes the sum of the layers instead of their
maximum.  The captured graph never reads the device, because its count comes
from the host side table, and that is what the price is made of.

**So the price of the graph is the price of the synchronisation of the eager
path.**  The count of the eager path does not have to come from the device:
the helper that computes it already takes the length as an argument, and the
length is known on the host.  **The count that is decided per call, which
section 4.25 named as the next ceiling of the attention, is worth about
sixty per cent of the tokens today, and it is worth nothing at all until the
eager path stops synchronising with the device.**

**Correction:  section 4.30 measures this price again, after the
synchronisation was fixed, and the attribution of this section is wrong by a
factor of ten.**
### 4.29 The weight GEMV: the half of the step that nobody measured

Section 4.1 said that the weight GEMV is about sixty per cent of the time of a
token at a batch of one.  It was a number from a cost model about a kernel
nobody here wrote: the vendor's own `b16gemvt`.  **This section measures it,
and the measurement closes the line.**  The weight GEMV of this model runs at
1408 GB/s, which is 87.4 per cent of the read peak of the card, and it is
faster than a pure read of the same bytes in the same structure.  There is
nothing left to win inside it at bfloat16, and the ceiling of the decode is
now measured on both of its axes.

**The traffic is fixed by the model.**  Qwen3-4B in bfloat16 reads 8.045 GB of
weights per decode step: 4.022 G parameters, 100.9 M of them per layer across
the thirty six layers, and 389 M of the head.  At the 1611 GB/s read peak of
the C500 that is 4.99 ms of a step, and that is the roofline of the weight
GEMV.

**The trace of the running server says what is actually paid.**  The weight
GEMV calls come in a cycle of exactly 145 calls, and the cycle repeats
exactly sixty three times in the window of the trace: one head, and four
projections for each of the thirty six layers.  That is the shape of a decode
step, and it is not the shape the first micro benchmark of the weights used -
that one measured every matrix on its own and added the times up, which is
253 calls for the same step.

| the matrix | the shape of the call | the time of a call | the bytes of a step | the bandwidth | the read peak |
| --- | --- | --- | --- | --- | --- |
| the fused qkv | gemvt<64> | 24.10 us | 1.132 GB | 1305 GB/s | 81.0 % |
| o_proj | gemvtwave<512> | 18.46 us | 0.755 GB | 1136 GB/s | 70.5 % |
| the fused gate and up | gemvt<128> | 67.13 us | 3.586 GB | 1484 GB/s | 92.1 % |
| down_proj | gemvtwave<64> | 35.85 us | 1.793 GB | 1389 GB/s | 86.2 % |
| lm_head | gemvt<128> | 475.65 us | 0.778 GB | 1636 GB/s | 101.5 % |
| **the step** | 145 calls | **5715 us** | **8.045 GB** | **1408 GB/s** | **87.4 %** |

The head measures *above* the read peak of the campaign, which is worth a
sentence: 1611 GB/s is a probe, not a wall.  The two small projections are the
only place where the line is not near the roofline, and their gap is worth at
most 260 us of a step, 2.8 per cent of a token, if they ran at the rate of the
big ones.  That is the smallest target left in the campaign.

**The whole step, from the same trace.**  Sixty three steps of 9.33 ms of wall
clock, which is 107 tok/s with the profiler on, against the 111 tok/s of the
end to end run of the campaign: the trace is the same engine.

| the line of a step | the device time | the share |
| --- | --- | --- |
| the weight GEMV | 5.715 ms | 61.4 % |
| the attention, the decode kernel and the combine | 1.583 ms | 17.0 % |
| everything else, the norms, the rotary, the silu, the copies | 1.368 ms | 14.7 % |
| the device idle | 0.651 ms | 7.0 % |

**And the first micro benchmark, which said 14.541 ms per step, was wrong in
two ways, and both of them are the price of measuring a thing that is not the
thing.**  The first is the window: the faithful instrument of this campaign
flushes the L2, reads the time from the device with events, and holds one
window for the whole call, and an empty call of that instrument costs 30 us.
The micro benchmark paid that window cost once per matrix, 253 times per step,
which is 6.9 ms of pure instrument.  The second is the structure: the model
fuses the qkv projections and the gate and up projections, so a step is 145
calls and not 253.

| the measurement of the same 8.045 GB | the time | the bandwidth |
| --- | --- | --- |
| the trace of the running server, 145 calls | 5.715 ms | 1408 GB/s |
| one graph of 145 calls, replayed alone | 6.167 ms | 1304 GB/s |
| one graph of 253 calls, the unfused structure | 7.659 ms | 1050 GB/s |
| 253 windows of one matrix each | 14.541 ms | 553 GB/s |

The 14.541 ms is 6.167 ms of work, 1.492 ms of the price of not fusing and
6.882 ms of the price of the instrument.  The first row is the server.

**The control settles the question of the headroom.**  A pure read of the same
8.045 GB, as 145 reductions in the same structure, takes 6.575 ms: 1224 GB/s.
The GEMV is 0.408 ms *faster* than the read that moves the same bytes in the
same structure.  **There is nothing left inside the weight GEMV at bfloat16,
and the last per cent of the ceiling of this campaign is not in a kernel: it
is in the number of bytes.**

Three ways to change the number of bytes, in the order of what they cost:

* **the weights at eight bits.**  4.02 GB instead of 8.045, about 2.7 ms of a
  step, which is a third of the time of a token.  It is a decision about
  precision and not about a kernel, and it has to be paid for in the accuracy
  of the model: it is a research project and not a session of measurement.
* **the KV cache at eight bits.**  The other axis, already priced by the
  campaign, and the same trade.
* **the batch.**  The weights are read once per step and not once per token,
  so the weight traffic per token falls with the batch.  At a batch of eight
  the weight GEMV costs an eighth of what it costs at a batch of one: the
  question of the weights is a question of the single request regime only.

**So the ceiling of the decode at bfloat16 is now measured on both of its
axes.**  The attention is at 1433 GB/s against the 1611 GB/s of the read peak,
which is 88.9 per cent, and the weight GEMV is at 1408 GB/s, which is 87.4
per cent.  Both big lines of a decode step are within about twelve per cent
of the memory roofline of the card.  The third line, the elementwise work, is
1.368 ms of small tensors that no roofline can hold; it is the only part of a
step that no amount of bandwidth would fix, and it is where the next campaign
has to look if the bytes do not change.

### 4.30 The price of the eager path, again, and the correction of 4.28

The two defects of section 4.28 are fixed:  the eager path no longer reads the
length of the KV from the device, and the refusal of the routing table now
sends the request to the vendor and not to a decode with a count of one.
**The price of the eager path was measured again, and the price fell by a
tenth.  The other nine tenths are not ours.**

| the arm | session 38b, before | session 46, after | the price then | the price now |
| --- | --- | --- | --- | --- |
| the graph at 52 counts | 109.765 tok/s | 109.021 tok/s | | |
| the eager path at 52 counts | 41.410 tok/s | 48.437 tok/s | -62.27 % | **-55.57 %** |
| the graph at 104 counts | 108.428 tok/s | 108.488 tok/s | | |
| the eager path at 104 counts | 43.471 tok/s | 48.678 tok/s | -59.91 % | **-55.13 %** |

The guard is the guard of section 4.28:  every run of every arm ran the count it
names, read out of the dispatch log of the run, and the tokens of every arm are
the tokens of the vendor, one for one.  The spread of the four arms is 1.01,
1.84, 0.60 and 6.86 per cent.

**What the fix of the synchronisation was worth.**  The eager path at 52 counts
went from 41.410 to 48.437 tok/s, which is 7.03 tok/s or 16.96 per cent of that
arm;  at 104 counts it went from 43.471 to 48.678, which is 5.21 tok/s.
**That is 6.7 of the 62.3 points of the old price at 52 counts and 4.8 of the
59.9 at 104 counts:  about a tenth.**  The graph arm did not move - 109.765
became 109.021 and 108.428 became 108.488, which is -0.68 and +0.06 per cent -
and that is the control:  the fix touched the eager path and nothing else.

**And here is the correction of section 4.28.**  The two arms differ in more
than the attention.  `scripts/validate_graph_worker.py` sets
`enforce_eager=not args.graphs`, so the graph arm captures a CUDA graph of the
whole model and the eager arm launches every operator of the model on its own.
**The 55 points that are left are the price of not capturing the model, and
they are not the price of the count.**  Section 4.28 wrote that "the price of
the graph is the price of the synchronisation of the eager path" and that the
count that is decided per call "is worth about sixty per cent of the tokens
today".  Both sentences are wrong by a factor of ten:  the synchronisation is
a tenth of the price, and the other nine tenths is the launch path of the
runtime, which no count can buy back.

**What this does to the ceiling of section 4.25.**  Section 4.25 priced the
count that moves at 1.6 to 2.5 per cent of the end to end number and wrote
that the eager path is "a matter of a rule and of a measurement rather than of
a kernel".  The measurement says that the eager path is not a cheaper way of
doing the same thing:  it costs 55 per cent.  **A count that follows the call
and a captured graph are not two ways of doing one thing; they are two halves
of one thing**, and the half that exists is the half that is expensive.

**And the kernel already does the half that is hard.**  The decode kernel reads
the length of the sequence from device memory on every call,
`const int seq_len = (seqlens != nullptr) ? seqlens[bid] : S;` - **the length
of the KV cache already follows the call inside a captured graph, because it
is a device value and not a host one.**  The count does not follow:  it is a
parameter of the launch, `dim3 grid(B, Hkv, num_splits)`, and a captured graph
bakes it.  **So the count can be moved the way the length was moved:**  a
scalar in device memory, the grid launched at the ceiling of the table, every
CTA whose `blockIdx.z` is beyond the count of the call leaving before it reads
anything, and the merge reading the same scalar, or the partials beyond the
count being inert.  The slices are already divided at runtime
(`tiles_per_split = (ntiles + num_splits - 1) / num_splits`), so the claiming
of the slices that section 4.25 wanted is still not needed.  It is a new shared
object in the v20 family, and it touches neither of the frozen sources.

**What it would be worth.**  The count axis is flat end to end - 52 counts and
104 counts are one number, -0.20 per cent - so the gain of a count that follows
the call exactly is the 1.6 to 2.5 per cent of section 4.25 and the insurance
of the cliff (a count of 52 at 32768 tokens is slower than the vendor by 1.9
per cent, a count of 112 by 15.1).  **It is not sixty per cent, and it never
was going to be.**

**Where the ceiling stands after the correction.**  The attention line is at
1433 GB/s against the 1611 GB/s of the read peak, 88.9 per cent, and the weight
line is at 1408 GB/s, 87.4 per cent.  **The count is not where the attention is
slow:  the count is worth at most two per cent of the end to end number, and
the two big lines of a decode step are both within about twelve per cent of
the memory roofline of the card.**  A count that follows the call is the last
item of this campaign that belongs to the attention, and it is worth two points.

### 4.31 The byte axis, measured

Section 4.29 ended with a number that was arithmetic and not a measurement:
eight bit weights would be 4.02 GB instead of 8.045, which is about 2.7 ms of
a step, a third of the time of a token.  **This section measures it, and the
answer is that the byte axis is closed with the stack as it stands.**

**The instrument reproduces session 45.**  The step as one graph of 145 calls
is 6.172 ms against the 6.167 ms of session 45, and the pure read of the same
bytes is 6.575 ms against the 6.575 ms of session 45.

**And the first thing the measurement says is that half the bytes is not half
the time.**  The read of 4.022 GB - half the bytes of the step, the same
format, the same 145 calls - takes 4.087 ms and not 3.3.  The difference
between the two reads is the roofline exactly:

    (8.045 - 4.022) GB / (6.575 - 4.087) ms = 1613 GB/s

which is the read peak of the campaign, 1611 GB/s, measured for the third
time and from the other side.  What is left of the 6.575 ms when the bytes
are taken away is **1.593 ms of fixed cost, 11.0 us for each of the 145
launches**.  **A launch on this card is not free.**

**The eight bit product of this stack refuses a single row.**  `torch._int_mm`
says `self.size(0) needs to be greater than 16`, and sixteen is not enough
either:  it wants seventeen.  A product reads its right hand side once and
multiplies it by the rows of the left hand side, so the padded shape does not
change the weight bytes, and the padded bfloat16 arm says the padding itself
is nearly free:  6.685 ms against 6.172 ms, 1203 against 1303 GB/s.  So the
eight bit path can be measured, and this is what it says:

| the product | the bytes | the time | the rate |
| --- | --- | --- | --- |
| the bfloat16 product at one row | 8.045 GB | 6.172 ms | 1303 GB/s |
| the bfloat16 product at seventeen rows | 8.045 GB | 6.685 ms | 1203 GB/s |
| **the eight bit product at seventeen rows** | **4.022 GB** | **7.452 ms** | **540 GB/s** |
| the eight bit product at thirty two rows | 4.022 GB | 7.650 ms | 526 GB/s |
| the eight bit product at sixty four rows | 4.022 GB | 7.872 ms | 511 GB/s |

**Half the bytes and a third of the rate:  the eight bit product of this card
is slower, in absolute time, than the bfloat16 product it would replace.**  It
is 111.5 per cent of the time of the bfloat16 product at the same shape, and
the rate falls further as the shape grows.  The byte axis is closed for us:
it is not a matter of quantizing the model and turning a switch, because the
stack's eight bit path does not read the card's memory at the card's rate.

**And the reads of eight bit and four bit tensors are the instrument, not the
format.**  The reduction of an int8 tensor runs at 76.4 GB/s and the reduction
of a packed uint8 tensor at 71.2 GB/s, against the 1223 GB/s of the bfloat16
read:  the reduction of a narrow type on this backend is sixteen times slower
per byte, so those two arms say nothing about the format and everything about
the backend.  **A W8A16 or W4A16 kernel would have to do its own loads and its
own unpack**, which is a kernel of our own and not a configuration.

**What the axis would be worth if that kernel existed.**  With the roofline
and the launch floor measured, the floor of the weight line is arithmetic and
not a guess:

| the format | the bytes | the line | the step | the tokens | against today |
| --- | --- | --- | --- | --- | --- |
| bfloat16 today | 8.045 GB | 5.729 ms | 9.33 ms | 107 | 1.00x |
| eight bit, at the roofline | 4.022 GB | 3.235 ms | 6.836 ms | 146 | **1.36x** |
| four bit, at the roofline | 2.011 GB | 1.989 ms | 5.590 ms | 179 | **1.67x** |
| eight bit, with no launch cost at all | 4.022 GB | 2.489 ms | 6.095 ms | 164 | 1.53x |
| four bit, with no launch cost at all | 2.011 GB | 1.244 ms | 4.848 ms | 206 | 1.92x |

The arithmetic of section 4.29 said 2.7 ms of a step for eight bit weights;
the measurement says 2.494 ms of it, and the difference is the launch cost
that does not shrink with the bytes.  **The number of section 4.29 was right
to two per cent, and the reason it was not bigger is now known:  a hundred
and forty five launches cost 1.593 ms whatever they move.**

**And this is where the ceiling of the campaign stands.**  The attention is at
88.9 per cent of the read peak and the weights at 87.4 per cent, both
measured.  The third lever, the bytes, is closed by the stack, and it would
cost a kernel of our own and an accuracy bill to open.  The launch floor of
this card, eleven microseconds, is what stands between the campaign and the
rest of the step.

### 4.32 The elementwise line, decomposed

The budget of section 4.29 carried a line called "everything else, the norms,
the rotary, the silu, the copies":  1.368 ms of a 9.33 ms step, 14.7 per
cent.  **It had never been broken down.**  The trace of session 45 has every
kernel in it, and the breakdown costs one file and no card at all.

| the kernels of the line | the calls in a step | the time | the share of the step |
| --- | --- | --- | --- |
| the reductions of the two norms of every layer | 4 x 36 | 0.641 ms | 6.9 % |
| the rotary of every layer | 2 x 36 | 0.368 ms | 3.9 % |
| the silu and the multiply of every layer | 1 x 36 | 0.131 ms | 1.4 % |
| **the whole line of small kernels** | **252** | **1.139 ms** | **12.2 %** |
| the write of the KV cache | 36 | 0.172 ms | 1.8 % |
| the rest of the line | | 0.057 ms | 0.6 % |

**Every one of those kernels is a launch, and not a byte of bandwidth.**  At
a batch of one the tensors of a layer are a few kilobytes each:  the norm of
a hidden state of 4096 is 8 KB, the rotary is 10 KB, the silu of the gate and
the up projection is 48 KB.  The whole line moves about five megabytes of a
step, and it costs 1.139 ms of it:  **an effective rate of a few GB/s, three
orders of magnitude below the read peak of the card.**  Each of the 252 calls
costs 4.4 us of device time, which is the launch floor of section 4.31 at the
size of a small kernel:  the eleven microseconds of a big launch and the four
of a small one are the same price, and the line is nothing but the price.

**And it is not ours.**  The vendor arm of the same trace has the same 261
calls of the same kernels in the same step, 1.255 ms against 1.238 ms:  the
line belongs to the model of vLLM, to the Triton backend of the card, and to
nothing that MXFlashAttn writes.

**What it would be worth if it were fused.**  One kernel per layer instead of
seven would be thirty six launches instead of two hundred and fifty two, and
the line would cost about 0.16 ms instead of 1.139:  **0.98 ms of a step, 10.5
per cent of a token, the largest single item that is left on the card.**  It
is also a fusion of somebody else's Triton kernels, in somebody else's model
layer, and its number is a bound and not a promise.

### 4.33 The obligation behind the selection, and the public trail that answers it

The seed plan was entered with MXFlashAttn among the selected projects, and the
question it raises for this campaign is a version question: does the program
ask the project to keep being maintained, and what would an evaluator look at
to decide whether it is?

**What the public material says.**  The announcement of the plan carries six
conditions of entry, and only one of them is an obligation that outlives the
selection:

- condition 3, "at least one core maintainer, able to sustain maintenance and
  iteration", is a qualification of the applicant, and it is scored under the
  review dimensions of feasibility, community potential and influence;
- condition 6, "after selection the project must be mirrored to GitLink, for
  display, management and the settling of results", is **unconditional, and it
  binds every release from now on**.

The money is named for the same purpose: the grants are "for development,
iteration and promotion".

**What the fund's own governance adds.**  The programme runs with the youth
open source fund of the China Guanghua Science and Technology Foundation, and
that foundation publishes the rules under which it manages its projects.  They
are not a per-project release contract, but they say what "maintained" is made
of:

- the key project rules, article 7: the evaluation weighs the regularity, the
  contribution, the openness, the **sustainable development capability** and
  the social impact of the project;
- article 8: a project running longer than six months publishes its state of
  implementation **at least once every three months**;
- article 10: a close-out report at the end of the project;
- the special fund rules, article 12: the fund is reviewed and cleaned up
  regularly, and a fund that has **not worked to its plan** is told to
  rectify, and may have its public activity suspended or be terminated;
  article 13: missing the annual plan and budget, or not working to plan
  without a public explanation, suspends the public activity, with three
  months to rectify; article 14: **a fund that has not run for a
  consecutive year**, and has no renewal plan, is terminated.

**What the public trail of this project actually says.**  Measured on
2026-12-03 by `scripts/audit_public_maintenance.py`, which only reads:

| the surface | the state of it |
| --- | --- |
| GitHub | last push 2026-10-24, forty days old; 83 commits; one tag, v1.5.0; **no release entry at all**; 1 star, 0 forks, 0 open issues |
| GitLink mirror | present, in sync with the same commit 1b8b143, 83 commits, one tag - **condition 6 satisfied** |
| PyPI | 1.4.0, 1.4.1, 1.5.0 - the last on 2026-10-24 |
| the working copy | 99 commits ahead of the published baseline, 505 files, 333 828 added lines, none of it published; the v1.6.0 candidate is complete and validated |

**The conclusion is not comfortable.**  Condition 6 is met, and the condition
of entry is met.  But the words of the fund are sustainable development
capability and openness, and those are measured on the public side, not in the
working copy.  What a reviewer opens today is a repository with one release in
eighty three commits, forty days of silence, and an empty releases tab - while
the evidence that would answer them sits in a branch that was never pushed.

**This makes the version ladder a condition, not a plan.**  The quarterly
disclosure of article 8 and the openness dimension ask the same thing: a trail
that moves.  So the ladder stays as it was decided - v1.6.0 first, then the
refresh of the routing table, then the count per call, then the int8 KV - but
with two rules attached: at least one rung per quarter, and the GitLink mirror
refreshed with each of them, because that mirror is the written condition.

Nothing was pushed by that part of the work: at the time the manifest still
said `publish_allowed=false`, and the tag, the push and the package were the
owner's decision.  v1.6.0 was published on 2026-12-03.


## 5. Negative records kept from this session

| direction | result | decision |
| --- | --- | --- |
| two alternating shared staging buffers per warp (`MXFA_V9_ALT_BUF`) | 509 vs 857 GB/s | rejected |
| scalar page table instead of the per-element lookup | 848 vs 857 GB/s | rejected, off by default |
| re-read the Q fragment per dim tile instead of keeping it in registers | 730 vs 857 GB/s | rejected |
| the serial QK accumulator chain instead of eight independent ones | 844 vs 857 GB/s | rejected |
| two tiles in flight (`MXFA_V4_PREFETCH_DEPTH=2`) | 1242.7 vs 1433.3 GB/s at split 12 | rejected, -13.3 %; the earlier "no effect" line was a build that never enabled the switch |
| dropping the fragment hoist | 859 vs 857 GB/s | no effect |
| V transpose in shared memory, re-tested on the branch-free build | 356 vs 1332 GB/s | rejected, twice |
| V transpose in registers (shuffle) | not implemented | closed by the occupancy curve: the warps are not what the kernel is short of |
| the V fragment read widened to one 8-byte load per dim tile | 1441.6 vs 1433.3 GB/s at split 12 | the ceiling of every widening route is +0.6 %; the narrow reads are not the cost |
| the shared stride 128, the only way to eight CTAs | 1092.9 vs 1433.3 GB/s at split 12 | rejected, -23.8 %: the unpadded stride puts the K fragment read on one bank |
| the swizzled 128-column layout, eight CTAs without the conflict (`MXFA_SWIZZLE`, v16) | 1437.6 at split 8, 1426.9 at split 12 | rejected: +0.95 % at split 8, -0.4 % at the champion's split; the extra warp is worth about one per cent |
| the Q fragments re-read per dim tile, re-tested on the champion build | 1253.3 vs 1432.5 GB/s at split 12 | rejected, -12.5 % |
| reading the split partials in chunks of sixteen (`MXFA_COMBINE_V4`, v15) | bit for bit the same value, 1359.6 vs 1368.2 GB/s at split 12 | rejected, the merge is not read-latency bound |
| fusing the split merge into the decode kernel (`MXFA_FUSED_MERGE`, v15) | correct, but 1085.8 vs 1368.4 GB/s at split 12 | rejected, the merge loses its parallelism |
| the split merge specialised for 32 and 64 splits (`MXFA_COMBINE_V3_WIDE`, v16) | 0.0837 ms against 0.0809 ms for the generic template at the production shape | rejected, 3.5 % slower: the unrolled loop costs more than the runtime divisions it saves |
| the page id clamp that makes the kernel survive a CUDA graph capture (`MXFA_CLAMP_PAGE`, v16) | numerically free (3.05e-05) but +34 % at batch 64 and +27 % at batch 1 | rejected on speed; it is the price of a capture, and the routing table says the capture should not go to this backend |
| the routing table extended to 32768 keys | 14 classes, **0** to the MMA backend, the worst case of the production class -23.65 % | the tensor-core backend does not clear the 5 % gate anywhere over the full KV range; **section 4.10 shows that this is a property of the rule and not of the kernel** |
| two tiles in flight, re-measured in the single request regime (`MXFA_V4_PREFETCH_DEPTH=2`, v16) | 0.0922 vs 0.0878 ms at 32 splits | rejected, 5 % slower: the second staging set costs registers, and the kernel is short of warps, not of loads |
| the chunked merge, re-measured in the single request regime (`MXFA_COMBINE_V5`, v16) | 0.0927 vs 0.0878 ms at 32 splits | rejected, 5.5 % slower: 170 registers at 64 splits leave two resident warps per PEU |
| the merge block shape as a variable (`MXFA_COMBINE_WARPS`, v16) | 0.0804 vs 0.0814 ms at 64 splits | no effect: the merge is bound by the number of groups, not by the shape of the block |
| three and four warps per CTA in the single request regime | 0.0980 and 0.1060 ms against 0.0893 ms for the vendor | rejected |
| eight warps per CTA | 73728 bytes of shared memory against the 65536 the device offers | does not fit |
| the operator level benchmark's timing window | the host side launch latency is inside the measured window and differs per arm | the instrument was wrong: the graph replay of section 4.8.2 is the faithful one |
| the cooperative merge with two warps (`MXFA_COMBINE_V7_WARPS=2`) | 81.7 us against 75.8 us for eight warps and 82.4 us for the vendor | rejected: the chain is still 32 loads long |
| the cooperative merge in the serving regime | 1632.5 us against 1595.4 us for the v3 merge at batch 64 | rejected for that regime; the kernel falls back to v3 above `MXFA_COMBINE_V7_MAX_GROUPS` |
| the first v7 builds, without the champion's warp barrier | the decode 74.2 us against 68.6 us for the champion | rejected: the builds did not carry `MXFA_WARP_BARRIER`; the control with the merge switched off was exactly as slow |
| the 32 lane butterfly in the maximum reduction | an error of 1.2e-3 against the vendor | rejected: the warp of this kernel is 64 lanes wide, so the butterfly starts at 32 |
| the output write of the one warp variant | 2048 of 4096 elements were never written | rejected: a CTA of one warp has 64 threads and the head dimension is 128 |
| sixteen warps of a CTA in the cooperative merge (`MXFA_COMBINE_V7_WARPS=16`) | 0.0778 ms against 0.0765 ms for eight warps at the production shape | rejected: 1.7 % slower.  The warp count of the cooperative merge has an optimum at eight: below it the chain is too long, above it the cross warp reduction and the shared memory traffic cost more than the shorter chain saves |
| the first sweep of the intermediate KV lengths | the vendor baseline of the 12288 key shape was 0.1075 ms against 0.0975 ms in the unified sweep | discarded: the grid was re-measured in one single run of fifteen rounds, and the table is built only from that run |
| the merge with a template for every count of the table (mma_combine_v9.cpp, v18) | -0.35 % at 88 splits against the merge of v8, and +0.6 % at 12288 | rejected: the count was not what the merge was paying for |
| the merge with the dimensions of a group split over more CTAs (mma_combine_v9.cpp, v18) | +1.8 % with two CTAs per group and +9.5 % with four, against the merge of v8 | rejected: the merge is not bound by the number of groups, and narrower reads cost more than the CTAs save |
| the merge with sixteen warps (mma_combine_v9.cpp, v18) | +3.9 % against the merge of v8 at 88 splits | rejected, and it agrees with the record of the merge of v7 above |
| two and four warps per CTA of the decode, at the counts of the fine sweep (mma_decode_kernel_v16.cpp with MXFA_NWARP, v18) | the best arm of the two warp build is -6.2 % against the vendor against -13.3 % for the champion, and the four warp build is +10.8 % | rejected: a CTA of two warps needs twice the shared memory and the card has 64 KiB of it per AP, so the wave holds six warps per AP instead of seven |
| the swizzled layout with two warps per CTA (MXFA_SWIZZLE=1 with MXFA_NWARP=2, v19) | 11 % slower than the champion at every count | rejected: the layout and the warps both live in the 64 KiB of shared memory per AP, and only one of them fits |
| the table of the swizzled build at 104 counts, end to end (session 33) | 108.688 tok/s against 109.586 for the table at 52 counts and 108.729 for the table of the champion at 88 counts | rejected as the table of the campaign, and the reason it was given was wrong: the merge of the splits is paid once per layer, but the merge is 0.0927 us per count for the thirty six layers of one token, so it is 0.06 per cent of the time of a token and it cannot pay for a difference of the size that was observed. The end to end count axis of session 35 measured the count directly: 48, 52 and 104 counts are one number end to end (52 and 104 differ by -0.20 per cent and the spread of the arms is 1.01 per cent), so 52 counts stays as the table of the campaign because the operator sweep and the long context sweep both like it, and not because it won a race that it did not win |
| the table of the long context, the champion build at 88 counts, end to end (session 33) | 108.729 tok/s against 109.586 for the swizzled build at 52 counts | superseded: the swizzled layout is the better table end to end, not only at the operator level |
| the model of the count that the campaign had built on the merge - the cost of a layer is the decode of the sweep plus 0.0927 us per count | it says that 52 counts is the best at 8192 tokens, while the sweep of session 30 says that 104 counts is 1.8 % faster there | rejected: the constant is the merge of the thirty six layers of one token and the sweep measures one layer, so the two scales never met.  The merge is 0.06 per cent of the time of a token and cannot pay for a difference of the size that was observed; what decides the count is the parallelism of the splits, and its slope changes sign at 6144 tokens |
| the page id bound of the rule in its two other forms - the number of pages of the sequence (v20) and the same bound with a shift instead of a division (v22) | +2.08 % and +1.57 % against the champion, in the sweep of forty shapes with the recipe of the champion on every arm | kept as controls, not shipped:  the rule of v21 needs no division and no shift, and the other two forms are as correct and as free |
| the recipe of the champion is not in the script that rebuilds the champion | every build that `build_mma_v19.sh` makes without `-DMXFA_WARP_BARRIER=1` is seventeen per cent slower than the champion, and the script makes it that way by default | fixed:  the flag is the default of `build_mma_v20.sh` and `build_mma_v21.sh`; the script of the champion is left as it is, because it is evidence |
| the fallback of the forced capture when the routing table refuses the graph | the capture runs the decode with a count of one, and the arm measures 10.1 tok/s against the 101 tok/s of the vendor | rejected as a measurement:  a decode without the parallelism of the splits is an order of magnitude slower than the vendor, so the refusal of the table has to send the request to the vendor and not to a count of one |
| the design of a kernel that owns its work - a fixed number of CTAs that claim their slice of the KV cache from an atomic counter, so that the count becomes a decision of the call | it was written as the way to close the gap of the count | rejected as unnecessary: the decode kernel divides the key tiles by the count at runtime and the merge takes the count at runtime, so the count is a parameter of the launch and the claiming was never needed.  The runtime already has an eager path whose count follows the length of the call |
| the micro benchmark of the weight GEMV, one matrix at a time (`scripts/map_weight_gemv.py`, session 44) | 14.541 ms per step against the 5.715 ms of the trace of the running server | rejected as a measurement: the instrument paid a window of 30 us for each of the 253 matrices of a step, and the model of the step did not fuse the projections.  Section 4.29 measures the step the way the model runs it: 145 calls, 8.045 GB, 1408 GB/s, which is 87.4 per cent of the read peak of the card |
| the byte axis, measured (session 47) | the eight bit product of this stack refuses one row and, padded to seventeen rows, moves its bytes at 540 GB/s against 1203 GB/s for the bfloat16 product at the same shape:  7.452 ms against 6.685 ms | rejected with the stack as it stands:  half the bytes and a third of the rate is a slower product, not a faster one.  The axis would open at 1.36x for eight bit and 1.67x for four bit, and only with a kernel of our own and an accuracy bill |
| the attribution of section 4.28 - the price of the graph is the price of the synchronisation of the eager path | after the synchronisation was fixed the eager path is still 55.57 per cent behind the graph, and the synchronisation was 6.7 of the 62.3 points | rejected:  nine tenths of the price is the launch path of the runtime, which no count can buy back.  The count that follows the call is worth the 1.6 to 2.5 points of section 4.25, not sixty |
| the design of a kernel that owns its work, re-read after section 4.30 | the count is a parameter of the launch and the claiming of the slices is still not needed, but the eager path whose count follows the length of the call costs 55.57 per cent | the claiming stays rejected;  the question is open again in a different form - the count has to be read from device memory, which is a new shared object in the v20 family and not an adapter rule |


## 5.1 What is left

The probe says the same addressing with the same pipeline reaches 1502 GB/s
without the real fragment reads, and 1366 GB/s with them.  The champion is at
1433 GB/s at the operator level, so the branch-free staging path removed the
gap to the probe almost completely.  What is left is the fragment-read layer
itself and, next to it, the split merge (1.6 %) - not the arithmetic, which
section 4.5 measures at 0.8 %.

The fragment reads are narrow - 32 two-byte reads for the PV products - and
the address arithmetic says the default shared-memory stride puts four lanes
on every bank of the K read and of the V read.

**Correction (sections 4.4 and 4.5).**  The stride sweep of the earlier
session (padding 8 to 56, all of them at seven CTAs or fewer) concluded that
the conflict degree is free: "halving the conflict degree changes nothing
(1359.0 vs 1359.9 GB/s)".  That sweep never built the one stride that
matters - the unpadded 128, the only one that reaches eight CTAs - and that
build is **23.8 % slower** than the champion.  The shared-memory layout is
load bearing, not free.

The narrow reads themselves are not the cost either.  A probe that reads the
V fragment with one 8-byte load per dim tile instead of four 2-byte loads -
the ceiling of every route that widens them - is worth **+0.6 %**.  What the
fragment reads cost is their latency, and widening them does not shorten it.

So the last untested route is closed too: the register-level transpose of V
was open because it would take the V tile out of shared memory and give the
kernel more resident warps, and the occupancy curve shows that the warps are
not what the kernel is short of.  The shared-memory transpose was measured
twice and is 2.7x slower, because the transposing store hits a bank
conflict; the shuffle-based transpose avoids the store, but the MMA wants
four keys at one dimension, the staging register holds eight dimensions of
one key, and the word index of the half that has to move depends on the lane
- every way of fixing that costs more instructions than the 32 narrow loads
it would replace.

**What section 4.8 adds to this list, and what sections 4.9 and 4.10 close.**
Three items were open, and all three are closed now:

* **The routing table has to be rebuilt.**  It was built from sweeps whose
  timing window contained the host side launch latency, and that latency is
  different on the two sides of every comparison, so the ratios in the table
  are biased in favour of the tensor-core operator.  The table's *shape* - a
  class is routed only when it wins at every swept KV length - is right; its
  numbers are not.  `csrc_native/bench_prod_ab.py --mode graph` is the
  instrument the rebuild needs, and `csrc_native/bench_route_table.py` is the
  sweep that uses it: graph replay, an L2 flush before every timed call and
  scattered pages.  **CLOSED in section 4.10:** the sweep was run (98 cases
  over the full shape grid, and 26 more over a unified KV grid of the single
  request shape), the rule was corrected to judge the served request instead
  of every length of a range, and **the first table that routes anything was
  produced**.
* **The split merge is bound by the number of groups.**  In the single request
  regime it has 32 warps and it costs 9 to 13 us, which is exactly what it
  takes from the 12 to 24 % the decode kernel wins.  A merge with more
  parallelism needs a different scratch layout: the partials of one group
  would have to be contiguous, so that a warp could take one split per lane
  and reduce them with shuffles.  That changes the write pattern of the
  decode kernel and it changes the order of the arithmetic, so it is a new
  kernel family and not a switch.  **CLOSED in section 4.9:** the new kernel
  family exists (v7), and it did not need the new scratch layout after all.
  Splitting the *splits* across the warps of a CTA keeps the layout of the
  decode kernel, shortens the chain of every warp to `ns / WARPS` loads and
  takes the merge from 12.6 us to 7.2 us.  The price is that the warps of a
  CTA read eight different splits at the same time, which is the wrong shape
  for a saturated memory system, so the kernel falls back to v3 above a
  crossover in the group count.
* **The warp count is part of the routing decision.**  One warp per CTA is
  the right choice in the serving regime and two warps per CTA is the right
  choice in the single request regime, and they are different builds.  The
  kernel is templated on the warp count, so the adapter would have to load
  two builds, or the kernel would have to instantiate both and select at
  runtime.  **CLOSED in section 4.10:** the machinery was done in session
  nine - the routing table names a build and not only a split count,
  `scripts/build_graph_profile.py` keeps the best `(split count, build)` per
  class and carries the map from a build name to its file, and the adapter
  loads the shared object that the class names - and the sweep that fills the
  table has been run.

**What section 4.10 leaves open.**

* **The deployment assumption is part of the table.**  The lifetime table
  names the request profiles it was built for.  A deployment that also serves
  very short prompts has to be measured again with a profile set that
  includes them, and the answer is already known: with a 128 token prompt in
  the set, no class clears the gate.
* **The multi request classes need a different merge, not a different
  decision.**  They lose because the merge is bandwidth bound there and the
  v7 merge is the wrong shape for a saturated memory system.  The table says
  so per class now instead of hiding it in a single envelope.
* **The merge is still 7.2 us against a floor of about 1 us.**  The
  cooperative merge shortened the chain of the loads; it did not make the
  merge bandwidth bound.  Sixteen warps are worse than eight, so the next
  direction is not more warps.

---


**What sections 4.17 and 4.18 close.**  The three items above were written
before the split count was swept finely, and two of them are closed by the
work of the campaign:

* **The deployment assumption is part of the table.**  The answer above said
  that a 128 token prompt in the profile set sends every class back to the
  vendor.  The swizzled build of section 4.18 changes that answer: at 52
  counts it wins at 128 tokens as well, and the table built for the four
  profiles of the campaign covers the KV lengths 128 to 12288 with a worst
  case of **+13.89 %**, against the +10.47 % of the table of the champion,
  which could not cover 128 at all and started at 512.
* **The merge is still 7.2 us against a floor of about 1 us.**  The direction
  that had not been tried is the number of CTAs of the merge: the sum over
  the splits does not couple the dimensions of a head, so the dimensions of a
  group can be split over more CTAs.  It was built and measured in section
  4.17 and it is worse: +1.8 % with two CTAs per group and +9.5 % with four,
  against the merge of v8, and a template for every count changes nothing.
  The merge is a launch cost and not an arithmetic cost, as section 4.2
  said, and the only two ways to take the launch away are to fuse it into the
  decode - measured in v15 and rejected, because the merge loses its
  parallelism - and to overlap it with something else, and nothing can run
  between the merge of a layer and the projection that consumes its result.

## 6. Reproduction

```bash
# the champion
MXFA_NWARP=1 MXFA_V10_NOPRED=1 MXFA_V12_VFRAG_EARLY=1 \
  bash build_mma_v9.sh _w1npfe -DMXFA_WARP_BARRIER=1

# the staged-path probe
bash build_probe_stage.sh
python run_probe_stage.py --output probe_stage.json --so mxstageprobe.so \
  --modes 0 1 2 3 4 5 6 7 --nwarps 1 --splits 4

# the final A/B against the vendor
PYTHONPATH=... python bench_ceiling_ab.py --output ab.json \
  --so champ=mxmmadecv9_w1npfe.so --so old=mxmmadecv9_w1.so \
  --splits 1 2 3 4 6 8 12 16 --vendor-splits 0 1 2 4 8 16 \
  --rounds 21 --iterations 20 --warmup 10

# the head to head over every swept shape (reads the sweep, measures nothing)
python scripts/summarize_head_to_head.py \
  --sweep artifacts/v16_ceiling_v6/v6_hd128_sweep.json \
  --sweep artifacts/v16_ceiling_v6/v6_hd64_sweep.json \
  --output docs/results/head_to_head_v6.json

# the occupancy throttle: the champion source plus unused shared memory
MXFA_NWARP=1 MXFA_V10_NOPRED=1 MXFA_V12_VFRAG_EARLY=1 MXFA_COMBINE_V3=1 \
  MXFA_SMEM_PAD_BYTES=3584 \
  bash build_mma_v16.sh _pad5 -DMXFA_WARP_BARRIER=1

# the swizzled 128-column layout: eight CTAs per PEU without the conflict
MXFA_NWARP=1 MXFA_V10_NOPRED=1 MXFA_V12_VFRAG_EARLY=1 MXFA_COMBINE_V3=1 \
  MXFA_SWIZZLE=1 \
  bash build_mma_v16.sh _swz -DMXFA_WARP_BARRIER=1

# the three probes of section 4.5
MXFA_VFRAG_WIDE_PROBE=1 bash build_mma_v16.sh _vw  -DMXFA_WARP_BARRIER=1
MXFA_NO_QK_MMA=1        bash build_mma_v16.sh _nqk -DMXFA_WARP_BARRIER=1
MXFA_NO_PV_MMA=1        bash build_mma_v16.sh _npv -DMXFA_WARP_BARRIER=1

# the cooperative split merge of section 4.9: eight warps of a CTA share one
# group, and the merge falls back to v3 above MXFA_COMBINE_V7_MAX_GROUPS
MXFA_NWARP=1 MXFA_V10_NOPRED=1 MXFA_V12_VFRAG_EARLY=1 MXFA_COMBINE_V3=1 \
  MXFA_COMBINE_V7=1 MXFA_COMBINE_V7_WARPS=8 \
  bash build_mma_v16.sh _v7b8 -DMXFA_WARP_BARRIER=1

# the routing table sweep with the faithful instrument: graph replay, an L2
# flush before every timed call, scattered pages
python bench_route_table.py --output route_table_d128.json \
  --so v3=mxmmadecv16_nw1.so --so v7b8=mxmmadecv16_v7b8.so \
  --batches 1 2 4 8 16 32 64 \
  --seqlens 128 512 2048 4096 8192 16384 32768 \
  --gq 4 8 --splits 8 16 32 64 --head-dims 128 --kv-heads 8 --page-size 16 \
  --rounds 9 --warmup 2 --flush-mb 512 --pages scatter

# the routing table from that sweep, with the build of every class
python scripts/build_graph_profile.py --sweep route_table_d128.json \
  --output graph_profile_v9.json --minimum-improvement-pct 5.0

# the cooperative merge with sixteen warps (rejected: eight is the optimum)
MXFA_NWARP=1 MXFA_V10_NOPRED=1 MXFA_V12_VFRAG_EARLY=1 MXFA_COMBINE_V3=1 \
  MXFA_COMBINE_V7=1 MXFA_COMBINE_V7_WARPS=16 \
  bash build_mma_v16.sh _v7b16 -DMXFA_WARP_BARRIER=1

# the unified KV grid of the single request shape, one single run of fifteen
# rounds: the vendor baseline and every arm of every length come from it
python bench_route_table.py --output route_table_b1_full.json \
  --so v3=mxmmadecv16_nw1.so --so v7b8=mxmmadecv16_v7b8.so \
  --batches 1 \
  --seqlens 128 512 1024 1536 2048 3072 4096 6144 8192 12288 16384 24576 32768 \
  --gq 4 8 --splits 8 16 32 64 --head-dims 128 --kv-heads 8 --page-size 16 \
  --rounds 15 --flush-mb 512 --pages scatter

# the routing table of the served request: the lifetime rule, the score of an
# arm is its worst profile
python scripts/build_graph_profile.py --sweep route_table_d128.json \
  --sweep route_table_b1_full.json --output graph_profile_v10.json \
  --mode lifetime --request 512:256 --request 1024:512 \
  --request 2048:512 --request 4096:1024

# the conservative variant: the KV window of the deployment as an argument
python scripts/build_graph_profile.py --sweep route_table_d128.json \
  --sweep route_table_b1_full.json --output graph_profile_v10_envelope.json \
  --min-kv-len 1024 --max-kv-len 12288

# the end to end run with the table driving the capture.  There is no
# MXFA_GRAPH_SPLITS here: the dispatch log has to show graph_profile_class_match
python scripts/validate_graph_worker.py --mode mma_graph --graphs \
  --capture-sizes 1,2,4 \
  --mma-mode auto --mma-so mxmmadecv16_v7b8.so --graph-profile graph_profile_v10.json \
  --output v10_table_1.json --model /mnt/moark-models/Qwen3-4B \
  --prompt-tokens 8128 --max-tokens 64 --max-model-len 16384

# the static screen of section 4.11: the recipe hash of a build and the
# resource table of every kernel it instantiates.  No device is involved.
python csrc_native/static_build_ledger.py --output static_ledger.json \
  --source mma_decode_kernel_v16.cpp \
  --recipe "v7b8:MXFA_V10_NOPRED=1,MXFA_V12_VFRAG_EARLY=1,MXFA_COMBINE_V7=1,MXFA_COMBINE_V7_WARPS=8"

# the merge on the host: the arithmetic and the addressing, without a device
python csrc_native/sim_merge.py --keys 8192 --splits 64 --dim 128 --warps 8 \
  --trials 8 --output merge_model.json

# the cost model of the decode: the fixed cost, the traffic of the split
# partials and the number of splits that every shape should use.  No device
# is involved: it reads the sweeps of the faithful instrument.
python scripts/decode_cost_model.py \
  --sweep docs/results/route_table_d128.json \
  --sweep docs/results/route_table_b1_full.json \
  --output docs/results/decode_cost_model.json

# the whole campaign in one command, for the day the device is back
bash scripts/run_ceiling_campaign.sh session11
```

Evidence: `docs/results/ab_round11_ladder.json`,
`docs/results/ab_round12_nopred.json`,
`docs/results/ab_round13_nopred_sweep.json`,
`docs/results/ab_round14_vtranspose.json`,
`docs/results/ab_round15_vfragearly.json`,
`docs/results/ab_round16_final.json`,
`docs/results/ab_round17_final.json`,
`docs/results/probe_stage3.json`,
`docs/results/split_parts.json`,
`docs/results/tail_*.json`, `docs/results/tailg_*.json`.
