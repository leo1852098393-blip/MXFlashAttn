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
| our champion, paged decode | 857 GB/s | **1368 GB/s** |
| gap to the vendor FA2 | 1.60x | **1.004x** |

The reason was not the memory system, not the tensor core and not the shared
memory.  It was a **per-element branch in the staging loop**, and after that
the **split merge**.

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

## 5. Negative records kept from this session

| direction | result | decision |
| --- | --- | --- |
| two alternating shared staging buffers per warp (`MXFA_V9_ALT_BUF`) | 509 vs 857 GB/s | rejected |
| scalar page table instead of the per-element lookup | 848 vs 857 GB/s | rejected, off by default |
| re-read the Q fragment per dim tile instead of keeping it in registers | 730 vs 857 GB/s | rejected |
| the serial QK accumulator chain instead of eight independent ones | 844 vs 857 GB/s | rejected |
| two tiles in flight (`MXFA_V4_PREFETCH_DEPTH=2`) | 1332.05 vs 1332.11 GB/s | no effect, not integrated |
| dropping the fragment hoist | 859 vs 857 GB/s | no effect |
| V transpose in shared memory, re-tested on the branch-free build | 356 vs 1332 GB/s | rejected, twice |
| V transpose in registers (shuffle) | not implemented | open, the only untested route left |
| reading the split partials in chunks of sixteen (`MXFA_COMBINE_V4`, v15) | bit for bit the same value, 1359.6 vs 1368.2 GB/s at split 12 | rejected, the merge is not read-latency bound |
| fusing the split merge into the decode kernel (`MXFA_FUSED_MERGE`, v15) | correct, but 1085.8 vs 1368.4 GB/s at split 12 | rejected, the merge loses its parallelism |

## 5.1 What is left

The probe says the same addressing with the same pipeline reaches 1502 GB/s
without the real fragment reads, and 1366 GB/s with them.  The champion is at
1359 GB/s, so the branch-free staging path removed the gap to the probe
almost completely.  What is left is the fragment-read layer itself (9 %) and
the arithmetic (5 %).

The fragment reads are narrow - 32 two-byte reads for the PV products - and
the address arithmetic says the default shared-memory stride puts four lanes
on every bank of the K read and of the V read.  Sweeping the stride (the
padding was never swept before) shows that this is not what costs the 9 %:
halving the conflict degree changes nothing (1359.0 vs 1359.9 GB/s) and a
larger stride only loses occupancy.  The cost is the width of the reads,
which is fixed by the MMA fragment layout.  The only untested way to make the
fragment reads cheaper is a register-level transpose of V - the shared-memory
transpose was measured twice and is 2.7x slower, because the transposing
store hits a bank conflict.  A shuffle-based transpose avoids the store, at
the cost of a much larger change to the fragment layout.

---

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
