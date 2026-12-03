# MXFlashAttn Technical Highlights

Version: v1.6.0 (release candidate)

Updated: 2026-12-03

This document explains the implementation work behind the public performance
figures. It focuses on problems that had to be solved between an isolated
attention kernel and a kernel that can be selected, measured, and safely
rejected inside a real vLLM worker.

Sections 1 to 4 are the work of v1.5.0, and they are kept as it was written:
the exact-shape dispatch of section 4 is what v1.6.0 replaced with a routing
table, and section 5 says how and why.

## 1. Recovering the C500 MMA fragment contract

The available MXMACA headers expose
`__builtin_mxc_mma_16x16x16f16`, but the project could not rely on a complete
fragment-layout contract for the decode implementation. Two device probes
therefore enumerated candidate layouts and compared every result with a NumPy
reference:

- `csrc_native/mma0_kernel.cpp` and `csrc_native/test_mma0.py`
- `csrc_native/mma1_probe_kernel.cpp` and `csrc_native/test_mma1.py`

The probes established the contract used by the v1.5.0 kernel:

- the C500 execution group observed by the probe contains 64 threads;
- for thread `t`, `q = t >> 4` and `c = t & 15`;
- accumulator element `j` maps to `D[4q + j][c]`;
- the tested intrinsic computes the transpose-oriented product required by the
  implementation, with FP32 accumulation.

This mapping is implemented in
`csrc_native/mma_decode_kernel.cpp`. A wrong fragment assumption does not
necessarily crash the program; it can produce finite but incorrect attention
values. The probe is therefore part of the correctness evidence, not only a
bring-up utility.

## 2. Finding a nondeterministic Split-KV memory defect

The first MMA Split-KV implementation produced per-split softmax state that
changed between identical runs. A slot-by-slot diagnostic exposed a stable
fingerprint inside an unstable set of damaged slots:

```text
m = 0.0000
l = 256.00
```

The value `256` corresponds to 16 tiles with 16 zero-score keys per tile. It
identified lanes whose query fragment had been cleared because the lane did
not represent a real GQA query.

The publication guard used `lane < 16`, while the valid query count was
`GQ in {1, 2, 4, 8}`. Lanes with `lane >= GQ` wrote their state into the next
scratch slot. Concurrent CTAs then raced with the legitimate writer for that
slot, which explains why the damaged-slot set changed on every run. The final
slot could also write beyond the allocated scratch tensor.

The fix contains two independent corrections:

```cpp
// Publish only state that belongs to a real query.
if (lp != nullptr && lane < GQ) {
    // ...
}

// Bound every split by its own right edge.
if (tb < tile_hi) {
    // ...
}
```

After the fix:

| Check | Before | After |
| --- | ---: | ---: |
| Correct per-split `(m, l)` slots | 4 / 8 | 8 / 8 |
| Combined output max error vs FP32 reference | `2.99e-2` | `6.81e-5` |
| Non-split output max error vs FP32 reference | - | `6.10e-5` |

The public implementation and diagnostic record are in
`csrc_native/mma_decode_kernel.cpp` and
[`V1_5_MMA_KV_SPLIT.md`](V1_5_MMA_KV_SPLIT.md).

## 3. Registering the backend in the process that executes it

vLLM may create an EngineCore worker in a separate interpreter. Registering an
attention backend only in the launcher process can therefore report success
while the worker continues to use the vendor implementation.

v1.5.0 installs `integrations.vllm.plugin:register` through the
`vllm.general_plugins` entry-point group. Registration is repeated in every
process that vLLM creates, and the integration verifies the resolved
implementation class before reporting success.

The runtime then records the path selected for every sampled attention call:

```json
{
  "path": "mma_split_decode",
  "operation": "mma_decode_paged",
  "selection": "profile_exact_shape_match",
  "kv_splits": 4,
  "fallback": "false"
}
```

This prevents a benchmark from being attributed to MXFlashAttn merely because
the launcher printed `registered=true`.

## 4. Exact-shape dispatch instead of nearby-shape extrapolation

The MMA path is selected only when the runtime request matches a calibrated
point across all relevant dimensions:

- phase, batch size, query length, and KV length;
- dtype, head dimension, GQA ratio, and KV-head count;
- page size, MMA variant, and shared-object identity.

An unknown or mismatched shape returns to the MetaX vendor path. The validated
Qwen3-4B point uses 32 query heads and 8 KV heads; an earlier generic profile
used 4 KV heads and is not accepted for that model.

The public profile and its source sweep are available in:

- [`results/c500-mma-qwen3-4b-hkv8-2026-10-24.json`](results/c500-mma-qwen3-4b-hkv8-2026-10-24.json)
- [`results/c500-mma-profile-qwen3-4b-hkv8-2026-10-24.json`](results/c500-mma-profile-qwen3-4b-hkv8-2026-10-24.json)

## 5. The routing table that replaced the exact shape

An exact match needs the KV length, and the KV length is a device value:
reading it is a device-to-host synchronization, and a synchronization is
illegal while a CUDA graph is being captured.  A captured graph is worse than
that - the decision is baked into the graph at capture time, while the KV
length keeps growing with every replayed step.

v1.6.0 therefore decides by a **shape class and a KV range** instead of by an
exact shape.  The table is host-side data, built from a sweep:

- a class is `(batch, gqa, head_dim)`, together with the KV heads and the
  page size;
- a class is routed to the tensor-core backend only when the chosen split
  count and build win by the routing gate over the whole served request, so
  the baked decision cannot fall out of the gate while the KV length grows;
- the table publishes the KV range it was proven over, and a capture whose
  extent is outside that range is refused;
- the table carries the SHA-256 of the shared object that was measured, so a
  rebuilt artifact can be told from the measured one.

A refusal is a hand-off to the vendor.  Before v1.6.0 a refused capture fell
back to a decode with one split, which is an order of magnitude slower than
the vendor it was supposed to beat (10.1 tok/s against 101).

The shipped table of v1.6.0 is
[`results/graph_profile_v1_6_0.json`](results/graph_profile_v1_6_0.json): two
shape classes at batch one, a split count of 52, the build `v21`, and KV
ranges that reach 12288 tokens.

## 6. The rule that makes the service safe, and the two defects that were fixed

**The page rule.**  A page belongs to a sequence when its first key is inside
it: one comparison, no division, no runtime bound of its own.  It removes the
fault that the batch axis found - a split count above one, rows of the block
table wider than the sequence needs, and page ids in the tail of those rows
that no pool holds - and it costs nothing measurable (+0.11 % end to end).

**The eager path stopped synchronising with the device.**  It read the length
of the KV from the device once per layer per token, and a device to host copy
makes the host wait for the device to drain, so the pipeline of the thirty six
layers was broken and the time of a token became the sum of the layers.  The
length comes from the metadata of vLLM now, and the state of the batch is
read once per step.  The eager path at 52 counts went from 41.410 to 48.437
tok/s, and at 104 counts from 43.471 to 48.678 tok/s.

**The ceiling of a step was measured on both of its memory-bound axes.**  The
attention runs at 1433 GB/s and the weight GEMV at 1408 GB/s, against a read
peak of 1611 GB/s, and a pure read of the same 8.045 GB in the same structure
is *slower* than the GEMV.  At bfloat16 there is no kernel-level room left on
either line; the last per cent is in the number of bytes.

The numbers behind this section, and the sessions that produced them, are in
[`C500_CEILING_STAGING_PATH_20261127.md`](C500_CEILING_STAGING_PATH_20261127.md)
and [`V1_6_RELEASE_VALIDATION.md`](V1_6_RELEASE_VALIDATION.md).

## 7. Measurement rules

MXFlashAttn applies the following rules before publishing a performance
comparison:

1. Use identical model, prompts, output length, and software stack.
2. Disable or explicitly report prefix caching.
3. Run vendor and candidate paths in isolated or controlled processes.
4. Require dispatch evidence for the candidate kernel.
5. Keep operator latency separate from end-to-end token throughput.
6. Report the project v7 baseline separately from the MetaX vendor baseline.
7. Publish negative and noisy regions instead of extrapolating a crossover.

The resulting evidence map is maintained in [`EVIDENCE.md`](EVIDENCE.md).
