# MXFlashAttn Technical Highlights

Version: v1.5.0

Updated: 2026-10-24

This document explains the implementation work behind the public performance
figures. It focuses on problems that had to be solved between an isolated
attention kernel and a kernel that can be selected, measured, and safely
rejected inside a real vLLM worker.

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

## 5. Measurement rules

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
