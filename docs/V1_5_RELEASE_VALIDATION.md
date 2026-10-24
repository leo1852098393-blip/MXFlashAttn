# MXFlashAttn v1.5.0 Release Validation

Release date: 2026-10-24

Target: MetaX C500 / MXMACA

License: Apache-2.0

## Release scope

v1.5.0 advances MXFlashAttn from a standalone Split-KV kernel project to an
observable C500 attention integration:

- M1 Split-KV decode is connected to real vLLM 0.17.0 and 0.28.0 workers.
- Candidate execution is recorded through dispatch events.
- Unsupported requests return to the MetaX vendor path.
- An opt-in MMA Split-KV path uses exact-shape profiles instead of nearby-shape
  extrapolation.
- The Python package exposes explicit forward, fallback, and MetaX-provider
  autograd behavior.

Prefill remains on the MetaX vendor path in production requests. The
correctness-oriented chunked prefill implementation remains a research
reference.

## Exact Qwen3-4B MMA validation

Qwen3-4B uses 32 query heads, 8 KV heads, and GQA 4. The public v1.5.0 profile
was rebuilt with the actual `kv_heads=8` configuration; an older generic
`kv_heads=4` profile is not accepted for this model.

The validated operator point is:

| Field | Value |
| --- | --- |
| Device | MetaX C500 64 GiB |
| Stack | MACA 3.5.3.20, PyTorch `2.8.0+metax3.5.3.9`, vLLM 0.17.0 |
| Dtype | FP16 |
| Shape | batch 1, query length 1, KV 128 |
| Heads | 32 Q heads, 8 KV heads, GQA 4 |
| Head dimension / page size | 128 / 16 |
| MMA split count | 4 |
| Measurement | 100 interleaved rounds |

Results:

| Backend | Median latency |
| --- | ---: |
| MetaX vendor | `0.046592 ms` |
| MXFlashAttn MMA Split-KV | `0.043520 ms` |

MMA median latency is about 6.6% lower for this exact operator shape. The
source sweep and selected profile are public:

- [`results/c500-mma-qwen3-4b-hkv8-2026-10-24.json`](results/c500-mma-qwen3-4b-hkv8-2026-10-24.json)
- [`results/c500-mma-profile-qwen3-4b-hkv8-2026-10-24.json`](results/c500-mma-profile-qwen3-4b-hkv8-2026-10-24.json)

This is an operator-level result. It is not presented as a 6.6% improvement
for the full generation request.

## Real-worker dispatch validation

A Qwen3-4B FP16 request used a 127-token prompt and generated 6 tokens through
vLLM 0.17.0. The request produced 396 sampled attention events:

| Dispatch path | Count | Meaning |
| --- | ---: | --- |
| `vendor_prefill_or_blocked` | 72 | Prefill stayed on MetaX vendor |
| `mma_split_decode` | 36 | The first exact KV=128 decode profile matched |
| `vendor_direct` | 288 | Later unprofiled decode shapes returned to vendor |

Every MMA event recorded:

```text
selection=profile_exact_shape_match
kv_splits=4
fallback=false
```

The result validates the path from an exact operator profile to the
EngineCore worker. It does not claim that every generated token used MMA.

## vLLM 0.17 long-decode validation

Four Qwen3-4B/8B workloads generated 1024 tokens with prefix caching disabled
and recorded `m1_split_decode`:

- M1 delivered `2.67-3.54x` the throughput of project v7.
- M1 reached `79.2%-86.5%` of MetaX vendor throughput.
- M1 remained `13.5%-20.8%` below MetaX vendor.

Project v7 is an in-house historical baseline, not the vendor baseline. The
full table and methodology are in
[`V1_5_017_RECHECK.md`](V1_5_017_RECHECK.md).

## vLLM 0.28 validation

The vLLM 0.28.0 integration was validated on a separate stack:

- MACA 3.8.2.6
- PyTorch `2.10.0+metax3.8.2.2`
- Qwen3-8B

The general plugin reached the EngineCore process and real M1 dispatch was
recorded. The published shape matrix also exposes the current boundary:
medium/long-KV, large-batch workloads remain below vendor, with the largest
reported long-KV gap around 46%.

See [`V1_5_028_MATRIX.md`](V1_5_028_MATRIX.md).

## Safety and correctness gates

- M1 accepts only its documented dtype, layout, head-dimension, and GQA
  contract.
- MMA auto mode requires an exact profile match and matching KV-head count,
  page size, compiled variant, and shared-object identity.
- MMA rejects BF16 and unprofiled shapes before loading the candidate kernel.
- CUDA Graph capture uses a conservative fallback when host-side profile
  checks or first-time scratch allocation would violate capture constraints.
- The Split-KV publication guard uses `lane < GQ`; split iteration is bounded
  by `tile_hi`.
- Candidate performance is reported only when dispatch records show that the
  intended kernel executed.

## Explicit limits

- Prefill performance comes from MetaX vendor in the production route.
- Backward uses an explicit MetaX provider; v1.5.0 does not include an
  in-house backward kernel.
- MMA is currently FP16 single-token decode and exact-profile only.
- GQ=7, FP8 KV cache, multi-card execution, and SGLang do not have release
  support claims.
- Operator latency, end-to-end token throughput, TTFT, and memory use are
  reported as separate metrics.
- Results do not transfer automatically across MACA, PyTorch, vLLM, model, or
  workload changes.

## Local release checks

The release tree is validated with:

```bash
python -m pytest -q
python -m compileall -q mxflashattn integrations scripts benchmarks tests csrc_native
python scripts/release_audit.py .
git diff --check
```

The release audit checks required files, credential patterns, Apache-2.0
metadata, package-version consistency, and accidental source archives in the
repository root.

The complete public evidence map is in [`EVIDENCE.md`](EVIDENCE.md).
