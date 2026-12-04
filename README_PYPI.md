# MXFlashAttn

**MXFlashAttn 1.6.1** provides a FlashAttention-compatible Python API and an
observable paged-decode integration for **MetaX C500 / MXMACA**, with a
shape-level routing table that sends a decode step to the in-house
tensor-core kernel only where that kernel was measured to win, and hands
every request it cannot serve back to the MetaX vendor.

The package combines:

- validated dense, varlen, and KV-cache forward entry points;
- explicit validation, dispatch information, and opt-in reference fallback;
- an M1 Split-KV decode path for C500 paged KV cache;
- a shape-level MMA Split-KV routing table: the split count and the build per
  shape class and KV range, bound to the SHA-256 of the measured binary;
- vLLM EngineCore registration and per-dispatch evidence.

Native C500 extensions are compiled inside the target MetaX/MACA environment.
The PyPI artifact supplies the Python API, integration layer, routing-table
handling, and registration entry point; the kernel sources and the shipped
routing table are in the source distribution and in the repository.

## Install

```bash
python -m pip install mxflashattn==1.6.1
```

Base requirements:

- Python 3.10+
- PyTorch 2.4+
- PyYAML 6.x

For the vLLM 0.17 dependency contract:

```bash
python -m pip install "mxflashattn[vllm]==1.6.1"
```

MetaX deployments normally provide their own compatible PyTorch, vLLM, and
MXMACA wheels. vLLM 0.17.0 and 0.28.0 were validated on separate C500 software
stacks; they are not interchangeable environments.

## What v1.6.1 measures

Qwen3-4B on two MetaX C500 instances, vLLM 0.17.0, the vendor arm and the
in-house arm measured in the same session on the same card, with the arms
rotated so that no arm could benefit from its position.

On the instance the shipped routing table was measured on:

| Arm | Throughput | Against the vendor |
| --- | ---: | ---: |
| MetaX vendor | 100.643 tok/s | - |
| MXFlashAttn, the table of v1.6.0 | 110.848 tok/s | +10.14 % |
| MXFlashAttn, the refreshed table | 110.586 tok/s | **+9.88 %** |

On the first instance, where v1.6.0 was released:

| Arm | Throughput | Against the vendor |
| --- | ---: | ---: |
| MetaX vendor | 101.587 tok/s | - |
| MXFlashAttn, v21 build | 111.208 tok/s | **+9.47 %** |
| MXFlashAttn, swizzled build | 111.088 tok/s | +9.35 % |

The request was an 8128-token prompt that generated 64 tokens, at a batch of
one. At a batch of 8, 16 and 32 the same path stays within **1.3 %** of the
vendor. The 12288 tokens are the coverage of the routing table, not the
context of that measurement.

So the result replicates on a second card, and the refresh of v1.6.1 does not
change what the path delivers: the two tables sit 0.26 points apart on that
card while the vendor arm itself spans 1.6 points. What the refresh changes is
what the table knows about itself - the table of v1.6.0 carried no measured
worst case for one of its two classes.


Both memory-bound lines of a decode step were measured against the read peak
of the card:

| Line | Bandwidth | Read peak of the card | Share |
| --- | ---: | ---: | ---: |
| The attention decode kernel | 1433 GB/s | 1611 GB/s | 88.9 % |
| The weight GEMV of a step | 1408 GB/s | 1611 GB/s | 87.4 % |

A pure read of the same 8.045 GB in the same structure is *slower* than the
GEMV, so at bfloat16 there is no kernel-level room left on either line: the
last per cent is in the number of bytes.

## The routing table

The table is host-side data, built from a sweep, and it decides by a shape
class `(batch, gqa, head_dim)` and a KV range instead of by one exact shape:

- a class is routed to the tensor-core backend only when the chosen split
  count and build win by the routing gate over the whole served request, so
  the decision baked into a captured graph cannot fall out of the gate while
  the KV length grows;
- the table publishes the KV range it was proven over, and a capture whose
  extent is outside that range is refused;
- the table carries the SHA-256 of the shared object that was measured, so a
  rebuilt artifact can be told from the measured one;
- a refusal is a hand-off to the vendor, never a slow in-house decode.

The table of the release is `docs/results/graph_profile_v1_6_0.json`: two shape
classes at batch one, a split count of 52, the build `v21`, and KV ranges that
reach 12288 tokens.

Deploying it takes three commands, from a checkout of the repository:

```bash
export MACA_PATH=/opt/maca
bash csrc_native/build_mma_v21.sh 21 _swz     # -> csrc_native/mxmmadecv21_swz.so

export MXFA_MMA_SO=csrc_native/mxmmadecv21_swz.so
export MXFA_MMA_GRAPH_PROFILE=docs/results/graph_profile_v1_6_1.json

python scripts/pin_build_fingerprint.py \
  --table "$MXFA_MMA_GRAPH_PROFILE" --build v21 \
  --so csrc_native/mxmmadecv21_swz.so --force
```

`--force` replaces the hash of the artifact the campaign measured with the
hash of the binary you deploy; the command prints both hashes. Without that
step the runtime keeps the request on the vendor path, which is the designed
behaviour and not a failure.

## Python API

```python
import os
import torch

from mxflashattn import flash_attn_func, get_last_dispatch_info

# Explicitly enable the correctness/reference path when no native provider exists.
os.environ["MXFLASHATTN_ALLOW_FALLBACK"] = "1"

q = torch.randn(1, 32, 8, 64, dtype=torch.float16)
k = torch.randn(1, 128, 2, 64, dtype=q.dtype)
v = torch.randn_like(k)

out = flash_attn_func(q, k, v, causal=True)
print(out.shape)
print(get_last_dispatch_info())
```

The reference path is intended for API checks and correctness comparison. It
is not a C500 performance backend. Without
`MXFLASHATTN_ALLOW_FALLBACK=1`, a missing native provider raises an explicit
error instead of silently selecting a slow path.

Public entry points:

```python
from mxflashattn import (
    flash_attn_func,
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
    get_last_dispatch_info,
)
```

## Verified Scope

| Area | v1.6.1 status |
| --- | --- |
| M1 decode | FP16 / BF16, head dimensions 64 / 128, GQA ratios 2 / 4 / 8 |
| vLLM 0.17.0 | Real Qwen3-4B/8B generation, M1 and MMA dispatch, the routing table, the captured graph, the safe fallback to vendor, and long-decode measurements |
| vLLM 0.28.0 | EngineCore plugin registration, real M1 dispatch, and a Qwen3-8B shape matrix |
| MMA decode | FP16 single-token decode, routed by a shape class and a KV range; the table of the release covers 12288 tokens |
| Prefill | MetaX vendor production path; chunked prefill remains a correctness reference |
| Backward | Explicit MetaX provider integration; no in-house backward kernel |

In four vLLM 0.17.0 long-decode workloads, M1 delivered 2.67-3.54x the
throughput of the project's historical v7 path and reached 79.2%-86.5% of
MetaX vendor throughput. In one exact Qwen3-4B operator shape, MMA median
latency was `43.520 us` versus `46.592 us` for vendor over 100 rounds.

In the reported
[vLLM 0.28.0 Qwen3-8B matrix](https://github.com/leo1852098393-blip/MXFlashAttn/blob/main/docs/V1_5_028_MATRIX.md),
long-KV samples at batch 16 or larger remained 28%-46% below MetaX vendor. No
general M1-over-vendor crossover is claimed.

These results are bound to their recorded device, software stack, model,
shape, and baseline. The MMA operator comparison is operator-level, not an
end-to-end request-speedup claim; the +9.47 % is an end-to-end request-level
result in the single-request regime.

## Runtime Boundaries

- Prefill and unprofiled decode shapes retain the MetaX vendor path.
- M1 requires its documented dtype, layout, head-dimension, and GQA contract.
- MMA requires a routing-table match: the shape class, the KV range the table
  was proven over, the KV heads, the page size, the binary variant, and the
  identity of the shared object. A request outside the range is served by the
  vendor.
- The weights and the KV cache are bfloat16. Eight-bit is the next subject
  and it is not a capability of this version.
- Short or low-concurrency requests may not benefit from M1.
- FP8 KV cache, multi-card execution, SGLang, GQ=7, and general TTFT gains are
  not v1.6.1 support claims.
- Unsupported API options fail explicitly or follow a documented fallback.

## Development and Audit

The project's own kernel implementations under `csrc_native/` were written by
AI coding agents. The project owner set the project goals, verification rules,
and release boundary, and made the final accept-or-reject decisions for code
changes and public claims.

Favorable measurements do not automatically become performance claims. The
short-KV `+15.2%` difference was the same order as repeated-run variance; the
long-KV `+22.7%` result was a single observation and does not establish a
general crossover. Neither is used for a general performance claim.

A performance result is attributed to MXFlashAttn only when the associated
`dispatch.jsonl` contains a successful `m1_split_decode` or
`mma_split_decode` event.

## Documentation

- [GitHub repository](https://github.com/leo1852098393-blip/MXFlashAttn)
- [GitLink mirror](https://gitlink.org.cn/Leo77/MXFlashAttn)
- [API guide](https://github.com/leo1852098393-blip/MXFlashAttn/blob/main/docs/API.md)
- [Support matrix](https://github.com/leo1852098393-blip/MXFlashAttn/blob/main/docs/support-matrix.md)
- [Evidence index](https://github.com/leo1852098393-blip/MXFlashAttn/blob/main/docs/EVIDENCE.md)
- [Release validation](https://github.com/leo1852098393-blip/MXFlashAttn/blob/main/docs/V1_6_RELEASE_VALIDATION.md)
- [The ceiling of a decode step](https://github.com/leo1852098393-blip/MXFlashAttn/blob/main/docs/C500_CEILING_STAGING_PATH_20261127.md)

## License

Apache License 2.0. MXMACA runtime, MetaX vendor packages, vLLM, model
weights, and datasets remain subject to their respective licenses.
