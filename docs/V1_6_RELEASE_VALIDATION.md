# MXFlashAttn v1.6.0 Release Validation

Status: **published** on 2026-12-03 - the tag `v1.6.0` on GitHub and on the
GitLink mirror, and the `mxflashattn==1.6.0` distribution on PyPI.

Baseline: v1.5.0 (`1b8b143`, 2026-10-24)

Date: 2026-12-03

Target: MetaX C500 / MXMACA

License: Apache-2.0

## Release scope

v1.5.0 connected one exact operator shape to a real vLLM worker.  **v1.6.0
turns that into a routing table that serves a request, and it measures where
the ceiling of that request is.**

The campaign ran twenty four sessions on one C500 and produced the following
state:

- the tensor-core decode kernel is routed by a shape class and a KV range
  instead of by one exact shape;
- the page rule that makes a service safe is in the kernel, and it is free;
- the count is baked into a captured CUDA graph, and the price of the graph
  is measured instead of estimated;
- the eager path, which decides the count per call, does not synchronise
  with the device any more;
- the ceiling of a decode step is measured on both of its memory-bound axes,
  and it is the memory roofline of the card.

## The end to end result

Qwen3-4B in FP16, vLLM 0.17.0, an 8128-token prompt that generated 64
tokens, batch one, the vendor and the in-house path measured in the same
session on the same card:

| Arm | Throughput | Against the vendor |
| --- | ---: | ---: |
| MetaX vendor | 101.587 tok/s | - |
| MXFlashAttn, v21 build | 111.208 tok/s | **+9.47 %** |
| MXFlashAttn, swizzled build | 111.088 tok/s | +9.35 % |

The cost of the rule that makes the service safe is **+0.11 %**: it is one
comparison per tile and no value that the decode does not already hold.

At a batch of eight, sixteen and thirty two the same path is within **1.3 %**
of the vendor, and the number of tokens does not multiply with the batch: the
weight GEMV is read once per step and not once per token, and the attention
grows with the batch while the copy does not.  The campaign's number is the
number of a single request.

## The ceiling of a decode step

A decode step of this model reads 8.045 GB of weights and the KV of the
context.  The weights are 61 % of the step, the attention 17 %, the
elementwise work 15 %, and the device is idle 7 % of the time.

| Line | Bandwidth | The read peak of the card | Share |
| --- | ---: | ---: | ---: |
| The attention decode kernel | 1433 GB/s | 1611 GB/s | 88.9 % |
| The weight GEMV of a step | 1408 GB/s | 1611 GB/s | 87.4 % |

The weight GEMV was measured from the trace of a running server: the calls
come in a cycle of exactly 145 per step - one head and four projections for
each of the thirty six layers - and that cycle repeats sixty three times in
the window of the trace.  The step costs 5.715 ms of device time for
8.045 GB, which is 1408 GB/s.

**There is no kernel-level room left on either line at bfloat16.**  A pure
read of the same 8.045 GB in the same structure, as 145 reductions, takes
6.575 ms:  the GEMV is 0.408 ms *faster* than the read that moves the same
bytes in the same structure.  The last per cent of this campaign is not in a
kernel, it is in the number of bytes: eight-bit weights would take 2.7 ms off
a step, and eight-bit KV is the other axis.

## The routing table and the safe fallback

- The table publishes the KV range each class was proven over, and a capture
  whose extent is past that range is refused and the request goes to the
  vendor.  The table of the campaign covers 12288 tokens; above it the
  vendor serves the request, and the advantage there is zero by design and
  not by accident.
- A page belongs to a sequence when its first key is inside it.  The rule
  removes the fault that the batch axis found - a split count above one,
  rows of the block table wider than the sequence needs, and page ids in the
  tail of those rows that no pool holds - and it costs one comparison.
- Every arm of every end to end run is checked before its number is read: an
  arm that did not run the count it names, or whose tokens are not the
  tokens of the vendor, one for one, is discarded.  One arm of the campaign
  was discarded by that guard.

## The two runtime defects that were fixed

- **The eager path synchronised with the device.**  It read the length of
  the KV from the device once per layer per token, and a device to host copy
  makes the host wait for the device to drain, so the pipeline of the
  thirty six layers was broken and the time of a token became the sum of the
  layers instead of their maximum.  vLLM carries the maximum of the lengths
  on the host in its metadata, so the length is read from there now, and the
  state of the batch is read from the device once per step.
- **A refusal of the table became a decode with one split.**  A forced
  capture whose count the table refuses fell back to a decode with one
  split, which is an order of magnitude slower than the vendor it was
  supposed to beat:  10.1 tok/s against 101.  A refusal now goes to the
  vendor.

Both fixes are measured.  The eager path at 52 counts went from 41.410 to
48.437 tok/s and at 104 counts from 43.471 to 48.678 tok/s, so the price of
the eager path against the captured graph fell from -62.27 % to -55.57 % and
from -59.91 % to -55.13 %.  The graph arm did not move (-0.68 % and +0.06 %),
which is the control.

**The attribution of that price is a correction, not a number.**  The two
arms differ in more than the attention:  the harness sets
`enforce_eager=not args.graphs`, so the graph arm captures a CUDA graph of the
whole model and the eager arm launches every operator of the model on its own.
The synchronisation was 6.7 of the 62.3 points;  the other nine tenths is the
launch path of the runtime, which no count can buy back.  **A count that
follows the call is worth about two per cent of the end to end number, not
sixty.**

## The shipped routing table

- The table of the release is
  [`results/graph_profile_v1_6_0.json`](results/graph_profile_v1_6_0.json).
  It is a byte-identical copy of the campaign's
  `results/graph_profile_session41_single_v21.json`, the table that served
  the run above.
- It holds two shape classes at batch one - GQA 4 and GQA 8, head dimension
  128, eight KV heads, page size 16 - both routed to the MMA backend with a
  split count of 52 and the build `v21`, over KV ranges that reach 12288
  tokens.
- The table carries the SHA-256 of the shared object that was measured.  A
  rebuilt shared object hashes differently, so a deployment declares the
  artifact it deploys with
  [`../scripts/pin_build_fingerprint.py`](../scripts/pin_build_fingerprint.py)
  (`--force`, which replaces the hash of the measured artifact with the hash
  of the deployed one) before the table routes to it.  Until it does, the
  runtime refuses the class and the vendor serves the request, which is the
  designed behaviour.

## Reproduction assets

- The ceiling document, with every session behind it:
  [`C500_CEILING_STAGING_PATH_20261127.md`](C500_CEILING_STAGING_PATH_20261127.md)
- The evidence index:
  [`EVIDENCE.md`](EVIDENCE.md)
- The raw evidence of every session:
  [`results/`](results/)
- The measurement scripts:
  [`../scripts/`](../scripts/)
- The development gates this release is measured against:
  [`V1_6_DEVELOPMENT_GATES.md`](V1_6_DEVELOPMENT_GATES.md)

## What is not claimed

- No general claim over the vendor.  The path is ahead in the single request
  regime and within 1.3 % of the vendor under concurrency, and the vendor
  serves every request above the KV range of the table.
- No TTFT claim, no prefill claim, no BF16 claim, no GQ=7 claim, and no
  vLLM version beyond the ones named.
- The weights and the KV cache are bfloat16.  Eight-bit is the next
  subject and it is not a capability of this version.  Eight-bit weights were
  measured on this card after the candidate was frozen:  the eight bit
  product of the stack moves its bytes at 540 GB/s against 1203 GB/s for the
  bfloat16 product at the same shape, so it would be slower, not faster,
  without a kernel of our own.
- The backward pass is the explicit MetaX provider; there is no in-house
  backward kernel.

## Release status

The tree is the published release: the tests pass locally, the documentation,
the evidence index and the changelog are updated, and the artefacts rebuild
byte for byte on the C500.  **The tag, the push and the package were made on
2026-12-03** on the owner's order, and the manifest of the campaign carries
`publish_allowed=true` from the release commit on.

The three platforms of the release - GitHub tag and release, the PyPI package
and the GitLink mirror - and the checks that follow each of them are in
[`V1_6_RELEASE_PROCEDURE.md`](V1_6_RELEASE_PROCEDURE.md).
