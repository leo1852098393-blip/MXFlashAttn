# v1.5.0 C500 Unrolled Combine Validation

Date: 2026-10-23

## Scope

This note records the first v1.5.0 serving-wiring check for the
compile-time-unrolled split-KV combine. The v1.5.0 branch remains local-only;
no GitHub, GitLink, or PyPI push was performed.

## Local Gate

- Python suite: `157 passed, 10 skipped`.
- New tests cover:
  - explicit unrolled selection;
  - legacy fallback when the extension has no unrolled binding;
  - strided packed KV views staying on the safe strided binding;
  - separate unrolled dispatch evidence in TTFT summaries.
- The TTFT comparison gate now also rejects incomplete request records,
  generated-token counts that disagree with token-ID arrays, and dispatch paths
  that lack an explicit verification flag.
- The default dispatcher is unchanged unless the opt-in environment variable is
  set.

## C500 Operator Smoke

Environment:

- MetaX C500, 64 GiB
- MACA `3.5.3.20`
- PyTorch `2.8.0+metax3.5.3.9`
- vLLM `0.17.0` installed, not used for this operator-only result

The isolated v1.5.0 tree was rebuilt with the C500 `mxcc` toolchain. The native
binding exported `paged_decode_split_unrolled`. Three short cases completed:

| Batch | Context | NP | Existing | Unrolled | Max abs error |
|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 4 | 43.435 us | 40.576 us | 0 |
| 1 | 512 | 4 | 100.651 us | 97.835 us | 0 |
| 1 | 512 | 16 | 49.408 us | 45.909 us | 0 |

The short smoke measured `1.03x` to `1.08x` speedup. It is consistent with the
larger split/combine study: the benefit is small, shape-dependent, and most
visible when combine overhead is a meaningful fraction of total kernel time.

Raw output remained in the ignored remote directory:

`/tmp/mxfa_v15_unrolled_eval_20261023/artifacts/unrolled_eval/operator_smoke.json`

## vLLM Runtime Finding

The first vLLM 0.17.0 streaming attempts loaded Qwen3-0.6B and allocated the
KV cache, but the request stayed at `Processed prompts: 0/1` until a bounded
90-second timeout. Both the vendor baseline and the project path showed this
behavior, so those attempts are not performance evidence.

A separate one-request runtime probe with
`async_scheduling=False` completed successfully:

```text
DONE 1  Paged KV cache is a type of
```

The C500 streaming harness now exposes this as the explicit
`--disable-async-scheduling` option. It does not alter the library default.

## Next Evidence Gate

Run fresh-process vLLM baseline, M1, and unrolled-combine candidates with:

- `--disable-async-scheduling`;
- identical prompts, model, context limit, and output token limit;
- dispatch evidence proving the selected kernel variant;
- output-token equality checks;
- repeated TTFT/throughput measurements.

The earlier `stream_baseline.json`, `stream_m1.json`, and
`stream_unrolled.json` files each contain only four requests and no output
token-ID arrays. They are smoke evidence only. The separate
`streaming_100/preflight_baseline.json` is also a four-request preflight, not a
100-request measurement. The hardened local summarizer correctly leaves the
kernel TTFT claim and percentage change unset for those legacy files.

Until that gate completes, the unrolled binding remains an opt-in research
path and must not be described as a serving speedup.

## 2026-10-23 Run Status

The current local commit was archived and the source bundle transfer to the
C500 instance completed. Before extraction/build confirmation, the instance
began closing SSH sessions immediately after authentication, including a
minimal `echo` probe. The GPU was idle in the last successful health check and
no vLLM process was left running. This is an infrastructure/session blocker,
not a code or compiler result.

No v1.5.0 remote push was performed. Resume from local commit `a1844f7` after
the instance SSH service is available again, then rebuild the native extension
and run the three fresh-process measurements described above.

## Follow-up Dispatch Smoke

Date: 2026-10-23

The C500 instance was reachable on the previously supplied vLLM 0.17.0
endpoint. The earlier SSH disconnect did not indicate that the instance was
stopped. Preflight passed on the live instance:

- MetaX C500, 65,536 MiB reported memory;
- driver 3.8.30 and MACA 3.5.3.20;
- PyTorch `2.8.0+metax3.5.3.9`;
- vLLM `0.17.0` and Triton `3.0.0+metax3.5.3.9`;
- `mxmmain.so` imported successfully and exposed
  `paged_decode_split_unrolled`.

A bounded one-request M1 smoke used Qwen3-0.6B, eager mode, async scheduling
disabled, and an eight-token output limit. The request completed with all
eight token IDs. The process exited successfully. This confirms that the
current environment can complete the small streaming request when async
scheduling is disabled.

It did **not** pass the project-kernel dispatch gate:

- candidate registration returned `registered=true`;
- the runtime log selected the `FLASH_ATTN` family;
- the plugin log recorded only its import, with the parent implementation
  module `vllm_metax.v1.attention.backends.flash_attn`;
- no `MXFlashAttnImpl` construction or forward-entry record appeared;
- dispatch event count was zero, so neither M1 nor unrolled combine was
  verified.

The measured one-request TTFT (`70.11 ms`) and token rate (`49.80 token/s`)
are diagnostic only. They are not baseline comparisons and must not be used
as kernel performance claims. Since the dispatch gate failed, the planned
baseline/M1/unrolled E2E comparison was stopped without running a larger
request matrix.

After shutdown, `mx-smi` reported 0% utilization, 826 MiB used, and no GPU
process. The test JSON, full process log, plugin log, and empty dispatch log
are archived under
`artifacts/v15_vllm017_dispatch_gate_20261023/`.

This follow-up supersedes the earlier statement that the instance was
unavailable. The remaining blocker is the vLLM backend-selection/registration
boundary, not C500 availability, model loading, or request completion. Before
renting more test time, add a local integration check that proves the selected
implementation class is `MXFlashAttnImpl`; then repeat only a one-request
dispatch smoke. Do not run the larger A/B until a successful
`m1_split_decode` event is present.
