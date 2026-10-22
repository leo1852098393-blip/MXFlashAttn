# vLLM Integration

The integration supports the vLLM v1 registration path. vLLM 0.17.0 remains
the historical validated target. A separate C500 run on vLLM/vllm-metax 0.28.0,
MACA 3.8.2.6 and PyTorch 2.10.0 validated packed, non-contiguous KV-cache
strides through the native M1 split-KV decode path.

On the tested Qwen3-0.6B model, a deterministic 16-token generation matched
the vendor-only output exactly. Its worker dispatch log recorded 420
`m1_split_decode` calls (`np=64`) and 448 official vendor split calls. This is
a compatibility and short-generation correctness smoke test, not a performance
benchmark or general production-support claim. Prefill remains on the MetaX
vendor path; M1 remains opt-in.

Use `smoke_generate.py --baseline-only` for a vendor baseline and
`--candidate` to register the integration and record candidate dispatch.
Weights and hardware-specific native binaries are not included in this source
tree. See `../../docs/C500_20261022_STAGE_B_REPORT.md` for environment,
limitations and evidence locations.
