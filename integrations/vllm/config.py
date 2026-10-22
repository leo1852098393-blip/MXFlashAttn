VLLM_TARGET_VERSION = "0.17.0"
VLLM_SUPPORTED_VERSIONS = ("0.17.0", "0.28.0")
QUICK_MODEL = "/mnt/moark-models/Qwen3-0.6B"
SHOWCASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"


def validate_vllm_version(version: str) -> None:
    if version not in VLLM_SUPPORTED_VERSIONS:
        raise RuntimeError(
            f"MXFlashAttn supports vLLM versions {', '.join(VLLM_SUPPORTED_VERSIONS)}; found {version}. "
            "Confirm compatibility before selecting an attention backend."
        )
