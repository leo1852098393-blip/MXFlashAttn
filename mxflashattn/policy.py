from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


Phase = Literal["prefill", "decode"]
Backend = Literal["vendor", "m1_prefill_chunked", "m1_split_kv", "mma_split_kv"]


@dataclass(frozen=True)
class WorkloadShape:
    """Shape metadata used by the v1.4 candidate policy.

    This object contains no tensors and performs no device queries. It is
    deliberately suitable for local tests and for later integration with a
    vLLM adapter.
    """

    phase: Phase
    batch_size: int
    query_len: int
    kv_len: int
    head_dim: int
    gqa_ratio: int

    def __post_init__(self) -> None:
        if self.phase not in ("prefill", "decode"):
            raise ValueError("phase must be 'prefill' or 'decode'")
        if self.batch_size <= 0 or self.query_len <= 0 or self.kv_len <= 0:
            raise ValueError("batch_size, query_len, and kv_len must be positive")
        if self.head_dim <= 0 or self.gqa_ratio <= 0:
            raise ValueError("head_dim and gqa_ratio must be positive")


@dataclass(frozen=True)
class DispatchPolicyConfig:
    """Candidate thresholds, not production calibration.

    The values are intentionally disabled by default. They must be calibrated
    on the target C500 environment before being used for runtime dispatch.
    """

    enabled: bool = False
    calibrated: bool = False
    prefill_batch_min: int = 4
    prefill_kv_len_min: int = 512
    decode_batch_min: int = 16
    decode_kv_len_min: int = 256
    profile_min_improvement_pct: float = 5.0
    # Parameterised fallback for shapes that are not in the profile.  It is
    # disabled by default: the profile is the measured evidence, and a rule
    # that was fitted on it must not silently extrapolate to unseen shapes.
    fallback_split_enabled: bool = False
    fallback_split_divisor: int = 16
    fallback_split_max: int = 32
    fallback_split_page_size: int = 16


@dataclass(frozen=True)
class DispatchDecision:
    backend: Backend
    reason: str
    eligible: bool
    policy_enabled: bool
    thresholds_calibrated: bool
    mma_splits: int | None = None
    mma_variant: str | None = None
    mma_so: str | None = None


def split_rule_fallback(
    shape: WorkloadShape,
    *,
    page_size: int = 16,
    divisor: int = 16,
    max_splits: int = 32,
) -> int:
    """Parameterised KV-split fallback for shapes that are not in the profile.

    The rule mirrors the shape of the measured optimum: the number of splits
    grows with the number of KV pages but never exceeds the number of pages
    (a split that owns less than one page is slower than no split at all) and
    never exceeds ``max_splits``.  The divisor is a calibration parameter, not
    a constant of nature; it has to be refitted whenever the kernel changes.
    """
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    if divisor <= 0:
        raise ValueError("divisor must be positive")
    if max_splits <= 0:
        raise ValueError("max_splits must be positive")
    pages = -(-shape.kv_len // page_size)
    splits = int(round(pages / divisor))
    return max(1, min(splits, pages, max_splits))


class AdaptiveDispatchPolicy:
    """Safe, tensor-free candidate policy for later runtime integration."""

    def __init__(self, config: DispatchPolicyConfig | None = None, profile=None) -> None:
        self.config = config or DispatchPolicyConfig()
        self.profile = profile

    def select(self, shape: WorkloadShape) -> DispatchDecision:
        config = self.config
        if not config.enabled:
            return DispatchDecision(
                backend="vendor",
                reason="policy_disabled",
                eligible=False,
                policy_enabled=False,
                thresholds_calibrated=config.calibrated,
            )
        if not config.calibrated:
            return DispatchDecision(
                backend="vendor",
                reason="thresholds_not_calibrated",
                eligible=False,
                policy_enabled=True,
                thresholds_calibrated=False,
            )

        if self.profile is not None:
            if not self.profile.calibrated:
                return DispatchDecision(
                    backend="vendor",
                    reason="profile_not_calibrated",
                    eligible=False,
                    policy_enabled=True,
                    thresholds_calibrated=False,
                )
            selected = self.profile.best_point(
                shape,
                minimum_improvement_pct=config.profile_min_improvement_pct,
            )
            if selected is not None:
                backend = selected.backend
                reason = (
                    "profile_no_material_improvement"
                    if backend == "vendor"
                    else "profile_exact_shape_match"
                )
                return DispatchDecision(
                    backend=backend,
                    reason=reason,
                    eligible=backend != "vendor",
                    policy_enabled=True,
                    thresholds_calibrated=True,
                    mma_splits=selected.mma_splits,
                    mma_variant=selected.mma_variant,
                    mma_so=selected.mma_so,
                )
            if config.fallback_split_enabled:
                splits = split_rule_fallback(
                    shape,
                    page_size=config.fallback_split_page_size,
                    divisor=config.fallback_split_divisor,
                    max_splits=config.fallback_split_max,
                )
                return DispatchDecision(
                    backend="mma_split_kv",
                    reason="profile_fallback_split_rule",
                    eligible=True,
                    policy_enabled=True,
                    thresholds_calibrated=True,
                    mma_splits=splits,
                )
            return DispatchDecision(
                backend="vendor",
                reason="profile_no_exact_match",
                eligible=False,
                policy_enabled=True,
                thresholds_calibrated=True,
            )

        if shape.phase == "prefill":
            eligible = (
                shape.batch_size >= config.prefill_batch_min
                and shape.kv_len >= config.prefill_kv_len_min
            )
            return DispatchDecision(
                backend="m1_prefill_chunked" if eligible else "vendor",
                reason="prefill_threshold_match" if eligible else "prefill_below_threshold",
                eligible=eligible,
                policy_enabled=True,
                thresholds_calibrated=True,
            )

        eligible = (
            shape.batch_size >= config.decode_batch_min
            and shape.kv_len >= config.decode_kv_len_min
            and shape.gqa_ratio in (2, 4, 8)
            and shape.head_dim in (64, 128)
        )
        return DispatchDecision(
            backend="m1_split_kv" if eligible else "vendor",
            reason="decode_threshold_match" if eligible else "decode_shape_or_threshold_miss",
            eligible=eligible,
            policy_enabled=True,
            thresholds_calibrated=True,
        )
