#!/usr/bin/env python3
"""End-to-end check of a dispatch profile against the dispatch policy.

The profile is the table that the runtime consults, the policy is the code that
reads it.  This script proves that the two agree on every measured shape, that
the uncovered shapes stay on the vendor backend, and that the optional
parameterised split fallback stays off by default.

    python scripts/verify_dispatch_profile.py <profile.json> [--verbose]

Exit status 0 means every check passed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mxflashattn.policy import (  # noqa: E402
    AdaptiveDispatchPolicy,
    DispatchPolicyConfig,
    WorkloadShape,
    split_rule_fallback,
)
from mxflashattn.profile import load_profile  # noqa: E402


def shape_of(point) -> WorkloadShape:
    return WorkloadShape(
        phase=point.phase,
        batch_size=point.batch_size,
        query_len=point.query_len,
        kv_len=point.kv_len,
        head_dim=point.head_dim,
        gqa_ratio=point.gqa_ratio,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", type=Path)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    profile = load_profile(args.profile)
    # The shipped defaults are fail-closed: the policy is disabled and not
    # calibrated, so it can only answer "vendor".
    default_config = DispatchPolicyConfig()
    default_policy = AdaptiveDispatchPolicy(default_config, profile)
    default_decision = default_policy.select(WorkloadShape(
        phase="decode", batch_size=1, query_len=1, kv_len=4096,
        head_dim=128, gqa_ratio=4,
    ))
    if default_decision.backend != "vendor":
        failures.append("the default policy is not fail-closed")
    if default_decision.reason != "policy_disabled":
        failures.append(
            "the default policy reason is %s, expected policy_disabled"
            % default_decision.reason)

    # With the profile calibrated, the policy has to reproduce it exactly.
    config = DispatchPolicyConfig(enabled=True, calibrated=True)
    policy = AdaptiveDispatchPolicy(config, profile)

    failures: list[str] = []
    covered = 0
    vendor_only = 0
    by_head_dim: dict[int, list[int]] = {}
    by_variant: dict[str, int] = {}

    for point in profile.points:
        if point.backend != "vendor":
            continue
        shape = shape_of(point)
        decision = policy.select(shape)
        slot = by_head_dim.setdefault(point.head_dim, [0, 0])
        slot[1] += 1
        expected = [p for p in profile.points
                    if p.backend == "mma_split_kv" and p.matches(shape)]
        if not expected:
            vendor_only += 1
            if decision.backend != "vendor":
                failures.append(
                    "shape %s must stay on vendor, policy chose %s"
                    % (shape, decision.backend))
            elif decision.reason not in (
                    "profile_no_exact_match", "profile_no_material_improvement"):
                failures.append(
                    "shape %s uncovered, unexpected reason %s"
                    % (shape, decision.reason))
            continue

        covered += 1
        slot[0] += 1
        best = min(expected, key=lambda p: p.median_latency_ms)
        if decision.backend != "mma_split_kv":
            failures.append(
                "shape %s must use mma_split_kv, policy chose %s"
                % (shape, decision.backend))
            continue
        if decision.mma_so != best.mma_so:
            failures.append(
                "shape %s chose %s, profile recorded %s"
                % (shape, decision.mma_so, best.mma_so))
        if decision.mma_splits != best.mma_splits:
            failures.append(
                "shape %s chose %s splits, profile recorded %s"
                % (shape, decision.mma_splits, best.mma_splits))
        key = "%s/%s" % (best.mma_variant, best.mma_so)
        by_variant[key] = by_variant.get(key, 0) + 1

    # A shape that was never measured must fall back to the vendor backend.
    unknown = WorkloadShape(
        phase="decode", batch_size=7, query_len=1, kv_len=1023,
        head_dim=96, gqa_ratio=3,
    )
    unknown_decision = policy.select(unknown)
    if unknown_decision.backend != "vendor":
        failures.append(
            "unmeasured shape did not fall back to vendor: %s"
            % unknown_decision.backend)

    # The parameterised split fallback stays off by default.
    if config.fallback_split_enabled:
        failures.append("fallback split rule must be disabled by default")
    fallback_config = DispatchPolicyConfig(
        enabled=True, calibrated=True, fallback_split_enabled=True)
    fallback_policy = AdaptiveDispatchPolicy(fallback_config, profile)
    fallback_decision = fallback_policy.select(unknown)
    expected_splits = split_rule_fallback(
        unknown,
        page_size=fallback_config.fallback_split_page_size,
        divisor=fallback_config.fallback_split_divisor,
        max_splits=fallback_config.fallback_split_max,
    )
    if fallback_decision.backend != "mma_split_kv":
        failures.append("fallback rule did not produce an mma decision")
    elif fallback_decision.mma_splits != expected_splits:
        failures.append(
            "fallback rule produced %s splits, expected %s"
            % (fallback_decision.mma_splits, expected_splits))

    total = covered + vendor_only
    summary = {
        "profile": str(args.profile),
        "shapes": total,
        "dispatched_to_mma": covered,
        "kept_on_vendor": vendor_only,
        "coverage_pct": round(100.0 * covered / max(1, total), 1),
        "by_head_dim": {
            "hd%d" % hd: "%d/%d" % (hit, tot)
            for hd, (hit, tot) in sorted(by_head_dim.items())
        },
        "winners": dict(sorted(by_variant.items(), key=lambda kv: -kv[1])),
        "failures": failures,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if failures:
        print("FAILED: %d check(s)" % len(failures), file=sys.stderr)
        return 1
    print("OK: the policy reproduces the profile on every measured shape",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
