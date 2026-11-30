#!/usr/bin/env python3
"""The count that every KV length wants, as a table that a runtime can read.

The law of the ceiling campaign says that the count a request wants is the
count that buys enough parallelism to cover the KV cache, and that this count
walks to the right as the context grows.  A routing table cannot walk, because
a captured graph bakes its count into it, so a table takes a compromise of the
range it covers.  The eager path does not have to take that compromise: its
count is a function of the length of the call.

This script writes the table that the eager path would use instead of the
fixed ceiling.  It reads an interleaved split sweep - the sweep of the
campaign, where every arm of the sweep is one count of one build at one
shape - and for every KV length it writes the count that was the fastest for
the build, next to the improvement against the vendor.

The rule of the table is that the count of a call is the count of the
largest measured length that is not above the length of the call, and a call
below the smallest measured length takes the smallest measured count.  The
rule is stated in the file itself, so that a runtime that reads it does not
have to guess what it means.

usage:
    python scripts/build_count_policy.py <sweep.json> [--build swz]
        [--output policy.json]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import statistics
import sys

ARM_RE = re.compile(r"^mma_s(\d+)_(v17|swz|g256)$")
DEFAULT_BUILD = "swz"


def _median(values):
    if not values:
        return None
    return statistics.median(values)


def build_policy(payload, build=DEFAULT_BUILD):
    """The count that every measured length wants, for one build.

    The sweep holds one case per shape and one arm per count of the build,
    so the fastest arm of a case is the count that the case wants.
    """
    cases = payload.get("cases") or []
    groups = {}
    for case in cases:
        samples = case.get("timing_samples_ms") or {}
        vendor = _median(samples.get("vendor") or [])
        if not vendor:
            continue
        best = None
        for arm, values in samples.items():
            match = ARM_RE.match(arm)
            if not match or match.group(2) != build:
                continue
            ms = _median(values)
            if ms and (best is None or ms < best[1]):
                best = (int(match.group(1)), ms)
        if best is None:
            continue
        kv_len = int(case["seqlen"])
        groups.setdefault(str(int(case["gq"])), {})[str(kv_len)] = {
            "count": best[0],
            "median_ms": best[1],
            "vendor_ms": vendor,
            "improvement_pct": 100.0 * (vendor - best[1]) / vendor,
            "tiles": max(1, (kv_len + 15) // 16),
        }

    return {
        "kind": "mma_count_policy",
        "build": build,
        "rule": (
            "the count of a call is the count of the largest measured KV "
            "length that is not above the length of the call; a call below "
            "the smallest measured length takes the smallest measured count"
        ),
        "groups": groups,
    }


def count_for_length(policy, gqa_ratio, kv_len):
    """The count that the policy names for a call of this length.

    The measured lengths of a group are walked from the longest one that is
    not above the length of the call, and the count of that length is the
    answer.  A call below every measured length takes the smallest measured
    count, which is the count that the shortest measured length wanted.
    """
    groups = (policy.get("groups") or {}).get(str(int(gqa_ratio)))
    if not groups:
        return None
    lengths = sorted((int(k) for k in groups), key=int)
    if not lengths:
        return None
    chosen = None
    for length in lengths:
        if length <= kv_len:
            chosen = length
        else:
            break
    if chosen is None:
        chosen = lengths[0]
    return int(groups[str(chosen)]["count"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=pathlib.Path)
    parser.add_argument("--build", default=DEFAULT_BUILD)
    parser.add_argument("--output", type=pathlib.Path)
    args = parser.parse_args(argv)

    payload = json.loads(args.sweep.read_text(encoding="utf-8"))
    policy = build_policy(payload, build=args.build)

    print("%-6s %-8s %-8s %-14s %s"
          % ("gqa", "KV", "tiles", "the count", "against the vendor"))
    for gqa in sorted(policy["groups"], key=int):
        lengths = policy["groups"][gqa]
        for kv_len in sorted(lengths, key=int):
            row = lengths[kv_len]
            print("%-6s %-8d %-8d %-14d %+.2f %%"
                  % (gqa, int(kv_len), row["tiles"], row["count"],
                     row["improvement_pct"]))

    text = json.dumps(policy, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8", newline="\n")
        print("wrote %s" % args.output)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
