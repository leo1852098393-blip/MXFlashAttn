"""Summarize independent-process C500 M1/v7 runs.

The generated profile is deliberately uncalibrated. A separate correctness
gate must approve candidate points before runtime dispatch can consume it.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


NAME = re.compile(r"^(?P<path>v7|m1)_b(?P<batch>\d+)_s(?P<seqlen>\d+)_np(?P<np>\d+)\.json$")


def _read_run(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    results = payload.get("results", {})
    if payload.get("path") == "v7":
        rows = results.get("v7", [])
        label = "v7"
    else:
        rows = results.get("m1_um2") or results.get("m1_um") or []
        label = "m1"
    row = rows[0] if rows else {}
    events = row.get("dispatch_events", {})
    m1_events = int(events.get("m1_split_decode", 0))
    v7_events = int(events.get("native_decode", 0))
    return {
        "path": label,
        "throughput": float(row["tokens_per_s"]) if row.get("tokens_per_s") else None,
        "wall_s": float(row["wall_s"]) if row.get("wall_s") else None,
        "prompt_tokens_max": row.get("prompt_tokens_max"),
        "dispatch_events": events,
        "dispatch_verified": (m1_events > 0 if label == "m1" else v7_events > 0),
        "payload": payload,
    }


def summarize(directory: Path, *, minimum_gain_pct: float, head_dim: int, gqa_ratio: int) -> dict:
    grouped: dict[tuple[int, int, int], dict[str, dict]] = {}
    for path in sorted(directory.glob("*.json")):
        match = NAME.match(path.name)
        if not match:
            continue
        data = _read_run(path)
        key = (int(match["batch"]), int(match["seqlen"]), int(match["np"]))
        grouped.setdefault(key, {})[data["path"]] = data

    cases = []
    profile_candidates: dict[tuple[int, int], tuple[float, dict]] = {}
    for (batch, seqlen, nparts), runs in sorted(grouped.items()):
        v7 = runs.get("v7")
        m1 = runs.get("m1")
        candidate = None
        reason = "missing_pair"
        if v7 and m1 and v7["throughput"] and m1["throughput"]:
            gain_pct = (m1["throughput"] / v7["throughput"] - 1.0) * 100.0
            candidate = gain_pct >= minimum_gain_pct
            if not v7["dispatch_verified"]:
                reason = "v7_dispatch_unverified"
                candidate = False
            elif not m1["dispatch_verified"]:
                reason = "m1_dispatch_unverified"
                candidate = False
            elif candidate:
                reason = "throughput_gate_pass_pending_correctness"
            else:
                reason = "no_material_throughput_gain"
        else:
            gain_pct = None
        actual_kv_len = (
            m1.get("prompt_tokens_max")
            if m1 and m1.get("prompt_tokens_max") is not None
            else seqlen
        )
        case = {
            "batch": batch,
            "kv_len_request": seqlen,
            "prompt_tokens_max": actual_kv_len,
            "np": nparts,
            "v7_tokens_per_s": v7["throughput"] if v7 else None,
            "m1_tokens_per_s": m1["throughput"] if m1 else None,
            "gain_pct": round(gain_pct, 3) if gain_pct is not None else None,
            "dispatch_verified": bool(v7 and m1 and v7["dispatch_verified"] and m1["dispatch_verified"]),
            "candidate": bool(candidate),
            "reason": reason,
        }
        cases.append(case)
        # No point is marked calibrated here. The runtime profile must also
        # pass token-level correctness and repeated-run stability checks.
        if candidate:
            point = {
                "phase": "decode",
                "batch_size": batch,
                "query_len": 1,
                "kv_len": actual_kv_len,
                "head_dim": head_dim,
                "gqa_ratio": gqa_ratio,
                "backend": "m1_split_kv",
                "median_latency_ms": round(1000.0 / m1["throughput"], 6),
                "sample_count": 1,
            }
            shape_key = (batch, seqlen)
            previous = profile_candidates.get(shape_key)
            if previous is None or gain_pct > previous[0]:
                profile_candidates[shape_key] = (gain_pct, point)
    profile_points = [point for _, point in sorted(profile_candidates.values(), key=lambda item: item[1]["kv_len"])]
    selected_np = {
        f"b{batch}_s{seqlen}": next(
            case["np"] for case in cases
            if case["batch"] == batch and case["kv_len_request"] == seqlen
            and case["candidate"]
            and case["gain_pct"] == round(gain, 3)
        )
        for (batch, seqlen), (gain, _) in profile_candidates.items()
    }
    return {
        "schema_version": 1,
        "calibrated": False,
        "minimum_gain_pct": minimum_gain_pct,
        "correctness_gate": "pending",
        "cases": cases,
        "profile": {
            "schema_version": 1,
            "calibrated": False,
            "environment": {"source": str(directory)},
            "points": profile_points,
            "metadata": {
                "correctness_gate": "pending",
                "np_by_point": {
                    **selected_np,
                },
            },
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--minimum-gain-pct", type=float, default=5.0)
    parser.add_argument("--head-dim", type=int, required=True)
    parser.add_argument("--gqa-ratio", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(
        args.directory,
        minimum_gain_pct=args.minimum_gain_pct,
        head_dim=args.head_dim,
        gqa_ratio=args.gqa_ratio,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(result['cases'])} cases; {sum(c['candidate'] for c in result['cases'])} candidates")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
