"""Build the graph routing table from the interleaved sweep.

The dispatch profile routes a decode step to the MMA backend by an exact
shape match, and an exact match needs the KV length.  The KV length is a
device value, so reading it is a device-to-host synchronization, and a
synchronization is illegal while a CUDA graph is being captured.

A captured graph is worse than that: the decision is baked into the graph at
capture time, while the KV length keeps growing with every replayed step.
A decision that is correct at capture time is therefore not necessarily
correct later, and a decision that depends on the KV length cannot be
evaluated at all during a capture.

This script derives a decision that does not depend on the KV length at all.
It groups the swept shapes into classes of (batch, gqa, head_dim) and keeps
a class only when the MMA backend wins by the routing gate at **every**
swept KV length of that class.  The split count of a class is the one that
maximizes the worst case over the KV lengths, so the baked decision stays
inside the gate for the whole lifetime of the graph.

The output is a small host-side table.  Nothing in it needs the device.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

DEFAULT_MINIMUM_IMPROVEMENT_PCT = 5.0
DEFAULT_ERROR_GATE = 1e-3


def _median(samples: list[float]) -> float:
    return statistics.median(samples)


def load_cases(path: Path) -> tuple[list[dict], dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    status = payload.get("status")
    if status not in (None, "ok"):
        raise SystemExit(f"{path}: sweep status is {status!r}")
    return payload.get("cases", []), payload


def _parse_arm(label: str) -> tuple[int, str] | None:
    """The split count and the build of an arm label.

    The label of an arm is `mma_s<splits>` for the sweeps that used a single
    build and `mma_s<splits>_<build>` for the sweeps that compared more than
    one build.  A label without a build suffix is the default build, which is
    what every sweep before the build ladder used.

    The build matters as much as the split count: the warp count of the decode
    and the variant of the split merge are compile time properties of the
    shared object, so a shape class can be served by one build and another
    class by another one.
    """
    if not label.startswith("mma_s"):
        return None
    rest = label[len("mma_s"):]
    build = ""
    if "_" in rest:
        rest, _, build = rest.partition("_")
    try:
        splits = int(rest)
    except ValueError:
        return None
    if splits < 1:
        return None
    return splits, build


def _case_improvements(case: dict) -> dict[tuple[int, str], float]:
    """The improvement of every (split count, build) of one swept shape."""
    timing = case.get("timing_samples_ms", {})
    if "vendor" not in timing:
        return {}
    vendor_ms = _median(timing["vendor"])
    if vendor_ms <= 0.0:
        return {}
    improvements: dict[tuple[int, str], float] = {}
    for label, samples in timing.items():
        if label == "vendor" or not samples:
            continue
        arm = _parse_arm(label)
        if arm is None:
            continue
        candidate_ms = _median(samples)
        improvements[arm] = (vendor_ms - candidate_ms) / vendor_ms * 100.0
    return improvements


def _case_passes_error_gate(case: dict, error_gate: float) -> bool:
    quality = case.get("quality", {})
    for label, report in quality.items():
        if not label.startswith("mma_s"):
            continue
        err = report.get("max_abs_err_vs_vendor")
        if err is None or err > error_gate or not bool(report.get("all_finite")):
            return False
    return True


def build_classes(
    cases: list[dict], minimum_improvement_pct: float, error_gate: float
) -> list[dict]:
    grouped: dict[tuple, dict] = {}
    for case in cases:
        improvements = _case_improvements(case)
        if not improvements:
            continue
        key = (
            int(case["batch"]),
            int(case["gq"]),
            int(case["head_dim"]),
            int(case.get("kv_heads", 8)),
            int(case.get("page_size", 16)),
        )
        entry = grouped.setdefault(
            key,
            {
                "batch": key[0],
                "gqa": key[1],
                "head_dim": key[2],
                "kv_heads": key[3],
                "page_size": key[4],
                "kv_lens": [],
                "by_kv_len": {},
                "error_gate_ok": True,
            },
        )
        seqlen = int(case["seqlen"])
        entry["kv_lens"].append(seqlen)
        entry["by_kv_len"][str(seqlen)] = improvements
        if not _case_passes_error_gate(case, error_gate):
            entry["error_gate_ok"] = False

    classes = []
    for key in sorted(grouped):
        entry = grouped[key]
        arms = sorted({a for per_len in entry["by_kv_len"].values() for a in per_len})
        best_arm = None
        best_worst = None
        best_median = None
        for arm in arms:
            values = [
                per_len[arm]
                for per_len in entry["by_kv_len"].values()
                if arm in per_len
            ]
            if len(values) != len(entry["by_kv_len"]):
                continue  # the arm was not measured at every KV length
            worst = min(values)
            median = statistics.median(values)
            if (
                best_worst is None
                or worst > best_worst
                or (worst == best_worst and median > best_median)
            ):
                best_arm, best_worst, best_median = arm, worst, median
        route = "mma"
        if best_arm is None:
            route = "vendor"
            best_worst = 0.0
            best_median = 0.0
        elif best_worst < minimum_improvement_pct:
            route = "vendor"
        if not entry["error_gate_ok"]:
            route = "vendor"
        classes.append(
            {
                "batch": entry["batch"],
                "gqa": entry["gqa"],
                "head_dim": entry["head_dim"],
                "kv_heads": entry["kv_heads"],
                "page_size": entry["page_size"],
                "route": route,
                "splits": best_arm[0] if best_arm else None,
                "build": best_arm[1] if best_arm else None,
                "worst_case_improvement_pct": round(best_worst, 4),
                "median_improvement_pct": round(best_median, 4),
                "kv_lens": sorted(entry["kv_lens"]),
                "improvement_by_kv_len": {
                    seqlen: {
                        f"{arm[0]}_{arm[1]}".rstrip("_"): round(value, 4)
                        for arm, value in sorted(per_len.items())
                    }
                    for seqlen, per_len in sorted(
                        entry["by_kv_len"].items(), key=lambda kv: int(kv[0])
                    )
                },
            }
        )
    return classes


def build_payload(
    sources: list[Path],
    minimum_improvement_pct: float,
    error_gate: float,
) -> dict:
    cases: list[dict] = []
    provenance: list[dict] = []
    digests: set[str] = set()
    devices: set[str] = set()
    builds: dict[str, str] = {}
    for path in sources:
        loaded, payload = load_cases(path)
        cases.extend(loaded)
        provenance.append(
            {
                "path": str(path),
                "cases": len(loaded),
                "manifest_sha256": payload.get("experiment_manifest_sha256"),
            }
        )
        source = payload.get("source", {}) or {}
        if source.get("mma_so_sha256"):
            digests.add(str(source["mma_so_sha256"]))
        if payload.get("device"):
            devices.add(str(payload["device"]))
        for label, so_name in (source.get("mma_so") or {}).items():
            builds[str(label)] = str(so_name)

    classes = build_classes(cases, minimum_improvement_pct, error_gate)
    routed = [c for c in classes if c["route"] == "mma"]
    return {
        "schema_version": 1,
        "kind": "c500_graph_routing",
        "device": sorted(devices),
        "candidate_so_sha256": sorted(digests),
        "builds": builds,
        "sources": provenance,
        "gating": {
            "minimum_improvement_pct": minimum_improvement_pct,
            "error_gate": error_gate,
            "rule": (
                "a class is routed to the MMA backend only when the chosen "
                "split count and build win by the gate at every swept KV "
                "length of the class, so the baked graph decision cannot "
                "fall out of the gate while the KV length grows"
            ),
        },
        "classes": classes,
        "summary": {
            "classes": len(classes),
            "routed_to_mma": len(routed),
            "routed_to_vendor": len(classes) - len(routed),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", action="append", type=Path, required=True,
                        help="an interleaved sweep result (repeatable)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-improvement-pct", type=float,
                        default=DEFAULT_MINIMUM_IMPROVEMENT_PCT)
    parser.add_argument("--error-gate", type=float, default=DEFAULT_ERROR_GATE)
    args = parser.parse_args()

    payload = build_payload(
        args.sweep, args.minimum_improvement_pct, args.error_gate
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    summary = payload["summary"]
    print(
        "graph routing: {classes} classes, {routed_to_mma} on the MMA backend, "
        "{routed_to_vendor} on the vendor".format(**summary)
    )
    for entry in payload["classes"]:
        print(
            "  b{:<3} gq{:<2} d{:<4} {} splits={} build={} worst={:+.2f}%".format(
                entry["batch"],
                entry["gqa"],
                entry["head_dim"],
                entry["route"],
                entry["splits"],
                entry["build"],
                entry["worst_case_improvement_pct"],
            )
        )


if __name__ == "__main__":
    main()
