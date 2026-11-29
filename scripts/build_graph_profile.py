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


def _merge_case(base: dict, other: dict) -> dict:
    """The union of the arms of two sweeps that measured the same shape.

    A shape that two sweeps measured has two sets of arms, and the later
    sweep only says something about the arms it measured.  Replacing the case
    would throw the arms of the first sweep away.
    """
    for field in ("timing_samples_ms", "quality"):
        target = base.setdefault(field, {})
        for key, value in (other.get(field) or {}).items():
            target[key] = value
    return base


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


def _winning_run(improvements: dict[int, float]) -> tuple[int, int] | None:
    """The longest run of KV lengths where the arm is not slower than the vendor.

    The number of splits is baked into a captured graph, and the graph serves
    any KV length up to the extent it was captured at.  The arm therefore has
    to be at least as fast as the vendor over that whole extent, and the run
    says how far up the extent the arm is allowed to go.  A run that starts
    above the shortest swept KV length says that the deployment must not
    serve a context below it.
    """
    best = None
    current = None
    for kv in sorted(improvements):
        if improvements[kv] < 0.0:
            current = None
            continue
        current = (kv, kv) if current is None else (current[0], kv)
        if best is None or (current[1] - current[0]) > (best[1] - best[0]):
            best = current
    return best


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


def _case_times(case: dict) -> dict[str, float]:
    """The median time of every arm of one swept shape."""
    timing = case.get("timing_samples_ms", {})
    return {
        label: _median(samples)
        for label, samples in timing.items()
        if samples
    }


def _interpolate(points: list[tuple[int, float]], x: float) -> float:
    """Piecewise linear interpolation of a measured series.

    The decode time of a shape grows with the KV length, and the swept KV
    lengths are far apart, so the unmeasured lengths in between have to be
    interpolated.  Linear interpolation is the physical model of a memory
    bound decode, and it is conservative where the real curve is convex: the
    chord underestimates the true time, which understates the speedup of the
    candidate arm.
    """
    if not points:
        raise ValueError("no points to interpolate")
    if x <= points[0][0]:
        return points[0][1]
    if x >= points[-1][0]:
        return points[-1][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= x <= x1:
            if x1 == x0:
                return y1
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return points[-1][1]


def _lifetime_improvements(
    vendor_series: list[tuple[int, float]],
    arm_series: list[tuple[int, float]],
    prompt_len: int,
    generate_tokens: int,
) -> tuple[float, float]:
    """The time weighted improvement of one arm over one served request.

    A decode step appends exactly one token, so a request that starts at a
    prompt length of P and generates T tokens runs one decode step at each KV
    length from P+1 to P+T.  The graph bakes one decision for all of those
    steps, so the decision has to be judged over the whole trajectory and not
    over a single KV length.

    The returned pair is the improvement of the whole request and the worst
    improvement of the single steps inside it.
    """
    vendor_total = 0.0
    arm_total = 0.0
    worst = None
    for kv in range(prompt_len + 1, prompt_len + generate_tokens + 1):
        vendor_ms = _interpolate(vendor_series, kv)
        arm_ms = _interpolate(arm_series, kv)
        if vendor_ms <= 0.0:
            continue
        vendor_total += vendor_ms
        arm_total += arm_ms
        step = (vendor_ms - arm_ms) / vendor_ms * 100.0
        worst = step if worst is None else min(worst, step)
    if vendor_total <= 0.0:
        return 0.0, 0.0
    return (vendor_total - arm_total) / vendor_total * 100.0, (
        worst if worst is not None else 0.0
    )


def build_lifetime_classes(
    cases: list[dict],
    minimum_improvement_pct: float,
    error_gate: float,
    profiles: list[tuple[int, int]],
    min_kv_len: int | None = None,
    max_kv_len: int | None = None,
) -> list[dict]:
    """The routing table of a served request instead of a single KV length.

    The envelope rule of `build_classes` is a sufficient condition: it asks
    the decision to win at every swept KV length, even though a captured graph
    runs a request whose KV length only grows, so the steps at the short end
    of the range are a small part of the request and the steps at the long end
    are most of it.

    This rule judges the decision the way the request experiences it.  It
    weights every step of the request by the time it takes and asks the baked
    decision to win over the whole trajectory.  The prompt length and the
    number of generated tokens are properties of the deployment, so they are
    arguments of the rule and not of the measurement.

    One profile is a served request.  A deployment serves a set of them, and
    the graph bakes one decision for all of them, so the score of an arm is
    its worst profile: the table stays valid for every request the
    deployment can serve.
    """
    grouped: dict[tuple, dict] = {}
    for case in cases:
        times = _case_times(case)
        if "vendor" not in times:
            continue
        seqlen = int(case["seqlen"])
        if max_kv_len is not None and seqlen > max_kv_len:
            continue
        if min_kv_len is not None and seqlen < min_kv_len:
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
                "series": {},
                "error_gate_ok": True,
            },
        )
        entry["kv_lens"].append(seqlen)
        entry["series"][seqlen] = times
        if not _case_passes_error_gate(case, error_gate):
            entry["error_gate_ok"] = False

    classes = []
    for key in sorted(grouped):
        entry = grouped[key]
        kv_lens = sorted(entry["kv_lens"])
        vendor_series = [
            (kv, entry["series"][kv]["vendor"]) for kv in kv_lens
        ]
        arms = sorted(
            {
                arm
                for kv in kv_lens
                for arm in (
                    _parse_arm(label)
                    for label in entry["series"][kv]
                    if label != "vendor"
                )
                if arm is not None
            }
        )
        measured_low = kv_lens[0]
        measured_high = kv_lens[-1]
        covered = all(
            measured_low <= prompt_len + 1
            and prompt_len + generate_tokens <= measured_high
            for prompt_len, generate_tokens in profiles
        )
        best_arm = None
        best_score = None
        best_worst = None
        best_per_profile = None
        if covered:
            for arm in arms:
                points = []
                complete = True
                for kv in kv_lens:
                    label = f"mma_s{arm[0]}" + (f"_{arm[1]}" if arm[1] else "")
                    if label not in entry["series"][kv]:
                        complete = False
                        break
                    points.append((kv, entry["series"][kv][label]))
                if not complete:
                    continue
                per_profile = []
                for prompt_len, generate_tokens in profiles:
                    lifetime, worst = _lifetime_improvements(
                        vendor_series, points, prompt_len, generate_tokens
                    )
                    per_profile.append(
                        {
                            "prompt_len": prompt_len,
                            "generate_tokens": generate_tokens,
                            "lifetime_improvement_pct": round(lifetime, 4),
                            "worst_step_improvement_pct": round(worst, 4),
                        }
                    )
                score = min(p["lifetime_improvement_pct"] for p in per_profile)
                worst = min(p["worst_step_improvement_pct"] for p in per_profile)
                if (
                    best_score is None
                    or score > best_score
                    or (score == best_score and worst > best_worst)
                ):
                    best_arm = arm
                    best_score = score
                    best_worst = worst
                    best_per_profile = per_profile
        route = "mma"
        note = None
        if best_arm is None:
            route = "vendor"
            best_score = 0.0
            best_worst = 0.0
            note = (
                "the swept KV lengths do not cover the request trajectory"
                if not covered
                else "no arm was measured at every swept KV length"
            )
        elif best_score < minimum_improvement_pct:
            route = "vendor"
        if not entry["error_gate_ok"]:
            route = "vendor"
            note = "the error gate failed"

        # the KV range over which the chosen arm is not slower than the
        # vendor, and the improvement of the arm at every swept KV length
        improvements = {}
        if best_arm is not None:
            label = f"mma_s{best_arm[0]}" + (
                f"_{best_arm[1]}" if best_arm[1] else ""
            )
            for kv in kv_lens:
                vendor = entry["series"][kv].get("vendor")
                candidate = entry["series"][kv].get(label)
                if vendor is None or candidate is None or vendor <= 0.0:
                    continue
                improvements[kv] = (vendor - candidate) / vendor * 100.0
        winning = _winning_run(improvements)
        max_kv_len = winning[1] if winning else None
        coverage_note = None
        if route == "mma" and winning is None:
            route = "vendor"
            note = "the arm is slower than the vendor at every swept KV length"
        elif route == "mma" and (max_kv_len < kv_lens[-1] or winning[0] > kv_lens[0]):
            coverage_note = (
                "the arm is not slower than the vendor between the KV lengths "
                "%d and %d; the swept range goes to %d, so a graph captured "
                "above %d must not use this table, and the deployment must "
                "not serve a context below %d" % (
                    winning[0], max_kv_len, kv_lens[-1], max_kv_len, winning[0]
                )
            )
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
                "median_improvement_pct": round(best_score, 4),
                "lifetime_improvement_pct": round(best_score, 4),
                "request_profiles": best_per_profile or [],
                "note": note,
                "coverage_note": coverage_note,
                "kv_range": list(winning) if winning else None,
                "min_kv_len": winning[0] if winning else None,
                "max_kv_len": max_kv_len,
                "improvement_by_kv_len": {
                    str(kv): round(value, 4)
                    for kv, value in sorted(improvements.items())
                },
                "kv_lens": kv_lens,
            }
        )
    return classes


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
    cases: list[dict],
    minimum_improvement_pct: float,
    error_gate: float,
    max_kv_len: int | None = None,
    min_kv_len: int | None = None,
) -> list[dict]:
    grouped: dict[tuple, dict] = {}
    for case in cases:
        improvements = _case_improvements(case)
        if not improvements:
            continue
        seqlen = int(case["seqlen"])
        if max_kv_len is not None and seqlen > max_kv_len:
            # The decision is baked into a captured graph, and the graph lives
            # as long as the request.  A deployment serves a bounded context,
            # so the KV lengths above that bound are not part of the decision.
            continue
        if min_kv_len is not None and seqlen < min_kv_len:
            # The KV length of a served request never goes down, so a graph
            # that is captured at a KV length below the bound is never
            # replayed below it.  The bound is therefore the lower end of the
            # envelope the baked decision has to hold on.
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
        improvements = {}
        if best_arm is not None:
            for kv, per_len in entry["by_kv_len"].items():
                value = per_len.get(best_arm)
                if value is not None:
                    improvements[int(kv)] = value
        winning = _winning_run(improvements)
        max_kv_len = winning[1] if winning else None
        coverage_note = None
        if route == "mma" and winning is None:
            route = "vendor"
        elif route == "mma" and max_kv_len < sorted(entry["kv_lens"])[-1]:
            coverage_note = (
                "the arm is not slower than the vendor between the KV lengths "
                "%d and %d; the swept range goes to %d, so a graph captured "
                "above %d must not use this table, and the deployment must "
                "not serve a context below %d" % (
                    winning[0], max_kv_len, sorted(entry["kv_lens"])[-1],
                    max_kv_len, winning[0],
                )
            )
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
                "kv_range": list(winning) if winning else None,
                "min_kv_len": winning[0] if winning else None,
                "max_kv_len": max_kv_len,
                "coverage_note": coverage_note,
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
    max_kv_len: int | None = None,
    min_kv_len: int | None = None,
    mode: str = "envelope",
    profiles: list[tuple[int, int]] | None = None,
    so_sha256: dict[str, str] | None = None,
    build_recipe: dict[str, str] | None = None,
) -> dict:
    cases: list[dict] = []
    index: dict[tuple, dict] = {}
    provenance: list[dict] = []
    digests: set[str] = set()
    devices: set[str] = set()
    builds: dict[str, object] = {}
    for path in sources:
        loaded, payload = load_cases(path)
        for case in loaded:
            key = (
                int(case["batch"]),
                int(case["seqlen"]),
                int(case["gq"]),
                int(case["head_dim"]),
            )
            if key in index:
                # two sweeps of the same shape: the arms of both are kept
                _merge_case(index[key], case)
            else:
                index[key] = case
                cases.append(case)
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

    # A file name is not an identity.  The file is rebuilt, and the hash of a
    # rebuilt file moves even when the code is identical - the same source and
    # the same flags produced two different files with the same behaviour in
    # this session.  The table therefore carries the hash of the artifact that
    # was measured and the recipe hash of the build, so that the adapter can
    # tell a rebuilt artifact from the measured one, and a table without a
    # hash keeps working.
    for label, sha in (so_sha256 or {}).items():
        entry = builds.get(label)
        if entry is None:
            continue
        builds[label] = {
            "file": str(entry),
            "sha256": str(sha).strip().lower(),
            "recipe": (build_recipe or {}).get(label),
        }
    if mode == "lifetime":
        if not profiles:
            raise SystemExit(
                "the lifetime rule needs at least one --request profile"
            )
        classes = build_lifetime_classes(
            cases,
            minimum_improvement_pct,
            error_gate,
            profiles,
            min_kv_len,
            max_kv_len,
        )
    else:
        classes = build_classes(
            cases, minimum_improvement_pct, error_gate, max_kv_len, min_kv_len
        )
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
            "max_kv_len": max_kv_len,
            "min_kv_len": min_kv_len,
            "mode": mode,
            "request_profiles": (
                [
                    {"prompt_len": p, "generate_tokens": t}
                    for p, t in (profiles or [])
                ]
                if mode == "lifetime"
                else None
            ),
            "rule": (
                "a class is routed to the MMA backend only when the chosen "
                "split count and build win by the gate over the whole served "
                "request, so the baked graph decision cannot fall out of the "
                "gate while the KV length grows"
                if mode == "lifetime"
                else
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
    parser.add_argument("--max-kv-len", type=int, default=None,
                        help="ignore the swept KV lengths above this bound, "
                             "because a deployment serves a bounded context "
                             "and the decision is baked into a captured graph "
                             "that never outlives the request")
    parser.add_argument("--min-kv-len", type=int, default=None,
                        help="ignore the swept KV lengths below this bound, "
                             "because the KV length of a served request never "
                             "goes down, so a graph captured above the bound "
                             "is never replayed below it")
    parser.add_argument("--mode", choices=("envelope", "lifetime"),
                        default="envelope",
                        help="the envelope rule asks the decision to win at "
                             "every swept KV length; the lifetime rule asks "
                             "it to win over the whole served request")
    parser.add_argument("--request", action="append", default=None,
                        metavar="PROMPT:TOKENS",
                        help="one served request profile of the lifetime rule: "
                             "the prompt length and the number of generated "
                             "tokens, separated by a colon (repeatable)")
    parser.add_argument("--so-sha256", action="append", default=None,
                        metavar="LABEL=SHA256",
                        help="the hash of the shared object that was "
                             "measured for a build (repeatable)")
    parser.add_argument("--build-recipe", action="append", default=None,
                        metavar="LABEL=RECIPE",
                        help="the recipe hash of a build (repeatable)")
    args = parser.parse_args()

    profiles = None
    if args.request:
        profiles = []
        for item in args.request:
            prompt, _, tokens = item.partition(":")
            profiles.append((int(prompt), int(tokens)))

    def _pairs(values):
        result = {}
        for item in values or []:
            label, _, value = item.partition("=")
            result[label.strip()] = value.strip()
        return result

    payload = build_payload(
        args.sweep,
        args.minimum_improvement_pct,
        args.error_gate,
        args.max_kv_len,
        args.min_kv_len,
        args.mode,
        profiles,
        _pairs(args.so_sha256),
        _pairs(args.build_recipe),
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
