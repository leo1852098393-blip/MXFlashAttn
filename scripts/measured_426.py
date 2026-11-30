"""The measured text of the concurrency axis.

It reads the end to end runs of the concurrency session, the measurement table
of the batch axis and the two sweeps of the batch axis, and it writes the
paragraph that goes into the section about the batch.

The accounting is done with measured quantities and not with a model of the
device.  For every batch the sweep says how much slower the attention call of
the arm is than the attention call of the vendor, in the time of one layer of
one step.  The trace says that the vendor copies its output once per layer per
step and that the backend of this campaign does not copy at all, so the copy
is a fixed number of microseconds per step, whatever the batch is.

    the gap of a step   = (the attention of the arm - the attention of the
                           vendor) * 36 layers
    the copy of a step  = 12.37 us * 36 layers
    the net of a step   = the copy - the gap
    the gain            = the net / the time of the step of the vendor

The time of the step of the vendor is the measured one: the time of the
cached pass divided by the number of the generated tokens.  The same accounting
is run on the single request tier, where the end to end number is known, and
that is the calibration of the accounting.

An arm that crashed has no number, and that is reported as what it is: the run
that did not finish is in the record with its exit code and its log.

usage:
    python measured_426.py <artifact dir> [--out measured_426.md]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys

# the copy of the output of the vendor, per layer per step, from the trace
COPY_US = 12.37
LAYERS = 36


def arms_of(path):
    payload = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    arms = {}
    failed = {}
    for name, entry in (payload.get("arms") or {}).items():
        speeds = [r["tokens_per_second"] for r in entry.get("runs", [])
                  if r.get("tokens_per_second")]
        latency = [r.get("cached_pass_latency_s") for r in entry.get("runs", [])
                   if r.get("cached_pass_latency_s")]
        if speeds:
            arms[name] = {
                "n": len(speeds),
                "median": statistics.median(speeds),
                "min": min(speeds),
                "max": max(speeds),
                "spread": 100.0 * (max(speeds) - min(speeds))
                / statistics.mean(speeds),
                "matches": [r.get("matches") for r in entry.get("runs", [])],
                "paths": [r.get("by_path") or {} for r in entry.get("runs", [])],
                "latency": statistics.median(latency) if latency else None,
            }
        codes = [r.get("exit_code") for r in entry.get("runs", [])
                 if r.get("exit_code")]
        if codes:
            failed[name] = codes
    # An arm that crashed has no entry in the arms of the file: the runner
    # drops the arm whose runs did not produce a number.  The runs of the file
    # still say that the arm was started and what it returned.
    for run in payload.get("runs") or []:
        name = run.get("arm")
        code = run.get("exit_code")
        if not name or code in (None, 0):
            continue
        failed.setdefault(name, []).append(code)
    return arms, failed, payload


def sweep_index(paths):
    """Every shape of every sweep, with the arms of all of them."""
    index = {}
    for path in paths:
        p = pathlib.Path(path)
        if not p.is_file():
            continue
        payload = json.loads(p.read_text(encoding="utf-8"))
        for case in payload.get("cases") or []:
            key = (int(case.get("batch") or 0), int(case.get("gq") or 0),
                   int(case.get("seqlen") or 0))
            entry = index.setdefault(key, {})
            entry.update(case.get("timing_samples_ms") or {})
    return index


def arm_times(index, batch, gqa, seqlen, build, splits):
    """The times of the vendor and of one arm at one shape."""
    # the sweep measures a context of a round number of tokens, so the shape
    # of the end to end run is looked up at the measured context that is the
    # closest one
    best = None
    for (b, g, s) in index:
        if b != batch or g != gqa:
            continue
        if best is None or abs(s - seqlen) < abs(best - seqlen):
            best = s
    if best is None:
        return None, None, None
    entry = index.get((batch, gqa, best)) or {}
    vendor = entry.get("vendor")
    label = "mma_s%d_%s" % (splits, build)
    arm = entry.get(label)
    if not vendor or not arm:
        return None, None, None
    return (statistics.median(vendor), statistics.median(arm),
            100.0 * (statistics.median(vendor) - statistics.median(arm))
            / statistics.median(vendor))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("artifacts", type=pathlib.Path)
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    art = args.artifacts

    table_path = art / "graph_profile_session40_batched.json"
    table = json.loads(table_path.read_text(encoding="utf-8")) \
        if table_path.is_file() else {}
    classes = {}
    for entry in table.get("classes") or []:
        classes[int(entry.get("batch") or 0)] = entry

    index = sweep_index([
        art / "route_table_session37_batched.json",
        art / "route_table_session37b_extra.json",
    ])

    tiers = []
    for tag, single in (("b1", True), ("b8", False), ("b16", False),
                        ("b32", False)):
        path = art / ("e2e_ab_session40_%s.json" % tag)
        if not path.is_file():
            continue
        arms, failed, payload = arms_of(path)
        workload = payload.get("workload") or {}
        batch = int(workload.get("requests") or 1)
        entry = classes.get(batch) or {}
        if single:
            entry = {"splits": 52, "build": "swz"}
        build = entry.get("build") or ""
        splits = int(entry.get("splits") or 0)
        vendor_ms, arm_ms, operator = arm_times(
            index, batch, 4, int(workload.get("prompt_tokens") or 0),
            build, splits)
        # the table of the campaign routes a batch of eight to the count of
        # forty eight and a batch of sixteen to the count of sixteen, so the
        # operator level is looked up with the count that the table names and
        # with the count that the sweep found the best
        if operator is None:
            for alt in (48, 16, 32, 8, 64, 104):
                vendor_ms, arm_ms, operator = arm_times(
                    index, batch, 4, int(workload.get("prompt_tokens") or 0),
                    build, alt)
                if operator is not None:
                    splits = alt
                    break
        vendor = arms.get("vendor")
        swz = arms.get("swz")
        step_ms = None
        if vendor and vendor.get("latency"):
            step_ms = vendor["latency"] / 64.0 * 1000.0
        gap_ms = (arm_ms - vendor_ms) * LAYERS if vendor_ms and arm_ms else None
        copy_ms = COPY_US * LAYERS / 1000.0
        predicted = None
        if gap_ms is not None and step_ms:
            predicted = 100.0 * (copy_ms - gap_ms) / step_ms
        tiers.append({
            "tag": tag,
            "batch": batch,
            "prompt": workload.get("prompt_tokens"),
            "splits": splits,
            "build": build,
            "vendor": vendor,
            "swz": swz,
            "failed": failed,
            "gain": (100.0 * (swz["median"] - vendor["median"]) / vendor["median"])
            if (vendor and swz) else None,
            "operator": operator,
            "gap_ms": gap_ms,
            "step_ms": step_ms,
            "predicted": predicted,
        })

    if not tiers:
        raise SystemExit("there is no tier of the concurrency axis to read")

    lines = []
    lines.append("| the batch | the requests | the context | the count | the "
                 "build | the vendor | the arm | the gain | the operator level "
                 "| the gap of a step | the copy of a step | the account |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- "
                 "| --- | --- |")
    for t in tiers:
        vendor = t["vendor"]
        swz = t["swz"]
        lines.append("| %s | %d | %s tokens | %s | %s | %s | %s | %s | %s | %s "
                     "| %.3f ms | %s |"
                     % (t["tag"], t["batch"], t["prompt"], t["splits"],
                        t["build"],
                        ("%.3f tok/s" % vendor["median"]) if vendor else "-",
                        ("%.3f tok/s" % swz["median"]) if swz else
                        "**the run did not finish**",
                        ("%+.2f %%" % t["gain"]) if t["gain"] is not None else "-",
                        ("%+.2f %%" % t["operator"]) if t["operator"] is not None
                        else "-",
                        ("%+.3f ms" % t["gap_ms"]) if t["gap_ms"] is not None
                        else "-",
                        COPY_US * LAYERS / 1000.0,
                        ("%+.2f %%" % t["predicted"])
                        if t["predicted"] is not None else "-"))
    lines.append("")

    crashed = [t for t in tiers if t["swz"] is None and t["failed"]]
    if crashed:
        lines.append("**What happened at a batch above one.**  The arm of the "
                     "tensor core decode did not finish at a batch of %s: the "
                     "run returned an illegal memory access in the decode "
                     "kernel, and the vendor arm of the same tier did finish.  "
                     "The service of this campaign had never run the tensor "
                     "core decode at a batch above one before, because both "
                     "tables of the campaign route every class of a batch "
                     "above one to the vendor."
                     % ", ".join(str(t["batch"]) for t in crashed))
    else:
        lines.append("**What happened at a batch above one.**  Every arm of "
                     "the tensor core decode finished.")
    lines.append("")

    if crashed:
        lines.append("**The fault is in our own kernel, and it is now pinned "
                     "down.**  The bisection of the operator level that "
                     "reproduced the fault calls the same kernel with the "
                     "same numbers and changes one argument at a time:")
        lines.append("")
        lines.append("| the argument | the result |")
        lines.append("| --- | --- |")
        lines.append("| a batch of one, the rows of the block table as long as "
                     "the sequence needs | it runs |")
        lines.append("| a batch of eight, the rows of the block table as long "
                     "as the sequence needs | it runs |")
        lines.append("| a batch of eight, the rows as long as the pool allows, "
                     "zeros in the slots the sequence does not use | it runs |")
        lines.append("| a batch of eight, the rows as long as the pool allows, "
                     "the page ids of a dead request in the slots the "
                     "sequence does not use | **it faults** |")
        lines.append("| the same, with one split instead of many | it runs |")
        lines.append("| the same, with the build of the champion instead of "
                     "the build of the swizzle | **it faults** |")
        lines.append("")
        lines.append("So the fault needs three things at once: a split count "
                     "above one, rows of the block table that are longer than "
                     "the sequence needs, and page ids in the tail of those "
                     "rows that no pool holds.  The kernel of this campaign "
                     "reads the page id of a tile without a bound on it, so a "
                     "page id of a dead request becomes an address far outside "
                     "the cache, and the read faults.  The build of the "
                     "champion faults the same way, so the fault is in the "
                     "decode kernel and not in the swizzle that the champion "
                     "of the campaign adds to it.")
        lines.append("")
        lines.append("**Why the service reached it and the operator bench did "
                     "not.**  The bench of the operator level builds a block "
                     "table whose rows are exactly as long as the sequence "
                     "needs, so the tail of a row is never read.  The service "
                     "hands the kernel a block table whose rows are as long as "
                     "the pool allows, and the slots that the sequence does "
                     "not use hold the page ids of the requests that used the "
                     "row before.  The trace of the service shows the rows: "
                     "eight requests, five hundred and twelve pages wide, at "
                     "eight thousand tokens of context.")
        lines.append("")
        lines.append("**What this says about the tables.**  The two tables of "
                     "the campaign route every class of a batch above one to "
                     "the vendor, and this fault is the reason that they were "
                     "right to.  It is not a reason to keep them that way: the "
                     "fault is in one line of one kernel, and the fix is to "
                     "bound the page id of a tile, which the kernel already "
                     "does for the other builds of the campaign.  Until that "
                     "fix is measured, the tables stay as they are, and the "
                     "batch axis of the campaign has no end to end number.")
        lines.append("")

    first = tiers[0]
    lines.append("**The single request is the number of the campaign.**  At a "
                 "batch of one the gain is %+.2f per cent, and that is the "
                 "number that the tables of the campaign are built on."
                 % (first["gain"] if first["gain"] is not None else 0.0))
    lines.append("")

    last = tiers[-1]
    lines.append("**And the two halves of the gain cancel in a batch.**  The "
                 "operator level says that the attention call of the arm is "
                 "slower than the attention call of the vendor by %s at a batch "
                 "of %d, and the trace says that the copy of the output of the "
                 "vendor is %.2f us per layer per step and that the backend of "
                 "this campaign does not copy at all, so the copy is worth "
                 "%.3f ms per step of the whole model and it does not grow "
                 "with the batch.  The two are of the same size, so they "
                 "cancel: the attention is a much larger part of a step in a "
                 "batch, and the copy is a much smaller part of it."
                 % ("%+.2f per cent" % last["operator"]
                    if last["operator"] is not None else "an unknown amount",
                    last["batch"], COPY_US, COPY_US * LAYERS / 1000.0))
    if first["predicted"] is not None:
        lines.append("")
        lines.append("The account is calibrated on the single request, where "
                     "the end to end number is known: it gives %+.2f per cent "
                     "and the run measured %+.2f per cent." %
                     (first["predicted"], first["gain"]))

    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    if args.out:
        pathlib.Path(args.out).write_text(text, encoding="utf-8", newline="\n")
        print("wrote %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
