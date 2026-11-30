"""A balanced A/B of the end to end decode: the vendor against the table.

The campaign ran the two arms one after the other, always the vendor first,
and the vendor was 3.5% slower on its first run than on the two that followed
it, while the table was stable to 0.3%.  A design that puts one arm always in
the first position cannot tell a real difference from the position, so this
harness rotates the arms: with three arms and three repeats every arm sits in
every position exactly once, and the position cancels out of the comparison.

The arms are:

    vendor            the vendor attention, no routing table
    NAME=mma_graph:PATH   the routing table in PATH decides the backend

The result of every run is kept, and the summary carries the spread of every
arm and the gain of every arm over the baseline, so that a difference that is
inside the noise of the arm itself is visible as such and not as a result.

usage:
    python run_e2e_ab.py --artifact-dir ART --tag session13 \
        --arm vendor=vendor \
        --arm s32=/root/mxfa_ceiling_20261126/artifacts/campaign/graph_profile_session12.json \
        --arm s64=/root/mxfa_ceiling_20261126/artifacts/campaign/graph_profile_session13_s64.json \
        --repeats 3 --output ART/e2e_ab_session13.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path


def parse_arm(spec):
    """One arm: a name, a mode and the routing table that serves it."""
    name, _, rest = spec.partition("=")
    if not rest:
        raise SystemExit("an arm needs a mode: --arm NAME=vendor")
    mode, _, profile = rest.partition(":")
    if not name.strip() or not mode.strip():
        raise SystemExit("an arm needs a name and a mode: --arm NAME=vendor")
    return {
        "name": name.strip(),
        "mode": mode.strip(),
        "profile": profile.strip(),
    }


def build_command(args, arm, output, compare):
    """The command of one run of one arm."""
    command = [
        sys.executable,
        str(Path(args.repo) / "scripts" / "validate_graph_worker.py"),
        "--mode", arm["mode"],
        "--graphs",
        "--capture-sizes", args.capture_sizes,
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--output", str(output),
        "--model", args.model,
        "--prompt-tokens", str(args.prompt_tokens),
        "--max-tokens", str(args.max_tokens),
        "--max-model-len", str(args.max_model_len),
        "--requests", str(args.requests),
    ]
    if args.distinct_prompts:
        command += ["--distinct-prompts"]
    if arm["profile"]:
        command += [
            "--mma-mode", "auto",
            "--mma-so", args.mma_so,
            "--graph-profile", arm["profile"],
        ]
    if compare:
        command += ["--compare", str(compare)]
    return command


def run_one(args, arm, output, compare, env):
    """One run of one arm, with its log next to its result."""
    log = output.with_suffix(".log")
    command = build_command(args, arm, output, compare)
    started = time.time()
    with log.open("w", encoding="utf-8") as handle:
        handle.write("# " + " ".join(command) + "\n")
        handle.flush()
        process = subprocess.Popen(
            command, cwd=(args.cwd or args.repo), env=env,
            stdout=handle, stderr=subprocess.STDOUT,
        )
        code = process.wait()
    return {
        "arm": arm["name"],
        "mode": arm["mode"],
        "profile": arm["profile"],
        "output": str(output),
        "log": str(log),
        "exit_code": code,
        "wall_s": round(time.time() - started, 1),
    }


def read_result(path):
    """The measured throughput of one run, or None when the run failed."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None
    speed = payload.get("cached_pass_tokens_per_second")
    if speed is None:
        return None
    dispatch = payload.get("dispatch") or {}
    return {
        "tokens_per_second": float(speed),
        "cached_pass_latency_s": payload.get("cached_pass_latency_s"),
        "matches": payload.get("cached_pass_matches"),
        "by_path": dispatch.get("by_path") or {},
        "by_selection": dispatch.get("by_selection") or {},
    }


def describe(values):
    """The spread of an arm, so that a gain can be read against it."""
    if not values:
        return None
    out = {
        "n": len(values),
        "mean": round(statistics.mean(values), 3),
        "median": round(statistics.median(values), 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
        "spread_pct": round(
            100.0 * (max(values) - min(values)) / statistics.mean(values), 3
        ) if statistics.mean(values) else None,
    }
    if len(values) > 1:
        out["stdev"] = round(statistics.stdev(values), 3)
    return out


def rotated_order(arms, repeats):
    """The order of the arms, rotated so that the position cannot favour one.

    With three arms and three repeats every arm sits in every position exactly
    once, so a difference between the arms cannot be a difference between the
    positions.
    """
    order = []
    for repeat in range(repeats):
        shift = repeat % len(arms)
        order.append([arms[(i + shift) % len(arms)] for i in range(len(arms))])
    return order


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--repo", default=os.getcwd())
    parser.add_argument("--cwd", default=None,
                        help="the directory the run happens in; the shared "
                             "object of the build is named relatively, so it "
                             "has to be the directory that holds it")
    parser.add_argument("--model", default="/mnt/moark-models/Qwen3-4B")
    parser.add_argument("--mma-so", default="mxmmadecv16_v7b8.so")
    parser.add_argument("--capture-sizes", default="1,2,4")
    parser.add_argument("--requests", type=int, default=1,
                        help="How many requests run concurrently in one batch. "
                             "One request is a latency measurement, several "
                             "requests are a throughput measurement, and the "
                             "weight traffic is shared between them while the "
                             "KV traffic is not.")
    parser.add_argument("--distinct-prompts", action="store_true",
                        help="Give every request its own context, so that the "
                             "KV traffic scales with the batch instead of "
                             "being served out of the cache of the first "
                             "request.")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--prompt-tokens", type=int, default=8128)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--sleep", type=float, default=15.0)
    parser.add_argument("--baseline", default="vendor")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--arm", action="append", required=True,
                        metavar="NAME=MODE[:PROFILE]")
    args = parser.parse_args()

    arms = [parse_arm(spec) for spec in args.arm]
    names = [arm["name"] for arm in arms]
    if len(set(names)) != len(names):
        raise SystemExit("the arms need different names")
    baseline = args.baseline if args.baseline in names else names[0]

    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.pop("MXFA_GRAPH_SPLITS", None)

    # the rotation: the arm of position i of repeat r is the arm of position
    # i - r, so every arm sits in every position exactly once.
    order = rotated_order(arms, args.repeats)

    runs = []
    results = {}
    vendor_output = None
    for repeat, sequence in enumerate(order, start=1):
        for arm in sequence:
            output = args.artifact_dir / (
                "%s_%s_%d.json" % (args.tag, arm["name"], repeat)
            )
            compare = None
            if arm["mode"] == "vendor":
                vendor_output = output
            else:
                # the identity of the tokens is checked against the vendor; in
                # a rotated order the vendor of this repeat may not have run
                # yet, so the last vendor result is the reference
                compare = vendor_output
            print("repeat %d: %s" % (repeat, arm["name"]), flush=True)
            record = run_one(args, arm, output, compare, env)
            measured = read_result(output)
            record["measured"] = measured
            runs.append(record)
            if measured:
                results.setdefault(arm["name"], []).append(measured)
                print("    %.3f tok/s  %s" % (
                    measured["tokens_per_second"],
                    measured.get("by_path") or "",
                ), flush=True)
            else:
                print("    FAILED (exit %s), see %s"
                      % (record["exit_code"], record["log"]), flush=True)
            if args.sleep:
                time.sleep(args.sleep)

    base = results.get(baseline) or []
    base_median = statistics.median(
        [r["tokens_per_second"] for r in base]
    ) if base else None

    arms_out = {}
    for name, measurements in results.items():
        speeds = [m["tokens_per_second"] for m in measurements]
        entry = {"arm": name, "runs": measurements, "spread": describe(speeds)}
        if base_median:
            entry["median_vs_baseline_pct"] = round(
                100.0 * (statistics.median(speeds) - base_median) / base_median,
                3,
            )
            entry["mean_vs_baseline_pct"] = round(
                100.0 * (statistics.mean(speeds)
                         - statistics.mean([r["tokens_per_second"] for r in base]))
                / statistics.mean([r["tokens_per_second"] for r in base]), 3,
            )
        arms_out[name] = entry

    payload = {
        "schema_version": 1,
        "kind": "c500_e2e_ab",
        "tag": args.tag,
        "design": "the arms are rotated: every arm sits in every position "
                  "exactly once, so the position cannot favour one of them",
        "baseline": baseline,
        "arms": arms_out,
        "order": [[arm["name"] for arm in sequence] for sequence in order],
        "runs": runs,
        "workload": {
            "model": args.model,
            "prompt_tokens": args.prompt_tokens,
            "max_tokens": args.max_tokens,
            "max_model_len": args.max_model_len,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "capture_sizes": args.capture_sizes,
            "requests": args.requests,
        },
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        print("WROTE", args.output)

    print()
    print("%-12s %5s %9s %9s %9s %9s %9s"
          % ("arm", "n", "mean", "median", "min", "max", "vs base %"))
    for name, entry in arms_out.items():
        spread = entry["spread"]
        print("%-12s %5d %9.3f %9.3f %9.3f %9.3f %9s"
              % (name, spread["n"], spread["mean"], spread["median"],
                 spread["min"], spread["max"],
                 ("%+.2f" % entry["median_vs_baseline_pct"])
                 if "median_vs_baseline_pct" in entry else "-"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
