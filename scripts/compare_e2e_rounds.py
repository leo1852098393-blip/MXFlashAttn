"""Read the end to end rounds and put them next to each other.

A round measures a set of arms against the vendor, and a new round has to be
read against the old one: the vendor arm is the same code in every round, so
the difference between two rounds is the change between them.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def load(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    arms = {}
    for name, entry in (payload.get("arms") or {}).items():
        speeds = [run["tokens_per_second"] for run in entry.get("runs") or []
                  if run.get("tokens_per_second")]
        if not speeds:
            continue
        arms[name] = {
            "n": len(speeds),
            "median": statistics.median(speeds),
            "mean": statistics.mean(speeds),
            "spread_pct": entry.get("spread", {}).get("spread_pct"),
            "median_vs_baseline_pct": entry.get("median_vs_baseline_pct"),
            "mean_vs_baseline_pct": entry.get("mean_vs_baseline_pct"),
        }
    return {"tag": payload.get("tag"), "arms": arms}


def main() -> None:
    rounds = [load(Path(argument)) for argument in sys.argv[1:]]
    vendor = {}
    for index, entry in enumerate(rounds):
        speed = entry["arms"].get("vendor", {}).get("median")
        if speed:
            vendor[index] = speed
    print("%-14s %-8s %5s %10s %10s %10s %8s"
          % ("round", "arm", "n", "tok/s", "vs vendor", "vs vendor", "spread"))
    for index, entry in enumerate(rounds):
        base = vendor.get(index)
        for name, arm in sorted(entry["arms"].items()):
            gain = ""
            if base and name != "vendor" and arm["median"]:
                gain = "%+9.3f%%" % (100.0 * (arm["median"] - base) / base)
            print("%-14s %-8s %5d %10.3f %10s %10s %7s%%"
                  % (entry["tag"], name, arm["n"], arm["median"], gain,
                     "" if arm["median_vs_baseline_pct"] is None
                     else "%+.3f%%" % arm["median_vs_baseline_pct"],
                     "" if arm["spread_pct"] is None
                     else "%.2f" % arm["spread_pct"]))
        print()
    # the same arm in two rounds, with the vendor of both rounds
    if len(rounds) == 2 and vendor.get(0) and vendor.get(1):
        print("the vendor of the two rounds: %.3f and %.3f tok/s (%+.3f%%)"
              % (vendor[0], vendor[1],
                 100.0 * (vendor[1] - vendor[0]) / vendor[0]))
        for name in sorted(set(rounds[0]["arms"]) & set(rounds[1]["arms"])):
            first = rounds[0]["arms"][name]["median"]
            second = rounds[1]["arms"][name]["median"]
            print("  %-8s %9.3f -> %9.3f tok/s  (%+.3f%%)"
                  % (name, first, second, 100.0 * (second - first) / first))


if __name__ == "__main__":
    main()
