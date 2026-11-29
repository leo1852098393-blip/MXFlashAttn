"""Read a device trace and say where the time of the decode step goes.

The trace is the Chrome trace JSON that the tracer of the vendor writes.
The question the answer has to settle is the one the operator level cannot:
in the end to end run the attention is one kernel among many, and the whole
point of the campaign is how much of a decode step it is.

The script therefore reports the kernels by the time they took over the
whole trace, and it reports the attention kernels of both paths on their
own, so that the share of the attention in a decode step can be read off.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

# The kernels of the two paths.  The vendor path is the flash attention of
# the vendor; our path is the decode kernel and the merge of the champion.
ATTENTION_HINTS = (
    "flash", "attention", "attn", "decode", "combine", "merge",
    "split", "mma", "mck_", "hgemm", "gemm",
)


def load_events(paths):
    """The complete events of every trace file."""
    events = []
    for path in paths:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload = payload.get("traceEvents", [])
        for event in payload:
            if event.get("ph") == "X" and event.get("dur", 0) > 0:
                events.append(event)
    return events


def by_name(events):
    """The total time and the call count of every kernel."""
    totals = collections.defaultdict(float)
    counts = collections.Counter()
    for event in events:
        name = str(event.get("name", "?"))
        totals[name] += float(event.get("dur", 0))
        counts[name] += 1
    return totals, counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", nargs="+", type=Path)
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    events = load_events(args.trace)
    totals, counts = by_name(events)
    wall = max(
        (float(e.get("ts", 0)) + float(e.get("dur", 0)) for e in events),
        default=0.0,
    ) - min((float(e.get("ts", 0)) for e in events), default=0.0)

    print("events: %d, distinct kernels: %d, span: %.3f s"
          % (len(events), len(totals), wall / 1e6))

    print()
    print("%-64s %12s %8s %9s" % ("kernel", "total ms", "calls", "share %"))
    for name, total in sorted(totals.items(), key=lambda kv: -kv[1])[:args.top]:
        print("%-64s %12.3f %8d %8.2f%%"
              % (name[:64], total / 1e3, counts[name],
                 100.0 * total / wall if wall else 0.0))

    attention = {
        name: total for name, total in totals.items()
        if any(hint in name.lower() for hint in ATTENTION_HINTS)
    }
    if attention:
        print()
        print("the kernels of the attention paths:")
        for name, total in sorted(attention.items(), key=lambda kv: -kv[1]):
            print("  %-62s %12.3f ms  %8d calls  %8.2f%% of the span"
                  % (name[:62], total / 1e3, counts[name],
                     100.0 * total / wall if wall else 0.0))

    payload = {
        "schema_version": 1,
        "kind": "c500_trace_breakdown",
        "events": len(events),
        "span_ms": wall / 1e3,
        "kernels": [
            {
                "name": name,
                "total_ms": round(total / 1e3, 3),
                "calls": counts[name],
                "share_pct": round(100.0 * total / wall, 3) if wall else None,
            }
            for name, total in sorted(totals.items(), key=lambda kv: -kv[1])
        ],
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        print("WROTE", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
