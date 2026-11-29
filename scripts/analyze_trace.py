"""Read a device trace and say where the time of the decode step goes.

The trace is the Chrome trace JSON that the profiler of the framework writes.
The question the answer has to settle is the one the operator level cannot:
in the end to end run the attention is one kernel among many, and the whole
point of the campaign is how much of a decode step it is.

The trace holds two kinds of events and they must not be mixed.  The device
kernels carry the time the accelerator spent; the host events carry the time
the caller waited, and the waits overlap the kernels, so adding them up and
dividing by the span says nothing.  The script therefore reports the device
kernels on their own, with the time per call, and the host events apart.

The script also reports the attention kernels of both paths on their own, so
that the share of the attention in a decode step can be read off.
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


def is_device(event):
    """A kernel of the accelerator, not a host event."""
    category = str(event.get("cat", ""))
    if category:
        return category in ("kernel", "gpu_memcpy", "gpu_memset")
    args = event.get("args") or {}
    return "device" in args or "stream" in args


def by_name(events):
    """The total time and the call count of every kernel."""
    totals = collections.defaultdict(float)
    counts = collections.Counter()
    for event in events:
        name = str(event.get("name", "?"))
        totals[name] += float(event.get("dur", 0))
        counts[name] += 1
    return totals, counts


def report(title, events, span, top):
    totals, counts = by_name(events)
    if not totals:
        return {}
    print()
    print(title)
    print("%-64s %12s %8s %10s %8s" % (
        "kernel", "total ms", "calls", "us/call", "share %"))
    for name, total in sorted(totals.items(), key=lambda kv: -kv[1])[:top]:
        calls = counts[name]
        print("%-64s %12.3f %8d %10.3f %8.2f%%" % (
            name[:64], total / 1e3, calls, total / calls / 1e3,
            100.0 * total / span if span else 0.0))
    return totals


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", nargs="+", type=Path)
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    events = load_events(args.trace)
    device = [event for event in events if is_device(event)]
    host = [event for event in events if not is_device(event)]
    span = max(
        (float(e.get("ts", 0)) + float(e.get("dur", 0)) for e in events),
        default=0.0,
    ) - min((float(e.get("ts", 0)) for e in events), default=0.0)

    print("events: %d, device: %d, host: %d, distinct kernels: %d, span: %.3f s"
          % (len(events), len(device), len(host),
             len(by_name(device)[0]), span / 1e6))

    device_totals = report("the kernels of the device:", device, span, args.top)
    host_totals = report("the host events (they overlap the kernels):",
                          host, span, min(args.top, 10))

    attention = {
        name: total for name, total in device_totals.items()
        if any(hint in name.lower() for hint in ATTENTION_HINTS)
    }
    if attention:
        print()
        print("the kernels of the attention paths:")
        for name, total in sorted(attention.items(), key=lambda kv: -kv[1]):
            print("  %-62s %12.3f ms  %8d calls  %8.2f%% of the span"
                  % (name[:62], total / 1e3,
                     len([e for e in device if str(e.get("name", "")) == name]),
                     100.0 * total / span if span else 0.0))

    payload = {
        "schema_version": 2,
        "kind": "c500_trace_breakdown",
        "events": len(events),
        "device_events": len(device),
        "host_events": len(host),
        "span_ms": span / 1e3,
        "device_total_ms": sum(device_totals.values()) / 1e3,
        "kernels": [
            {
                "name": name,
                "total_ms": round(total / 1e3, 3),
                "calls": len([e for e in device if str(e.get("name", "")) == name]),
                "us_per_call": round(
                    total / max(1, len([e for e in device
                                        if str(e.get("name", "")) == name])) / 1e3, 4),
                "share_pct": round(100.0 * total / span, 3) if span else None,
            }
            for name, total in sorted(device_totals.items(), key=lambda kv: -kv[1])
        ],
        "host": [
            {"name": name, "total_ms": round(total / 1e3, 3)}
            for name, total in sorted(host_totals.items(), key=lambda kv: -kv[1])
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
