"""The breakdown of a device trace.

The question the operator level cannot answer is how much of a decode step
the attention is.  The tracer of the vendor writes a Chrome trace, and this
script reads it and says where the time went, so that the share of the
attention in a decode step can be read off the trace and not assumed.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import analyze_trace as trace  # noqa: E402


def _event(name, start, duration, category="kernel"):
    return {
        "name": name,
        "ph": "X",
        "ts": start,
        "dur": duration,
        "cat": category,
        "pid": 1,
        "tid": 1,
    }


def test_the_kernels_are_summed_by_name():
    events = [
        _event("attention_kernel", 0, 100),
        _event("attention_kernel", 200, 100),
        _event("gemm_kernel", 150, 50),
    ]
    totals, counts = trace.by_name(events)
    assert totals["attention_kernel"] == 200.0
    assert counts["attention_kernel"] == 2
    assert totals["gemm_kernel"] == 50.0


def test_the_events_without_a_duration_are_not_counted(tmp_path):
    """Only the complete events carry a duration."""
    path = tmp_path / "trace.json"
    path.write_text(
        "["
        '{"name": "a", "ph": "X", "ts": 0, "dur": 0},'
        '{"name": "b", "ph": "X", "ts": 0, "dur": 0},'
        '{"name": "c", "ph": "i", "ts": 0, "dur": 10},'
        '{"name": "d", "ph": "X", "ts": 0, "dur": 10}'
        "]",
        encoding="utf-8",
    )
    events = trace.load_events([path])
    assert [event["name"] for event in events] == ["d"]


def test_the_attention_kernels_are_found_by_their_name():
    events = [
        _event("mcblas__Mck_hgemm_nn_128x32x128", 0, 500),
        _event("mxmmadecv16_decode", 100, 80),
        _event("mxmmadecv16_combine", 200, 20),
        _event("mcMemset", 300, 10),
    ]
    attention = {
        name: total for name, total in trace.by_name(events)[0].items()
        if any(hint in name.lower() for hint in trace.ATTENTION_HINTS)
    }
    assert "mxmmadecv16_decode" in attention
    assert "mxmmadecv16_combine" in attention
    assert "mcMemset" not in attention


def test_a_trace_file_is_read_as_a_list_of_events(tmp_path):
    path = tmp_path / "trace.json"
    path.write_text(
        '[{"name": "a", "ph": "X", "ts": 0, "dur": 10}]',
        encoding="utf-8",
    )
    events = trace.load_events([path])
    assert len(events) == 1
    assert events[0]["name"] == "a"


def test_a_trace_file_may_hold_an_object_with_the_events(tmp_path):
    path = tmp_path / "trace.json"
    path.write_text(
        '{"traceEvents": [{"name": "a", "ph": "X", "ts": 0, "dur": 10}]}',
        encoding="utf-8",
    )
    events = trace.load_events([path])
    assert len(events) == 1
