from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "csrc_native"
    / "bench_v16_three_way_matrix.py"
)
sys.path.insert(0, str(MODULE_PATH.parent))
SPEC = importlib.util.spec_from_file_location(
    "bench_v16_three_way_matrix",
    MODULE_PATH,
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_frozen_matrix_has_seventy_logical_shapes():
    assert MODULE.logical_shape_count(
        [1, 2, 4, 8, 16, 32, 64],
        [128, 512, 2048, 4096, 8192],
        [4, 8],
    ) == 70


def test_split_filter_uses_page_count():
    assert MODULE.eligible_splits([1, 2, 4, 8], 16, 16) == [1]
    assert MODULE.eligible_splits([1, 2, 4, 8], 128, 16) == [1, 2, 4, 8]


def test_interleaved_timer_records_each_arm_once_per_round(monkeypatch):
    class FakeEvent:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            pass

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            return 0.01

    monkeypatch.setattr(MODULE.torch.cuda, "Event", FakeEvent)
    calls = {"w4": 0, "m1": 0, "vendor": 0}
    samples, order = MODULE._time_interleaved(
        {
            label: (
                lambda label=label: calls.__setitem__(label, calls[label] + 1)
            )
            for label in calls
        },
        rounds=5,
        rng=MODULE.random.Random(42),
    )

    assert calls == {"w4": 5, "m1": 5, "vendor": 5}
    assert all(set(round_order) == set(calls) for round_order in order)
    assert all(len(values) == 5 for values in samples.values())
