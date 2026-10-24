from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "csrc_native"
    / "bench_mma_components.py"
)
sys.path.insert(0, str(MODULE_PATH.parent))
SPEC = importlib.util.spec_from_file_location("bench_mma_components", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_split_one_total_does_not_call_combine():
    calls: list[str] = []

    MODULE._run_total(
        lambda: calls.append("decode"),
        lambda: calls.append("combine"),
        1,
    )

    assert calls == ["decode"]


def test_split_many_total_calls_decode_then_combine():
    calls: list[str] = []

    MODULE._run_total(
        lambda: calls.append("decode"),
        lambda: calls.append("combine"),
        8,
    )

    assert calls == ["decode", "combine"]


def test_optional_statistics_accept_empty_combine_samples():
    assert MODULE._median_optional([]) is None
    assert MODULE._percentile_optional([], 0.95) is None


def test_paired_component_timer_interleaves_arms_and_keeps_raw_samples(monkeypatch):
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

    calls = {"base": 0, "candidate": 0, "vendor": 0}
    samples, order = MODULE._time_cuda_paired_components(
        {
            "base": (
                lambda: calls.__setitem__("base", calls["base"] + 1),
                lambda: None,
            ),
            "candidate": (
                lambda: calls.__setitem__("candidate", calls["candidate"] + 1),
                lambda: None,
            ),
        },
        lambda: calls.__setitem__("vendor", calls["vendor"] + 1),
        splits=1,
        rounds=5,
        rng=MODULE.random.Random(42),
    )

    assert len(order) == 5
    assert all(set(round_order) == {"base", "candidate", "vendor"} for round_order in order)
    assert calls == {"base": 5, "candidate": 5, "vendor": 5}
    assert len(samples["base"]["total_us"]) == 5
    assert len(samples["candidate"]["decode_us"]) == 5
    assert samples["base"]["combine_us"] == []
    assert len(samples["vendor"]["total_us"]) == 5
