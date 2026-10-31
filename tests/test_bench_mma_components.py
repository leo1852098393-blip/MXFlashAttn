from __future__ import annotations

import importlib.util
import json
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


def test_candidate_manifest_binds_input_binary(tmp_path):
    shared_object = tmp_path / "candidate.so"
    shared_object.write_bytes(b"candidate")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "kind": "mxflashattn_mma_candidate_manifest",
                "status": "development_candidate_not_released",
                "publish_allowed": False,
                "candidate": {
                    "file": shared_object.name,
                    "sha256": MODULE._sha256_file(shared_object),
                },
                "source_files": [{"path": "kernel.cpp", "sha256": "abc"}],
            }
        ),
        encoding="utf-8",
    )

    loaded = MODULE._load_candidate_manifest(manifest, [shared_object])

    assert loaded["candidate"]["file"] == "candidate.so"
    assert loaded["publish_allowed"] is False
    assert loaded["sha256"] == MODULE._sha256_file(manifest)


def test_candidate_manifest_rejects_wrong_binary_hash(tmp_path):
    shared_object = tmp_path / "candidate.so"
    shared_object.write_bytes(b"candidate")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "kind": "mxflashattn_mma_candidate_manifest",
                "candidate": {
                    "file": shared_object.name,
                    "sha256": "0" * 64,
                },
            }
        ),
        encoding="utf-8",
    )

    try:
        MODULE._load_candidate_manifest(manifest, [shared_object])
    except ValueError as exc:
        assert "SHA-256" in str(exc)
    else:
        raise AssertionError("wrong binary hash was accepted")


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
    expected_arms = {
        "base:components",
        "base:total",
        "candidate:components",
        "candidate:total",
        "vendor",
    }
    assert all(set(round_order) == expected_arms for round_order in order)
    assert calls == {"base": 10, "candidate": 10, "vendor": 5}
    assert len(samples["base"]["total_us"]) == 5
    assert len(samples["base"]["decode_us"]) == 5
    assert len(samples["candidate"]["total_us"]) == 5
    assert len(samples["candidate"]["decode_us"]) == 5
    assert samples["base"]["combine_us"] == []
    assert len(samples["vendor"]["total_us"]) == 5


def test_paired_component_timer_separates_split_total_from_components(monkeypatch):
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

    calls = {"decode": 0, "combine": 0, "vendor": 0}
    samples, _ = MODULE._time_cuda_paired_components(
        {
            "candidate": (
                lambda: calls.__setitem__("decode", calls["decode"] + 1),
                lambda: calls.__setitem__("combine", calls["combine"] + 1),
            ),
        },
        lambda: calls.__setitem__("vendor", calls["vendor"] + 1),
        splits=8,
        rounds=3,
        rng=MODULE.random.Random(42),
    )

    # Each round has one component arm and one independently timed total arm.
    assert calls == {"decode": 6, "combine": 6, "vendor": 3}
    assert len(samples["candidate"]["decode_us"]) == 3
    assert len(samples["candidate"]["combine_us"]) == 3
    assert len(samples["candidate"]["total_us"]) == 3
