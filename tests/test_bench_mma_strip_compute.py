from __future__ import annotations

import importlib.util
import hashlib
import json
import sys
from pathlib import Path


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "csrc_native"
    / "bench_mma_strip_compute.py"
)
sys.path.insert(0, str(MODULE_PATH.parent))
SPEC = importlib.util.spec_from_file_location(
    "bench_mma_strip_compute",
    MODULE_PATH,
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_sink_element_count_matches_flat_grid_layout():
    assert MODULE.sink_element_count(8, 16, 8, 4) == 8 * 16 * 8 * 256


def test_nominal_kv_bytes_counts_k_and_v_fp16():
    assert MODULE.nominal_kv_bytes(2, 128, 8, 128) == 2 * 128 * 8 * 128 * 2 * 2


def test_base_manifest_binds_the_exact_binary(tmp_path):
    shared_object = tmp_path / "candidate.so"
    shared_object.write_bytes(b"candidate")
    digest = hashlib.sha256(b"candidate").hexdigest()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "kind": "mxflashattn_mma_candidate_manifest",
                "status": "development_candidate_not_released",
                "publish_allowed": False,
                "candidate": {
                    "file": shared_object.name,
                    "sha256": digest,
                },
                "source_files": [],
            }
        ),
        encoding="utf-8",
    )

    record = MODULE._load_base_manifest(
        manifest,
        shared_object,
        digest,
    )

    assert record["candidate"]["sha256"] == digest
    assert record["publish_allowed"] is False


def test_interleaved_timer_records_every_arm(monkeypatch):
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
    calls = {"base": 0, "strip": 0, "vendor": 0}
    samples, order = MODULE._time_interleaved(
        {
            label: (
                lambda label=label: calls.__setitem__(
                    label,
                    calls[label] + 1,
                )
            )
            for label in calls
        },
        rounds=5,
        rng=MODULE.random.Random(42),
    )

    assert len(order) == 5
    assert all(set(item) == set(calls) for item in order)
    assert calls == {"base": 5, "strip": 5, "vendor": 5}
    assert all(len(values) == 5 for values in samples.values())
