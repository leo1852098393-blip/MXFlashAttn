"""The dispatch verification script has to detect a policy/profile mismatch."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "verify_dispatch_profile.py"


def _vendor(batch, kv_len, head_dim, gqa, latency):
    return {
        "phase": "decode",
        "batch_size": batch,
        "query_len": 1,
        "kv_len": kv_len,
        "head_dim": head_dim,
        "gqa_ratio": gqa,
        "backend": "vendor",
        "median_latency_ms": latency,
        "sample_count": 100,
    }


def _mma(batch, kv_len, head_dim, gqa, latency):
    point = _vendor(batch, kv_len, head_dim, gqa, latency)
    point.update({
        "backend": "mma_split_kv",
        "mma_splits": 2,
        "mma_variant": "nwarp3",
        "mma_so": "mxmmadecv4_v4_n3_p16.so",
    })
    return point


def _run(payload, tmp_path):
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(path)],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )


def _summary(stdout: str) -> dict:
    """Read the summary out of the output of the script.

    The script prints its summary as JSON on the standard output.  A process
    that starts with the repository root on PYTHONPATH imports sitecustomize
    at interpreter start-up, and that imports the vLLM platform plugin, which
    logs to the same stream.  The summary is the JSON object inside the
    output, not the whole of it.
    """
    text = stdout.strip()
    start = text.find("{")
    assert start >= 0, ("the output holds no JSON", stdout)
    return json.JSONDecoder().raw_decode(text[start:])[0]


def test_verification_passes_on_a_consistent_profile(tmp_path):
    payload = {
        "schema_version": 2,
        "calibrated": True,
        "environment": {"source_kind": "mma_split_sweep_interleaved_multi"},
        "points": [
            _vendor(1, 128, 64, 4, 1.0),
            _mma(1, 128, 64, 4, 0.5),
            _vendor(2, 128, 64, 4, 1.0),
        ],
    }
    proc = _run(payload, tmp_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    summary = _summary(proc.stdout)
    assert summary["shapes"] == 2
    assert summary["dispatched_to_mma"] == 1
    assert summary["kept_on_vendor"] == 1
    assert summary["failures"] == []


def test_verification_fails_on_a_candidate_without_a_material_gain(tmp_path):
    # The profile claims an mma point, but it is only 2 % faster than the
    # vendor, so the policy keeps the shape on the vendor backend.  The
    # verification has to notice that the two disagree.
    payload = {
        "schema_version": 2,
        "calibrated": True,
        "environment": {},
        "points": [
            _vendor(1, 128, 64, 4, 1.0),
            _mma(1, 128, 64, 4, 0.98),
        ],
    }
    proc = _run(payload, tmp_path)
    assert proc.returncode == 1
    assert "must use mma_split_kv" in proc.stdout + proc.stderr


def test_verification_fails_on_a_wrong_split_count(tmp_path):
    payload = {
        "schema_version": 2,
        "calibrated": True,
        "environment": {},
        "points": [
            _vendor(1, 128, 64, 4, 1.0),
            _mma(1, 128, 64, 4, 0.5),
        ],
    }
    payload["points"][1]["mma_splits"] = 0
    proc = _run(payload, tmp_path)
    assert proc.returncode != 0
