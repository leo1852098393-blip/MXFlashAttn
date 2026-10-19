import json
from pathlib import Path

from scripts.run_c500_m1_profile_sweep import build_manifest
from scripts import run_c500_m1_profile_sweep as sweep


def test_profile_sweep_manifest_is_independent_and_complete(tmp_path):
    manifest = build_manifest(
        model="/models/qwen",
        batches=[1, 8],
        seqlens=[1024],
        nparts=[1, 16],
        output_dir=tmp_path,
        max_tokens=32,
        python_executable="python-test",
    )
    assert len(manifest) == 8
    assert {case["path"] for case in manifest} == {"vendor", "v7", "m1"}
    assert all("--path" in case["command"] for case in manifest)
    assert all(case["command"][0] == "python-test" for case in manifest)


def test_profile_sweep_manifest_rejects_invalid_np(tmp_path):
    try:
        build_manifest(
            model="/models/qwen",
            batches=[1],
            seqlens=[1024],
            nparts=[3],
            output_dir=tmp_path,
            max_tokens=32,
        )
    except ValueError as exc:
        assert "powers of two" in str(exc)
    else:
        raise AssertionError("invalid NP was accepted")


def test_profile_sweep_dry_run_persists_manifest_without_launching(tmp_path, monkeypatch):
    cases = build_manifest(
        model="/models/qwen", batches=[1], seqlens=[128], nparts=[1],
        output_dir=tmp_path, max_tokens=8, python_executable="python-test",
    )
    called = []
    monkeypatch.setattr(sweep.subprocess, "run", lambda *args, **kwargs: called.append(args))
    manifest_path = tmp_path / "manifest.json"
    assert sweep.run_manifest(cases, manifest_path, dry_run=True) == 0
    assert manifest_path.exists()
    assert called == []
    assert json.loads(manifest_path.read_text(encoding="utf-8"))[0]["status"] == "planned"


def test_profile_sweep_stops_after_first_failure_and_keeps_status(tmp_path, monkeypatch):
    cases = build_manifest(
        model="/models/qwen", batches=[1], seqlens=[128], nparts=[1, 2],
        output_dir=tmp_path, max_tokens=8, python_executable="python-test",
    )
    launched = []

    def fail_first(command, **kwargs):
        saved = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
        assert saved[0]["status"] == "running"
        launched.append(command)
        return type("Result", (), {"returncode": 3})()

    monkeypatch.setattr(sweep.subprocess, "run", fail_first)
    assert sweep.run_manifest(cases, tmp_path / "manifest.json", timeout=1) == 1
    assert len(launched) == 1
    saved = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert saved[0]["status"] == "failed"
    assert all(case["status"] == "planned" for case in saved[1:])


def test_profile_sweep_uses_no_chunk_override_and_scrubs_old_flags(tmp_path, monkeypatch):
    cases = build_manifest(
        model="/models/qwen", batches=[1], seqlens=[128], nparts=[1],
        output_dir=tmp_path, max_tokens=8,
    )
    seen = {}

    def complete(command, **kwargs):
        seen.update(kwargs)
        output = Path(command[command.index("--output") + 1])
        output.write_text(json.dumps({"kind": "fixed_path_e2e", "runs": [1]}), encoding="utf-8")
        return type("Result", (), {"returncode": 0})()

    monkeypatch.setenv("MXFA_M1_CHUNK_LEN", "1")
    monkeypatch.setattr(sweep.subprocess, "run", complete)
    assert sweep.run_manifest(cases, tmp_path / "manifest.json") == 0
    assert "--chunk-len" not in cases[0]["command"]
    assert "MXFA_M1_CHUNK_LEN" not in seen["env"]
    assert seen["env"]["PYTHONPATH"].startswith(str(sweep.ROOT))


def test_timeout_preserves_failure_and_does_not_launch_next_case(tmp_path, monkeypatch):
    cases = build_manifest(model="/models/qwen", batches=[1], seqlens=[128],
                           nparts=[1], output_dir=tmp_path, max_tokens=8)
    def timeout(command, **kwargs):
        raise sweep.subprocess.TimeoutExpired(command, kwargs["timeout"])
    monkeypatch.setattr(sweep.subprocess, "run", timeout)
    assert sweep.run_manifest(cases, tmp_path / "manifest.json", timeout=2) == 1
    saved = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert saved[0]["status"] == "failed"
    assert "timed out" in saved[0]["error"]
    assert saved[1]["status"] == "planned"
