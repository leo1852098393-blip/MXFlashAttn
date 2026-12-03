"""The fingerprint of a deployed build, and the table that declares it.

The routing table names the shared object that was measured, and the runtime
compares the hash of the file it loads with the hash the table carries.  A
rebuilt file has a different hash even when its source is identical, so a
deployment that compiles the kernel itself has to declare its own artifact
before the table routes to it.

These tests pin the three properties of that step:

* the hash of the deployed file is written into the build record;
* a hash that is already there is not replaced silently, because that is the
  step that unbinds a measured artifact from its measurement;
* the check reports a mismatch instead of hiding it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import pin_build_fingerprint  # noqa: E402


def _table(tmp_path: Path, sha256: str | None = "a" * 64) -> Path:
    builds = {"v21": {"file": "mxmmadecv21_swz.so"}}
    if sha256 is not None:
        builds["v21"]["sha256"] = sha256
    path = tmp_path / "table.json"
    path.write_text(
        json.dumps({"kind": "c500_graph_routing", "builds": builds}, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def _so(tmp_path: Path, payload: bytes = b"shared object") -> Path:
    path = tmp_path / "mxmmadecv21_swz.so"
    path.write_bytes(payload)
    return path


def test_pin_writes_the_hash_of_the_deployed_file(tmp_path):
    table = _table(tmp_path, sha256=None)
    so = _so(tmp_path)

    result = pin_build_fingerprint.pin(table, "v21", so)

    payload = json.loads(table.read_text(encoding="utf-8"))
    assert payload["builds"]["v21"]["sha256"] == result["sha256"]
    assert payload["builds"]["v21"]["sha256"] == pin_build_fingerprint.sha256_file(so)
    assert payload["builds"]["v21"]["file"] == "mxmmadecv21_swz.so"
    assert payload["kind"] == "c500_graph_routing"
    assert result["previous_sha256"] is None


def test_pin_refuses_to_replace_a_different_hash_without_force(tmp_path):
    table = _table(tmp_path, sha256="b" * 64)
    so = _so(tmp_path)

    with pytest.raises(SystemExit):
        pin_build_fingerprint.pin(table, "v21", so)

    payload = json.loads(table.read_text(encoding="utf-8"))
    assert payload["builds"]["v21"]["sha256"] == "b" * 64


def test_pin_replaces_a_different_hash_with_force(tmp_path):
    table = _table(tmp_path, sha256="b" * 64)
    so = _so(tmp_path)

    result = pin_build_fingerprint.pin(table, "v21", so, force=True)

    payload = json.loads(table.read_text(encoding="utf-8"))
    assert payload["builds"]["v21"]["sha256"] == result["sha256"]
    assert result["changed"] is True
    assert result["previous_sha256"] == "b" * 64


def test_pin_refuses_a_build_the_table_does_not_name(tmp_path):
    table = _table(tmp_path)
    so = _so(tmp_path)

    with pytest.raises(SystemExit):
        pin_build_fingerprint.pin(table, "v22", so)


def test_pin_refuses_a_file_that_does_not_exist(tmp_path):
    table = _table(tmp_path)

    with pytest.raises(SystemExit):
        pin_build_fingerprint.pin(table, "v21", tmp_path / "missing.so")


def test_check_reports_a_mismatch(tmp_path):
    table = _table(tmp_path, sha256="c" * 64)
    so = _so(tmp_path)

    result = pin_build_fingerprint.check(table, "v21", so)

    assert result["match"] is False
    assert result["expected_sha256"] == "c" * 64
    assert result["actual_sha256"] == pin_build_fingerprint.sha256_file(so)


def test_check_accepts_the_file_the_table_names(tmp_path):
    table = _table(tmp_path, sha256=None)
    so = _so(tmp_path)
    pin_build_fingerprint.pin(table, "v21", so)

    result = pin_build_fingerprint.check(table, "v21", so)

    assert result["match"] is True
