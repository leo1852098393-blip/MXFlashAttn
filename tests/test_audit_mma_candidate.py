from __future__ import annotations

import hashlib
import json
from pathlib import Path

from mxflashattn.profile import PerformanceProfile, ProfilePoint, save_profile
from scripts.audit_mma_candidate import audit_candidate


CANDIDATE_SHA = "a" * 64


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def make_fixture(tmp_path: Path) -> tuple[Path, Path]:
    repository_root = tmp_path / "repo"
    results = repository_root / "docs" / "results"
    source = repository_root / "csrc_native" / "kernel.cpp"
    results.mkdir(parents=True)
    source.parent.mkdir(parents=True)
    source.write_text("candidate source\n", encoding="utf-8")

    profile_path = results / "profile.json"
    profile = PerformanceProfile(
        schema_version=2,
        calibrated=True,
        environment={
            "device": "MetaX C500",
            "mma_so": "candidate.so",
            "mma_so_sha256": CANDIDATE_SHA,
            "mma_variant": "nwarp4",
            "mma_nwarp": "4",
            "kv_heads": "8",
            "page_size": "16",
        },
        points=[
            ProfilePoint(
                phase="decode",
                batch_size=1,
                query_len=1,
                kv_len=128,
                head_dim=128,
                gqa_ratio=4,
                backend="vendor",
                median_latency_ms=1.0,
                sample_count=200,
            ),
            ProfilePoint(
                phase="decode",
                batch_size=1,
                query_len=1,
                kv_len=128,
                head_dim=128,
                gqa_ratio=4,
                backend="mma_split_kv",
                median_latency_ms=0.9,
                sample_count=200,
                mma_splits=1,
                mma_variant="nwarp4",
                mma_so="candidate.so",
            ),
        ],
    )
    save_profile(profile, profile_path)

    validation_path = results / "recheck.json"
    validation = {
        "schema_version": 1,
        "kind": "mxflashattn_mma_candidate_recheck",
        "status": "ok",
        "candidate": {
            "file": "candidate.so",
            "size_bytes": 16,
            "sha256": CANDIDATE_SHA,
        },
        "profile": {
            "file": profile_path.name,
            "sha256": sha256_file(profile_path),
        },
        "common_shape": {
            "phase": "decode",
            "query_len": 1,
            "head_dim": 128,
            "gqa_ratio": 4,
            "kv_heads": 8,
            "page_size": 16,
            "dtype": "fp16",
        },
        "thresholds": {
            "minimum_samples_per_backend": 500,
            "minimum_improvement_pct": 5.0,
            "maximum_abs_error": 0.001,
        },
        "rows": [
            {
                "batch_size": 1,
                "kv_len": 128,
                "mma_splits": 1,
                "candidate_median_ms": 0.9,
                "vendor_median_ms": 1.0,
                "improvement_pct": 10.0,
                "sample_count": 500,
                "all_finite": True,
                "max_abs_error_vs_vendor": 0.0001,
            }
        ],
        "aggregates": {
            "minimum_improvement_pct": 10.0,
            "median_improvement_pct": 10.0,
            "maximum_abs_error": 0.0001,
        },
    }
    write_json(validation_path, validation)

    manifest_path = results / "manifest.json"
    manifest = {
        "schema_version": 1,
        "kind": "mxflashattn_mma_candidate_manifest",
        "status": "development_candidate_not_released",
        "publish_allowed": False,
        "candidate": {
            "file": "candidate.so",
            "size_bytes": 16,
            "sha256": CANDIDATE_SHA,
            "variant": "nwarp4",
            "nwarp": 4,
        },
        "profile": {
            "file": profile_path.name,
            "sha256": sha256_file(profile_path),
            "schema_version": 2,
            "calibrated": True,
            "kv_heads": 8,
            "page_size": 16,
            "expected_vendor_points": 1,
            "expected_mma_points": 1,
        },
        "validation": {
            "file": validation_path.name,
            "sha256": sha256_file(validation_path),
            "minimum_samples_per_backend": 500,
            "minimum_improvement_pct": 5.0,
            "maximum_abs_error": 0.001,
        },
        "expected_mma_shapes": [
            {
                "phase": "decode",
                "batch_size": 1,
                "query_len": 1,
                "kv_len": 128,
                "head_dim": 128,
                "gqa_ratio": 4,
                "mma_splits": 1,
            }
        ],
        "source_files": [
            {
                "path": "csrc_native/kernel.cpp",
                "sha256": sha256_file(source),
            }
        ],
    }
    write_json(manifest_path, manifest)
    return manifest_path, repository_root


def test_audit_candidate_accepts_consistent_development_manifest(tmp_path):
    manifest, root = make_fixture(tmp_path)

    result = audit_candidate(manifest, repository_root=root)

    assert result["pass"] is True
    assert result["publish_allowed"] is False
    assert result["candidate_binary_checked"] is False
    assert result["rebuild_reproducibility_verified"] is False
    assert result["warnings"]


def test_audit_candidate_rejects_tampered_profile(tmp_path):
    manifest, root = make_fixture(tmp_path)
    profile = manifest.parent / "profile.json"
    profile.write_text(profile.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    result = audit_candidate(manifest, repository_root=root)

    assert result["pass"] is False
    assert result["checks"]["profile_sha256"] is False


def test_audit_candidate_rejects_publishable_manifest(tmp_path):
    manifest, root = make_fixture(tmp_path)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["status"] = "release_candidate"
    payload["publish_allowed"] = True
    write_json(manifest, payload)

    result = audit_candidate(manifest, repository_root=root)

    assert result["pass"] is False
    assert result["checks"]["development_status"] is False


def test_audit_candidate_rejects_recheck_below_threshold(tmp_path):
    manifest, root = make_fixture(tmp_path)
    manifest_payload = json.loads(manifest.read_text(encoding="utf-8"))
    validation = manifest.parent / manifest_payload["validation"]["file"]
    payload = json.loads(validation.read_text(encoding="utf-8"))
    payload["rows"][0]["candidate_median_ms"] = 0.97
    payload["rows"][0]["improvement_pct"] = 3.0
    payload["aggregates"]["minimum_improvement_pct"] = 3.0
    payload["aggregates"]["median_improvement_pct"] = 3.0
    write_json(validation, payload)
    manifest_payload["validation"]["sha256"] = sha256_file(validation)
    write_json(manifest, manifest_payload)

    result = audit_candidate(manifest, repository_root=root)

    assert result["pass"] is False
    assert any("below the improvement threshold" in error for error in result["errors"])


def test_audit_candidate_checks_supplied_binary_identity(tmp_path):
    manifest, root = make_fixture(tmp_path)
    candidate = tmp_path / "candidate.so"
    candidate.write_bytes(b"0" * 16)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["candidate"]["sha256"] = sha256_file(candidate)
    profile = manifest.parent / payload["profile"]["file"]
    profile_payload = json.loads(profile.read_text(encoding="utf-8"))
    profile_payload["environment"]["mma_so_sha256"] = payload["candidate"]["sha256"]
    write_json(profile, profile_payload)
    payload["profile"]["sha256"] = sha256_file(profile)
    validation = manifest.parent / payload["validation"]["file"]
    validation_payload = json.loads(validation.read_text(encoding="utf-8"))
    validation_payload["candidate"]["sha256"] = payload["candidate"]["sha256"]
    validation_payload["profile"]["sha256"] = payload["profile"]["sha256"]
    write_json(validation, validation_payload)
    payload["validation"]["sha256"] = sha256_file(validation)
    write_json(manifest, payload)

    result = audit_candidate(
        manifest,
        repository_root=root,
        candidate_so=candidate,
    )

    assert result["pass"] is True
    assert result["candidate_binary_checked"] is True
    assert result["candidate_binary_matches"] is True
