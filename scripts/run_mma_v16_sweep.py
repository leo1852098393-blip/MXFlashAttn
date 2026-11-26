"""Run a frozen v1.6 MMA sweep one logical shape at a time.

The wrapper keeps a durable aggregate JSON and one child JSON per logical
shape.  If a rented instance stops, the next invocation with ``--resume``
continues from the last completed shape instead of repeating completed work.
This module does not import PyTorch; planning and resume logic can be tested on
the development machine.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "csrc_native" / "bench_mma_split_sweep.py"


def _sha256_object(value: dict[str, Any]) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("manifest root must be an object")
    if payload.get("kind") != "mxflashattn_mma_v16_sweep_manifest":
        raise ValueError("unexpected v1.6 sweep manifest kind")
    if payload.get("publish_allowed") is not False:
        raise ValueError("sweep manifest must keep publish_allowed=false")
    expected_hash = payload.get("manifest_sha256")
    calculated_hash = _sha256_object(
        {key: value for key, value in payload.items() if key != "manifest_sha256"}
    )
    if expected_hash != calculated_hash:
        raise ValueError("sweep manifest SHA-256 does not match its contents")
    return payload


def candidate_is_bound(manifest: dict[str, Any]) -> bool:
    candidate = manifest.get("candidate", {})
    digest = candidate.get("sha256")
    return isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest) is not None


def shape_key(batch: int, seqlen: int, gq: int) -> str:
    return f"b{batch}_kv{seqlen}_gq{gq}"


def expected_shapes(manifest: dict[str, Any]) -> list[dict[str, int]]:
    settings = manifest["settings"]
    return [
        {"batch": batch, "seqlen": seqlen, "gq": gq}
        for gq in settings["gq"]
        for batch in settings["batches"]
        for seqlen in settings["seqlens"]
    ]


def command_for_shape(
    manifest: dict[str, Any],
    shape: dict[str, int],
    output: Path,
) -> list[str]:
    """Build the command for a child process that owns exactly one shape."""
    group = {
        "label": shape_key(shape["batch"], shape["seqlen"], shape["gq"]),
        "batches": [shape["batch"]],
        "seqlens": [shape["seqlen"]],
        "gq": [shape["gq"]],
    }
    return command_for_group(manifest, group, output)


def group_shapes(manifest: dict[str, Any], mode: str) -> list[dict[str, Any]]:
    """Partition the logical shapes into child processes.

    The benchmark itself accepts whole lists of batches, seqlens and GQ values
    and covers their cross product.  Grouping only changes how many shapes one
    child process owns, never which shapes are measured.

    ``shape`` keeps one shape per child, which isolates a crash to a single
    logical shape at the cost of one interpreter start per shape.  ``gq`` puts
    every shape of one GQ value into one child, which is the same cross
    product the benchmark would have covered anyway.
    """
    settings = manifest["settings"]
    if mode == "shape":
        return [
            {
                "label": shape_key(shape["batch"], shape["seqlen"], shape["gq"]),
                "batches": [shape["batch"]],
                "seqlens": [shape["seqlen"]],
                "gq": [shape["gq"]],
            }
            for shape in expected_shapes(manifest)
        ]
    if mode == "gq":
        return [
            {
                "label": "gq%d" % gq,
                "batches": list(settings["batches"]),
                "seqlens": list(settings["seqlens"]),
                "gq": [gq],
            }
            for gq in settings["gq"]
        ]
    raise ValueError("unknown group mode %r" % mode)


def group_keys(group: dict[str, Any]) -> list[tuple[int, int, int]]:
    return [
        (batch, seqlen, gq)
        for gq in group["gq"]
        for batch in group["batches"]
        for seqlen in group["seqlens"]
    ]


def command_for_group(
    manifest: dict[str, Any],
    group: dict[str, Any],
    output: Path,
) -> list[str]:
    settings = manifest["settings"]
    candidate = manifest["candidate"]
    return [
        sys.executable,
        str(BENCHMARK),
        "--output",
        str(output),
        "--batches",
        *[str(value) for value in group["batches"]],
        "--seqlens",
        *[str(value) for value in group["seqlens"]],
        "--gq",
        *[str(value) for value in group["gq"]],
        "--splits",
        *[str(value) for value in settings["splits"]],
        "--kv-heads",
        str(settings["kv_heads"]),
        "--head-dim",
        str(settings["head_dim"]),
        "--page-size",
        str(settings["page_size"]),
        "--warmup-rounds",
        str(settings["warmup_rounds"]),
        "--rounds",
        str(settings["rounds"]),
        "--seed",
        str(settings["seed"]),
        "--mma-so",
        str(candidate["mma_so"]),
        "--mma-nwarp",
        str(candidate["mma_nwarp"]),
        "--source-commit",
        str(manifest.get("source_commit", "unknown")),
        "--experiment-manifest-sha256",
        str(manifest["manifest_sha256"]),
    ]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _settings_from_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    return dict(manifest["settings"])


def new_aggregate(manifest: dict[str, Any], manifest_path: Path) -> dict[str, Any]:
    settings = _settings_from_manifest(manifest)
    return {
        "schema_version": 2,
        "kind": "mma_split_sweep_interleaved",
        "status": "running",
        "device": "pending C500",
        "torch": "pending C500",
        "experiment_manifest": str(manifest_path),
        "experiment_manifest_sha256": manifest["manifest_sha256"],
        "source": {
            "commit": manifest.get("source_commit", "unknown"),
            "benchmark_path": str(BENCHMARK),
            "mma_so_path": str(manifest["candidate"]["mma_so"]),
            "mma_so_sha256": str(manifest["candidate"].get("sha256", "unknown")),
        },
        "settings": settings,
        "cases": [],
        "run_state": {
            "expected_logical_shape_count": manifest["expected"]["logical_shape_count"],
            "completed_logical_shape_count": 0,
            "completed_shapes": [],
            "failed_shape": None,
        },
        "started_at_unix": time.time(),
    }


def _case_from_child(
    child: dict[str, Any],
    shape: dict[str, int],
) -> dict[str, Any]:
    """Return the single logical shape a one-shape child process measured.

    Kept for the single-shape callers and tests.  A group child holds several
    shapes; use :func:`_cases_from_child` for those.
    """
    group = {
        "label": shape_key(shape["batch"], shape["seqlen"], shape["gq"]),
        "batches": [shape["batch"]],
        "seqlens": [shape["seqlen"]],
        "gq": [shape["gq"]],
    }
    cases = _cases_from_child(child, group)
    if len(cases) != 1:
        raise ValueError("child sweep must contain exactly one logical shape")
    return cases[0]


def _cases_from_child(
    child: dict[str, Any],
    group: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return the logical shapes a child process actually measured."""
    if child.get("status") != "ok":
        raise ValueError("child sweep did not finish successfully")
    cases = child.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("child sweep must contain at least one logical shape")
    wanted = set(group_keys(group))
    measured: dict[tuple[int, int, int], dict[str, Any]] = {}
    for case in cases:
        key = (case.get("batch"), case.get("seqlen"), case.get("gq"))
        if key not in wanted:
            raise ValueError("child sweep contains a shape outside its group")
        measured[key] = case
    return [measured[key] for key in group_keys(group) if key in measured]


def validate_child_identity(
    child: dict[str, Any],
    manifest: dict[str, Any],
    group: dict[str, Any],
) -> None:
    if "batches" not in group:
        # a single logical shape was given; treat it as a one-shape group
        shape = group
        group = {
            "label": shape_key(shape["batch"], shape["seqlen"], shape["gq"]),
            "batches": [shape["batch"]],
            "seqlens": [shape["seqlen"]],
            "gq": [shape["gq"]],
        }
    if child.get("experiment_manifest_sha256") != manifest["manifest_sha256"]:
        raise ValueError("existing child result belongs to a different manifest")
    expected_settings = dict(manifest["settings"])
    expected_settings["batches"] = list(group["batches"])
    expected_settings["seqlens"] = list(group["seqlens"])
    expected_settings["gq"] = list(group["gq"])
    if child.get("settings") != expected_settings:
        raise ValueError("existing child settings do not match the manifest")
    source = child.get("source")
    candidate = manifest["candidate"]
    if (
        not isinstance(source, dict)
        or Path(str(source.get("mma_so_path", ""))).name != candidate["mma_so"]
        or source.get("mma_so_sha256") != candidate["sha256"]
    ):
        raise ValueError("existing child candidate identity does not match the manifest")


def merge_case(aggregate: dict[str, Any], case: dict[str, Any]) -> None:
    key = (case["batch"], case["seqlen"], case["gq"])
    aggregate["cases"] = [
        existing
        for existing in aggregate["cases"]
        if (existing["batch"], existing["seqlen"], existing["gq"]) != key
    ]
    aggregate["cases"].append(case)
    aggregate["cases"].sort(
        key=lambda item: (item["gq"], item["batch"], item["seqlen"])
    )
    completed = [
        shape_key(item["batch"], item["seqlen"], item["gq"])
        for item in aggregate["cases"]
    ]
    aggregate["run_state"]["completed_shapes"] = completed
    aggregate["run_state"]["completed_logical_shape_count"] = len(completed)


def _load_or_create(
    output: Path,
    manifest: dict[str, Any],
    manifest_path: Path,
    *,
    resume: bool,
) -> dict[str, Any]:
    if output.exists():
        if not resume:
            raise FileExistsError(
                f"{output} already exists; pass --resume to continue it"
            )
        aggregate = json.loads(output.read_text(encoding="utf-8"))
        if not isinstance(aggregate, dict):
            raise ValueError("aggregate output must be an object")
        if aggregate.get("experiment_manifest_sha256") != manifest["manifest_sha256"]:
            raise ValueError("existing aggregate belongs to a different manifest")
        if aggregate.get("kind") != "mma_split_sweep_interleaved":
            raise ValueError("existing aggregate has an unexpected kind")
        if aggregate.get("status") == "ok":
            raise ValueError("aggregate is already complete")
        return aggregate
    return new_aggregate(manifest, manifest_path)


def run(
    manifest_path: Path,
    output: Path,
    *,
    work_dir: Path | None = None,
    resume: bool = False,
    dry_run: bool = False,
    timeout: int = 1800,
    group_mode: str = "shape",
) -> int:
    manifest_path = manifest_path.resolve()
    manifest = load_manifest(manifest_path)
    if not dry_run and not candidate_is_bound(manifest):
        raise ValueError(
            "candidate SHA-256 is unknown; rebuild on C500 and regenerate the "
            "manifest with --candidate-sha256 before running"
        )
    aggregate = _load_or_create(output, manifest, manifest_path, resume=resume)
    work_dir = (work_dir or output.with_name(output.stem + "_cases")).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output, aggregate)

    completed = {
        (case["batch"], case["seqlen"], case["gq"])
        for case in aggregate.get("cases", [])
    }
    for group in group_shapes(manifest, group_mode):
        group_id = group["label"]
        keys = group_keys(group)
        if all(key in completed for key in keys):
            continue
        child_output = work_dir / f"{group_id}.json"
        if resume and child_output.exists():
            try:
                child = json.loads(child_output.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                child = None
            if isinstance(child, dict) and child.get("status") == "ok":
                validate_child_identity(child, manifest, group)
                for field in ("device", "torch"):
                    if child.get(field):
                        aggregate[field] = child[field]
                child_source = child.get("source")
                if isinstance(child_source, dict):
                    for field in (
                        "benchmark_sha256",
                        "mma_so_path",
                        "mma_so_sha256",
                    ):
                        if child_source.get(field):
                            aggregate["source"][field] = child_source[field]
                for case in _cases_from_child(child, group):
                    merge_case(aggregate, case)
                _write_json(output, aggregate)
                continue
        command = command_for_group(manifest, group, child_output)
        if dry_run:
            aggregate["run_state"].setdefault("planned_commands", []).append(command)
            continue

        aggregate["run_state"]["current_shape"] = group_id
        aggregate["run_state"]["failed_shape"] = None
        _write_json(output, aggregate)
        log_path = child_output.with_suffix(".log")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        try:
            with log_path.open("w", encoding="utf-8") as log:
                completed_process = subprocess.run(
                    command,
                    cwd=ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=timeout,
                    check=False,
                )
            if completed_process.returncode != 0:
                raise RuntimeError(
                    f"child sweep failed with return code {completed_process.returncode}"
                )
            child = json.loads(child_output.read_text(encoding="utf-8"))
            validate_child_identity(child, manifest, group)
            for key in ("device", "torch"):
                if child.get(key):
                    aggregate[key] = child[key]
            child_source = child.get("source")
            if isinstance(child_source, dict):
                for key in ("benchmark_sha256", "mma_so_path", "mma_so_sha256"):
                    if child_source.get(key):
                        aggregate["source"][key] = child_source[key]
            for case in _cases_from_child(child, group):
                merge_case(aggregate, case)
            _write_json(output, aggregate)
        except (OSError, RuntimeError, TimeoutError, subprocess.TimeoutExpired, ValueError) as error:
            aggregate["run_state"]["failed_shape"] = {
                "id": group_id,
                "error": str(error),
                "log": str(log_path),
            }
            aggregate["status"] = "failed"
            _write_json(output, aggregate)
            return 1

    if dry_run:
        aggregate["status"] = "planned"
    else:
        expected = manifest["expected"]["logical_shape_count"]
        actual = len(aggregate["cases"])
        if actual != expected:
            aggregate["status"] = "incomplete"
            _write_json(output, aggregate)
            return 2
        aggregate["status"] = "ok"
        aggregate["finished_at_unix"] = time.time()
    aggregate["run_state"].pop("current_shape", None)
    _write_json(output, aggregate)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument(
        "--group-mode",
        choices=("shape", "gq"),
        default="shape",
        help=(
            "how many logical shapes one child process owns. 'shape' keeps the "
            "crash isolation of one shape per process at the cost of one "
            "interpreter start per shape; 'gq' puts every shape of one GQ value "
            "into a single child, which measures exactly the same shapes"
        ),
    )
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    return run(
        args.manifest,
        args.output,
        work_dir=args.work_dir,
        resume=args.resume,
        dry_run=args.dry_run,
        timeout=args.timeout,
        group_mode=args.group_mode,
    )


if __name__ == "__main__":
    raise SystemExit(main())
