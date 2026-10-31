"""Create a frozen, exact-shape manifest for the v1.6 C500 MMA sweep.

This script is deliberately CPU-only.  It does not import PyTorch, inspect a
GPU, build a native extension, or start a benchmark.  The resulting manifest
is the contract that a later C500 run must follow.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def _axis(values: list[int], label: str) -> list[int]:
    if not values or any(isinstance(value, bool) or value <= 0 for value in values):
        raise ValueError(f"{label} must contain positive integers")
    unique = list(dict.fromkeys(values))
    if len(unique) != len(values):
        raise ValueError(f"{label} contains duplicate values")
    return unique


def _power_of_two_axis(values: list[int], label: str) -> list[int]:
    result = _axis(values, label)
    if any(value & (value - 1) for value in result):
        raise ValueError(f"{label} must contain powers of two")
    return result


def _range(start: int, stop: int, step: int, label: str) -> list[int]:
    if min(start, stop, step) <= 0:
        raise ValueError(f"{label} range values must be positive")
    if stop < start:
        raise ValueError(f"{label} stop must be >= start")
    values = list(range(start, stop + 1, step))
    if not values or values[-1] != stop:
        raise ValueError(f"{label} range must land exactly on stop")
    return values


def _sha256_object(value: dict[str, Any]) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def current_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    commit = result.stdout.strip()
    return commit if result.returncode == 0 and commit else "unknown"


def build_manifest(
    *,
    stage: str,
    batches: list[int],
    kv_lengths: list[int],
    gq: list[int],
    splits: list[int],
    kv_heads: int,
    head_dim: int,
    page_size: int,
    warmup_rounds: int,
    rounds: int,
    seed: int,
    mma_so: str,
    mma_nwarp: int,
    candidate_sha256: str | None = None,
    minimum_improvement_pct: float,
    maximum_abs_error: float,
    source_commit: str,
) -> dict[str, Any]:
    batches = _axis(batches, "batches")
    kv_lengths = _axis(kv_lengths, "kv_lengths")
    gq = _axis(gq, "gq")
    splits = _power_of_two_axis(splits, "splits")
    for value, label in (
        (kv_heads, "kv_heads"),
        (head_dim, "head_dim"),
        (page_size, "page_size"),
        (rounds, "rounds"),
        (seed, "seed"),
        (mma_nwarp, "mma_nwarp"),
    ):
        if isinstance(value, bool) or value <= 0:
            raise ValueError(f"{label} must be positive")
    if isinstance(warmup_rounds, bool) or warmup_rounds < 0:
        raise ValueError("warmup_rounds must be non-negative")
    if not mma_so.strip():
        raise ValueError("mma_so must be non-empty")
    if candidate_sha256 is not None and re.fullmatch(
        r"[0-9a-fA-F]{64}", candidate_sha256
    ) is None:
        raise ValueError("candidate_sha256 must be a 64-character hexadecimal digest")
    if not 0 <= minimum_improvement_pct < 100:
        raise ValueError("minimum_improvement_pct must be in [0, 100)")
    if maximum_abs_error < 0:
        raise ValueError("maximum_abs_error must be non-negative")

    logical_shape_count = len(batches) * len(kv_lengths) * len(gq)
    settings = {
        "batches": batches,
        "seqlens": kv_lengths,
        "gq": gq,
        "splits": splits,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "page_size": page_size,
        "warmup_rounds": warmup_rounds,
        "rounds": rounds,
        "seed": seed,
        "mma_so": mma_so,
        "mma_nwarp": mma_nwarp,
    }
    manifest = {
        "schema_version": 1,
        "kind": "mxflashattn_mma_v16_sweep_manifest",
        "plan_id": f"v1.6.0-mma-{stage}",
        "stage": stage,
        "status": "local_plan_not_run",
        "publish_allowed": False,
        "created_at_unix": time.time(),
        "source_commit": source_commit,
        "target": {
            "device": "MetaX C500",
            "phase": "decode",
            "query_len": 1,
            "dtype": "float16",
            "reference": "vllm_metax flash_attn_with_kvcache",
        },
        "candidate": {
            "mma_so": mma_so,
            "mma_nwarp": mma_nwarp,
            "sha256": candidate_sha256.casefold() if candidate_sha256 else "unknown",
        },
        "settings": settings,
        "thresholds": {
            "minimum_improvement_pct": float(minimum_improvement_pct),
            "maximum_abs_error": float(maximum_abs_error),
        },
        "expected": {
            "logical_shape_count": logical_shape_count,
            "split_configuration_count": logical_shape_count * len(splits),
        },
    }
    manifest["manifest_sha256"] = _sha256_object(
        {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    )
    return manifest


def load_config(config_path: Path, stage: str) -> dict[str, Any]:
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("config root must be an object")
    stages = payload.get("stages")
    if not isinstance(stages, dict) or not isinstance(stages.get(stage), dict):
        raise ValueError(f"config does not define stage {stage!r}")
    stage_config = dict(stages[stage])
    common = payload.get("common", {})
    if not isinstance(common, dict):
        raise ValueError("config.common must be an object")
    merged = dict(common)
    merged.update(stage_config)
    if "kv_lengths" not in merged and {
        "kv_start",
        "kv_stop",
        "kv_step",
    }.issubset(merged):
        merged["kv_lengths"] = _range(
            int(merged.pop("kv_start")),
            int(merged.pop("kv_stop")),
            int(merged.pop("kv_step")),
            "kv_lengths",
        )
    return merged


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--stage", choices=("coarse", "dense", "recheck"), default="coarse")
    parser.add_argument("--batches", type=int, nargs="+")
    parser.add_argument("--kv-lengths", type=int, nargs="+")
    parser.add_argument("--kv-start", type=int)
    parser.add_argument("--kv-stop", type=int)
    parser.add_argument("--kv-step", type=int)
    parser.add_argument("--gq", type=int, nargs="+")
    parser.add_argument("--splits", type=int, nargs="+")
    parser.add_argument("--kv-heads", type=int)
    parser.add_argument("--head-dim", type=int)
    parser.add_argument("--page-size", type=int)
    parser.add_argument("--warmup-rounds", type=int)
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--mma-so")
    parser.add_argument("--mma-nwarp", type=int)
    parser.add_argument("--candidate-sha256")
    parser.add_argument("--minimum-improvement-pct", type=float)
    parser.add_argument("--maximum-abs-error", type=float)
    parser.add_argument("--source-commit", default=None)
    args = parser.parse_args(argv)

    values: dict[str, Any] = {}
    if args.config is not None:
        values.update(load_config(args.config, args.stage))
    if any(value is not None for value in (args.kv_start, args.kv_stop, args.kv_step)):
        if None in (args.kv_start, args.kv_stop, args.kv_step):
            parser.error("provide all of --kv-start, --kv-stop, and --kv-step")
        values["kv_lengths"] = _range(
            args.kv_start,
            args.kv_stop,
            args.kv_step,
            "kv_lengths",
        )
    explicit = vars(args)
    for key in (
        "batches",
        "kv_lengths",
        "gq",
        "splits",
        "kv_heads",
        "head_dim",
        "page_size",
        "warmup_rounds",
        "rounds",
        "seed",
        "mma_so",
        "mma_nwarp",
        "candidate_sha256",
        "minimum_improvement_pct",
        "maximum_abs_error",
        "source_commit",
    ):
        if explicit.get(key) is not None:
            values[key] = explicit[key]

    if "kv_lengths" not in values:
        if None in (args.kv_start, args.kv_stop, args.kv_step):
            parser.error("provide --kv-lengths or all of --kv-start/--kv-stop/--kv-step")
        values["kv_lengths"] = _range(
            args.kv_start, args.kv_stop, args.kv_step, "kv_lengths"
        )
    if "source_commit" not in values or values["source_commit"] is None:
        values["source_commit"] = current_commit()

    manifest = build_manifest(stage=args.stage, **values)
    write_manifest(args.output, manifest)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "manifest_sha256": manifest["manifest_sha256"],
                "logical_shape_count": manifest["expected"]["logical_shape_count"],
                "split_configuration_count": manifest["expected"][
                    "split_configuration_count"
                ],
                "publish_allowed": manifest["publish_allowed"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
