"""Bounded C500 sweep: explicit dry run, unique output directory and durable status."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def build_manifest(*, model, batches, seqlens, nparts, output_dir, max_tokens,
                   python_executable=sys.executable, repeats=3):
    if not batches or not seqlens or not nparts or min(*batches, *seqlens, max_tokens, repeats) <= 0:
        raise ValueError("nonempty positive workload values required")
    if any(n <= 0 or n > 64 or n & (n - 1) for n in nparts):
        raise ValueError("NP values must be powers of two in [1, 64]")
    output_dir = output_dir.resolve()
    cases = []
    for batch in dict.fromkeys(batches):
        for length in dict.fromkeys(seqlens):
            # Each reference is loaded once per workload, not once per NP.
            variants = [("vendor", 0), ("v7", 0)] + [("m1", n) for n in dict.fromkeys(nparts)]
            for path, np_value in variants:
                stem = f"{path}_b{batch}_s{length}_np{np_value}"
                output = output_dir / f"{stem}.json"
                command = [python_executable, str(ROOT / "csrc_native/bench_e2e_fixed.py"),
                           "--model", model, "--path", path, "--um", "2",
                           "--batches", str(batch), "--prompt-tokens", str(length),
                           "--max-tokens", str(max_tokens), "--repeats", str(repeats),
                           "--max-model-len", str(max(2048, length + max_tokens)),
                           "--output", str(output)]
                cases.append(dict(stem=stem, path=path, batch=batch, seqlen=length,
                                  np=np_value, output=str(output), command=command,
                                  status="planned"))
    return cases


def run_manifest(cases, manifest_path, *, dry_run=False, timeout=900):
    def save():
        temporary = manifest_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")
        temporary.replace(manifest_path)
    save()  # Persist before the first GPU command, including in dry-run mode.
    if dry_run:
        return 0
    for case in cases:
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("MXFA_", "MXFLASHATTN_"))}
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        if case["path"] == "m1":
            env["MXFA_M1_NP"] = str(case["np"])
        # No chunk override: capacity must cover the entire growing decode cache.
        case["status"] = "running"
        save()
        try:
            with Path(case["output"]).with_suffix(".log").open("w", encoding="utf-8") as log:
                completed = subprocess.run(case["command"], cwd=ROOT, env=env,
                                           stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
            case["returncode"] = completed.returncode
            case["status"] = "complete" if completed.returncode == 0 else "failed"
            if case["status"] == "complete":
                payload = json.loads(Path(case["output"]).read_text(encoding="utf-8"))
                if payload.get("kind") != "fixed_path_e2e" or not payload.get("runs"):
                    raise ValueError("missing benchmark evidence")
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            case["status"] = "failed"
            case["error"] = str(exc)
        finally:
            save()
        if case["status"] != "complete":
            return 1  # Do not spend money repeating a failed deployment.
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[1])
    parser.add_argument("--seqlen", type=int, nargs="+", default=[128])
    parser.add_argument("--np", type=int, nargs="+", default=[1, 16])
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    cases = build_manifest(model=args.model, batches=args.batches, seqlens=args.seqlen,
                           nparts=args.np, output_dir=args.output_dir, max_tokens=args.max_tokens,
                           repeats=args.repeats)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        parser.error("output directory must be empty; preserve previous evidence")
    print(f"Planned {len(cases)} independent engine processes", flush=True)
    return run_manifest(cases, args.output_dir / "manifest.json",
                        dry_run=args.dry_run or os.getenv("MXFLASHATTN_DRY_RUN") == "1",
                        timeout=args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
