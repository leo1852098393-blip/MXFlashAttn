"""Launch independent-process M1 profile cases on a C500 instance.

This orchestrator is intentionally not run during local CI. It keeps each
dispatch path in a fresh vLLM process and records the exact NP/chunk override
used for every result.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def build_manifest(
    *,
    model: str,
    batches: list[int],
    seqlens: list[int],
    nparts: list[int],
    output_dir: Path,
    max_tokens: int,
    python_executable: str = sys.executable,
) -> list[dict]:
    root = Path(__file__).resolve().parents[1]
    bench = root / "csrc_native" / "bench_e2e.py"
    manifest = []
    for batch in batches:
        for seqlen in seqlens:
            for np_value in nparts:
                if np_value <= 0 or np_value > 64 or np_value & (np_value - 1):
                    raise ValueError("NP values must be powers of two in [1, 64]")
                for path in ("v7", "m1"):
                    stem = f"{path}_b{batch}_s{seqlen}_np{np_value}"
                    output = output_dir / f"{stem}.json"
                    prompt_repeats = max(1, seqlen // 12)
                    command = [
                        python_executable, str(bench), "--path", path,
                        "--model", model, "--batches", str(batch),
                        "--max-tokens", str(max_tokens),
                        "--prompt-repeats", str(prompt_repeats),
                        "--max-model-len", str(max(2048, seqlen + 128)),
                        "--output", str(output),
                    ]
                    manifest.append({
                        "stem": stem, "path": path, "batch": batch,
                        "seqlen": seqlen, "np": np_value,
                        "output": str(output), "command": command,
                    })
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 8, 16, 32])
    parser.add_argument("--seqlen", nargs="+", type=int, default=[1024, 2048, 4096, 8192])
    parser.add_argument("--np", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32, 64])
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/m1-profile"))
    parser.add_argument("--max-tokens", type=int, default=32)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(
        model=args.model,
        batches=args.batches,
        seqlens=args.seqlen,
        nparts=args.np,
        output_dir=args.output_dir,
        max_tokens=args.max_tokens,
    )
    for case in manifest:
        env = os.environ.copy()
        env["MXFA_M1_NP"] = str(case["np"])
        env["MXFA_M1_CHUNK_LEN"] = str(
            max(16, (case["seqlen"] + case["np"] - 1) // case["np"])
        )
        if os.getenv("MXFLASHATTN_DRY_RUN") == "1":
            continue
        subprocess.run(case["command"], cwd=root, env=env, check=True)
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Wrote {len(manifest)} cases to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
