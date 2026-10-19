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
    bench = root / "csrc_native" / "bench_e2e.py"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for batch in args.batches:
        for seqlen in args.seqlen:
            for nparts in args.np:
                for path in ("v7", "m1"):
                    stem = f"{path}_b{batch}_s{seqlen}_np{nparts}"
                    output = args.output_dir / f"{stem}.json"
                    env = os.environ.copy()
                    env["MXFA_M1_NP"] = str(nparts)
                    env["MXFA_M1_CHUNK_LEN"] = str(max(16, (seqlen + nparts - 1) // nparts))
                    prompt_repeats = max(1, seqlen // 12)
                    command = [
                        sys.executable, str(bench), "--path", path,
                        "--model", args.model, "--batches", str(batch),
                        "--max-tokens", str(args.max_tokens),
                        "--prompt-repeats", str(prompt_repeats),
                        "--max-model-len", str(max(2048, seqlen + 128)),
                        "--output", str(output),
                    ]
                    manifest.append({
                        "stem": stem, "path": path, "batch": batch,
                        "seqlen": seqlen, "np": nparts,
                        "output": str(output), "command": command,
                    })
                    if os.getenv("MXFLASHATTN_DRY_RUN") == "1":
                        continue
                    subprocess.run(command, cwd=root, env=env, check=True)
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Wrote {len(manifest)} cases to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
