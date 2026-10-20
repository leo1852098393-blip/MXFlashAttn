"""Fail-fast C500 environment probe before any paid benchmark is launched."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys


def probe_mx_smi() -> dict:
    executable = shutil.which("mx-smi")
    if executable is None:
        for candidate in ("/opt/mxdriver/bin/mx-smi", "/opt/maca/bin/mx-smi"):
            if Path(candidate).exists():
                executable = candidate
                break
    if executable is None:
        return {"available": False, "error": "mx-smi not found"}
    try:
        result = subprocess.run(
            [executable],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "error": str(exc)}
    output = result.stdout + result.stderr
    return {
        "available": result.returncode == 0,
        "returncode": result.returncode,
        "attached_c500": "MetaX C500" in output or "MXC500" in output,
        "summary": "\n".join(line.strip() for line in output.splitlines() if line.strip())[:2000],
    }


def probe_torch() -> dict:
    try:
        import torch
    except Exception as exc:
        return {"available": False, "error": f"torch import failed: {exc}"}
    try:
        available = bool(torch.cuda.is_available())
        count = int(torch.cuda.device_count())
        name = torch.cuda.get_device_name(0) if available and count else None
    except Exception as exc:
        return {
            "available": False,
            "torch": torch.__version__,
            "error": f"torch device probe failed: {exc}",
        }
    return {
        "available": available and count > 0,
        "torch": torch.__version__,
        "cuda_available": available,
        "device_count": count,
        "device_name": name,
    }


def main() -> int:
    result = {
        "python": sys.executable,
        "mx_smi": probe_mx_smi(),
        "torch": probe_torch(),
    }
    print(json.dumps(result, indent=2, ensure_ascii=True))
    if not result["torch"].get("available"):
        print(
            "C500_PREFLIGHT_FAIL: mx-smi may see the board, but PyTorch cannot use it.",
            file=sys.stderr,
        )
        return 2
    print("C500_PREFLIGHT_OK: PyTorch can use at least one accelerator.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
