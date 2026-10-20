"""Fail-fast C500 environment probe before any paid benchmark is launched."""
from __future__ import annotations

import json
import ctypes
import os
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


def probe_maca_runtime() -> dict:
    """Call the vendor runtime directly so a torch failure is diagnosable."""
    candidates = (
        os.getenv("MACA_RUNTIME_LIB"),
        "/opt/maca/lib/libmcruntime.so",
        "/opt/maca-3.5.3/lib/libmcruntime.so",
    )
    library = next((path for path in candidates if path and Path(path).exists()), None)
    if library is None:
        return {"available": False, "error": "libmcruntime.so not found"}
    try:
        runtime = ctypes.CDLL(library)
        count = ctypes.c_int(-1)
        get_count = runtime.mcGetDeviceCount
        get_count.argtypes = [ctypes.POINTER(ctypes.c_int)]
        get_count.restype = ctypes.c_int
        code = int(get_count(ctypes.byref(count)))
        error = None
        try:
            get_error = runtime.mcGetErrorString
            get_error.argtypes = [ctypes.c_int]
            get_error.restype = ctypes.c_char_p
            raw = get_error(code)
            error = raw.decode("utf-8", errors="replace") if raw else None
        except (AttributeError, OSError):
            pass
        return {
            "available": code == 0 and count.value > 0,
            "library": library,
            "error_code": code,
            "error_string": error,
            "device_count": count.value,
        }
    except (OSError, AttributeError) as exc:
        return {"available": False, "library": library, "error": str(exc)}


def main() -> int:
    result = {
        "python": sys.executable,
        "mx_smi": probe_mx_smi(),
        "maca_runtime": probe_maca_runtime(),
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
