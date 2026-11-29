"""Build the native extension of the repository on a MetaX instance.

The MetaX fork of torch sets the CXX environment variable to the wrapper of
the cu-bridge when its cpp_extension module is imported, and that wrapper has
no --version, so the ABI check of the build fails before a single source file
is compiled.  Setting CXX from the shell does not help, because the fork
overwrites the variable when it is imported.  The sources of the extension are
plain host C++, so the wrapper is not needed: the variable is set again after
the import and the system compiler of the instance is used.

usage:
    python scripts/build_native_extension.py
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def host_compiler() -> str | None:
    """The system C++ compiler of the instance, if there is one."""
    for name in ("g++", "c++", "clang++"):
        found = shutil.which(name)
        if found and "cu-bridge" not in found:
            return found
    return None


def main() -> int:
    import torch.utils.cpp_extension as extension  # noqa: F401

    compiler = os.environ.get("MXFA_HOST_CXX") or host_compiler()
    if compiler:
        os.environ["CXX"] = compiler
        os.environ["CC"] = compiler.replace("g++", "gcc").replace("c++", "cc")
    print("compiler:", os.environ.get("CXX"))

    os.chdir(ROOT)
    sys.argv = ["setup.py", "build_ext", "--inplace"]
    source = (ROOT / "setup.py").read_text(encoding="utf-8")
    exec(compile(source, "setup.py", "exec"))  # noqa: S102
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
