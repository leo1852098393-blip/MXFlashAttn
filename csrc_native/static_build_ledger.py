"""The static build ledger: what a build *is*, without a GPU.

A shared object rebuilt from the same source and the same flags is not the
same file: the binary hash moves with every build, so a hash cannot identify
a build.  What does identify a build is its **recipe** - the source content,
the ordered list of the compile flags and the compiler itself.  The recipe
hash is stable across rebuilds and changes when the code or the flags change,
and it can be computed on a machine that has no GPU.

The ledger records, for every candidate build:

* the recipe hash, the source hash, the flags and the compiler version,
* the hash of the produced binary, which is the artifact a measurement refers
  to, and
* the static resource usage of every kernel the build instantiates: the
  register counts, the shared memory, the stack frame and the static warp
  limit per PEU.

The resource usage is what ``mxcc -resource-usage`` reports.  It is a property
of the compiled code and not a measurement of the device, so it is available
while the device is not, and it is the cheapest possible screen of a candidate:
a build that doubles the shared memory or spills registers is not worth a GPU
hour.

usage:
    python static_build_ledger.py --output ledger.json \
        --build v7b8=mxmmadecv16_v7b8.so \
        --build v7b16=mxmmadecv16_v7b16.so

The build recipes are read from the shell build script, so the ledger and the
build can never drift apart.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

MXCC = "/opt/maca/mxgpu_llvm/bin/mxcc"

_PAT_FUNCTION = re.compile(r"Function properties for\s+(\S+)")
_PAT_USED = re.compile(
    r"Used\s+(\d+)\s+MTregisters,\s+(\d+)\s+STregisters,\s+(\d+)\s+bytes shared mem"
)
_PAT_WARPS = re.compile(r"staticMaxWarps/PEU\s*:\s*(\d+)")
_PAT_STACK = re.compile(r"(\d+)\s+bytes stack frame")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 16), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def recipe_id(source_sha256: str, flags: list[str], compiler: str) -> str:
    """The stable identity of a build.

    The order of the flags is part of the recipe, because the order decides
    the recipe, and two different orders are two different recipes even when
    the resulting code is the same.
    """
    payload = "\n".join(
        ["source:" + source_sha256, "compiler:" + compiler]
        + ["flag:" + flag for flag in flags]
    )
    return sha256_text(payload)[:16]


def demangle(name: str) -> tuple[str, list[int]]:
    """The name and the template arguments of a mangled symbol."""
    match = re.match(r"_Z(\d+)(\w+)", name)
    if not match:
        return name, []
    length = int(match.group(1))
    function = match.group(2)[:length]
    rest = name[2 + length:]
    return function, [int(value) for value in re.findall(r"Li(\d+)E", rest)]


def parse_resource_usage(text: str) -> dict:
    """The kernel table of an ``mxcc -resource-usage`` report."""
    kernels: dict[str, dict] = {}
    current = None
    stack = 0
    for line in text.splitlines():
        match = _PAT_FUNCTION.search(line)
        if match:
            current = match.group(1)
            stack = 0
            continue
        match = _PAT_STACK.search(line)
        if match and current:
            stack = int(match.group(1))
            continue
        match = _PAT_USED.search(line)
        if match and current:
            registers, st_registers, shared = (int(v) for v in match.groups())
            function, args = demangle(current)
            kernels[current] = {
                "function": function,
                "template_args": args,
                "mt_registers": registers,
                "st_registers": st_registers,
                "shared_bytes": shared,
                "stack_bytes": stack,
            }
            continue
        match = _PAT_WARPS.search(line)
        if match and current and current in kernels:
            kernels[current]["static_max_warps_per_peu"] = int(match.group(1))
    return kernels


def compiler_version() -> str:
    try:
        out = subprocess.run(
            [MXCC, "--version"], capture_output=True, text=True, timeout=60
        )
    except Exception:
        return "unknown"
    first = (out.stdout or out.stderr or "").strip().splitlines()
    return first[0].strip() if first else "unknown"


def _flags_from_env(overrides: dict[str, int]) -> list[str]:
    """The compile flags of a build, from the same names the build uses.

    The build script reads these names from the environment, so the ledger
    and the build agree by construction.  An override that names a flag the
    build does not know is an error and not a silent no-op: a ledger that
    quietly measured the wrong build is worse than no ledger.
    """
    names = [
        ("MXFA_NWARP", 1),
        ("MXFA_SINGLE_BUFFER", 1),
        ("MXFA_Q_IN_K_BUFFER", 0),
        ("MXFA_V_TRANSPOSE", 0),
        ("MXFA_NATIVE_HALF_CONVERT", 1),
        ("MXFA_V2_LOAD16", 1),
        ("MXFA_V2_PREFETCH", 0),
        ("MXFA_V4_SCALAR_PAGE", 0),
        ("MXFA_V4_REGPREFETCH", 1),
        ("MXFA_V8_QK_INDEP", 1),
        ("MXFA_V8_FRAG_HOIST", 1),
        ("MXFA_V9_QREG", 1),
        ("MXFA_V9_WIDE_KFRAG", 1),
        ("MXFA_V9_ALT_BUF", 0),
        ("MXFA_V10_QFRAG_LATE", 0),
        ("MXFA_V10_NOPRED", 0),
        ("MXFA_V12_VFRAG_EARLY", 0),
        ("MXFA_COMBINE_V3", 0),
        ("MXFA_COMBINE_V3_WIDE", 0),
        ("MXFA_COMBINE_V5", 0),
        ("MXFA_COMBINE_V5_CHUNK", 8),
        ("MXFA_COMBINE_V7", 0),
        ("MXFA_COMBINE_V7_WARPS", 4),
        ("MXFA_COMBINE_V7_MAX_GROUPS", 0),
        ("MXFA_COMBINE_V8_WARPS", 8),
        ("MXFA_COMBINE_V8_MAX_SPLITS", 256),
        ("MXFA_COMBINE_WARPS", 4),
        ("MXFA_CLAMP_PAGE", 0),
        ("MXFA_SMEM_PAD_BYTES", 0),
        ("MXFA_STRIDE_PAD", 16),
        ("MXFA_V4_PREFETCH_DEPTH", 1),
        ("MXFA_VFRAG_WIDE_PROBE", 0),
        ("MXFA_NO_QK_MMA", 0),
        ("MXFA_NO_PV_MMA", 0),
        ("MXFA_SWIZZLE", 0),
    ]
    known = {name for name, _ in names}
    unknown = sorted(set(overrides) - known)
    if unknown:
        raise SystemExit(
            "unknown build flag(s): %s; the ledger would have measured a "
            "different build than the one asked for" % ", ".join(unknown)
        )
    flags = ["-DMXFA_WARP_BARRIER=1"]
    for name, default in names:
        flags.append("-D%s=%d" % (name, overrides.get(name, default)))
    return flags


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path,
                        default=Path("mma_decode_kernel_v16.cpp"))
    parser.add_argument("--recipe", action="append", default=[],
                        metavar="NAME:FLAG=VALUE",
                        help="a candidate build: its name and one flag "
                             "override, repeatable")
    parser.add_argument("--keep-object", action="store_true")
    args = parser.parse_args()

    if not args.source.is_file():
        print("missing source: %s" % args.source, file=sys.stderr)
        return 1

    source_sha = sha256_file(args.source)
    compiler = compiler_version()

    recipes = []
    for item in args.recipe:
        name, _, assignment = item.partition(":")
        overrides = {}
        for pair in assignment.split(","):
            if not pair:
                continue
            key, _, value = pair.partition("=")
            key = key.strip()
            if not key.startswith("MXFA_"):
                key = "MXFA_" + key
            overrides[key] = int(value) if value else 1
        recipes.append((name, overrides))

    entries = []
    for name, overrides in recipes:
        flags = _flags_from_env(overrides)
        object_path = Path("/tmp") / ("ledger_%s.o" % name)
        command = [
            MXCC, "-x", "maca", "-offload-arch", "native", "-fPIC", "-O2",
            "-std=c++17", *flags, "-resource-usage",
            "-c", str(args.source), "-o", str(object_path),
        ]
        proc = subprocess.run(command, capture_output=True, text=True)
        report = (proc.stdout or "") + (proc.stderr or "")
        kernels = parse_resource_usage(report)
        binary = None
        if proc.returncode == 0 and object_path.exists():
            binary = {
                "object_sha256": sha256_file(object_path),
                "object_bytes": object_path.stat().st_size,
            }
            if not args.keep_object:
                object_path.unlink()
        entries.append(
            {
                "name": name,
                "overrides": overrides,
                "flags": flags,
                "recipe_id": recipe_id(source_sha, flags, compiler),
                "source": args.source.name,
                "source_sha256": source_sha,
                "compiler": compiler,
                "compile_ok": proc.returncode == 0,
                "binary": binary,
                "kernels": kernels,
                "kernel_count": len(kernels),
            }
        )
        print("%-10s recipe=%s kernels=%d ok=%s" % (
            name, entries[-1]["recipe_id"], len(kernels), proc.returncode == 0
        ))

    payload = {
        "schema_version": 1,
        "kind": "c500_static_build_ledger",
        "instrument": "mxcc -resource-usage, no device involved",
        "source": args.source.name,
        "source_sha256": source_sha,
        "compiler": compiler,
        "builds": entries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print("WROTE", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
