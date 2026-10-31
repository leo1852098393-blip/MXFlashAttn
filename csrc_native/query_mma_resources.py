"""Query runtime resource attributes for the frozen v1.6 W4 candidate."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import time
from pathlib import Path

import torch


FIELD_NAMES = (
    "attribute_status",
    "occupancy_status",
    "active_blocks_per_multiprocessor",
    "block_threads",
    "dynamic_shared_bytes",
    "binary_version",
    "const_bytes",
    "local_bytes",
    "max_dynamic_shared_bytes",
    "max_threads_per_block",
    "registers_per_thread",
    "preferred_shared_carveout",
    "ptx_version",
    "static_shared_bytes",
    "nwarp",
    "q_in_k_buffer",
    "stride_pad",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def query_library(path: Path, gq_values: list[int]) -> list[dict[str, int]]:
    library = ctypes.CDLL(str(path), mode=ctypes.RTLD_LOCAL)
    query = library.mxfa_query_mma_resources
    query.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_longlong),
        ctypes.c_size_t,
    ]
    query.restype = ctypes.c_int
    records = []
    for gq in gq_values:
        values = (ctypes.c_longlong * len(FIELD_NAMES))()
        result = int(query(gq, values, len(values)))
        record = {
            "gq": gq,
            "query_status": result,
            **{
                name: int(values[index])
                for index, name in enumerate(FIELD_NAMES)
            },
        }
        records.append(record)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--so", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gq", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--variant-label", default="")
    parser.add_argument("--compile-define", action="append", default=[])
    args = parser.parse_args()

    path = args.so.expanduser().resolve()
    if not path.is_file():
        parser.error(f"probe shared object does not exist: {path}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one visible C500")
    if "C500" not in torch.cuda.get_device_name(0):
        raise RuntimeError(f"expected C500, got {torch.cuda.get_device_name(0)}")

    properties = torch.cuda.get_device_properties(0)
    records = query_library(path, args.gq)
    payload = {
        "schema_version": 1,
        "kind": "mma_v16_runtime_resource_probe",
        "status": (
            "ok"
            if all(
                record["query_status"] == 0
                and record["attribute_status"] == 0
                and record["occupancy_status"] == 0
                for record in records
            )
            else "failed"
        ),
        "development_status": "development validation / not released",
        "device": {
            "name": torch.cuda.get_device_name(0),
            "total_memory": int(properties.total_memory),
            "multi_processor_count": int(properties.multi_processor_count),
            "major": int(properties.major),
            "minor": int(properties.minor),
        },
        "probe": {
            "path": str(path),
            "sha256": _sha256_file(path),
            "variant_label": args.variant_label,
            "compile_defines": list(args.compile_define),
        },
        "source": {
            "probe_cpp_sha256": _sha256_file(
                Path(__file__).with_name("mma_resource_probe.cpp")
            ),
            "kernel_sha256": _sha256_file(
                Path(__file__).with_name("mma_decode_kernel.cpp")
            ),
            "build_script_sha256": _sha256_file(
                Path(__file__).with_name(
                    "build_mma_v16_resource_probe.sh"
                )
            ),
            "query_script_sha256": _sha256_file(Path(__file__)),
        },
        "api_semantics": (
            "active_blocks_per_multiprocessor is the value returned by "
            "mcOccupancyMaxActiveBlocksPerMultiprocessor; this report does "
            "not rename that runtime concept to an undocumented C500 unit"
        ),
        "records": records,
        "created_unix": time.time(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if payload["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
