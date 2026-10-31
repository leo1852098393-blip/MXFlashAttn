from __future__ import annotations

import importlib.util
from pathlib import Path


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "csrc_native"
    / "query_mma_resources.py"
)
SPEC = importlib.util.spec_from_file_location(
    "query_mma_resources",
    MODULE_PATH,
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_runtime_resource_field_contract_is_stable():
    assert MODULE.FIELD_NAMES == (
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
