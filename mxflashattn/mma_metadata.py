"""Shared metadata inference for C500 MMA research builds."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


_NWARP_RE = re.compile(r"(?:^|[_-])w([1-9][0-9]*)(?:[^.]*)\.so$", re.IGNORECASE)


def _positive_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def infer_mma_metadata(
    name: str | Path,
    *,
    nwarp: Any = None,
    variant: Any = None,
) -> dict[str, str]:
    """Infer stable runtime identity from a shared-object name.

    Research builds are deliberately kept as separate files.  The filename is
    therefore part of the identity, while ``mma_variant`` captures the
    coarse warp-count compatibility used by the runtime guard.
    """

    so_name = Path(str(name)).name
    explicit_nwarp = _positive_int(nwarp)
    explicit_variant = str(variant).strip() if variant is not None else ""

    match = _NWARP_RE.search(so_name)
    inferred_nwarp = int(match.group(1)) if match else None
    if inferred_nwarp is None and so_name in {
        "mxmmadec.so",
        "mxmmadec_base.so",
        "mxmmadec_generic.so",
        "mxmmadec_static.so",
        "mxmmadec_c2.so",
        "mxmmadec_vt.so",
    }:
        # These are all NWARP=2 research/default builds in the current tree.
        inferred_nwarp = 2

    resolved_nwarp = explicit_nwarp or inferred_nwarp
    resolved_variant = explicit_variant
    if not resolved_variant and resolved_nwarp is not None:
        resolved_variant = f"nwarp{resolved_nwarp}"
    if not resolved_variant:
        resolved_variant = "unknown"

    metadata = {
        "mma_so": so_name,
        "mma_variant": resolved_variant,
    }
    if resolved_nwarp is not None:
        metadata["mma_nwarp"] = str(resolved_nwarp)
    return metadata
