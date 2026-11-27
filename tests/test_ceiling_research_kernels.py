"""Guards for the ceiling research kernels.

Two rules hold for this repository and neither of them is visible in the
release audit:

* the v9 source is the source of the champion binary that the dispatch
  profile is bound to.  It has to stay byte for byte the source that
  reproduced `47f532888dd538c7dbf067c8dcddb3053f0c9ce3e5f202a1ca55a62b6a1196a4`
  on the C500, so its digest is pinned here;
* every switch of the v16 research kernel is a diagnostic or a rejected
  experiment, and every one of them has to default to off, so that a build
  of the research file can never be mistaken for a release candidate.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

CSRC = Path(__file__).resolve().parents[1] / "csrc_native"

CHAMPION_SOURCE_SHA256 = (
    "47803c533b1256ccaf284782f119314ee337119af92c2eedd743d8f37a86ec0e"
)

# The switches of the v16 research kernel that must default to off.
RESEARCH_SWITCHES = (
    "MXFA_SMEM_PAD_BYTES",
    "MXFA_VFRAG_WIDE_PROBE",
    "MXFA_NO_QK_MMA",
    "MXFA_NO_PV_MMA",
    "MXFA_SWIZZLE",
)


def _source(name: str) -> str:
    return (CSRC / name).read_text(encoding="utf-8")


def test_champion_source_is_byte_identical() -> None:
    digest = hashlib.sha256((CSRC / "mma_decode_kernel_v9.cpp").read_bytes()).hexdigest()
    assert digest == CHAMPION_SOURCE_SHA256


def test_research_switches_default_to_off() -> None:
    text = _source("mma_decode_kernel_v16.cpp")
    for switch in RESEARCH_SWITCHES:
        pattern = rf"#ifndef {switch}\n#define {switch} 0\n#endif"
        assert re.search(pattern, text), f"{switch} does not default to 0"


def test_swizzle_keeps_the_four_half_groups_aligned() -> None:
    """The swizzle may only permute the bits above the two that a four-half
    group needs, otherwise the 8-byte K fragment read and the 16-byte staging
    store would leave their alignment."""
    text = _source("mma_decode_kernel_v16.cpp")
    assert "return col ^ (8 * (row & 15));" in text
    for row in range(16):
        for col in (0, 4, 8, 12, 64, 120):
            swizzled = col ^ (8 * (row & 15))
            assert swizzled % 8 == col % 8
            assert 0 <= swizzled < 128


def test_swizzled_layout_is_only_the_unpadded_stride() -> None:
    text = _source("mma_decode_kernel_v16.cpp")
    assert "#define MXFA_EFF_STRIDE(D) (D)" in text
    assert 'static_assert(STRIDE == D,' in text
