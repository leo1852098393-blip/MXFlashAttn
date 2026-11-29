"""The design of the end to end A/B, and the reason it exists.

The campaign ran the vendor first in every repeat, and the vendor was 3.5%
slower on its first run than on the two that followed it, while the table was
stable to 0.3%.  A design that always puts one arm in the first position
cannot tell a real difference from the position, so the harness rotates the
arms, and these tests pin that rotation: every arm has to sit in every
position exactly once, or the comparison is not worth anything.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import run_e2e_ab as ab  # noqa: E402


ARMS = [
    {"name": "vendor", "mode": "vendor", "profile": ""},
    {"name": "s32", "mode": "mma_graph", "profile": "/p/s32.json"},
    {"name": "s64", "mode": "mma_graph", "profile": "/p/s64.json"},
]


def test_an_arm_carries_its_name_its_mode_and_its_table():
    arm = ab.parse_arm("s64=mma_graph:/root/p/s64.json")
    assert arm["name"] == "s64"
    assert arm["mode"] == "mma_graph"
    assert arm["profile"] == "/root/p/s64.json"


def test_the_vendor_arm_has_no_table():
    arm = ab.parse_arm("vendor=vendor")
    assert arm["mode"] == "vendor"
    assert arm["profile"] == ""


def test_every_arm_sits_in_every_position_exactly_once():
    """The rotation is what makes the comparison mean anything."""
    order = ab.rotated_order(ARMS, 3)
    positions = {arm["name"]: [] for arm in ARMS}
    for repeat, sequence in enumerate(order):
        for position, arm in enumerate(sequence):
            positions[arm["name"]].append(position)
    for name, seen in positions.items():
        assert sorted(seen) == [0, 1, 2], "%s sat at %s" % (name, seen)


def test_the_rotation_uses_every_arm_in_every_repeat():
    order = ab.rotated_order(ARMS, 3)
    for sequence in order:
        assert len(sequence) == 3
        assert {arm["name"] for arm in sequence} == {"vendor", "s32", "s64"}


def test_a_fourth_repeat_starts_over():
    """More repeats than arms repeat the design instead of breaking it."""
    order = ab.rotated_order(ARMS, 4)
    assert [arm["name"] for arm in order[0]] == [arm["name"] for arm in order[3]]


def test_the_spread_of_an_arm_is_reported_next_to_the_gain():
    """A gain has to be read against the spread of the arm it is measured on.

    The vendor was 3.5% wide on three runs, so a gain of a percent against it
    is not a result; the harness has to publish the width of every arm so that
    this is visible.
    """
    spread = ab.describe([98.860, 102.368, 102.243])
    assert spread["n"] == 3
    assert spread["min"] == 98.860
    assert spread["max"] == 102.368
    assert spread["spread_pct"] > 3.0
    assert "stdev" in spread
