from __future__ import annotations

import re
from pathlib import Path

import mxflashattn


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_package_version_matches_pyproject() -> None:
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'(?m)^version\s*=\s*"([^"]+)"\s*$', pyproject)
    assert match is not None
    assert mxflashattn.__version__ == match.group(1)
