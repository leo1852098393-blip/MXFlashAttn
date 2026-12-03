"""Compare a source distribution with the tracked tree.

`setuptools` collects the source distribution from the files on disk, not from
the Git index, so a file that sits in the working tree without being tracked
enters the package silently, and a tracked file that the manifest does not
name is left out of it.  Both directions are wrong for a release, and neither
is visible in the build log.

This script answers both questions:

* a file in the package that is not tracked is a file that nobody reviewed;
* a tracked file that is not in the package is a file the user of the package
  cannot get.

The build itself is done from a clean export of the tracked tree:

    git archive --format=tar HEAD | tar -x -C <dir>
    python -m build --sdist --outdir <dir>/dist <dir>

Nothing here uploads anything, and nothing here touches a remote.
"""

from __future__ import annotations

import argparse
import subprocess
import tarfile
from pathlib import Path

# The files that the build adds itself and that no tracked file corresponds to.
GENERATED = {
    "PKG-INFO",
    "setup.cfg",
    "mxflashattn.egg-info/PKG-INFO",
    "mxflashattn.egg-info/SOURCES.txt",
    "mxflashattn.egg-info/dependency_links.txt",
    "mxflashattn.egg-info/entry_points.txt",
    "mxflashattn.egg-info/requires.txt",
    "mxflashattn.egg-info/top_level.txt",
}

# A tracked file that the build leaves out on purpose.  Setuptools keeps the
# ignore file out of the source distribution, because a package should not
# carry the rules of the repository it was built from.
KNOWN_ABSENT = {".gitignore"}


def tracked_files(repo: Path) -> set[str]:
    result = subprocess.run(
        ["git", "-C", str(repo), "ls-files"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return {line.strip().replace("\\", "/") for line in result.stdout.splitlines() if line.strip()}


def packaged_files(tarball: Path) -> set[str]:
    with tarfile.open(tarball, "r:gz") as tar:
        members = tar.getmembers()
    if not members:
        return set()
    prefix = members[0].name.split("/")[0] + "/"
    files = set()
    for member in members:
        if not member.isfile() or not member.name.startswith(prefix):
            continue
        path = member.name[len(prefix):]
        if path in GENERATED:
            continue
        files.add(path)
    return files


def compare(repo: Path, tarball: Path) -> dict:
    tracked = tracked_files(repo)
    packaged = packaged_files(tarball)
    return {
        "tracked": len(tracked),
        "packaged": len(packaged),
        "only_tracked": sorted(tracked - packaged - KNOWN_ABSENT),
        "only_packaged": sorted(packaged - tracked),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("tarball", type=Path)
    args = parser.parse_args()

    result = compare(args.repo.resolve(), args.tarball.resolve())
    print("tracked: {0}  packaged: {1}".format(result["tracked"], result["packaged"]))
    print("only in the tracked tree ({0}):".format(len(result["only_tracked"])))
    for path in result["only_tracked"]:
        print("  -", path)
    print("only in the package ({0}):".format(len(result["only_packaged"])))
    for path in result["only_packaged"]:
        print("  +", path)

    # A file in the package that nobody tracked is the dangerous direction.
    raise SystemExit(1 if result["only_packaged"] else 0)


if __name__ == "__main__":
    main()
