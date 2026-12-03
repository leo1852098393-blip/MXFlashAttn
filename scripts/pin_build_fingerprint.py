"""Pin the fingerprint of a deployed build into a routing table.

A routing table names the shared object that was measured, and the runtime
compares the hash of the file it is about to load with the hash the table
carries.  A rebuilt file has a different hash even when its source is
identical, so a deployment that compiles the kernel itself has to declare its
own artifact before the table routes to it.  Until it does, the adapter
refuses the class and the request goes to the vendor, which is the designed
safe behaviour and not a crash.

This script writes the hash of a file into the build record of a table.  It
refuses to replace a hash that is already there and different unless the
caller says so explicitly, because that step unbinds a measured artifact from
the measurement behind the table, and a deployment takes it on purpose.

    python scripts/pin_build_fingerprint.py \\
        --table docs/results/graph_profile_v1_6_0.json \\
        --build v21 --so csrc_native/mxmmadecv21_swz.so --force

`--force` is the step of a deployment:  the table of the campaign pins the
artifact it measured, and the artifact of a deployment is a rebuild of the
same source with a different hash.  Both hashes are printed, and what changes
is the binding of the table, not the decision inside it.

Nothing here touches a device, a remote, or a published tree.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    """The hash of a file, read in blocks so that a large object is fine."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_table(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit(f"{path}: the routing table is not a JSON object")
    return payload


def build_entry(payload: dict, build: str) -> dict:
    """The record of one build of a table, as a mutable dict.

    A build is either a file name or a record with the file name and the
    fingerprint of the artifact that was measured.  The record has to survive
    the load as a record, or the fingerprint is lost.
    """
    builds = payload.get("builds")
    if not isinstance(builds, dict) or build not in builds:
        known = ", ".join(sorted(builds)) if isinstance(builds, dict) else "none"
        raise SystemExit(
            f"the table does not name the build {build!r}; it names: {known}"
        )
    entry = builds[build]
    if isinstance(entry, str):
        return {"file": entry}
    if not isinstance(entry, dict):
        raise SystemExit(
            f"the build {build!r} of the table is neither a file name nor a record"
        )
    return dict(entry)


def pin(table_path: Path, build: str, so_path: Path, *, force: bool = False) -> dict:
    """Write the hash of the deployed artifact into the table."""
    payload = read_table(table_path)
    entry = build_entry(payload, build)
    if not so_path.is_file():
        raise SystemExit(f"{so_path}: the shared object does not exist")
    digest = sha256_file(so_path)
    previous = str(entry.get("sha256") or "").strip().lower()
    if previous and previous != digest and not force:
        raise SystemExit(
            "the table pins {0} to {1} and the file hashes to {2}; "
            "pass --force to declare the artifact that is deployed".format(
                build, previous, digest
            )
        )
    entry["file"] = so_path.name
    entry["sha256"] = digest
    payload["builds"][build] = entry
    table_path.write_text(
        json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    return {
        "build": build,
        "file": entry["file"],
        "sha256": digest,
        "previous_sha256": previous or None,
        "changed": previous != digest,
    }


def check(table_path: Path, build: str, so_path: Path) -> dict:
    """Compare the artifact on disk with the hash the table carries."""
    payload = read_table(table_path)
    entry = build_entry(payload, build)
    expected = str(entry.get("sha256") or "").strip().lower()
    actual = sha256_file(so_path) if so_path.is_file() else None
    return {
        "build": build,
        "file": entry.get("file"),
        "expected_sha256": expected or None,
        "actual_sha256": actual,
        "match": bool(expected) and expected == actual,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True,
                        help="the routing table to write into")
    parser.add_argument("--build", required=True,
                        help="the name of the build inside the table")
    parser.add_argument("--so", type=Path, required=True,
                        help="the shared object that is deployed")
    parser.add_argument("--force", action="store_true",
                        help="replace a hash that is already there and different; "
                             "this is the step of a deployment, which deploys "
                             "a rebuilt artifact")
    parser.add_argument("--check", action="store_true",
                        help="only compare the file with the table, write nothing")
    args = parser.parse_args()

    if args.check:
        result = check(args.table, args.build, args.so)
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result["match"] else 1)

    result = pin(args.table, args.build, args.so, force=args.force)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
