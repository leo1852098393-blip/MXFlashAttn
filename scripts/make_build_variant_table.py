"""Clone a graph routing table with a different build artifact.

A routing table names, for every shape class, the build that serves it, and
the table of builds maps a name to the shared object and to the hash of that
object.  When a build is rebuilt - with a different bound, or with a different
geometry - the table of the campaign has to point at the new object, and the
hash has to be the hash of the new object, because the hash is what ties a
deployed file to the measurement that named it.

This script writes the new table out of the old one and changes nothing else:
the classes, their split counts, their coverage notes and their measured
numbers stay as they are.

usage:
    python make_build_variant_table.py IN.json OUT.json \\
        --build OLD:NEW:FILE.so:SHA256 [--build ...] [--note TEXT]
"""

from __future__ import annotations

import json
import pathlib
import sys


def parse_build(spec: str):
    parts = spec.split(":")
    if len(parts) != 4:
        raise SystemExit("a build is OLD:NEW:FILE.so:SHA256, got %r" % spec)
    old, new, file_name, sha256 = parts
    return old, new, file_name, sha256.strip().lower()


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 2:
        raise SystemExit(__doc__)
    in_path = pathlib.Path(argv[0])
    out_path = pathlib.Path(argv[1])
    builds = []
    note = None
    rest = argv[2:]
    index = 0
    while index < len(rest):
        item = rest[index]
        if item == "--build":
            builds.append(parse_build(rest[index + 1]))
            index += 2
        elif item == "--note":
            note = rest[index + 1]
            index += 2
        else:
            raise SystemExit("unknown argument %r" % item)

    payload = json.loads(in_path.read_text(encoding="utf-8"))
    table_builds = payload.get("builds")
    if not isinstance(table_builds, dict):
        raise SystemExit("the table has no builds")

    renamed = {}
    for old, new, file_name, sha256 in builds:
        if old not in table_builds:
            raise SystemExit("the table has no build %r" % old)
        table_builds[new] = {
            "file": file_name,
            "sha256": sha256,
            "recipe": None,
        }
        renamed[old] = new

    touched = 0
    for entry in payload.get("classes") or []:
        build = entry.get("build")
        if build in renamed:
            entry["build"] = renamed[build]
            touched += 1

    if note:
        payload["variant_note"] = note
    payload["variant_of"] = str(in_path)

    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    print("wrote %s" % out_path)
    for old, new, file_name, sha256 in builds:
        print("  build %s -> %s (%s)" % (old, new, file_name))
    print("  %d class(es) repointed" % touched)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
