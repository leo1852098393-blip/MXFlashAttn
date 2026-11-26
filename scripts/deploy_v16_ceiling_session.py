#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Upload the ceiling-probe session payload to a C500 instance.

Uploads three things and nothing else:

* the repository tree, without ``.git``, caches or previous artifacts;
* the frozen shared objects, into ``repo/csrc_native/``;
* the frozen manifests, into ``repo/artifacts/v16_ceiling_20261126/``.

After the upload it re-reads the remote digests of the shared objects and
refuses to continue if any of them does not match the frozen identity.
"""
from __future__ import annotations

import argparse
import os
import posixpath
import sys
import time
from pathlib import Path

import paramiko


def _creds() -> dict[str, str]:
    """Build the credential kwargs from the environment.

    The secret is never stored in this file.  The release audit scans the
    repository for credential patterns, and a literal default here would fail
    that audit and would leak the secret into every copy of the repository.
    """
    secret = os.environ.get("MXFA_C500_PASSWORD", "").strip()
    if not secret:
        raise SystemExit(
            "MXFA_C500_PASSWORD is not set. Export the instance password "
            "before running this script; it is never stored in the repository."
        )
    return {"password": secret}

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".idea",
             ".vscode", "node_modules", ".workbuddy"}
SKIP_SUFFIX = {".pyc", ".pyo", ".tar.gz", ".zip", ".mp4", ".so.orig"}

FROZEN = {
    "mxmmadec_w3sbwbnh.so":
        "6af2d6fb9cfd3e39a8b15162e7ad6e949037edeb05601e39d7c2909af395b736",
    "mxmmadec_w4sbwbnh.so":
        "09434a00da1d2f7e42d595055a2c01f9b7548a2849cbd43129f5be0b941c47fa",
    "mxmmadec_w2sbwbnh.so":
        "c88999528d652332f9019e00a7db809a3605bb797179b56633fd0331181c4968",
}


def mkdirs(sftp, path: str) -> None:
    parts = path.strip("/").split("/")
    current = ""
    for part in parts:
        current = "%s/%s" % (current, part)
        try:
            sftp.stat(current)
        except IOError:
            try:
                sftp.mkdir(current)
            except IOError:
                pass


def upload_tree(sftp, local: Path, remote: str, skip_artifacts: bool = True) -> int:
    count = 0
    for item in sorted(local.rglob("*")):
        rel = item.relative_to(local)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if item.suffix in SKIP_SUFFIX:
            continue
        if skip_artifacts and rel.parts and rel.parts[0] == "artifacts":
            # artifacts are handled separately and deliberately
            if not (rel.parts[1:2] and rel.parts[1] == "v16_ceiling_20261126"
                    and rel.suffix == ".json"):
                continue
        if item.is_dir():
            mkdirs(sftp, posixpath.join(remote, rel.as_posix()))
            continue
        target = posixpath.join(remote, rel.as_posix())
        mkdirs(sftp, posixpath.dirname(target))
        sftp.put(str(item), target)
        count += 1
    return count


def connect(host: str, port: int, user: str) -> paramiko.SSHClient:
    """Open a session, retrying the transient handshake failures.

    The instance closes the connection when too many authentication attempts
    are made in a row.  Offering the local SSH keys first counts as extra
    attempts, so the key and agent lookups are switched off and only the
    password is offered.
    """
    last: Exception | None = None
    for attempt in range(1, 6):
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            client.connect(host, port=port, username=user,
                           **_creds(), timeout=30, banner_timeout=30,
                           auth_timeout=30, look_for_keys=False,
                           allow_agent=False)
            return client
        except Exception as error:  # noqa: BLE001 - retried below
            last = error
            try:
                client.close()
            except Exception:
                pass
            if attempt < 5:
                print("  connect attempt %d failed (%s), retrying ..."
                      % (attempt, type(error).__name__))
                time.sleep(5 * attempt)
    raise SystemExit("cannot connect to %s@%s:%s: %s" % (user, host, port, last))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=32222)
    parser.add_argument("--user", required=True)
    parser.add_argument("--repo", type=Path, required=True,
                        help="local repository root of the development tree")
    parser.add_argument("--remote-dir", default="/root/mxfa_ceiling_20261126")
    args = parser.parse_args()

    repo = args.repo.resolve()
    remote_root = args.remote_dir
    remote_repo = posixpath.join(remote_root, "repo")

    print("connecting to %s@%s:%s ..." % (args.user, args.host, args.port))
    client = connect(args.host, args.port, args.user)
    sftp = client.open_sftp()

    print("creating remote directories ...")
    mkdirs(sftp, remote_repo)
    mkdirs(sftp, posixpath.join(remote_repo, "csrc_native"))
    mkdirs(sftp, posixpath.join(remote_repo, "artifacts", "v16_ceiling_20261126"))
    # The session driver reads the manifests from $WORKDIR/artifacts/, not from
    # inside the repository tree.  Both locations are needed: the driver looks
    # them up under the work directory, while the sweep writes its results
    # beside them there.
    mkdirs(sftp, posixpath.join(remote_root, "artifacts", "v16_ceiling_20261126"))

    print("uploading repository tree ...")
    uploaded = upload_tree(sftp, repo, remote_repo)
    print("  %d files" % uploaded)

    binaries_dir = repo / "artifacts" / "v16_phase1_20261101" / "binaries"
    wanted = ["mxmmadec_w3sbwbnh.so", "mxmmadec_w4sbwbnh.so",
              "mxmmadec_w2sbwbnh.so"]
    print("uploading frozen shared objects ...")
    for name in wanted:
        src = binaries_dir / name
        if not src.is_file():
            print("  MISSING LOCAL %s" % src)
            client.close()
            return 2
        dst = posixpath.join(remote_repo, "csrc_native", name)
        sftp.put(str(src), dst)
        print("  %s" % name)

    manifests_dir = repo / "artifacts" / "v16_ceiling_20261126"
    print("uploading frozen manifests ...")
    for src in sorted(manifests_dir.glob("*_manifest.json")):
        for dst in (
            posixpath.join(remote_root, "artifacts", "v16_ceiling_20261126",
                           src.name),
            posixpath.join(remote_repo, "artifacts", "v16_ceiling_20261126",
                           src.name),
        ):
            sftp.put(str(src), dst)
        print("  %s" % src.name)

    print("verifying the manifests reached the driver location ...")
    cmd = "ls -1 %s/artifacts/v16_ceiling_20261126/*_manifest.json 2>/dev/null | wc -l" % remote_root
    _, out, err = client.exec_command(cmd, timeout=120)
    count = out.read().decode("utf-8", "replace").strip()
    print("  %s manifests present where the driver looks for them" % count)
    if count != str(len(list(manifests_dir.glob("*_manifest.json")))):
        print("\nUPLOAD REJECTED: the driver would not find the manifests")
        client.close()
        return 4

    print("verifying remote digests of the frozen shared objects ...")
    cmd = "cd %s/csrc_native && sha256sum %s" % (
        remote_repo, " ".join(wanted))
    _, out, err = client.exec_command(cmd, timeout=120)
    text = out.read().decode("utf-8", "replace")
    error = err.read().decode("utf-8", "replace")
    print(text.strip() or error.strip())

    client.close()

    got = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2:
            got[parts[1]] = parts[0]

    bad = 0
    for name, expected in FROZEN.items():
        actual = got.get(name)
        if actual != expected:
            print("  MISMATCH %s got=%s want=%s" % (name, actual, expected))
            bad += 1
        else:
            print("  MATCH    %s" % name)
    if bad:
        print("\nUPLOAD REJECTED: frozen identity broken")
        return 3
    print("\nUPLOAD OK - frozen identities intact on the instance")
    print("next: bash %s/scripts/run_v16_ceiling_session.sh" % remote_repo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
