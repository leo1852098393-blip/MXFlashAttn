#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fetch the v1.6 ceiling-probe evidence from a C500 instance and verify it.

The remote session writes ``mxfa_ceiling_<date>.tar.gz`` plus a
``SHA256SUMS`` manifest next to it.  This script downloads both, extracts the
archive into a local evidence directory and re-verifies every file against
the remote manifest.  A mismatch is reported and the exit code is non-zero;
nothing is silently accepted.

    python fetch_v16_ceiling_session.py --host HOST --port PORT --user USER
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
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


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_sums(text: str) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        digest, name = parts
        entries[name.strip().lstrip("./")] = digest.strip()
    return entries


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
    parser.add_argument("--remote-dir", default="/root/mxfa_ceiling_20261126")
    parser.add_argument("--local-dir", type=Path, required=True)
    parser.add_argument("--keep-archive", action="store_true")
    args = parser.parse_args()

    args.local_dir.mkdir(parents=True, exist_ok=True)

    print("connecting to %s@%s:%s ..." % (args.user, args.host, args.port))
    client = connect(args.host, args.port, args.user)

    sftp = client.open_sftp()
    remote_files = []
    try:
        for attr in sftp.listdir_attr(args.remote_dir):
            if attr.filename.startswith("mxfa_ceiling_") and attr.filename.endswith(".tar.gz"):
                remote_files.append((attr.filename, attr.st_size))
    except IOError as exc:
        print("cannot list %s: %s" % (args.remote_dir, exc))
        client.close()
        return 2

    # The checksum manifest is written next to the session logs, not next to
    # the archive, so it has to be picked up from there.
    sums_name = "SHA256SUMS"
    for candidate_dir in ("%s/logs" % args.remote_dir, args.remote_dir):
        try:
            sftp.stat("%s/%s" % (candidate_dir, sums_name))
        except IOError:
            continue
        remote_files.append((sums_name, 0))
        sums_remote_dir = candidate_dir
        break
    else:
        sums_remote_dir = None

    if not remote_files:
        print("no archive or SHA256SUMS found in %s" % args.remote_dir)
        client.close()
        return 2

    print("remote artifacts:")
    for name, size in remote_files:
        print("  %-46s %d bytes" % (name, size))

    local_archive = None
    for name, _ in remote_files:
        if name == sums_name:
            remote_path = "%s/%s" % (sums_remote_dir, name)
        else:
            remote_path = "%s/%s" % (args.remote_dir, name)
        local_path = args.local_dir / name
        print("downloading %s ..." % name)
        sftp.get(remote_path, str(local_path))
        if name.endswith(".tar.gz"):
            local_archive = local_path

    if local_archive is None:
        print("no tar.gz among the downloads")
        client.close()
        return 2

    print("extracting ...")
    with tarfile.open(local_archive, "r:gz") as tar:
        members = tar.getnames()
        tar.extractall(path=str(args.local_dir))
    print("  %d members" % len(members))

    client.close()

    sums_path = args.local_dir / "SHA256SUMS"
    if not sums_path.is_file():
        print("SHA256SUMS not found locally")
        return 2

    entries = parse_sums(sums_path.read_text(encoding="utf-8", errors="replace"))
    checked = 0
    missing: list[str] = []
    mismatch: list[tuple[str, str, str]] = []
    for name, digest in entries.items():
        candidate = args.local_dir / name
        if not candidate.is_file():
            missing.append(name)
            continue
        got = sha256_of(candidate)
        checked += 1
        if got != digest:
            mismatch.append((name, digest, got))

    print()
    print("=" * 70)
    print("remote manifest entries : %d" % len(entries))
    print("verified on this machine: %d" % checked)
    print("missing                 : %d" % len(missing))
    print("digest mismatch         : %d" % len(mismatch))
    print("=" * 70)
    for name in missing[:20]:
        print("  MISSING   %s" % name)
    for name, want, got in mismatch[:20]:
        print("  MISMATCH  %s\n    want %s\n    got  %s" % (name, want, got))

    if not args.keep_archive:
        try:
            local_archive.unlink()
            print("\narchive removed (use --keep-archive to retain)")
        except OSError:
            pass

    if missing or mismatch:
        print("\nRESULT: FAILED - evidence is not complete or not intact")
        return 3
    print("\nRESULT: OK - every file in the remote manifest verified locally")
    return 0


if __name__ == "__main__":
    sys.exit(main())
