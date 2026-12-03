"""Audit the public maintenance trail of this project.

The seed plan asks for a project that keeps being maintained.  That claim is
not visible from inside the working copy: it is visible on the three public
surfaces of the project - the GitHub repository, the GitLink mirror, and the
PyPI index.  This script reads those three surfaces and writes what they say.

It only reads.  It never pushes, never tags, never uploads.  The release
remains a decision of the project owner.

usage:
  python scripts/audit_public_maintenance.py --output docs/results/<file>.json
"""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path

GITHUB_REPO = "leo1852098393-blip/MXFlashAttn"
GITLINK_REPO = "Leo77/MXFlashAttn"
PYPI_PACKAGE = "mxflashattn"

USER_AGENT = "mxflashattn-maintenance-audit"
TIMEOUT_SECONDS = 30


def fetch(url: str) -> bytes:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/vnd.github+json",
        },
    )
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        return response.read()


def fetch_json(url: str) -> object:
    return json.loads(fetch(url).decode("utf-8"))


def audit_github() -> dict:
    base = "https://api.github.com/repos/" + GITHUB_REPO
    result: dict = {"repository": "https://github.com/" + GITHUB_REPO}

    try:
        repo = fetch_json(base)
    except (urllib.error.URLError, OSError, ValueError) as error:
        result["reachable"] = False
        result["error"] = str(error)
        return result

    result["reachable"] = True
    result["license"] = (repo.get("license") or {}).get("spdx_id")
    result["created_at"] = repo.get("created_at")
    result["pushed_at"] = repo.get("pushed_at")
    result["updated_at"] = repo.get("updated_at")
    result["default_branch"] = repo.get("default_branch")
    result["stars"] = repo.get("stargazers_count")
    result["forks"] = repo.get("forks_count")
    result["open_issues"] = repo.get("open_issues_count")

    try:
        tags = fetch_json(base + "/tags")
        result["tags"] = [tag.get("name") for tag in tags]
        result["tag_count"] = len(tags)
    except (urllib.error.URLError, OSError, ValueError) as error:
        result["tags"] = []
        result["tag_count"] = 0
        result["tags_error"] = str(error)

    try:
        releases = fetch_json(base + "/releases")
        result["releases"] = [
            {
                "tag": release.get("tag_name"),
                "published_at": release.get("published_at"),
            }
            for release in releases
        ]
    except (urllib.error.URLError, OSError, ValueError) as error:
        result["releases"] = []
        result["releases_error"] = str(error)

    try:
        commits = fetch_json(base + "/commits?per_page=100")
        result["recent_commit_count"] = len(commits)
        if commits:
            result["newest_commit_date"] = commits[0]["commit"]["author"]["date"]
            result["newest_commit_subject"] = commits[0]["commit"]["message"].splitlines()[0]
            result["oldest_commit_date"] = commits[-1]["commit"]["author"]["date"]
    except (urllib.error.URLError, OSError, ValueError) as error:
        result["recent_commit_count"] = 0
        result["commits_error"] = str(error)

    return result


def audit_gitlink() -> dict:
    """The GitLink mirror is required by the plan after selection.

    GitLink has no public API that this script can rely on, so the mirror is
    checked the way a visitor sees it: the project page is fetched and the
    facts that the page states are recorded.  A failure to read the page is
    recorded as such and is not turned into a claim about the mirror.
    """

    url = "https://gitlink.org.cn/" + GITLINK_REPO
    result: dict = {"repository": url}

    try:
        page = fetch(url).decode("utf-8", errors="replace")
    except (urllib.error.URLError, OSError) as error:
        result["reachable"] = False
        result["error"] = str(error)
        return result

    result["reachable"] = True
    result["has_readme"] = "README" in page
    result["has_license"] = "Apache-2.0" in page

    # The page embeds its state as JSON.  These fields are read from it when
    # they are present; when they are not, the key stays absent.
    for key in ("commits_count", "tags_count", "branches_count"):
        marker = '"' + key + '":'
        index = page.find(marker)
        if index < 0:
            continue
        tail = page[index + len(marker):]
        digits = ""
        for character in tail:
            if character.isdigit():
                digits += character
            else:
                break
        if digits:
            result[key] = int(digits)

    index = page.find('"last_commit"')
    if index >= 0:
        tail = page[index:index + 4000]
        sha_at = tail.find('"sha":"')
        if sha_at >= 0:
            sha = tail[sha_at + 7:]
            result["last_commit_sha"] = sha[:40]
        date_at = tail.find('"date":"')
        if date_at >= 0:
            date = tail[date_at + 8:]
            result["last_commit_date"] = date[:19]

    return result


def audit_pypi() -> dict:
    url = "https://pypi.org/pypi/" + PYPI_PACKAGE + "/json"
    result: dict = {"project": "https://pypi.org/project/" + PYPI_PACKAGE + "/"}

    try:
        payload = fetch_json(url)
    except (urllib.error.URLError, OSError, ValueError) as error:
        result["reachable"] = False
        result["error"] = str(error)
        return result

    result["reachable"] = True
    result["latest_version"] = (payload.get("info") or {}).get("version")

    releases = []
    for version, files in (payload.get("releases") or {}).items():
        if not files:
            continue
        uploads = sorted(
            file.get("upload_time_iso_8601") or file.get("upload_time") or ""
            for file in files
        )
        releases.append({"version": version, "first_upload": uploads[0] if uploads else None})
    releases.sort(key=lambda item: item["version"])
    result["versions"] = [item["version"] for item in releases]
    result["release_dates"] = {
        item["version"]: item["first_upload"] for item in releases
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="docs/results/public_maintenance_audit.json",
        help="where to write the audit",
    )
    arguments = parser.parse_args()

    payload = {
        "kind": "mxflashattn_public_maintenance_audit",
        "read_only": True,
        "publishes_nothing": True,
        "github": audit_github(),
        "gitlink": audit_gitlink(),
        "pypi": audit_pypi(),
    }

    output = Path(arguments.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print("written: %s" % output)


if __name__ == "__main__":
    main()
