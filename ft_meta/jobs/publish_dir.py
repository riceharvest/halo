#!/usr/bin/env python3
"""Publish one directory twice: to the run bucket's mount, and to a private Hub repo.

Why twice. Night 3 lost four of nine `copy to /outputs` artefacts on this bucket: the copy succeeded
inside the container and the files never reached the bucket, with no correlation to size, depth or file
count. A Hub upload is a normal API call that returns a commit, so it does not depend on that mount.
The job scripts call this module for every artefact they produce.

Usage:
    python ft_meta/jobs/publish_dir.py SRC BUCKET_DST|- REPO_ID REPO_TYPE PATH_IN_REPO LABEL [--ignore PATTERN]

`BUCKET_DST` of `-` skips the mount copy (a preflight), and `PATH_IN_REPO` of `""` publishes at the repo
root. The listing that verifies the upload is recursive, because a non-recursive one reports a directory
as a missing file.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

from huggingface_hub import HfApi


def publish(
    src: Path,
    bucket_dst: Path | None,
    repo_id: str,
    repo_type: str,
    path_in_repo: str,
    label: str,
    ignore_patterns: Sequence[str] = (),
) -> dict[str, object]:
    """Copy to the mount, upload to the repo, and report both with the commit the Hub returned."""
    files = sorted(path for path in src.rglob("*") if path.is_file())
    if not files:
        raise SystemExit(f"[{label}] {src} holds no file to publish")
    report: dict[str, object] = {"label": label, "src": str(src), "files": len(files)}

    if bucket_dst is not None:
        for path in files:
            target = bucket_dst / path.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        on_disk = sum(1 for path in files if (bucket_dst / path.relative_to(src)).exists())
        report["bucket"] = {"path": str(bucket_dst), "files_on_disk": on_disk}
        print(f"[{label}] bucket {bucket_dst}: {on_disk}/{len(files)} files", flush=True)  # noqa: T201 - job log

    api = HfApi()
    commit = api.upload_folder(
        folder_path=str(src),
        repo_id=repo_id,
        repo_type=repo_type,
        path_in_repo=path_in_repo,
        ignore_patterns=list(ignore_patterns) or None,
        commit_message=f"{label}: {len(files)} files from {src.name}",
    )
    listed = {
        entry.rfilename
        for entry in api.list_repo_tree(repo_id, repo_type=repo_type, recursive=True)
        if hasattr(entry, "rfilename")
    }
    report["hub"] = {"repo": repo_id, "repo_type": repo_type, "commit": commit.oid, "files_on_repo": len(listed)}
    print(f"[{label}] hub {repo_id} commit={commit.oid} files_on_repo={len(listed)}", flush=True)  # noqa: T201
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("src", type=Path)
    parser.add_argument("bucket_dst", type=str, help="a directory under the mount, or - to skip")
    parser.add_argument("repo_id")
    parser.add_argument("repo_type", choices=("model", "dataset"))
    parser.add_argument("path_in_repo", type=str, help='a subfolder, or "" for the repo root')
    parser.add_argument("label")
    parser.add_argument("--ignore", action="append", default=[], help="a glob to leave out, repeatable")
    args = parser.parse_args(argv)
    publish(
        args.src,
        None if args.bucket_dst == "-" else Path(args.bucket_dst),
        args.repo_id,
        args.repo_type,
        args.path_in_repo,
        args.label,
        args.ignore,
    )
    return 0


__all__ = ["main", "publish"]


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
