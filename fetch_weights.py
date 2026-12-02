"""Restore and verify model weights from a project GitHub release."""

import argparse
from fnmatch import fnmatchcase
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent


def matches_manifest(path, expected):
    if path.stat().st_size != expected["size"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as weights:
        while chunk := weights.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest() == expected["sha256"]


def check_existing(path, expected):
    if not path.exists():
        return False
    if not matches_manifest(path, expected):
        raise ValueError(f"Existing file differs from the release. Move it aside to restore {path}.")
    return True


def fetch_weight(path, expected, repository, release):
    destination = ROOT / path
    if check_existing(destination, expected):
        print(f"Verified {path}", flush=True)
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        download = Path(temporary) / destination.name
        subprocess.run(
            ["gh", "release", "download", release, "--repo", repository,
             "--pattern", path.replace("/", "__"), "--output", str(download)],
            check=True,
        )
        if not matches_manifest(download, expected):
            raise ValueError(f"Release download failed checksum verification for {path}.")
        if not check_existing(destination, expected):
            download.replace(destination)
    print(f"Restored {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="Repository-relative checkpoint paths or quoted glob patterns.")
    parser.add_argument("--all", action="store_true", help="Restore every weight in the selected manifest.")
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "weights_manifest.json",
        help="Release manifest path (defaults to the original model-weights manifest).",
    )
    args = parser.parse_args()
    if args.all == bool(args.paths):
        parser.error("Pass checkpoint paths or --all.")

    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        parser.error(f"Could not read release manifest {args.manifest}: {error}")
    weights = manifest["weights"]
    selected = set(weights) if args.all else set()
    for pattern in args.paths:
        pattern = pattern.replace("\\", "/").removeprefix("./")
        matches = {path for path in weights if fnmatchcase(path, pattern)}
        if not matches:
            parser.error(f"No released weights match {pattern!r}.")
        selected.update(matches)

    try:
        for path in sorted(selected):
            fetch_weight(path, weights[path], manifest["repository"], manifest["release"])
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Could not restore weights: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
