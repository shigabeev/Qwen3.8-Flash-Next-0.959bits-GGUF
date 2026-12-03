#!/usr/bin/env python3
"""Verify all files recorded in a Flash-Next recovery release manifest."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verification_entries(manifest, scope):
    files = []
    if scope in {"all", "checkpoint"}:
        files.extend(manifest["checkpoint"]["files"])
    if scope in {"all", "reports"}:
        files.extend(manifest["reports"])
    if not files:
        raise ValueError(f"No files are recorded for scope {scope}")
    seen = set()
    for item in files:
        name = item["path"]
        path = PurePosixPath(name)
        if (not path.parts or path.is_absolute() or ".." in path.parts or "\\" in name
                or name != path.as_posix() or name in seen):
            raise ValueError(f"Invalid or duplicate manifest path {name!r}")
        expected_bytes = item["bytes"]
        expected_hash = item["sha256"]
        if not isinstance(expected_bytes, int) or isinstance(expected_bytes, bool) or expected_bytes <= 0:
            raise ValueError(f"Invalid size for {name}")
        if not isinstance(expected_hash, str) or re.fullmatch(r"[0-9a-f]{64}", expected_hash) is None:
            raise ValueError(f"Invalid SHA-256 for {name}")
        seen.add(name)
        yield path, expected_bytes, expected_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path,
                        help="local directory with release files, defaulting to the manifest directory")
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("release-manifest.json"),
                        help="path to the published release manifest")
    parser.add_argument("--scope", choices=("all", "checkpoint", "reports"), default="all")
    args = parser.parse_args()
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        entries = list(verification_entries(manifest, args.scope))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Invalid release manifest: {exc}", file=sys.stderr)
        return 2

    root = args.root if args.root is not None else args.manifest.parent
    failed = 0
    for name, expected_bytes, expected_hash in entries:
        file = root.joinpath(*name.parts)
        try:
            actual_bytes = file.stat().st_size
            if actual_bytes != expected_bytes:
                raise ValueError(f"expected {expected_bytes:,} bytes, got {actual_bytes:,}")
            actual_hash = sha256(file)
            if actual_hash != expected_hash:
                raise ValueError(f"SHA-256 mismatch, got {actual_hash}")
        except (OSError, ValueError) as exc:
            failed += 1
            print(f"{name}: FAILED ({exc})", file=sys.stderr, flush=True)
        else:
            print(f"{name}: OK", flush=True)
    print(f"Verified {len(entries) - failed}/{len(entries)} files.", flush=True)
    return int(failed != 0)


if __name__ == "__main__":
    sys.exit(main())
