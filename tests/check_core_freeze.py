#!/usr/bin/env python3
"""Verify frozen runtime source files against a history-independent manifest."""

import argparse
import hashlib
import json
import os
import subprocess
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MANIFEST_PATH = os.path.join(ROOT_DIR, "tests", "core_freeze_manifest.json")
CORE_PATHS = ("include/harmony", "src")


def _core_files():
    result = subprocess.run(
        [
            "git",
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "-z",
            "--",
            *CORE_PATHS,
        ],
        cwd=ROOT_DIR,
        capture_output=True,
    )
    if result.returncode:
        detail = result.stderr.decode(errors="replace").strip()
        print(f"ERROR: Cannot enumerate runtime core files: {detail}", file=sys.stderr)
        return None
    return sorted({os.fsdecode(path) for path in result.stdout.split(b"\0") if path})


def _file_hash(path):
    full_path = os.path.join(ROOT_DIR, path)
    if os.path.islink(full_path):
        content = b"symlink\0" + os.fsencode(os.readlink(full_path))
    else:
        with open(full_path, "rb") as handle:
            content = b"file\0" + handle.read().replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def _actual_files(paths):
    files = {}
    missing = []
    for path in paths:
        if not os.path.lexists(os.path.join(ROOT_DIR, path)):
            missing.append(path)
            continue
        files[path] = _file_hash(path)
    return files, missing


def _write_manifest(files):
    manifest = {"schema_version": 1, "files": files}
    with open(MANIFEST_PATH, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write-baseline",
        action="store_true",
        help="refresh the manifest from the current runtime files",
    )
    args = parser.parse_args()

    paths = _core_files()
    if paths is None:
        return 1
    actual, missing_from_disk = _actual_files(paths)
    if missing_from_disk and not args.write_baseline:
        print("ERROR: Runtime core files are missing:", file=sys.stderr)
        for path in missing_from_disk:
            print(f"  {path}", file=sys.stderr)
        return 1

    if args.write_baseline:
        _write_manifest(actual)
        print(
            "UPDATED: Runtime core content manifest at "
            f"{os.path.relpath(MANIFEST_PATH, ROOT_DIR)} ({len(actual)} files)."
        )
        return 0

    try:
        with open(MANIFEST_PATH, encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: Cannot read runtime core manifest {MANIFEST_PATH}: {exc}", file=sys.stderr)
        return 1

    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != 1
        or not isinstance(manifest.get("files"), dict)
        or not all(
            isinstance(path, str) and isinstance(digest, str)
            for path, digest in manifest["files"].items()
        )
    ):
        print(f"ERROR: Invalid runtime core manifest format: {MANIFEST_PATH}", file=sys.stderr)
        return 1

    expected = manifest["files"]
    missing = sorted(expected.keys() - actual.keys())
    added = sorted(actual.keys() - expected.keys())
    changed = sorted(
        path for path in expected.keys() & actual.keys() if expected[path] != actual[path]
    )
    if missing or added or changed:
        print("ERROR: Frozen runtime core differs from tests/core_freeze_manifest.json.", file=sys.stderr)
        for path in changed:
            print(f"  changed: {path}", file=sys.stderr)
        for path in missing:
            print(f"  missing: {path}", file=sys.stderr)
        for path in added:
            print(f"  added: {path}", file=sys.stderr)
        return 1

    print(f"PASS: Runtime core matches the content manifest ({len(actual)} files).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
