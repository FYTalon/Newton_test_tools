#!/usr/bin/env python3
"""Download or verify the third-party packages in dependencies.tsv."""

import argparse
import csv
import hashlib
import shutil
import sys
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(row, directory, check_only):
    path = directory / row["filename"]
    expected = row["sha256"]
    if path.is_file() and digest(path) == expected:
        return f"OK  {path.name}"
    if check_only:
        raise ValueError(f"Missing file or incorrect SHA-256: {path.name}")
    for attempt in range(3):
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
            candidate = Path(stream.name)
        try:
            with urlopen(row["url"], timeout=90) as response, candidate.open("wb") as output:
                shutil.copyfileobj(response, output, length=1024 * 1024)
            if digest(candidate) != expected:
                raise ValueError(f"Incorrect SHA-256: {path.name}")
            candidate.chmod(0o644)
            candidate.replace(path)
            return f"OK  {path.name}"
        except (OSError, HTTPException, ValueError) as error:
            if attempt == 2:
                raise ValueError(f"{path.name}: {error}") from error
            time.sleep(2 ** attempt)
        finally:
            candidate.unlink(missing_ok=True)


def pack(rows, directory, output):
    root = Path(__file__).resolve().parent
    package = "linux-cuda-build-env"
    entries = [(root / name, name) for name in ("README.md", "dependencies.tsv", "download.py", "install.sh", "portable.py")]
    entries.extend((directory / row["filename"], "downloads/" + row["filename"]) for row in rows)
    if output.resolve() in {p.resolve() for p, _ in entries}:
        raise ValueError("Choose an archive path separate from its inputs.")
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        with tarfile.open(temp, "w", format=tarfile.PAX_FORMAT) as archive:
            for path, name in entries:
                info = tarfile.TarInfo(f"{package}/{name}")
                info.size = path.stat().st_size
                info.mode = 0o755 if name in ("download.py", "install.sh", "portable.py") else 0o644
                with path.open("rb") as source:
                    archive.addfile(info, source)
        checksum = digest(temp)
        temp.chmod(0o644)
        temp.replace(output)
        print(f"SHA-256  {checksum}  {output}")
    finally:
        temp.unlink(missing_ok=True)


def main():
    if sys.version_info < (3, 11):
        sys.exit("Python 3.11 or later is required for downloading and verification.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Package download directory")
    parser.add_argument("--check-only", action="store_true", help="Verify local packages offline")
    parser.add_argument("--pack", type=Path, metavar="FILE.tar", help="Package the verified inputs and offline installer")
    args = parser.parse_args()
    if not args.check_only:
        args.directory.mkdir(parents=True, exist_ok=True)
    with Path(__file__).with_name("dependencies.tsv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(fetch, row, args.directory, args.check_only) for row in rows]
        for future in futures:
            print(future.result(), flush=True)
    print(f"Verified {len(rows)} files.")
    if args.pack:
        pack(rows, args.directory, args.pack)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        sys.exit(str(error))
