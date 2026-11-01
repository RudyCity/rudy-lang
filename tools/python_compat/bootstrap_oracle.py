#!/usr/bin/env python3
"""Fetch an isolated, checksum-pinned official CPython 3.15.2 Windows oracle.

Opt-in only. Never modifies PATH, registry, site-packages or system Python.
"""
from __future__ import annotations
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile

URL = "https://www.python.org/ftp/python/3.15.2/python-3.15.2-embed-amd64.zip"
EXPECTED_SHA256 = "d012f3aa29cf07436dae8aea1fec0fd195c2612a0b059b1f915ae0afb9ad1f62"

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--download", action="store_true", help="Allow official network fetch")
    p.add_argument("--root", type=Path,
                   default=Path(tempfile.gettempdir()) / "rudy-cpython3152-oracle")
    ns = p.parse_args()
    if os.name != "nt":
        p.error("Pinned Windows AMD64 embeddable distribution; use an official Linux build on Linux")
    dest = ns.root.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / "python-3.15.2-embed-amd64.zip"
    if not archive.exists():
        if not ns.download:
            p.error("Archive absent. Explicit --download required")
        with urllib.request.urlopen(URL, timeout=60) as stream, archive.open("wb") as output:
            shutil.copyfileobj(stream, output)
    actual = sha256(archive)
    if actual != EXPECTED_SHA256:
        raise RuntimeError(f"Official SHA256 mismatch: {actual} != {EXPECTED_SHA256}")
    target = dest / "embedded"
    python = target / "python.exe"
    if not python.exists():
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            z.extractall(target)
    output = subprocess.check_output([str(python), "--version"], text=True, timeout=10).strip()
    if "3.15.2" not in output:
        raise RuntimeError("Oracle unexpectedly has wrong version: " + output)
    print("ORACLE=" + str(python))
    print("VERSION=" + output)
    print("ZIP_SHA256=" + actual)

if __name__ == "__main__":
    main()
