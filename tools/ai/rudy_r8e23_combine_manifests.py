#!/usr/bin/env python3
"""R8-E23 strict evidence combiner for independent Rudy suite-range manifests.

All 232 names must appear exactly once, all logs must attest PASS, and all
subprocesses must be from one identical first-party Rudy executable SHA256.
No cross-binary or partial PASS laundering.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

from rudy_r8e23_suite_runner import classify, sha256_file, suites_from_binary


def verify_manifest(data: dict, expected_sha: str, registry: list[str]) -> dict[str, dict]:
    if data.get("binary_sha256") != expected_sha:
        raise ValueError("binary SHA256 mismatch")
    if data.get("registered_suite_count") != len(registry):
        raise ValueError("registry suite count mismatch")
    if data.get("status") != "PASS":
        raise ValueError("incomplete suite-range manifest")
    selected = data.get("suite_names")
    results = data.get("results")
    if not isinstance(selected, list) or not isinstance(results, list):
        raise ValueError("missing selected-suite metadata")
    if len(selected) != len(results) or len(set(selected)) != len(selected):
        raise ValueError("suite count or uniqueness mismatch")
    if not set(selected).issubset(set(registry)):
        raise ValueError("manifest contains suite not in binary registry")
    verified = {}
    for name, result in zip(selected, results):
        if result.get("suite") != name or result.get("status") != "PASS":
            raise ValueError("suite result mismatched or incomplete")
        path = Path(result.get("log_file", ""))
        if not path.is_file():
            raise ValueError("missing PASS log: " + name)
        raw = path.read_text(encoding="utf-8", errors="replace")
        if classify(name, result.get("exit_code"),
                    result.get("timed_out", False), raw) != "PASS":
            raise ValueError("forged, stale or incomplete PASS log: " + name)
        verified[name] = {
            "exit_code": result["exit_code"],
            "log_file": str(path),
            "log_bytes": path.stat().st_size,
            "duration_seconds": result.get("duration_seconds"),
        }
    return verified


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--manifest", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve()
    if not binary.is_file():
        parser.error("binary missing")
    expected_sha = sha256_file(binary)
    names = suites_from_binary(binary, Path.cwd().resolve())
    collected = {}
    sources = []
    for path in args.manifest:
        data = json.loads(path.read_text(encoding="utf-8"))
        verified = verify_manifest(data, expected_sha, names)
        duplicate = set(verified) & set(collected)
        if duplicate:
            raise ValueError("duplicate suite evidence from multiple manifests: " +
                             ", ".join(sorted(duplicate)))
        collected.update(verified)
        sources.append({"path": str(path), "sha256": sha256_file(path),
                        "suite_count": len(verified)})
    missing = [name for name in names if name not in collected]
    result = {
        "status": "PASS" if not missing else "INCOMPLETE",
        "binary": str(binary),
        "binary_sha256": expected_sha,
        "registered_count": len(names),
        "verified_pass_count": len(collected),
        "missing_count": len(missing),
        "missing_suites": missing,
        "sources": sources,
        "verified_suites": [
            {"index": i + 1, "name": name, **collected[name]}
            for i, name in enumerate(names) if name in collected
        ],
        "qualification": (
            "Local first-party Rudy binary suite evidence only. Not target "
            "Instabox, independent model-quality or full production certification."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"RUDY E23 {result['status']} {len(collected)}/{len(names)} "
          f"sha256={expected_sha[:12]} missing={len(missing)}")
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())
