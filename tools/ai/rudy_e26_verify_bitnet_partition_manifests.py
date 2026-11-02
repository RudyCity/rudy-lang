#!/usr/bin/env python3
"""Validate E26 BitNet 9-shard diagnostic evidence without mislabeling suite #223.

All records are explicit, real GGUF, same experimental flags and executable.
This does *not* certify one uninterrupted #223 run or a clean-tree build.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

EXPECTED = {
    "core", "forward_single", "forward_hamlet", "forward_indonesian",
    "r5_greedy", "r5_text", "r5_tiny", "r5_detok", "r5_abort",
}

def fail(reason: str) -> None:
    raise ValueError(reason)

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, choices=[2,4], default=4)
    args = parser.parse_args()
    observed = {}
    source_files = []
    identity = None
    duration = 0.0
    for source in args.inputs:
        source = source.resolve(strict=True)
        record = json.loads(source.read_text(encoding="utf-8"))
        if record.get("is_unpartitioned_suite_223_pass") is not False:
            fail(f"Invalid full-suite claim: {source}")
        if record.get("experimental_parallel_workers") != args.workers:
            fail(f"Parallel worker mismatch: {source}")
        if not record.get("experimental_fullblock"):
            fail(f"Fullblock experiment not enabled: {source}")
        settings = (
            record.get("executed_binary"),
            record.get("fixture"),
            record.get("fixture_size_bytes"),
            record.get("revision",{}).get("head"),
        )
        if identity is None:
            identity = settings
        elif identity != settings:
            fail(f"Mismatched build, model fixture or revision: {source}")
        selection = record.get("selected_partitions",[])
        runs = record.get("runs",[])
        if len(selection) != len(runs):
            fail(f"Missing or extra partition in {source}")
        for item in runs:
            part = item.get("partition")
            if part not in EXPECTED or part in observed or part not in selection:
                fail(f"Duplicate, unexpected or unselected partition: {part}")
            if (
                item.get("status") != "PASS" or item.get("returncode") != 0 or
                item.get("timed_out") is not False or
                item.get("unique_success_marker") is not True or
                item.get("runner_success_footer") is not True or
                item.get("fixture_skip_found") is not False
            ):
                fail(f"Incomplete test evidence for: {part}")
            log = Path(item["log"])
            if not log.is_file():
                fail(f"Missing log: {log}")
            content = log.read_bytes()
            if b"[SKIP]" in content or b"PASSED testNativeInferenceSuite" not in content:
                fail(f"Unexpected skip or missing PASS in log: {log}")
            duration += float(item["elapsed_seconds"])
            observed[part] = {
                **item, "sha256_log": hashlib.sha256(content).hexdigest(),
            }
        source_files.append(str(source))

    if set(observed) != EXPECTED:
        fail(f"Missing partitions: {sorted(EXPECTED-set(observed))}")
    result = {
        "status": "ALL_NINE_DIAGNOSTIC_PARTITIONS_PASS",
        "is_unpartitioned_suite_223_pass": False,
        "is_clean_tree_ci_certification": False,
        "provenance": "E26 nine independently executed real-GGUF diagnostic partitions",
        "experimental_parallel_workers": args.workers,
        "experimental_fullblock": True,
        "executed_binary": identity[0],
        "model_fixture": identity[1],
        "fixture_size_bytes": identity[2],
        "git_head": identity[3],
        "elapsed_seconds_sum": round(duration,3),
        "partitions": [observed[k] for k in sorted(EXPECTED)],
        "source_manifests": source_files,
    }
    dest = args.output.resolve()
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({
        "status":result["status"],
        "count":len(observed),
        "elapsed_seconds_sum":result["elapsed_seconds_sum"],
        "is_unpartitioned_suite_223_pass":False,
        "output":str(dest)
    }))
    return 0

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, OSError) as exc:
        print("E26 EVIDENCE VALIDATION FAILED:",exc,file=sys.stderr)
        raise SystemExit(1)
