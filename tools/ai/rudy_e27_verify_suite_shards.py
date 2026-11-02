#!/usr/bin/env python3
"""Verify Rudy's 232 registered test suites from exactly three E27 shards.

Does not claim a clean-tree build, single monolithic run, production readiness
or isolated 4-vCPU/8-GiB deployment benchmarks.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

RANGES = ((1, 222), (223, 223), (224, 232))

def verify(inputs: list[Path]) -> dict:
    suites = 0
    duration = 0.0
    records = []
    for file, (start, end) in zip(inputs, RANGES):
        data = json.loads(file.resolve(strict=True).read_text(encoding="utf-8"))
        expected = end - start + 1
        if (data.get("requested_range") != [str(start), str(end)] or
                data.get("status") != "PASS" or
                data.get("exit_code") != 0 or
                data.get("timed_out") is not False or
                data.get("executed_suite_count") != expected or
                data.get("passed_suite_count") != expected or
                data.get("failed_suite_names") or
                "PASSED SUCCESSFULLY" not in (data.get("final_summary") or "")):
            raise ValueError(f"Failed or incomplete suite shard {start}-{end}: {file}")
        log_file = Path(data["log_path"]).resolve(strict=True)
        body = log_file.read_bytes()
        match = re.search(rb"Overall Result\s*:\s*ALL (\d+) TEST SUITES PASSED SUCCESSFULLY",body)
        if not match or int(match.group(1)) != expected:
            raise ValueError(f"Invalid raw log footer for {start}-{end}")
        if b"<<< [1/" not in body or b">>> [1/" not in body:
            raise ValueError(f"Missing test runner markers for {start}-{end}")
        if start == 223:
            if b"[SKIP]" in body:
                raise ValueError("Suite 223 skipped real GGUF test")
            required = [
                b"BitNet 30-Layer Forward & Prompt Prefill Parity",
                b"R5 P1-G2 truncation defense",
                b"R5 P1-G3 detokenizer feed failure",
                b"R5 P1-G4 transactional callback abort",
                b"Native Inference Runtime Suite: ALL ASSERTIONS PASSED",
            ]
            for marker in required:
                if marker not in body:
                    raise ValueError(f"Suite 223 missing required assertion evidence: {marker!r}")
        suites += expected
        duration += float(data["elapsed_seconds"])
        records.append({
            "suite_range": [start,end],
            "count": expected,
            "seconds": data["elapsed_seconds"],
            "log": str(log_file),
            "log_sha256": hashlib.sha256(body).hexdigest(),
            "raw_runner_footer_verified": True
        })
    if suites != 232:
        raise ValueError(f"Expected exactly 232 suites, got {suites}")
    return {
        "status":"ALL_232_SUITES_PASS_IN_THREE_PROCESSES",
        "passed":232,
        "failed":0,
        "processes":3,
        "is_monolithic_232_suite_execution":False,
        "is_clean_tree_ci_certification":False,
        "is_4vcpu_8gib_production_certification":False,
        "test_mode_observed_in_invocation": "experimental winpool 4; fullblock 1; helper CPU budget 4",
        "note":"flags are recorded from invoking commands, not embedded in suite runner JSON",
        "sum_elapsed_seconds":round(duration,3),
        "shards":records,
    }

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards",nargs=3,required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    a=parser.parse_args()
    result=verify(a.shards)
    output=a.output.resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({
        "status":result["status"],
        "passed":result["passed"],
        "sum_elapsed_seconds":result["sum_elapsed_seconds"],
        "output":str(output)
    }))
    return 0

if __name__ == "__main__":
    try: raise SystemExit(main())
    except (OSError,KeyError,ValueError) as err:
        print(f"E27 verification failed: {err}",file=sys.stderr)
        raise SystemExit(1)
