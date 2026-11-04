#!/usr/bin/env python3
"""Repeat Rudy BitNet suite #223 core and preserve numeric evidence.

This verifies the bounded same-cache contention + post-handoff test repeatedly
against a REAL GGUF, not the generation/forward partitions. A PASS is never a
full suite-223 certificate; explicit output and exit code checks are required.

Example:
  python tools/ai/rml25_bitnet_concurrency_stress.py \
    --runner /path/to/rudy_test --fixture-dir /path/to/fixture \
    --runs 30 --receipt /path/to/audit.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

_CONCURRENT = re.compile(
    r"\[PASS\] BitNet same-cache stress: main=(\d+)/(\d+), "
    r"worker=(\d+)/(\d+), worker_conflict_rejections=(\d+); "
    r"both post-handoff resets succeeded"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--fixture-dir", type=Path, required=True,
                        help="directory with models/ggml-model-i2_s.gguf")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--timeout-sec", type=float, default=180.0)
    parser.add_argument("--receipt", type=Path, required=True)
    a = parser.parse_args()
    if a.runs < 1 or a.runs > 1000 or a.timeout_sec <= 0:
        parser.error("1 <= --runs <= 1000 and --timeout-sec > 0 required")
    exe = a.runner.resolve(strict=True)
    directory = a.fixture_dir.resolve(strict=True)
    model = directory / "models" / "ggml-model-i2_s.gguf"
    if not model.is_file():
        parser.error(f"required real BitNet I2_S GGUF missing: {model}")
    receipt = a.receipt.resolve()
    if receipt.exists():
        parser.error(f"refusing to overwrite existing receipt: {receipt}")
    receipt.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for key in ("RUDY_NATIVE_FORWARD_PART", "RUDY_BITNET_R5_PART",
                "RUDY_BITNET_R5_FAILURE_PART"):
        env.pop(key, None)
    env["RUDY_NATIVE_INFERENCE_PART"] = "core"
    results = []
    for i in range(1, a.runs + 1):
        start = time.perf_counter()
        try:
            proc = subprocess.run([str(exe), "223"], cwd=directory, env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  timeout=a.timeout_sec, check=False)
            code = proc.returncode
            output = (proc.stdout + proc.stderr).decode("utf-8", errors="replace")
        except subprocess.TimeoutExpired as exc:
            code = -999
            output = "TIMEOUT: " + str(exc)
        elapsed = time.perf_counter() - start
        match = _CONCURRENT.search(output)
        checks = {
            "numeric_exit_zero": code == 0,
            "native_concurrency_marker": bool(match),
            "suite_runner_footer": "ALL 1 TEST SUITES PASSED SUCCESSFULLY" in output,
            "no_skipped_tests": "[SKIP]" not in output,
            "core_only_partition": "Diagnostic partition complete: core" in output,
            "model_loaded": "Full 332-Tensor Schema Validation" in output,
        }
        main_success = worker_success = worker_rejected = None
        if match:
            main_success, main_total, worker_success, worker_total, worker_rejected = (
                int(x) for x in match.groups()
            )
            checks["bounded_200_attempts"] = (
                main_total == 200 and worker_total == 200
                and 0 <= main_success <= main_total
                and worker_success + worker_rejected == worker_total
            )
        passed = all(checks.values())
        results.append({
            "run": i, "exit_code": code, "duration_seconds": round(elapsed, 3),
            "passed": passed, "checks": checks,
            "main_in_race_success": main_success,
            "worker_in_race_success": worker_success,
            "worker_conflict_rejections": worker_rejected,
        })
        if not passed:
            failure = receipt.with_name(f"{receipt.stem}-run{i}-failed.log")
            failure.write_text(output, encoding="utf-8")
            break
    contention_observed = any(
        x["main_in_race_success"] is not None
        and (200 - x["main_in_race_success"] + x["worker_conflict_rejections"]) > 0
        for x in results
    )
    passed = len(results) == a.runs and all(x["passed"] for x in results)
    report = {
        "schema": "rudy.rml25.bitnet-kv-stress.v1",
        "scope": "core diagnostic partition only, not full BitNet 223",
        "runner": str(exe), "runner_sha256": sha256(exe),
        "fixture_model_sha256": sha256(model),
        "requested_runs": a.runs, "executed_runs": len(results),
        "passed_runs": sum(x["passed"] for x in results),
        "actual_collision_observed_across_runs": contention_observed,
        "status": "PASS" if passed and contention_observed else "FAIL_OR_INCONCLUSIVE",
        "results": results,
    }
    staging = receipt.with_name(receipt.name + ".tmp")
    if staging.exists():
        parser.error(f"temporary receipt already exists: {staging}")
    staging.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    staging.replace(receipt)
    print(json.dumps({
        "status": report["status"], "passed": report["passed_runs"],
        "executed": report["executed_runs"],
        "contention_observed": contention_observed, "receipt": str(receipt),
    }))
    return 0 if passed and contention_observed else 1


if __name__ == "__main__":
    sys.exit(main())
