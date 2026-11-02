#!/usr/bin/env python3
"""Run Rudy's BitNet #223 E25 diagnostic partitions with strict provenance.

A PASS here is not one unpartitioned testNativeInferenceSuite PASS. The
default no-env suite is intentionally unchanged; each diagnostic partition
exits before later stages, and this script reports that distinction.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time

# Name -> (environment overrides, unique success marker)
PARTS = {
    "core": (
        {"RUDY_NATIVE_INFERENCE_PART": "core"},
        "[R8-E25] Diagnostic partition complete: core",
    ),
    "forward_single": (
        {"RUDY_NATIVE_INFERENCE_PART": "forward",
         "RUDY_NATIVE_FORWARD_PART": "single"},
        "[R8-E25] PASS forward subset=single",
    ),
    "forward_hamlet": (
        {"RUDY_NATIVE_INFERENCE_PART": "forward",
         "RUDY_NATIVE_FORWARD_PART": "hamlet"},
        "[R8-E25] PASS forward subset=hamlet",
    ),
    "forward_indonesian": (
        {"RUDY_NATIVE_INFERENCE_PART": "forward",
         "RUDY_NATIVE_FORWARD_PART": "indonesian"},
        "[R8-E25] PASS forward subset=indonesian",
    ),
    "r5_greedy": (
        {"RUDY_NATIVE_INFERENCE_PART": "generation",
         "RUDY_BITNET_R5_PART": "greedy"},
        "[R8-E25] PASS R5 subset=greedy",
    ),
    "r5_text": (
        {"RUDY_NATIVE_INFERENCE_PART": "generation",
         "RUDY_BITNET_R5_PART": "text"},
        "[R8-E25] PASS R5 subset=text+quota",
    ),
    "r5_tiny": (
        {"RUDY_NATIVE_INFERENCE_PART": "generation",
         "RUDY_BITNET_R5_PART": "failures",
         "RUDY_BITNET_R5_FAILURE_PART": "tiny"},
        "[R8-E25] PASS R5 failure subset=tiny",
    ),
    "r5_detok": (
        {"RUDY_NATIVE_INFERENCE_PART": "generation",
         "RUDY_BITNET_R5_PART": "failures",
         "RUDY_BITNET_R5_FAILURE_PART": "detok"},
        "[R8-E25] PASS R5 failure subset=detok",
    ),
    "r5_abort": (
        {"RUDY_NATIVE_INFERENCE_PART": "generation",
         "RUDY_BITNET_R5_PART": "failures",
         "RUDY_BITNET_R5_FAILURE_PART": "abort"},
        "[R8-E25] PASS R5 subset=failures/rollback/overflow",
    ),
}

SUCCESS_FOOTER = re.compile(
    r"Overall Result\s*:\s*ALL 1 TEST SUITES PASSED SUCCESSFULLY"
)
SKIP_MARKERS = re.compile(r"\[SKIP\]")

def git_info(root: Path) -> dict:
    out = {}
    for key, command in (
        ("head", ["git", "rev-parse", "HEAD"]),
        ("dirty_files", ["git", "status", "--porcelain"]),
    ):
        try:
            proc = subprocess.run(command, cwd=root, text=True,
                                  capture_output=True, timeout=15, check=True)
            out[key] = proc.stdout.strip() if key == "head" else len(proc.stdout.splitlines())
        except (subprocess.SubprocessError, OSError):
            out[key] = None
    return out

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", required=True, type=Path)
    p.add_argument("--root", default=Path.cwd(), type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--only", nargs="+", choices=list(PARTS))
    p.add_argument("--max-seconds", type=int, default=300)
    p.add_argument("--experimental-fullblock", action="store_true",
                   help="Opt into RUDY_BITNET_EXPERIMENTAL_FULLBLOCK_F32=1")
    p.add_argument("--experimental-parallel-workers", type=int,
                   choices=[0, 2, 4], default=0,
                   help="Opt into Windows BitNet I2_S F32 threadpool (2 or 4)")
    p.add_argument("--parallel-cpu-budget", type=int,
                   choices=[0, 1, 2, 3, 4], default=0,
                   help="E27 process-wide helper CPU budget (0 = host default)")
    args = p.parse_args()
    if not 15 <= args.max_seconds <= 1800:
        p.error("--max-seconds must be 15..1800")
    root = args.root.resolve()
    exe = args.exe.resolve()
    if not exe.is_file():
        p.error("rudy_test executable not found")
    fixture = root / "models" / "ggml-model-i2_s.gguf"
    if not fixture.is_file() or fixture.stat().st_size == 0:
        p.error("Real BitNet I2_S GGUF fixture not found; refusing SKIP")
    selected = list(dict.fromkeys(args.only or PARTS))
    if not selected:
        p.error("No partitions requested")

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "purpose": "E25 independently bounded BitNet suite #223 diagnostics",
        "is_unpartitioned_suite_223_pass": False,
        "executed_from_dirty_workspace": None,
        "executed_binary": str(exe),
        "fixture": str(fixture),
        "fixture_size_bytes": fixture.stat().st_size,
        "revision": git_info(root),
        "selected_partitions": selected,
        "complete_partition_manifest": len(selected) == len(PARTS),
        "experimental_fullblock": args.experimental_fullblock,
        "experimental_parallel_workers": args.experimental_parallel_workers,
        "parallel_cpu_budget": args.parallel_cpu_budget,
        "max_seconds_each": args.max_seconds,
        "runs": [],
    }
    report["executed_from_dirty_workspace"] = bool(
        report["revision"].get("dirty_files")
    )
    for name in selected:
        overrides, marker = PARTS[name]
        env = os.environ.copy()
        for key in ("RUDY_NATIVE_INFERENCE_PART",
                    "RUDY_NATIVE_FORWARD_PART", "RUDY_BITNET_R5_PART",
                    "RUDY_BITNET_R5_FAILURE_PART",
                    "RUDY_BITNET_EXPERIMENTAL_FULLBLOCK_F32",
                    "RUDY_BITNET_EXPERIMENTAL_PARALLEL_F32",
                    "RUDY_BITNET_PARALLEL_CPU_BUDGET"):
            env.pop(key, None)
        env.update(overrides)
        if args.experimental_fullblock:
            env["RUDY_BITNET_EXPERIMENTAL_FULLBLOCK_F32"] = "1"
        if args.experimental_parallel_workers:
            env["RUDY_BITNET_EXPERIMENTAL_PARALLEL_F32"] = str(args.experimental_parallel_workers)
        if args.parallel_cpu_budget:
            env["RUDY_BITNET_PARALLEL_CPU_BUDGET"] = str(args.parallel_cpu_budget)
        cmd = [str(exe), "testNativeInferenceSuite"]
        started = time.monotonic()
        timed_out = False
        rc = None
        try:
            result = subprocess.run(
                cmd, cwd=root, env=env, capture_output=True, text=True,
                encoding="utf-8", errors="replace",
                timeout=args.max_seconds,
            )
            rc = result.returncode
            stdout = result.stdout + result.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            def decode(data):
                return data.decode("utf-8", errors="replace") if isinstance(data, bytes) else (data or "")
            stdout = decode(exc.stdout) + decode(exc.stderr)

        elapsed = round(time.monotonic() - started, 3)
        log_file = output.with_name(output.stem + "." + name + ".log")
        log_file.write_text(stdout, encoding="utf-8")
        complete = (
            not timed_out and rc == 0 and
            marker in stdout and
            SUCCESS_FOOTER.search(stdout) is not None and
            SKIP_MARKERS.search(stdout) is None
        )
        info = {
            "partition": name,
            "status": "PASS" if complete else "INCOMPLETE_OR_FAILED",
            "returncode": rc,
            "timed_out": timed_out,
            "elapsed_seconds": elapsed,
            "unique_success_marker": marker in stdout,
            "runner_success_footer": SUCCESS_FOOTER.search(stdout) is not None,
            "fixture_skip_found": SKIP_MARKERS.search(stdout) is not None,
            "log": str(log_file),
        }
        report["runs"].append(info)
        print(json.dumps(info, ensure_ascii=False), flush=True)
        report["status"] = (
            "FULL_PARTITION_MANIFEST_PASS"
            if len(selected) == len(PARTS) and
               all(r["status"] == "PASS" for r in report["runs"])
            else "PARTIAL_PARTITIONS_PASS"
            if all(r["status"] == "PASS" for r in report["runs"])
            else "INCOMPLETE_OR_FAILED"
        )
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if not complete:
            return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
