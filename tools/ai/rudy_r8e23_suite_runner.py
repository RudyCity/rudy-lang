#!/usr/bin/env python3
"""R8-E23 Rudy native test isolation: strict, evidence-preserving local runner.

No test is skipped or treated as PASS based on partial output. Each suite is
its own process and timeout budget with a durable log and JSON manifest.
Use ONLY with the first-party Rudy rudy_test binary.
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

PASS_RE = re.compile(r"<<<\s+\[1/1\]\s+PASSED\s+(\w+)\s+\(")
FULL_RE = re.compile(r"Overall Result\s*:\s*ALL 1 TEST SUITES PASSED SUCCESSFULLY")


def classify(name: str, return_code: int | None, timed_out: bool, log: str) -> str:
    if timed_out:
        return "TIMEOUT"
    if return_code != 0:
        return "FAILED"
    match = PASS_RE.search(log)
    if match is None or match.group(1) != name or not FULL_RE.search(log):
        return "INCOMPLETE"
    return "PASS"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_checked(argv: list[str], cwd: Path, timeout: float = 15) -> tuple[int, str]:
    p = subprocess.run(argv, cwd=cwd, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, timeout=timeout,
                       errors="replace", check=False)
    return p.returncode, p.stdout


def suites_from_binary(binary: Path, cwd: Path) -> list[str]:
    code, stdout = run_checked([str(binary), "--list"], cwd)
    if code != 0:
        raise RuntimeError("--list failed")
    discovered = [(int(i), name) for i, name
                  in re.findall(r"^\s*\[\s*(\d+)\]\s+(test\w+)\s*$",
                                stdout, flags=re.MULTILINE)]
    if not discovered or any(j != index for j, (index, _)
                             in enumerate(discovered, start=1)):
        raise RuntimeError("Malformed or non-contiguous first-party Rudy test list")
    return [name for _, name in discovered]


def parse_phase_markers(log_text: str) -> list[dict]:
    """Emit bounded, structured CPU-time checkpoints, not PASS claims."""
    result = []
    pattern = re.compile(
        r"^\[R8-E23\]\s+(.+?)\s+stage=([a-zA-Z0-9-]+)"
        r"\s+cpu_seconds=(\d+(?:\.\d+)?)$",
        re.MULTILINE)
    for match in pattern.finditer(log_text):
        result.append({
            "component": match.group(1),
            "stage": match.group(2),
            "process_cpu_seconds": float(match.group(3)),
        })
    return result[-64:]


def run_one(binary: Path, cwd: Path, timeout: int, name: str,
            log_path: Path, trace_native: bool = False) -> dict:
    start = time.monotonic()
    timed_out = False
    exit_code = None
    with log_path.open("wb") as log:
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
        env = os.environ.copy()
        if trace_native:
            env["RUDY_NATIVE_R8E23_TRACE"] = "1"
        proc = subprocess.Popen([str(binary), name], cwd=cwd, stdout=log,
                                stderr=subprocess.STDOUT, creationflags=flags,
                                start_new_session=os.name != "nt", env=env)
        try:
            exit_code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            if os.name == "nt":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                               capture_output=True, check=False)
            else:
                import signal
                os.killpg(proc.pid, signal.SIGKILL)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    return {
        "suite": name,
        "status": classify(name, exit_code, timed_out, log_text),
        "exit_code": exit_code,
        "timed_out": timed_out,
        "duration_seconds": round(time.monotonic() - start, 3),
        "log_file": str(log_path),
        "log_bytes": log_path.stat().st_size,
        "last_lines": log_text.splitlines()[-8:],
        "native_phase_markers": parse_phase_markers(log_text),
    }


def parse_timeout_overrides(entries: list[str], names: list[str]) -> dict[str, int]:
    """Validate per-suite time budgets before creating or modifying artifacts."""
    overrides: dict[str, int] = {}
    allowed = set(names)
    for entry in entries:
        name, separator, raw_seconds = entry.partition("=")
        if not separator or name not in allowed or name in overrides:
            raise ValueError("unknown, duplicate or malformed suite override: " + entry)
        if not raw_seconds.isdecimal() or int(raw_seconds) <= 0:
            raise ValueError("suite timeout must be an integer >=1: " + entry)
        overrides[name] = int(raw_seconds)
    return overrides


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", required=True, type=Path)
    ap.add_argument("--suite", action="append", default=[])
    ap.add_argument("--start", type=int)
    ap.add_argument("--end", type=int)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--suite-timeout", action="append", default=[],
                    metavar="NAME=SECONDS",
                    help="Override one slow named suite without increasing every suite timeout")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="Reuse only previous PASS records, reverified against logs and binary SHA")
    ap.add_argument("--trace-native", action="store_true",
                    help="Enable R8-E23 native CPU-time phase markers, no test skipping")
    args = ap.parse_args()
    if args.timeout < 1:
        ap.error("timeout must be >=1 second")
    cwd = Path.cwd().resolve()
    binary = args.binary.resolve()
    if not binary.is_file():
        ap.error("binary does not exist")
    suite_names = suites_from_binary(binary, cwd)
    if args.start is None and args.end is None and not args.suite:
        ap.error("Specify --suite or --start/--end; no silent all-suite run")
    selected = []
    if args.start is not None or args.end is not None:
        if args.start is None or args.end is None:
            ap.error("--start and --end must both be supplied")
        if not 1 <= args.start <= args.end <= len(suite_names):
            ap.error("suite range out of bounds")
        selected.extend(suite_names[args.start - 1: args.end])
    selected.extend(args.suite)
    if len(selected) != len(set(selected)) or any(n not in suite_names for n in selected):
        ap.error("unknown or duplicate suite")
    try:
        timeout_overrides = parse_timeout_overrides(args.suite_timeout, selected)
    except ValueError as error:
        ap.error(str(error))
    if args.list_only:
        print("Registered", len(suite_names), "selected", selected,
              "timeouts", timeout_overrides)
        return 0
    manifest = {
        "tool": "Rudy Lang R8-E23 suite isolation runner",
        "binary": str(binary),
        "binary_sha256": sha256_file(binary),
        "registered_suite_count": len(suite_names),
        "selected_suite_count": len(selected),
        "suite_names": selected,
        "timeout_per_suite_seconds": args.timeout,
        "timeout_overrides_seconds": timeout_overrides,
        "trace_native_enabled": args.trace_native,
        "results": [],
        "status": "NOT_RUN",
        "limits": [
            "Unselected suites are not certified.",
            "A timed-out test is NOT a pass.",
            "Source tree may be dirty; binary hash identifies only executable bytes.",
            "This does not certify target Instabox hardware or overall 232-suite CI.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prior_passes = []
    if args.resume:
        if not args.output.is_file():
            ap.error("--resume requires an existing manifest")
        old = json.loads(args.output.read_text(encoding="utf-8"))
        for key in ("binary_sha256", "registered_suite_count", "suite_names",
                    "timeout_per_suite_seconds", "timeout_overrides_seconds",
                    "trace_native_enabled"):
            if old.get(key) != manifest.get(key):
                ap.error("cannot resume: incompatible existing manifest " + key)
        for index, previous in enumerate(old.get("results", [])):
            if index >= len(selected) or previous.get("suite") != selected[index]:
                ap.error("cannot resume: suite order differs")
            if previous.get("status") != "PASS":
                break  # Never trust or skip an incomplete / timed-out run.
            log_path = Path(previous.get("log_file", ""))
            if not log_path.is_file():
                ap.error("cannot resume: missing suite PASS log")
            log_data = log_path.read_text(encoding="utf-8", errors="replace")
            if classify(selected[index], previous.get("exit_code"),
                        previous.get("timed_out", False), log_data) != "PASS":
                ap.error("cannot resume: PASS record lacks verified log")
            prior_passes.append(previous)
        print(f"[RESUME] reverified {len(prior_passes)} completed PASS logs",
              flush=True)
    manifest["results"] = prior_passes
    manifest["status"] = ("PASS" if len(prior_passes) == len(selected) and
                          len(selected) > 0 else "NOT_RUN")
    args.output.write_text(json.dumps(manifest, indent=2) + "\n",
                           encoding="utf-8")
    logs_dir = args.output.parent / (args.output.stem + "-logs")
    logs_dir.mkdir(parents=True, exist_ok=True)
    for ix, name in enumerate(selected, start=1):
        if ix <= len(prior_passes):
            continue
        log_path = logs_dir / f"{ix:03d}-{name}.log"
        effective_timeout = timeout_overrides.get(name, args.timeout)
        manifest["status"] = "RUNNING"
        manifest["active_suite"] = name
        args.output.write_text(json.dumps(manifest, indent=2) + "\n",
                               encoding="utf-8")
        print(f"[RUN] {name}, timeout={effective_timeout}s", flush=True)
        result = run_one(binary, cwd, effective_timeout, name, log_path,
                         trace_native=args.trace_native)
        manifest.pop("active_suite", None)
        manifest["results"].append(result)
        manifest["status"] = ("PASS" if len(manifest["results"]) == len(selected)
                              and all(r["status"] == "PASS" for r in manifest["results"])
                              else "INCOMPLETE_OR_FAILED")
        args.output.write_text(json.dumps(manifest, indent=2) + "\n",
                               encoding="utf-8")
        print(f"[{result['status']}] {name} {result['duration_seconds']}s; "
              f"log={log_path}", flush=True)
    return 0 if manifest["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
