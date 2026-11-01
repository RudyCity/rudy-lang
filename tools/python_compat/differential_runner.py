#!/usr/bin/env python3
"""M0 Rudy-native vs CPython differential runner; stdlib only, no bridge.

Hardened differential testing engine comparing observable execution results
between official CPython 3.15.2 oracle and native Rudy VM.
Enforces:
- Isolated local subprocesses with strict timeout and output bounds
- Comprehensive exception hierarchy classification
- Exit code, crash, and stderr tracking
- Explicit backend verification (no CPython bridge permitted in native score)
- Fail-closed version gating
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CASES = ROOT / "tests/python_compat/cases.json"
DEFAULT_REPORT = ROOT / "docs/audits/python-compat-m0-baseline.json"

# Comprehensive standard exception hierarchy for error classification
ERROR_KINDS = (
    "IndentationError", "TabError", "SyntaxError",
    "UnboundLocalError", "NameError",
    "ZeroDivisionError", "OverflowError", "FloatingPointError", "ArithmeticError",
    "IndexError", "KeyError", "LookupError",
    "StopAsyncIteration", "StopIteration",
    "ModuleNotFoundError", "ImportError",
    "UnicodeDecodeError", "UnicodeEncodeError", "UnicodeError",
    "AttributeError", "TypeError", "ValueError",
    "RecursionError", "AssertionError", "NotImplementedError",
    "FileNotFoundError", "PermissionError", "OSError",
    "BaseExceptionGroup", "ExceptionGroup",
    "SystemExit", "KeyboardInterrupt", "MemoryError", "RuntimeError",
)

# Known crash / abort exit codes (Windows SEH codes and POSIX signals)
CRASH_EXIT_CODES = {
    -1073741819,  # 0xC0000005 STATUS_ACCESS_VIOLATION
    -1073741510,  # 0xC000013A STATUS_CONTROL_C_EXIT
    -1073740791,  # 0xC0000409 STATUS_STACK_BUFFER_OVERRUN
    -1073741571,  # 0xC00000FD STATUS_STACK_OVERFLOW
    -1073741674,  # 0xC0000096 STATUS_PRIVILEGED_INSTRUCTION
    3221225477,   # 0xC0000005 unsigned
    3221226505,   # 0xC0000409 unsigned
    3221225725,   # 0xC00000FD unsigned
    134,          # SIGABRT
    139,          # SIGSEGV
    138,          # SIGBUS
    136,          # SIGFPE
}


def invoke(args: list[str], *, timeout: float, limit: int, extra_env: dict[str, str] | None = None) -> dict:
    env = os.environ.copy()
    # Explicitly disable any bridge in Rudy native runs
    env["RUDY_NO_BRIDGE"] = "1"
    if extra_env:
        env.update(extra_env)

    start_time = time.perf_counter()
    try:
        completed = subprocess.run(
            args,
            cwd=ROOT,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=timeout,
            shell=False,
            env=env,
        )
        duration_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        stdout = completed.stdout.replace("\r\n", "\n")
        stderr = completed.stderr.replace("\r\n", "\n")

        truncated = len(stdout) > limit or len(stderr) > limit
        return {
            "exit_code": completed.returncode,
            "stdout": stdout[:limit],
            "stderr": stderr[:limit],
            "truncated": truncated,
            "timed_out": False,
            "duration_ms": duration_ms,
        }
    except subprocess.TimeoutExpired as exc:
        duration_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        stdout = (exc.stdout or "").replace("\r\n", "\n") if isinstance(exc.stdout, str) else ""
        stderr = (exc.stderr or "").replace("\r\n", "\n") if isinstance(exc.stderr, str) else ""
        return {
            "exit_code": None,
            "stdout": stdout[:limit],
            "stderr": stderr[:limit],
            "truncated": False,
            "timed_out": True,
            "duration_ms": duration_ms,
        }
    except OSError as exc:
        duration_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        return {
            "exit_code": None,
            "stdout": "",
            "stderr": str(exc),
            "truncated": False,
            "timed_out": False,
            "spawn_failed": True,
            "duration_ms": duration_ms,
        }


def classify_error(result: dict) -> str:
    if result.get("timed_out"):
        return "TIMEOUT"
    if result.get("spawn_failed"):
        return "SPAWN_ERROR"

    code = result.get("exit_code")
    if code is not None and (code in CRASH_EXIT_CODES or (isinstance(code, int) and code < 0)):
        return "CRASH"

    if code == 0:
        return "OK"

    # Search for standard exception patterns in stderr and stdout
    output = (result.get("stderr", "") + "\n" + result.get("stdout", "")).strip()
    for kind in ERROR_KINDS:
        # Match "ErrorKind:" or "ErrorKind" as word
        if re.search(r"\b" + re.escape(kind) + r"(?::|\b)", output):
            return kind

    return "UNKNOWN_FAILURE"


def file_hash(path: str) -> str | None:
    file = Path(path)
    if not file.is_file():
        return None
    h = hashlib.sha256()
    with file.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluate_case(case: dict, cp: dict, rd: dict) -> tuple[str, str | None]:
    """Determine PASS/FAIL/TIMEOUT/UNSUPPORTED and diagnostic reason."""
    if cp.get("timed_out") or rd.get("timed_out"):
        return "TIMEOUT", "process_timeout_exceeded"
    if cp.get("spawn_failed") or rd.get("spawn_failed"):
        return "UNSUPPORTED", "process_spawn_failed"
    if cp.get("truncated") or rd.get("truncated"):
        return "UNSUPPORTED", "output_buffer_limit_exceeded"

    cclass = classify_error(cp)
    rclass = classify_error(rd)

    if cclass == "CRASH" or rclass == "CRASH":
        return "FAIL", f"interpreter_crash (cp={cp.get('exit_code')}, rd={rd.get('exit_code')})"

    # Positive success case: both exit 0 and outputs match exactly
    if cclass == "OK" and rclass == "OK":
        if cp["stdout"] == rd["stdout"]:
            return "PASS", None
        return "FAIL", "stdout_mismatch"

    # Negative case / matching exception raised
    if cclass == rclass and cclass not in ("UNKNOWN_FAILURE", "SPAWN_ERROR", "CRASH"):
        # Both raised the same exception type!
        return "PASS", None

    if cclass == "OK" and rclass != "OK":
        return "FAIL", f"rudy_raised_unexpected_{rclass}"
    if cclass != "OK" and rclass == "OK":
        return "FAIL", f"rudy_failed_to_raise_{cclass}"
    if cclass != rclass:
        return "FAIL", f"exception_mismatch_{cclass}_vs_{rclass}"

    return "FAIL", "unknown_differential_mismatch"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpython", default=sys.executable,
                   help="Direct CPython executable; never use an implicit bridge")
    p.add_argument("--rudy", default=str(ROOT / "build/Release/rudy.exe"))
    p.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    p.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    p.add_argument("--target", default="3.15.2")
    p.add_argument("--allow-provisional", action="store_true",
                   help="Test older CPython for development; cannot certify G0")
    p.add_argument("--timeout", type=float, default=7.0)
    p.add_argument("--max-output", type=int, default=16_384)
    ns = p.parse_args()

    if ns.timeout <= 0 or ns.max_output < 128:
        p.error("Invalid execution limits")
    if not ns.cases.is_file():
        p.error(f"Cases file not found: {ns.cases}")

    cases = json.loads(ns.cases.read_text(encoding="utf-8"))
    assert isinstance(cases, list), "Cases manifest must be a JSON array"
    names: set[str] = set()
    for case in cases:
        assert set(case) >= {"id", "category", "source"}, f"Invalid case format: {case}"
        assert case["id"] not in names, f"Duplicate case id: {case['id']}"
        names.add(case["id"])
        assert isinstance(case["source"], str) and case["source"].strip(), f"Empty source: {case['id']}"

    meta = invoke(
        [
            ns.cpython, "-c",
            "import sys,json,platform; print(json.dumps({'version':sys.version.split()[0],"
            "'executable':sys.executable,'implementation':sys.implementation.name,"
            "'platform':platform.platform(),'machine':platform.machine()}))"
        ],
        timeout=ns.timeout,
        limit=ns.max_output,
    )
    if meta["exit_code"] != 0:
        print("CPython oracle unavailable: " + str(meta["stderr"]), file=sys.stderr)
        return 3
    try:
        oracle = json.loads(meta["stdout"])
    except (ValueError, KeyError):
        print("Oracle did not return valid version metadata", file=sys.stderr)
        return 3
    if oracle["implementation"] != "cpython":
        print("Oracle is not CPython", file=sys.stderr)
        return 3

    is_exact = oracle["version"] == ns.target
    if not is_exact and not ns.allow_provisional:
        print(f"Wrong CPython oracle: expected {ns.target}, found {oracle['version']}. Use --allow-provisional for non-certifying run.", file=sys.stderr)
        return 3

    rows = []
    current_tuple = tuple(int(n) for n in oracle["version"].split(".")[:2])

    for case in cases:
        min_version = case.get("minimum_oracle_version")
        min_tuple = tuple(int(n) for n in min_version.split(".")[:2]) if min_version else (0, 0)
        if current_tuple < min_tuple:
            rows.append({
                "id": case["id"],
                "category": case["category"],
                "status": "SKIPPED",
                "reason": "oracle_version_too_old",
                "required_oracle": min_version,
                "oracle_version": oracle["version"],
            })
            print(f"[SKIPPED    ] {case['id']:32} requires >= {min_version}")
            continue

        cp = invoke([ns.cpython, "-c", case["source"]], timeout=ns.timeout, limit=ns.max_output)
        rd = invoke([ns.rudy, "-c", case["source"]], timeout=ns.timeout, limit=ns.max_output)

        cclass = classify_error(cp)
        rclass = classify_error(rd)
        status, reason = evaluate_case(case, cp, rd)

        row = {
            "id": case["id"],
            "category": case["category"],
            "status": status,
            "reason": reason,
            "oracle_class": cclass,
            "rudy_class": rclass,
            "oracle": cp,
            "rudy_native": rd,
        }
        rows.append(row)
        reason_str = f" ({reason})" if reason else ""
        print(f"[{status:11}] {case['id']:32} CPython={cclass} Rudy={rclass}{reason_str}")

    counts = {
        key: sum(1 for x in rows if x["status"] == key)
        for key in ("PASS", "FAIL", "UNSUPPORTED", "SKIPPED", "TIMEOUT", "BRIDGED_PASS")
    }

    report = {
        "schema": "rudy-python-compat-m0-v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "target_cpython": ns.target,
        "oracle": oracle,
        "oracle_sha256": file_hash(oracle["executable"]),
        "rudy_executable": str(Path(ns.rudy).resolve()),
        "rudy_sha256": file_hash(str(Path(ns.rudy).resolve())),
        "machine": platform.platform(),
        "backend": "rudy_native_cli_no_bridge",
        "strict_python_mode_available": False,
        "oracle_exact": is_exact,
        "gate": (
            "M0_NO_GO_PROVISIONAL_ORACLE"
            if not is_exact
            else "M0_BASELINE_ONLY_PENDING_COMPLETE_INVENTORY_AND_REVIEW"
        ),
        "cases_total": len(rows),
        "counts": counts,
        "cases": rows,
    }

    ns.report.parent.mkdir(parents=True, exist_ok=True)
    ns.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nREPORT: {ns.report}")
    print(
        f"GATE: {report['gate']}  PASSED={counts['PASS']}/{len(rows)}"
        f" FAIL={counts['FAIL']}  UNSUPPORTED={counts['UNSUPPORTED']}"
        f" TIMEOUT={counts['TIMEOUT']}  SKIPPED={counts['SKIPPED']}"
    )
    return 0 if counts["FAIL"] == counts["UNSUPPORTED"] == counts["TIMEOUT"] == 0 and is_exact else 1


if __name__ == "__main__":
    raise SystemExit(main())
