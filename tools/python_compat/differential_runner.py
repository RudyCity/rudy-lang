#!/usr/bin/env python3
"""M0 Rudy-native vs CPython differential runner; stdlib only, no bridge.

Hardened differential testing engine comparing observable execution results
between official CPython 3.15.2 oracle and native Rudy VM.
Enforces:
- Isolated local subprocesses with strict timeout and output bounds
- Comprehensive exception hierarchy classification with reverse-traceback inspection
- Exit code, crash, signal (Windows SEH, POSIX, MSVC CRT abort/signals), and assertion tracking
- Unconditional CRASH classification for MSVC CRT abort (code 3) and Rudy fatal crash banners
- Strict binary identity verification (rejecting CPython or bridge masquerades)
- Mode-aware evaluation (preventing false PASS on broken positive cases or negative crash bypass)
- Fail-closed version gating with full patch/micro precision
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

# Known crash / abort exit codes (Windows SEH NTSTATUS codes and POSIX/MSVC signals)
CRASH_EXIT_CODES = {
    # Windows Signed SEH
    -1073741819,  # 0xC0000005 STATUS_ACCESS_VIOLATION
    -1073741510,  # 0xC000013A STATUS_CONTROL_C_EXIT
    -1073740791,  # 0xC0000409 STATUS_STACK_BUFFER_OVERRUN
    -1073741571,  # 0xC00000FD STATUS_STACK_OVERFLOW
    -1073741674,  # 0xC0000096 STATUS_PRIVILEGED_INSTRUCTION
    -1073741845,  # 0xC000002B STATUS_FLOAT_MULTIPLE_FAULTS / 0x40000015
    -1073740940,  # 0xC0000374 STATUS_HEAP_CORRUPTION
    -1073741795,  # 0xC000001D STATUS_ILLEGAL_INSTRUCTION
    -1073741787,  # 0xC0000025 STATUS_NONCONTINUABLE_EXCEPTION
    -1073741801,  # 0xC0000017 STATUS_NO_MEMORY
    # Windows Unsigned DWORD SEH
    3221225477,   # 0xC0000005
    3221226505,   # 0xC0000409
    3221225725,   # 0xC00000FD
    3221226356,   # 0xC0000374 STATUS_HEAP_CORRUPTION
    3221225501,   # 0xC000001D STATUS_ILLEGAL_INSTRUCTION
    3221225509,   # 0xC0000025 STATUS_NONCONTINUABLE_EXCEPTION
    2147483651,   # 0x80000003 STATUS_BREAKPOINT
    1073741845,   # 0x40000015 STATUS_FATAL_APP_EXIT
    3765269347,   # 0xE06D7363 MSVC C++ Exception
    # POSIX and MSVC CRT Signals
    134,          # POSIX SIGABRT (128 + 6)
    139,          # POSIX SIGSEGV (128 + 11)
    138,          # POSIX SIGBUS (128 + 10)
    136,          # POSIX SIGFPE (128 + 8)
    137,          # POSIX SIGKILL (128 + 9)
    132,          # MSVC SIGILL (128 + 4)
    143,          # SIGTERM (128 + 15)
    150,          # MSVC CRT SIGABRT (128 + 22)
    3,            # MSVC CRT abort() exit code
}

# Substring indicators of C-level crash / assertion failure (case-insensitive checks)
CRASH_INDICATORS = (
    "assertion failed",
    "fatal error:",
    "segmentation fault",
    "core dumped",
    "stack overflow",
    "status_access_violation",
    "status_stack_buffer_overrun",
    "rudy assertion failed",
    "[rudy fatal crash]",
    "caught signal 11: sigsegv",
    "caught signal 22: sigabrt",
    "caught signal",
    "abnormal termination",
    "heap corruption",
)

# Bridge contamination markers that must never appear in native Rudy execution
BRIDGE_CONTAMINATION_MARKERS = (
    "CPythonDynamicBridge",
    "CPython Dynamic Bridge",
    "Rudy C11 Python Bridge",
    "py.import_module",
    "py.eval",
    "__py__",
)


def invoke(args: list[str], *, timeout: float, limit: int, extra_env: dict[str, str] | None = None) -> dict:
    env = os.environ.copy()
    env["RUDY_NO_BRIDGE"] = "1"
    env["RUDY_STRICT_NATIVE"] = "1"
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


def extract_error_details(result: dict) -> dict:
    """Extract exception kind, message, and line span if available (supporting rustc and python format)."""
    output = (result.get("stderr", "") + "\n" + result.get("stdout", "")).strip()
    kind = classify_error(result)
    msg = None
    line = None

    # Search backwards from the end of output for the active exception
    lines = output.splitlines()
    for l in reversed(lines):
        m_msg = re.search(r"\b([A-Z][a-zA-Z]+Error):\s*(.+)", l)
        if m_msg:
            msg = m_msg.group(2).strip()
            break

    # Extract line numbers in standard Python format ('line 42') or Rudy rustc style ('--> <script>:42:5' or '<script>:42:')
    m_line = re.search(r"(?:\bline\s+(\d+)\b|<script>:(\d+):|-->\s*[^:\n]+:(\d+):)", output, re.IGNORECASE)
    if m_line:
        for g in m_line.groups():
            if g is not None:
                line = int(g)
                break

    return {
        "kind": kind,
        "message": msg,
        "line": line,
    }


def classify_error(result: dict) -> str:
    if result.get("timed_out"):
        return "TIMEOUT"
    if result.get("spawn_failed"):
        return "SPAWN_ERROR"

    code = result.get("exit_code")
    stdout = result.get("stdout", "")
    stderr = result.get("stderr", "")
    output = (stderr + "\n" + stdout).strip()
    output_lower = output.lower()

    # 1. Unconditional Crash Indicator Check:
    # Any crash/assertion banner in stderr or stdout is ALWAYS a CRASH, regardless of exit code
    for ind in CRASH_INDICATORS:
        if ind in output_lower:
            return "CRASH"

    # 2. Check Crash Exit Codes:
    # MSVC CRT abort (code 3) is unconditionally CRASH (Python unhandled errors exit 1, never 3)
    if code == 3:
        return "CRASH"

    # Negative exit codes (POSIX signals) or unsigned 32-bit Windows SEH ranges (0x80000000 - 0xFFFFFFFF)
    if code is not None:
        if code < 0 or (0x80000000 <= code <= 0xFFFFFFFF) or code in CRASH_EXIT_CODES:
            return "CRASH"

    if code == 0:
        return "OK"

    # 3. Exception Classification with Reverse-Traceback Search:
    # The active unhandled exception in Python is at the end of traceback
    lines = output.splitlines()
    for l in reversed(lines):
        for kind in ERROR_KINDS:
            if re.search(r"\b" + re.escape(kind) + r"(?::|\b)", l):
                return kind

    # Secondary full-output search if not found in tail lines
    for kind in ERROR_KINDS:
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


def verify_rudy_native_environment(rudy_exe: str, timeout: float = 5.0) -> dict:
    """Pre-flight verification: asserts genuine Rudy native binary identity and absence of CPython."""
    # 1. Verify engine identity via --version
    ver_res = invoke([rudy_exe, "--version"], timeout=timeout, limit=1024)
    if ver_res.get("exit_code") != 0:
        raise RuntimeError(f"Rudy version check failed (exit code {ver_res.get('exit_code')}): {ver_res.get('stderr')}")
    ver_out = ver_res.get("stdout", "")
    if "Rudy" not in ver_out or "Python " in ver_out or "CPython" in ver_out:
        raise RuntimeError(
            f"Binary at {rudy_exe} failed native identity verification! "
            f"Expected Rudy engine banner, got: {ver_out.strip()}"
        )

    # 2. Sanity execution check
    res = invoke([rudy_exe, "-c", "print(42)"], timeout=timeout, limit=1024)
    if res.get("exit_code") != 0 or res.get("stdout") != "42\n":
        raise RuntimeError(f"Rudy native preflight sanity check failed: {res}")

    # 3. Bridge marker inspection
    for marker in BRIDGE_CONTAMINATION_MARKERS:
        if marker in res.get("stdout", "") or marker in res.get("stderr", ""):
            raise RuntimeError(f"Rudy executable loaded bridge during native run: {marker}")

    return {
        "verified": True,
        "rudy_executable": rudy_exe,
        "version_banner": ver_out.strip(),
        "sha256": file_hash(rudy_exe),
    }


def parse_version_tuple(ver_str: str) -> tuple[int, ...]:
    """Parse a full version string into a numeric tuple preserving micro/patch versions."""
    parts = re.findall(r"\d+", ver_str)
    return tuple(int(p) for p in parts) if parts else (0, 0, 0)


def evaluate_case(case: dict, cp: dict, rd: dict) -> tuple[str, str | None]:
    """Determine PASS/FAIL/TIMEOUT/UNSUPPORTED and diagnostic reason.

    Guards strictly against false PASS:
    - Positive cases must succeed in oracle; oracle failure is a test failure.
    - Negative cases must fail with matching exception type; crashes are ALWAYS FAIL.
    - Bridge contamination in Rudy output causes instant FAIL.
    - Stderr crash/assertion text in Rudy causes instant FAIL even if stdout matches.
    """
    if cp.get("timed_out") or rd.get("timed_out"):
        return "TIMEOUT", "process_timeout_exceeded"
    if cp.get("spawn_failed") or rd.get("spawn_failed"):
        return "UNSUPPORTED", "process_spawn_failed"
    if cp.get("truncated") or rd.get("truncated"):
        return "UNSUPPORTED", "output_buffer_limit_exceeded"

    # Native bridge contamination verification
    rd_out = rd.get("stdout", "") + "\n" + rd.get("stderr", "")
    for marker in BRIDGE_CONTAMINATION_MARKERS:
        if marker in rd_out:
            return "FAIL", f"bridge_contamination_detected: {marker}"

    cclass = classify_error(cp)
    rclass = classify_error(rd)

    if cclass == "CRASH" or rclass == "CRASH":
        return "FAIL", f"interpreter_crash (cp={cp.get('exit_code')}, rd={rd.get('exit_code')})"

    mode = case.get("mode")
    if not mode:
        mode = "negative" if ("negative" in case["id"] or "invalid" in case["id"] or case.get("expected_error")) else "positive"

    if mode == "positive":
        # Oracle MUST succeed on a positive test case!
        if cclass != "OK":
            return "FAIL", f"oracle_failed_on_positive_case ({cclass})"
        if rclass != "OK":
            return "FAIL", f"rudy_raised_unexpected_{rclass}"
        if cp["stdout"] == rd["stdout"]:
            return "PASS", None
        return "FAIL", "stdout_mismatch"

    else:  # mode == "negative"
        # Oracle MUST fail with an exception on a negative test case!
        if cclass == "OK":
            return "FAIL", "oracle_unexpectedly_succeeded_on_negative_case"
        if rclass == "OK":
            return "FAIL", f"rudy_failed_to_raise_{cclass}"
        if cclass != rclass:
            return "FAIL", f"exception_mismatch_{cclass}_vs_{rclass}"

        expected_error = case.get("expected_error")
        if expected_error and cclass != expected_error:
            return "FAIL", f"expected_{expected_error}_but_got_{cclass}"

        if cclass in ("UNKNOWN_FAILURE", "SPAWN_ERROR", "CRASH"):
            return "FAIL", f"unhandled_error_state_{cclass}"

        return "PASS", None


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
    p.add_argument("--no-python-mode", action="store_true",
                   help="Do not pass --python flag to Rudy executable")
    p.add_argument("--timeout", type=float, default=7.0)
    p.add_argument("--max-output", type=int, default=16_384)
    ns = p.parse_args()

    if ns.timeout <= 0 or ns.max_output < 128:
        p.error("Invalid execution limits")
    if not ns.cases.is_file():
        p.error(f"Cases file not found: {ns.cases}")

    # Verify native Rudy environment and binary identity before running
    verify_rudy_native_environment(ns.rudy, timeout=ns.timeout)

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
    current_tuple = parse_version_tuple(oracle["version"])

    for case in cases:
        min_version = case.get("minimum_oracle_version")
        min_tuple = parse_version_tuple(min_version) if min_version else (0, 0, 0)
        if current_tuple < min_tuple:
            rows.append({
                "id": case["id"],
                "category": case["category"],
                "mode": case.get("mode", "positive"),
                "grammar_rules": case.get("grammar_rules", []),
                "status": "SKIPPED",
                "reason": "oracle_version_too_old",
                "required_oracle": min_version,
                "oracle_version": oracle["version"],
            })
            print(f"[SKIPPED    ] {case['id']:32} requires >= {min_version}")
            continue

        cp = invoke([ns.cpython, "-c", case["source"]], timeout=ns.timeout, limit=ns.max_output)
        rudy_cmd = [ns.rudy]
        if not ns.no_python_mode and case.get("python_mode", True):
            rudy_cmd.append("--python")
        rudy_cmd.extend(["-c", case["source"]])
        rd = invoke(rudy_cmd, timeout=ns.timeout, limit=ns.max_output)

        cclass = classify_error(cp)
        rclass = classify_error(rd)
        status, reason = evaluate_case(case, cp, rd)

        cp_details = extract_error_details(cp)
        rd_details = extract_error_details(rd)

        row = {
            "id": case["id"],
            "category": case["category"],
            "mode": case.get("mode", "negative" if ("negative" in case["id"] or "invalid" in case["id"]) else "positive"),
            "grammar_rules": case.get("grammar_rules", []),
            "status": status,
            "reason": reason,
            "oracle_class": cclass,
            "rudy_class": rclass,
            "oracle_error_details": cp_details,
            "rudy_error_details": rd_details,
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
