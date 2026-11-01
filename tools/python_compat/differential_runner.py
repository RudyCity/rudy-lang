#!/usr/bin/env python3
"""M0 Rudy-native vs CPython differential runner; stdlib only, no bridge.

Never reports target-version certification when the oracle has the wrong version.
All executions are separate local subprocesses with bounded output and timeouts.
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
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CASES = ROOT / "tests/python_compat/cases.json"
DEFAULT_REPORT = ROOT / "docs/audits/python-compat-m0-baseline.json"
ERROR_KINDS = ("SyntaxError", "IndentationError", "NameError", "TypeError",
               "ZeroDivisionError", "ValueError", "IndexError", "KeyError",
               "OverflowError", "StopIteration", "ImportError", "ModuleNotFoundError",
               "AttributeError", "UnboundLocalError", "AssertionError", "RuntimeError")

def invoke(args: list[str], *, timeout: float, limit: int) -> dict:
    try:
        completed = subprocess.run(args, cwd=ROOT, text=True, encoding="utf-8",
                                   errors="replace", capture_output=True,
                                   timeout=timeout, shell=False)
        stdout = completed.stdout.replace("\r\n", "\n")
        stderr = completed.stderr.replace("\r\n", "\n")
        if len(stdout) > limit or len(stderr) > limit:
            return {"exit_code": completed.returncode, "stdout": stdout[:limit],
                    "stderr": stderr[:limit], "truncated": True, "timed_out": False}
        return {"exit_code": completed.returncode, "stdout": stdout,
                "stderr": stderr, "truncated": False, "timed_out": False}
    except subprocess.TimeoutExpired:
        return {"exit_code": None, "stdout": "", "stderr": "",
                "truncated": False, "timed_out": True}
    except OSError as exc:
        return {"exit_code": None, "stdout": "", "stderr": str(exc),
                "truncated": False, "timed_out": False, "spawn_failed": True}

def classify_error(result: dict) -> str:
    if result["timed_out"]: return "TIMEOUT"
    if result.get("spawn_failed"): return "SPAWN_ERROR"
    if result["exit_code"] == 0: return "OK"
    # Match exception kind only; detailed messages/spans get separate G1 cases.
    output = result["stderr"] + "\n" + result["stdout"]
    for kind in ERROR_KINDS:
        if re.search(r"\b" + re.escape(kind) + r"\b", output):
            return kind
    return "UNKNOWN_FAILURE"

def file_hash(path: str) -> str | None:
    file = Path(path)
    if not file.is_file(): return None
    h = hashlib.sha256()
    with file.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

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
    if ns.timeout <= 0 or ns.max_output < 128: p.error("Invalid execution limits")
    cases = json.loads(ns.cases.read_text(encoding="utf-8"))
    assert isinstance(cases, list)
    names: set[str] = set()
    for case in cases:
        assert set(case) >= {"id", "category", "source"}
        assert case["id"] not in names
        names.add(case["id"])
        assert isinstance(case["source"], str) and case["source"].strip()

    meta = invoke([ns.cpython, "-c",
                   "import sys,json,platform; print(json.dumps({'version':sys.version.split()[0],"
                   "'executable':sys.executable,'implementation':sys.implementation.name,"
                   "'platform':platform.platform(),'machine':platform.machine()}))"],
                  timeout=ns.timeout, limit=ns.max_output)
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
        print("Wrong CPython oracle: expected " + ns.target + ", found " +
              oracle["version"] + ". Use --allow-provisional for non-certifying run.",
              file=sys.stderr)
        return 3

    rows = []
    for case in cases:
        min_version = case.get("minimum_oracle_version")
        current_tuple = tuple(int(n) for n in oracle["version"].split(".")[:2])
        min_tuple = tuple(int(n) for n in min_version.split(".")[:2]) if min_version else (0, 0)
        if current_tuple < min_tuple:
            rows.append({"id": case["id"], "category": case["category"],
                         "status": "SKIPPED", "reason": "oracle_version_too_old",
                         "required_oracle": min_version, "oracle_version": oracle["version"]})
            print(f"[SKIPPED    ] {case['id']:28} requires >= {min_version}")
            continue
        cp = invoke([ns.cpython, "-c", case["source"]], timeout=ns.timeout,
                    limit=ns.max_output)
        rd = invoke([ns.rudy, "-c", case["source"]], timeout=ns.timeout,
                    limit=ns.max_output)
        cclass = classify_error(cp)
        rclass = classify_error(rd)
        if cp["timed_out"] or rd["timed_out"]:
            status = "TIMEOUT"
        elif cp.get("spawn_failed") or rd.get("spawn_failed"):
            status = "UNSUPPORTED"
        elif cp["truncated"] or rd["truncated"]:
            status = "UNSUPPORTED"
        elif cclass == rclass == "OK":
            status = "PASS" if cp["stdout"] == rd["stdout"] else "FAIL"
        elif cclass == rclass and cclass not in ("UNKNOWN_FAILURE", "SPAWN_ERROR"):
            status = "PASS"
        else:
            status = "FAIL"
        row = {"id": case["id"], "category": case["category"], "status": status,
               "oracle": cp, "rudy_native": rd,
               "oracle_class": cclass, "rudy_class": rclass}
        rows.append(row)
        print(f"[{status:11}] {case['id']:28} CPython={cclass} Rudy={rclass}")

    counts = {key: sum(x["status"] == key for x in rows) for key in
              ("PASS", "FAIL", "UNSUPPORTED", "SKIPPED", "TIMEOUT", "BRIDGED_PASS")}
    report = {
        "schema": "rudy-python-compat-m0-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "target_cpython": ns.target, "oracle": oracle,
        "oracle_sha256": file_hash(oracle["executable"]),
        "rudy_executable": str(Path(ns.rudy).resolve()),
        "rudy_sha256": file_hash(str(Path(ns.rudy).resolve())),
        "machine": platform.platform(),
        "backend": "rudy_native_cli_no_bridge_request",
        "strict_python_mode_available": False,
        "oracle_exact": is_exact,
        "gate": "M0_NO_GO_PROVISIONAL_ORACLE" if not is_exact else
                "M0_BASELINE_ONLY_PENDING_COMPLETE_INVENTORY_AND_REVIEW",
        "cases_total": len(rows), "counts": counts, "cases": rows
    }
    ns.report.parent.mkdir(parents=True, exist_ok=True)
    ns.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    print(f"REPORT {ns.report}")
    print(f"GATE {report['gate']}  PASSED={counts['PASS']}/{len(rows)}"
          f" FAIL={counts['FAIL']}  UNSUPPORTED={counts['UNSUPPORTED']}"
          f" TIMEOUT={counts['TIMEOUT']}")
    return 0 if counts["FAIL"] == counts["UNSUPPORTED"] == counts["TIMEOUT"] == 0 and is_exact else 1

if __name__ == "__main__":
    raise SystemExit(main())
