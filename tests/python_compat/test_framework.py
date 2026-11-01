#!/usr/bin/env python3
"""Focused tests for M0 framework correctness; no CPython 3.15 install required."""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "tools/python_compat/differential_runner.py"
spec = importlib.util.spec_from_file_location("rudy_diff", RUNNER)
diff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diff)


class DifferentialRunnerTests(unittest.TestCase):
    def test_success_output_and_hash(self):
        result = diff.invoke([sys.executable, "-c", "print(42)"], timeout=3, limit=1024)
        self.assertEqual(diff.classify_error(result), "OK")
        self.assertEqual(result["stdout"], "42\n")
        self.assertIn("duration_ms", result)
        self.assertGreaterEqual(result["duration_ms"], 0)
        self.assertEqual(len(diff.file_hash(sys.executable)), 64)

    def test_syntax_error(self):
        result = diff.invoke([sys.executable, "-c", "x = (1 + )"], timeout=3, limit=2048)
        self.assertEqual(diff.classify_error(result), "SyntaxError")

    def test_crash_error_classification(self):
        crash_result = {"exit_code": -1073741819, "stdout": "", "stderr": "", "timed_out": False}
        self.assertEqual(diff.classify_error(crash_result), "CRASH")
        posix_crash = {"exit_code": 139, "stdout": "", "stderr": "", "timed_out": False}
        self.assertEqual(diff.classify_error(posix_crash), "CRASH")

    def test_extended_exception_classification(self):
        err_res = {"exit_code": 1, "stdout": "", "stderr": "ZeroDivisionError: division by zero", "timed_out": False}
        self.assertEqual(diff.classify_error(err_res), "ZeroDivisionError")

        unbound_res = {"exit_code": 1, "stdout": "", "stderr": "UnboundLocalError: cannot access local", "timed_out": False}
        self.assertEqual(diff.classify_error(unbound_res), "UnboundLocalError")

    def test_evaluate_case_matrix(self):
        case = {"id": "test_div", "category": "test"}
        cp_ok = {"exit_code": 0, "stdout": "42\n", "stderr": "", "timed_out": False, "truncated": False}
        rd_ok = {"exit_code": 0, "stdout": "42\n", "stderr": "", "timed_out": False, "truncated": False}
        status, reason = diff.evaluate_case(case, cp_ok, rd_ok)
        self.assertEqual(status, "PASS")
        self.assertIsNone(reason)

        rd_diff = {"exit_code": 0, "stdout": "99\n", "stderr": "", "timed_out": False, "truncated": False}
        status, reason = diff.evaluate_case(case, cp_ok, rd_diff)
        self.assertEqual(status, "FAIL")
        self.assertEqual(reason, "stdout_mismatch")

        cp_err = {"exit_code": 1, "stdout": "", "stderr": "SyntaxError: invalid", "timed_out": False, "truncated": False}
        rd_err = {"exit_code": 1, "stdout": "", "stderr": "SyntaxError: parse failed", "timed_out": False, "truncated": False}
        status, reason = diff.evaluate_case(case, cp_err, rd_err)
        self.assertEqual(status, "PASS")

        rd_other = {"exit_code": 1, "stdout": "", "stderr": "RuntimeError: unhandled", "timed_out": False, "truncated": False}
        status, reason = diff.evaluate_case(case, cp_err, rd_other)
        self.assertEqual(status, "FAIL")
        self.assertIn("exception_mismatch", reason)

    def test_provisional_oracle_skips_newer_cases(self):
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            cases = tmp / "cases.json"
            report = tmp / "report.json"
            cases.write_text(json.dumps([
                {"id": "feature_future", "category": "test",
                 "source": "print(123)", "minimum_oracle_version": "9.99"}
            ]))
            p = subprocess.run([sys.executable, str(RUNNER),
                                "--cpython", sys.executable,
                                "--rudy", sys.executable,
                                "--target", "9.99.0", "--allow-provisional",
                                "--cases", str(cases), "--report", str(report)],
                               capture_output=True, text=True, timeout=10)
            self.assertEqual(p.returncode, 1)
            data = json.loads(report.read_text())
            self.assertEqual(data["counts"]["SKIPPED"], 1)
            self.assertEqual(data["counts"]["PASS"], 0)
            self.assertFalse(data["oracle_exact"])

    def test_exact_version_gate_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp) / "not_written.json"
            p = subprocess.run([sys.executable, str(RUNNER),
                                "--cpython", sys.executable,
                                "--target", "9.99.0", "--report", str(report)],
                               capture_output=True, text=True, timeout=10)
            self.assertEqual(p.returncode, 3)
            self.assertFalse(report.exists())

    def test_cases_manifest_unique(self):
        rows = json.loads((ROOT / "tests/python_compat/cases.json").read_text())
        self.assertTrue(rows)
        self.assertEqual(len(rows), len({r["id"] for r in rows}))
        self.assertGreaterEqual(len(rows), 90)


if __name__ == "__main__":
    unittest.main()
