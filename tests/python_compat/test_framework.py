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
        # Windows SEH access violation signed and unsigned
        self.assertEqual(diff.classify_error({"exit_code": -1073741819, "stdout": "", "stderr": ""}), "CRASH")
        self.assertEqual(diff.classify_error({"exit_code": 3221225477, "stdout": "", "stderr": ""}), "CRASH")
        # Windows SEH heap corruption (0xC0000374)
        self.assertEqual(diff.classify_error({"exit_code": 3221226356, "stdout": "", "stderr": ""}), "CRASH")
        # POSIX SIGSEGV
        self.assertEqual(diff.classify_error({"exit_code": 139, "stdout": "", "stderr": ""}), "CRASH")
        # POSIX SIGABRT
        self.assertEqual(diff.classify_error({"exit_code": 134, "stdout": "", "stderr": ""}), "CRASH")
        # Windows MSVC CRT SIGABRT (128 + 22 = 150)
        self.assertEqual(diff.classify_error({"exit_code": 150, "stdout": "", "stderr": ""}), "CRASH")
        # Windows MSVC CRT abort() exit code 3 unconditionally CRASH
        self.assertEqual(diff.classify_error({"exit_code": 3, "stdout": "", "stderr": ""}), "CRASH")
        # C assertion failure text in stderr
        assert_res = {"exit_code": 1, "stdout": "", "stderr": "Assertion failed: ptr != NULL, file vm.c, line 42"}
        self.assertEqual(diff.classify_error(assert_res), "CRASH")

    def test_msvc_abort_false_pass_vector(self):
        # Finding 1.1: If an abort (exit code 3) happens and output contains 'SyntaxError',
        # it must STILL classify as CRASH, never falsely pass!
        abort_res = {"exit_code": 3, "stdout": "", "stderr": "Crash in SyntaxError parser: abort()"}
        self.assertEqual(diff.classify_error(abort_res), "CRASH")
        case = {"id": "test_neg", "category": "test", "mode": "negative", "expected_error": "SyntaxError"}
        cp_err = {"exit_code": 1, "stdout": "", "stderr": "SyntaxError: invalid", "timed_out": False, "truncated": False}
        status, reason = diff.evaluate_case(case, cp_err, abort_res)
        self.assertEqual(status, "FAIL")
        self.assertIn("interpreter_crash", reason)

    def test_rudy_fatal_crash_banner(self):
        # Finding 1.2: Rudy fatal crash signal handler banner must classify as CRASH
        crash_res = {
            "exit_code": 1,
            "stdout": "",
            "stderr": "[RUDY FATAL CRASH] Caught signal 11: SIGSEGV (Segmentation Fault / Access Violation)\nSource: raise SyntaxError",
            "timed_out": False,
        }
        self.assertEqual(diff.classify_error(crash_res), "CRASH")
        case = {"id": "test_crash", "category": "test", "mode": "negative", "expected_error": "SyntaxError"}
        cp_err = {"exit_code": 1, "stdout": "", "stderr": "SyntaxError: invalid", "timed_out": False, "truncated": False}
        status, reason = diff.evaluate_case(case, cp_err, crash_res)
        self.assertEqual(status, "FAIL")
        self.assertIn("interpreter_crash", reason)

    def test_assertion_in_stderr_when_exit_zero(self):
        # Finding 1.3: If assertion failure is in stderr, it must classify as CRASH even if code is 0
        res = {"exit_code": 0, "stdout": "42\n", "stderr": "Assertion failed: ptr != NULL\n"}
        self.assertEqual(diff.classify_error(res), "CRASH")

    def test_extended_exception_classification(self):
        err_res = {"exit_code": 1, "stdout": "", "stderr": "ZeroDivisionError: division by zero", "timed_out": False}
        self.assertEqual(diff.classify_error(err_res), "ZeroDivisionError")

        unbound_res = {"exit_code": 1, "stdout": "", "stderr": "UnboundLocalError: cannot access local", "timed_out": False}
        self.assertEqual(diff.classify_error(unbound_res), "UnboundLocalError")

    def test_reverse_traceback_exception_precedence(self):
        # Finding 1.4: In chained traceback, the final unhandled exception must be extracted
        output = "TypeError: during handling of ValueError\n\nRuntimeError: unhandled fatal error"
        res = {"exit_code": 1, "stdout": "", "stderr": output}
        self.assertEqual(diff.classify_error(res), "RuntimeError")

    def test_evaluate_case_positive_matrix(self):
        case = {"id": "test_div", "category": "test", "mode": "positive"}
        cp_ok = {"exit_code": 0, "stdout": "42\n", "stderr": "", "timed_out": False, "truncated": False}
        rd_ok = {"exit_code": 0, "stdout": "42\n", "stderr": "", "timed_out": False, "truncated": False}
        status, reason = diff.evaluate_case(case, cp_ok, rd_ok)
        self.assertEqual(status, "PASS")
        self.assertIsNone(reason)

        rd_diff = {"exit_code": 0, "stdout": "99\n", "stderr": "", "timed_out": False, "truncated": False}
        status, reason = diff.evaluate_case(case, cp_ok, rd_diff)
        self.assertEqual(status, "FAIL")
        self.assertEqual(reason, "stdout_mismatch")

    def test_false_pass_defense_on_positive_case(self):
        case = {"id": "test_pos_fixture", "category": "test", "mode": "positive"}
        cp_err = {"exit_code": 1, "stdout": "", "stderr": "SyntaxError: invalid", "timed_out": False, "truncated": False}
        rd_err = {"exit_code": 1, "stdout": "", "stderr": "SyntaxError: parse failed", "timed_out": False, "truncated": False}
        status, reason = diff.evaluate_case(case, cp_err, rd_err)
        self.assertEqual(status, "FAIL")
        self.assertIn("oracle_failed_on_positive_case", reason)

    def test_evaluate_case_negative_matrix(self):
        case = {"id": "test_neg", "category": "test", "mode": "negative", "expected_error": "SyntaxError"}
        cp_err = {"exit_code": 1, "stdout": "", "stderr": "SyntaxError: invalid", "timed_out": False, "truncated": False}
        rd_err = {"exit_code": 1, "stdout": "", "stderr": "SyntaxError: parse failed", "timed_out": False, "truncated": False}
        status, reason = diff.evaluate_case(case, cp_err, rd_err)
        self.assertEqual(status, "PASS")

        rd_other = {"exit_code": 1, "stdout": "", "stderr": "RuntimeError: unhandled", "timed_out": False, "truncated": False}
        status, reason = diff.evaluate_case(case, cp_err, rd_other)
        self.assertEqual(status, "FAIL")
        self.assertIn("exception_mismatch", reason)

        rd_ok = {"exit_code": 0, "stdout": "1\n", "stderr": "", "timed_out": False, "truncated": False}
        status, reason = diff.evaluate_case(case, cp_err, rd_ok)
        self.assertEqual(status, "FAIL")
        self.assertIn("rudy_failed_to_raise", reason)

    def test_bridge_contamination_detection(self):
        case = {"id": "test_bridge", "category": "test", "mode": "positive"}
        cp_ok = {"exit_code": 0, "stdout": "42\n", "stderr": "", "timed_out": False, "truncated": False}
        rd_bridged = {"exit_code": 0, "stdout": "42\n", "stderr": "using CPythonDynamicBridge fallback", "timed_out": False, "truncated": False}
        status, reason = diff.evaluate_case(case, cp_ok, rd_bridged)
        self.assertEqual(status, "FAIL")
        self.assertIn("bridge_contamination_detected", reason)

    def test_output_limit_enforcement(self):
        res = diff.invoke([sys.executable, "-c", "print('A' * 5000)"], timeout=3, limit=100)
        self.assertTrue(res["truncated"])
        self.assertEqual(len(res["stdout"]), 100)
        case = {"id": "test_trunc", "category": "test", "mode": "positive"}
        status, reason = diff.evaluate_case(case, res, res)
        self.assertEqual(status, "UNSUPPORTED")
        self.assertEqual(reason, "output_buffer_limit_exceeded")

    def test_timeout_classification(self):
        res = diff.invoke([sys.executable, "-c", "import time; time.sleep(10)"], timeout=0.2, limit=1024)
        self.assertTrue(res["timed_out"])
        self.assertIsNone(res["exit_code"])
        case = {"id": "test_time", "category": "test", "mode": "positive"}
        status, reason = diff.evaluate_case(case, res, res)
        self.assertEqual(status, "TIMEOUT")
        self.assertEqual(reason, "process_timeout_exceeded")

    def test_rudy_binary_identity_preflight_rejects_cpython(self):
        # Finding 3.3: Passing CPython as --rudy must be rejected by preflight check
        with self.assertRaises(RuntimeError) as cm:
            diff.verify_rudy_native_environment(sys.executable, timeout=3.0)
        self.assertIn("failed native identity verification", str(cm.exception))

    def test_full_version_tuple_comparison(self):
        # Finding 7.2: Verify full patch/micro version parsing
        self.assertEqual(diff.parse_version_tuple("3.15.2"), (3, 15, 2))
        self.assertEqual(diff.parse_version_tuple("3.15.0a1"), (3, 15, 0, 1))
        self.assertGreater(diff.parse_version_tuple("3.15.2"), diff.parse_version_tuple("3.15.1"))
        self.assertGreater(diff.parse_version_tuple("3.15.2"), diff.parse_version_tuple("3.15.0"))

    def test_error_line_number_extraction_rustc_style(self):
        # Finding 7.3: Extract line numbers from rustc-style error formatting
        res = {"exit_code": 1, "stdout": "", "stderr": "error: expected identifier\n --> <script>:42:10\n"}
        details = diff.extract_error_details(res)
        self.assertEqual(details["line"], 42)

    def test_provisional_oracle_skips_newer_cases(self):
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            cases = tmp / "cases.json"
            report = tmp / "report.json"
            cases.write_text(json.dumps([
                {"id": "feature_future", "category": "test",
                 "source": "print(123)", "minimum_oracle_version": "9.99.1"}
            ]))
            p = subprocess.run([sys.executable, str(RUNNER),
                                "--cpython", sys.executable,
                                "--rudy", str(ROOT / "build/Release/rudy.exe"),
                                "--target", "9.99.1", "--allow-provisional",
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
        self.assertGreaterEqual(len(rows), 110)


if __name__ == "__main__":
    unittest.main()
