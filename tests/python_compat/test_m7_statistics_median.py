"""Focused native M7 statistics median tests (odd integer lists only).

Supply RUDY_COMPAT_BINARY; use RUDY_CPYTHON315_ORACLE for the pinned oracle.
Otherwise the current Python executable supplies a local smoke comparator,
not certification against CPython 3.15.2.
"""
import os
import pathlib
import subprocess
import sys
import unittest

BINARY = pathlib.Path(os.environ.get("RUDY_COMPAT_BINARY", ""))
ORACLE = os.environ.get("RUDY_CPYTHON315_ORACLE", sys.executable)
CASES = [
    ("odd_int", "[9, 1, 4]", "4 int", "4.0 float"),
    ("odd_negative", "[-5, -1, -9]", "-5 int", "-5.0 float"),
    ("single_int", "[7]", "7 int", "7.0 float"),
    ("duplicate_int", "[2, 2, 3]", "2 int", "2.0 float"),
    ("odd_float", "[1.0, 9.0, 4.5]", "4.5 float", "4.5 float"),
    ("even_int", "[7, 1, 4, 2]", "3.0 float", "3.0 float"),
    ("even_float", "[4.0, 1.0, 6.0, 2.5]", "3.25 float", "3.25 float"),
    ("mixed_float_center", "[1, 2.5, 5]", "2.5 float", "2.5 float"),
]


@unittest.skipUnless(BINARY.is_file(), "Set RUDY_COMPAT_BINARY to a built Rudy executable")
class StatisticsMedianMode(unittest.TestCase):
    def run_native(self, mode, source):
        args = [str(BINARY.resolve()), "-B"] + (["--python"] if mode == "strict" else [])
        result = subprocess.run(args + ["-c", source], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        return result.stdout.strip()

    def test_strict_matches_oracle(self):
        for name, data, strict, _ in CASES:
            with self.subTest(case=name):
                source = f"import statistics; result = statistics.median({data}); print(result, type(result).__name__)"
                cp = subprocess.run([ORACLE, "-B", "-c", source], capture_output=True, text=True, timeout=10)
                self.assertEqual(cp.returncode, 0, cp.stderr)
                self.assertEqual(cp.stdout.strip(), strict)
                self.assertEqual(self.run_native("strict", source), strict)

    def test_default_keeps_float_contract(self):
        for name, data, _, legacy in CASES:
            with self.subTest(case=name):
                source = f"import statistics; result = statistics.median({data}); print(result, type(result).__name__)"
                self.assertEqual(self.run_native("default", source), legacy)

    def test_native_integer_median_no_float_rounding(self):
        source = "import statistics; result = statistics.median([9007199254740995, 9007199254740991, 9007199254740993]); print(result, type(result).__name__)"
        expected = "9007199254740993 int"
        cp = subprocess.run([ORACLE, "-B", "-c", source], capture_output=True, text=True, timeout=10)
        self.assertEqual(cp.returncode, 0, cp.stderr)
        self.assertEqual(cp.stdout.strip(), expected)
        self.assertEqual(self.run_native("strict", source), expected)

    def test_list_unchanged(self):
        source = "import statistics; data = [9, 1, 4]; statistics.median(data); print(data)"
        self.assertEqual(self.run_native("strict", source), "[9, 1, 4]")
        self.assertEqual(self.run_native("default", source), "[9, 1, 4]")


if __name__ == "__main__":
    unittest.main()
