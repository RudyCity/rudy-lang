"""Ordinary two-native-integer strict LCM sign compatibility.

Set RUDY_COMPAT_BINARY to a native CLI. RUDY_CPYTHON315_ORACLE
selects the pinned reference; the current local CPython is only a smoke
comparator, not 3.15.2 certification.
"""
import os
import pathlib
import subprocess
import sys
import unittest

BINARY = pathlib.Path(os.environ.get("RUDY_COMPAT_BINARY", ""))
ORACLE = os.environ.get("RUDY_CPYTHON315_ORACLE", sys.executable)
OPPOSITE = [
    (-4, 6), (4, -6), (-21, 6), (21, -6), (-35, 14),
    (35, -14), (-3, 7), (3, -7), (-7, 1), (7, -1),
    (-8, 8), (8, -8), (-12, 15), (12, -15),
]
CONTROL = [(4, 6), (-4, -6), (12, 15), (-12, -15),
           (0, -6), (-6, 0), (0, 0), (1, 7), (-1, -7)]


@unittest.skipUnless(BINARY.is_file(), "Set RUDY_COMPAT_BINARY to a native executable")
class MathLcmMode(unittest.TestCase):
    def run_source(self, executable, dialect, source):
        result = subprocess.run([str(executable), "-B", *dialect, "-c", source],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        return result.stdout.strip()

    def source_for(self, pair, method):
        a, b = pair
        return f"import math; result = math.{method}({a}, {b}); print(result, type(result).__name__)"

    def test_strict_lcm_matches_numeric_oracle(self):
        for pair in OPPOSITE + CONTROL:
            with self.subTest(pair=pair):
                source = self.source_for(pair, "lcm")
                expected = self.run_source(ORACLE, [], source)
                self.assertEqual(self.run_source(BINARY.resolve(), ["--python"], source), expected)

    def test_default_historical_signed_result_retained(self):
        for pair in OPPOSITE + CONTROL:
            with self.subTest(pair=pair):
                source = self.source_for(pair, "lcm")
                answer, kind = self.run_source(ORACLE, [], source).split()
                self.assertEqual(kind, "int")
                value = int(answer)
                expected = -value if (pair[0] < 0) != (pair[1] < 0) else value
                self.assertEqual(self.run_source(BINARY.resolve(), [], source), f"{expected} int")

    def test_gcd_unchanged_in_both_modes(self):
        for pair in OPPOSITE + CONTROL:
            with self.subTest(pair=pair):
                source = self.source_for(pair, "gcd")
                expected = self.run_source(ORACLE, [], source)
                self.assertEqual(self.run_source(BINARY.resolve(), ["--python"], source), expected)
                self.assertEqual(self.run_source(BINARY.resolve(), [], source), expected)


if __name__ == "__main__":
    unittest.main()
