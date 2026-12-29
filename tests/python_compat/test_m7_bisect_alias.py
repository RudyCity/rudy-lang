"""Ordinary two-argument strict numeric bisect alias compatibility.

Set RUDY_COMPAT_BINARY to a built native CLI. RUDY_CPYTHON315_ORACLE
selects the pinned reference; the current local CPython is a smoke
comparator, not 3.15.2 certification.
"""
import os
import pathlib
import subprocess
import sys
import unittest

BINARY = pathlib.Path(os.environ.get("RUDY_COMPAT_BINARY", ""))
ORACLE = os.environ.get("RUDY_CPYTHON315_ORACLE", sys.executable)
ORDINARY = [
    ([], 2), ([5], 5), ([5], 4), ([5], 6),
    ([1, 2, 2, 3], 2), ([1, 2, 3], 2),
    ([1, 2, 2, 3], 0), ([1, 2, 2, 3], 4),
    ([-5, -2, -2, 0], -2), ([-5, -2, 0], -3),
    ([0, 0, 0, 0], 0), ([1, 3, 5], 4),
    ([1.0, 2.5, 2.5, 3.0], 2.5), ([-3.0, -1.5, -1.5, 0.0], -1.5),
    ([0.25, 0.75, 1.25], 1.0), ([0.0, 0.0, 1.25], 0.0),
    ([-2, -1.5, 0, 2.5, 3], 2.5), ([-3, -1.0, 2, 2.0, 4], 2),
    ([-3, -1.0, 2, 2.0, 4], 2.0),
    ([1, 2.0, 4.5], 3),
]
EXACT_INTS = [
    ([9007199254740991, 9007199254740993, 9007199254740993, 9007199254740995], 9007199254740993),
    ([9007199254740991, 9007199254740993, 9007199254740995], 9007199254740992),
    ([-9007199254740995, -9007199254740993, -9007199254740991], -9007199254740993),
]


@unittest.skipUnless(BINARY.is_file(), "Set RUDY_COMPAT_BINARY to a native executable")
class BisectAliasMode(unittest.TestCase):
    def run_source(self, executable, dialect, source):
        result = subprocess.run([str(executable), "-B", *dialect, "-c", source],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        return result.stdout.strip()

    def source_for(self, data, target, method):
        return f"import bisect; a = {data!r}; result = bisect.{method}(a, {target!r}); print(result, type(result).__name__); print(a)"

    def test_strict_right_alias(self):
        for data, target in ORDINARY + EXACT_INTS:
            with self.subTest(data=data, target=target):
                source = self.source_for(data, target, "bisect")
                reference = self.run_source(ORACLE, [], source)
                self.assertEqual(self.run_source(BINARY.resolve(), ["--python"], source), reference)

    def test_default_left_alias_unchanged(self):
        for data, target in ORDINARY:
            with self.subTest(data=data, target=target):
                source = self.source_for(data, target, "bisect")
                reference = self.run_source(ORACLE, [], self.source_for(data, target, "bisect_left"))
                self.assertEqual(self.run_source(BINARY.resolve(), [], source), reference)

    def test_explicit_left_unchanged(self):
        for data, target in ORDINARY:
            with self.subTest(data=data, target=target):
                source = self.source_for(data, target, "bisect_left")
                reference = self.run_source(ORACLE, [], source)
                self.assertEqual(self.run_source(BINARY.resolve(), ["--python"], source), reference)
                self.assertEqual(self.run_source(BINARY.resolve(), [], source), reference)

    def test_ordinary_insort_retained(self):
        source = "import bisect; a = [1, 2, 2, 4]; bisect.insort(a, 2); print(a)"
        expected = "[1, 2, 2, 2, 4]"
        self.assertEqual(self.run_source(BINARY.resolve(), [], source), expected)
        self.assertEqual(self.run_source(BINARY.resolve(), ["--python"], source), expected)


if __name__ == "__main__":
    unittest.main()
