"""Ordinary valid civil calendar weekdays, strict/default dialect contract.

Set RUDY_COMPAT_BINARY to the built native CLI. RUDY_CPYTHON315_ORACLE
selects the pinned oracle, otherwise the current local CPython is a smoke
comparator only, not 3.15.2 certification.
"""
import os
import pathlib
import subprocess
import sys
import unittest

BINARY = pathlib.Path(os.environ.get("RUDY_COMPAT_BINARY", ""))
ORACLE = os.environ.get("RUDY_CPYTHON315_ORACLE", sys.executable)
WEEK = [(2024, 1, day) for day in range(1, 8)]
CIVIL = [
    (1, 1, 1), (1582, 10, 15), (1899, 12, 31), (1900, 2, 28),
    (1900, 3, 1), (1999, 12, 31), (2000, 2, 29), (2000, 3, 1),
    (2020, 2, 29), (2024, 2, 29), (2099, 12, 31), (2100, 3, 1),
    (2400, 2, 29), (9999, 12, 31),
]
LEGACY = WEEK + [(1999, 12, 31), (2000, 2, 29), (2020, 2, 29), (2024, 2, 29)]


@unittest.skipUnless(BINARY.is_file(), "Set RUDY_COMPAT_BINARY to a native executable")
class CalendarWeekdayMode(unittest.TestCase):
    def run_source(self, executable, dialect, source, timezone=None):
        env = os.environ.copy()
        if timezone is not None:
            env["TZ"] = timezone
        result = subprocess.run([str(executable), "-B", *dialect, "-c", source],
                                capture_output=True, text=True, timeout=10, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        return result.stdout.strip()

    def source_for(self, date, oracle=False):
        y, m, d = date
        # CPython 3.12+ may return the Day IntEnum. This limited candidate
        # matches its integer value, not the full enum/module surface.
        output = "print(int(result))" if oracle else "print(result, type(result).__name__)"
        return f"import calendar; result = calendar.weekday({y}, {m}, {d}); {output}"

    def test_strict_valid_weekdays(self):
        for date in WEEK + CIVIL:
            with self.subTest(date=date):
                source = self.source_for(date)
                reference = self.run_source(ORACLE, [], self.source_for(date, oracle=True), "UTC0")
                self.assertEqual(self.run_source(BINARY.resolve(), ["--python"], source, "UTC0"), f"{reference} int")

    def test_default_sunday_zero_unchanged(self):
        for date in LEGACY:
            with self.subTest(date=date):
                source = self.source_for(date)
                reference = self.run_source(ORACLE, [], self.source_for(date, oracle=True), "UTC0")
                expected = f"{(int(reference) + 1) % 7} int"
                self.assertEqual(self.run_source(BINARY.resolve(), [], source, "UTC0"), expected)

    def test_strict_timezone_independent_valid_dates(self):
        for date in [(2020, 2, 29), (2024, 3, 10), (2024, 11, 3)]:
            source = self.source_for(date)
            reference = self.run_source(ORACLE, [], self.source_for(date, oracle=True), "UTC0")
            for timezone in ("UTC0", "PST8PDT", "JST-9"):
                with self.subTest(date=date, timezone=timezone):
                    self.assertEqual(self.run_source(BINARY.resolve(), ["--python"], source, timezone), f"{reference} int")


if __name__ == "__main__":
    unittest.main()
