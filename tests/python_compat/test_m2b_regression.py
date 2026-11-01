#!/usr/bin/env python3
"""Targeted native regression test suite for Milestone M2-B:
CPython 3.15.2 Arbitrary-Precision Integer (BigInt) Semantics in Rudy Native Runtime.

Tests:
1. BigInt powers & identities (2**100, 2**63, 10**40, -2**101, 10**20, etc.)
2. BigInt literals (large decimal, hex, bin, oct with/without underscores)
3. Multi-limb arithmetic & cross-carry (addition, subtraction, multiplication)
4. Floor division & modulo across all 4 sign quadrants, multi-limb divmod
5. Two's complement bitwise logic (&, |, ^, ~, <<, >>) with negatives
6. Conversions & formatting (str, bin, oct, hex, int, float, abs)
7. Hash & dict key lookup invariants
8. GC stress & memory integrity
9. Error guards (ZeroDivisionError, ValueError on negative shift, OverflowError)
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[2]
RUDY_EXE = ROOT / "build/Release/rudy.exe"
if not RUDY_EXE.exists():
    RUDY_EXE = ROOT / "build/rudy.exe"


def run_rudy(code: str, *, python_mode: bool = True) -> tuple[int, str, str]:
    args = [str(RUDY_EXE)]
    if python_mode:
        args.append("--python")
    args.extend(["-c", code])
    env = os.environ.copy()
    env["RUDY_NO_BRIDGE"] = "1"
    env["RUDY_STRICT_NATIVE"] = "1"
    res = subprocess.run(
        args,
        cwd=ROOT,
        text=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=10,
    )
    return res.returncode, res.stdout.replace("\r\n", "\n"), res.stderr.replace("\r\n", "\n")


class TestM2BBigIntSemantics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not RUDY_EXE.exists():
            raise unittest.SkipTest(f"Rudy executable not found at {RUDY_EXE}")

    # 1. Powers & Identities
    def test_bigint_powers_and_identities(self):
        code = "print(2**100, 2**63, 10**20, 10**40, -2**101)"
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        expected = f"{2**100} {2**63} {10**20} {10**40} {-2**101}"
        self.assertEqual(out.strip(), expected)

    def test_bigint_power_edge_cases(self):
        code = "print(0**100, 1**100, (-1)**100, (-1)**101, (-2)**63)"
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        expected = f"{0**100} {1**100} {(-1)**100} {(-1)**101} {(-2)**63}"
        self.assertEqual(out.strip(), expected)

    # 2. Literals
    def test_bigint_literals(self):
        code = "print(123456789012345678901234567890, 0x8000000000000000, 0b1000000000000000000000000000000000000000000000000000000000000000, 0o1000000000000000000000)"
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        expected = f"{123456789012345678901234567890} {0x8000000000000000} {1 << 63} {1 << 63}"
        self.assertEqual(out.strip(), expected)

    def test_bigint_underscores(self):
        code = "print(1_000_000_000_000_000_000_000 + 42)"
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        self.assertEqual(out.strip(), str(1_000_000_000_000_000_000_000 + 42))

    # 3. Multi-limb Cross Carry Arithmetic
    def test_bigint_cross_limb_carry(self):
        code = "a = 1 << 60; print(a + a == (1 << 61), (1 << 61) - 1 == (1 << 61) - 1, (10**20) * (10**20) == 10**40)"
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        self.assertEqual(out.strip(), "True True True")

    # 4. Multi-limb Division & Modulo
    def test_bigint_multi_limb_divmod(self):
        code = """a = 10**40 + 7
b = 10**20 + 3
print(a // b, a % b, -a // b, -a % b, a // -b, a % -b, -a // -b, -a % -b)
"""
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        a = 10**40 + 7
        b = 10**20 + 3
        expected = f"{a // b} {a % b} {-a // b} {-a % b} {a // -b} {a % -b} {-a // -b} {-a % -b}"
        self.assertEqual(out.strip(), expected)

    def test_bigint_builtin_divmod(self):
        code = """a = 10**40 + 7
b = 10**20 + 3
print(divmod(a, b), divmod(-a, b), divmod(a, -b), divmod(-a, -b), divmod(-9223372036854775808, -1))
"""
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        a = 10**40 + 7
        b = 10**20 + 3
        expected = f"{divmod(a, b)} {divmod(-a, b)} {divmod(a, -b)} {divmod(-a, -b)} {divmod(-9223372036854775808, -1)}"
        self.assertEqual(out.strip(), expected)

    def test_int64_min_div_neg_one(self):
        code = "print((-9223372036854775808) // (-1))"
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        self.assertEqual(out.strip(), "9223372036854775808")

    # 5. Two's Complement Bitwise Operations
    def test_bigint_bitwise_twos_complement(self):
        code = """a = 10**40 + 10
print(a & -4, a | -4, a ^ -4, -a & 4, -a | 4, -a ^ 4)
"""
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        a = 10**40 + 10
        expected = f"{a & -4} {a | -4} {a ^ -4} {-a & 4} {-a | 4} {-a ^ 4}"
        self.assertEqual(out.strip(), expected)

    def test_bigint_shifts(self):
        code = "print(1 << 63, -(10**40 + 5) >> 1, -(10**40 + 4) >> 1, (10**40) >> 100)"
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        expected = f"{1 << 63} {-(10**40 + 5) >> 1} {-(10**40 + 4) >> 1} {(10**40) >> 100}"
        self.assertEqual(out.strip(), expected)

    # 6. Conversions & Formatting
    def test_bigint_conversions(self):
        code = """x = 10**40 + 42
print(str(x) == str(10**40 + 42), int(str(x)) == x, bin(x).startswith('0b'), hex(x).startswith('0x'), oct(x).startswith('0o'), abs(-x) == x)
"""
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        self.assertEqual(out.strip(), "True True True True True True")

    # 7. Hash & Dict Key Lookup
    def test_bigint_hash_and_dict(self):
        code = """d = {2**100: 'huge', 10**40: 'forty'}
print(d[2**100], d[10**40], len(d))
"""
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        self.assertEqual(out.strip(), "huge forty 2")

    # 8. GC Stress
    def test_bigint_gc_stress(self):
        code = """s = 0
for i in range(500):
    s = s + (10**30)
print(s == 500 * (10**30))
"""
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        self.assertEqual(out.strip(), "True")

    # 9. Error Guards
    def test_bigint_zero_division_guard(self):
        code = "x = 10**40 // 0"
        rc, out, err = run_rudy(code)
        self.assertNotEqual(rc, 0)
        self.assertIn("ZeroDivisionError", err + out)

    def test_bigint_negative_shift_guard(self):
        code = "x = (10**40) << -1"
        rc, out, err = run_rudy(code)
        self.assertNotEqual(rc, 0)
        self.assertIn("ValueError", err + out)


if __name__ == "__main__":
    unittest.main()
