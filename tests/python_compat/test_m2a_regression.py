#!/usr/bin/env python3
"""Targeted native regression test suite for Milestone M2-A:
CPython 3.15.2 Numeric Semantics in Rudy Native Runtime.

Tests:
1. Python boolean numeric subtype (arithmetic, bitwise, unary, comparisons, isinstance, issubclass)
2. Hash invariant & dict key coalescing (hash(True) == hash(1) == hash(1.0), len == 1)
3. Builtin divmod contract (tuple return (q, r), negative floor, ZeroDivisionError)
4. Small int constant folding & overflow UB guard (negative pow, zero exp)
5. Rudy mode preservation (standard .rdy execution unaffected)
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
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


class TestM2ANumericSemantics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not RUDY_EXE.exists():
            raise unittest.SkipTest(f"Rudy executable not found at {RUDY_EXE}")

    # 1. Boolean Numeric Subtype
    def test_bool_arithmetic_addition_subtraction(self):
        code = "print(True + 1, 1 + True, True + True, False + False, True - True, False - 1)"
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        self.assertEqual(out.strip(), "2 2 2 0 0 -1")

    def test_bool_multiplication_division_modulo(self):
        code = "print(True * 5, False * 10, True // 2, True % 2, 10 // True, 10 % True)"
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        self.assertEqual(out.strip(), "5 0 0 1 10 0")

    def test_bool_bitwise_and_shifts(self):
        code = "print(True << 2, True >> 1, True & 1, True | 2, True ^ 1, False ^ 1)"
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        self.assertEqual(out.strip(), "4 0 1 3 0 1")

    def test_bool_unary_operations(self):
        code = "print(~True, ~False, -True, -False, +True, +False)"
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        self.assertEqual(out.strip(), "-2 -1 -1 0 1 0")

    def test_bool_power_operations(self):
        code = "print(2 ** True, 2 ** False, True ** 10, False ** 10, False ** 0)"
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        self.assertEqual(out.strip(), "2 1 1 0 1")

    def test_bool_cross_numeric_equality(self):
        code = "print(True == 1, False == 0, True == 1.0, False == 0.0, True != 0.0, False != 1.0)"
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        self.assertEqual(out.strip(), "True True True True True True")

    def test_bool_isinstance_and_issubclass(self):
        code = "print(isinstance(True, int), isinstance(False, int), isinstance(1, bool), issubclass(bool, int), issubclass(int, bool))"
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        self.assertEqual(out.strip(), "True True False True False")

    def test_issubclass_tuple_targets(self):
        code = "print(issubclass(bool, (int, str)), issubclass(int, (bool, float)), isinstance(True, (str, int)))"
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        self.assertEqual(out.strip(), "True False True")

    # 2. Hash Invariant & Dict Key Coalescing
    def test_hash_invariants_bool_int_float(self):
        code = "print(hash(True) == hash(1) == hash(1.0), hash(False) == hash(0) == hash(0.0))"
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        self.assertEqual(out.strip(), "True True")

    def test_dict_key_coalescing_true_one(self):
        code = "d = {True: 'T', 1: 'I', 1.0: 'F'}\nprint(len(d), d[True], d[1], d[1.0])"
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        self.assertEqual(out.strip(), "1 F F F")

    def test_dict_key_coalescing_false_zero(self):
        code = "d = {False: 'F', 0: 'Z', 0.0: 'FL'}\nprint(len(d), d[False], d[0], d[0.0])"
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        self.assertEqual(out.strip(), "1 FL FL FL")

    # 3. Builtin divmod Contract
    def test_divmod_tuple_return(self):
        code = "res = divmod(17, 5)\nprint(res, isinstance(res, tuple), len(res), res[0], res[1])"
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        self.assertEqual(out.strip(), "(3, 2) True 2 3 2")

    def test_divmod_negative_floor_modulo(self):
        code = "print(divmod(17, 5), divmod(-17, 5), divmod(17, -5), divmod(-17, -5))"
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        self.assertEqual(out.strip(), "(3, 2) (-4, 3) (-4, -3) (3, -2)")

    def test_divmod_bool_operands(self):
        code = "print(divmod(True, 1), divmod(10, True), divmod(False, 5))"
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        self.assertEqual(out.strip(), "(1, 0) (10, 0) (0, 0)")

    def test_divmod_zero_division_guard(self):
        code = "divmod(10, 0)"
        rc, out, err = run_rudy(code)
        self.assertNotEqual(rc, 0)
        self.assertIn("ZeroDivisionError", err + out)

    # 4. Small Int Constant Folding & Overflow UB Guards
    def test_pow_negative_exponent_float(self):
        code = "print(2 ** -2, 2 ** -1, 10 ** -2)"
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        self.assertEqual(out.strip(), "0.25 0.5 0.01")

    def test_pow_zero_and_one_identities(self):
        code = "print(0 ** 0, 1 ** 100, (-1) ** 3, (-1) ** 4)"
        rc, out, err = run_rudy(code)
        self.assertEqual(rc, 0, f"Error: {err}")
        self.assertEqual(out.strip(), "1 1 -1 1")

    # 5. Rudy Native Mode Preservation
    def test_rudy_mode_unaffected(self):
        code = "a = 10; b = 20; print(a + b)"
        rc, out, err = run_rudy(code, python_mode=False)
        self.assertEqual(rc, 0, f"Error: {err}")
        self.assertEqual(out.strip(), "30")


if __name__ == "__main__":
    unittest.main(verbosity=2)
