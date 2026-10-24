#!/usr/bin/env python3
"""fix_p1_4_expected.py - correct the attribute_wide expected token.

a5 starts at 4 (self.a5 = 4), so after 300000 iterations of +2 it is
600004; result = a1(300000) + a5(600004) = 900004. The registry token said
900000, which flagged every correct run as WRONG-OUTPUT.
"""
import io

P = "benchmarks/run.py"
s = io.open(P, encoding="utf-8", newline="").read()
old = '"expected": "900000"'
new = '"expected": "900004"'
n = s.count(old)
s = s.replace(old, new)
io.open(P, "w", encoding="utf-8", newline="").write(s)
print("replaced:", n)
assert n == 1, "expected exactly one occurrence"
print("fixed attribute_wide expected token -> 900004")
