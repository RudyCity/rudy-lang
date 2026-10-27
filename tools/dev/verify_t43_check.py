#!/usr/bin/env python3
"""verify_t43_check.py - verifier for `rudy --check` (Task 43).

Writes small .rdy samples to a temp dir and asserts exit codes and
diagnostic text of `rudy --check <file>`. Exit 0 = all checks pass.

Usage: python tools/dev/verify_t43_check.py
"""
import os
import shutil
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUDY = os.path.join(REPO, "rudy.exe")

ok = 0
total = 0


def check(name, cond, detail=""):
    global ok, total
    total += 1
    if cond:
        ok += 1
        print("PASS:", name)
    else:
        print("FAIL:", name, "|", detail)


def run_check(src, name="sample.rdy"):
    d = tempfile.mkdtemp(prefix="t43_")
    path = os.path.join(d, name)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(src)
    try:
        r = subprocess.run([RUDY, "--check", path], capture_output=True,
                           text=True, errors="replace", timeout=60)
        return r.returncode, r.stdout, r.stderr
    finally:
        shutil.rmtree(d, ignore_errors=True)


CLEAN = """count: int = 42
ratio: float = 3.5
label: str = "rudy"
flag: bool = True
maybe: int | None = None
maybe2: int | None = 5
wide: int | str = "either"

def add(a: int, b: int) -> int:
    return a + b

def greet(name: str) -> str:
    return "hi " + name

def safe_len(s: str | None) -> int:
    if s is None:
        return 0
    return len(s)

def ping(when: str = "now") -> str:
    return "ping " + when

r1 = add(1, 2)
r2 = greet("bob")
r3 = safe_len(None)
r4 = ping()
count = 43
assert add(2, 3) == 5
"""

def main():
    rc, out, err = run_check(CLEAN)
    check("clean annotated program exits 0", rc == 0, "rc=%r err=%r" % (rc, err))
    check("clean prints OK line", "OK" in out, "out=%r" % out)

    rc, out, err = run_check('x: int = "s"\n')
    check("annotated assign str->int rejected (exit 2)", rc == 2, "rc=%r" % rc)
    check("annotated assign diagnostic mentions int", "[type]" in err and "int" in err, "err=%r" % err)

    rc, out, err = run_check('x: int = 5\nx = "s"\n')
    check("reassignment to annotated symbol rejected", rc == 2, "rc=%r err=%r" % (rc, err))

    rc, out, err = run_check("x: float = 5\n")
    check("int literal accepted for float (numeric tower)", rc == 0, "rc=%r err=%r" % (rc, err))

    rc, out, err = run_check("def f(a: int) -> int:\n    return \"s\"\n")
    check("literal return str against -> int rejected", rc == 2, "rc=%r err=%r" % (rc, err))

    rc, out, err = run_check("def f(a: int) -> int:\n    return\n")
    check("bare return against -> int rejected", rc == 2, "rc=%r err=%r" % (rc, err))

    rc, out, err = run_check("def f(a: int) -> int:\n    return 7\n")
    check("compatible literal return accepted", rc == 0, "rc=%r err=%r" % (rc, err))

    rc, out, err = run_check("def f(a: int, b: int) -> int:\n    return a + b\nf(1)\n")
    check("call arity too few rejected", rc == 2 and "at least" in err, "rc=%r err=%r" % (rc, err))

    rc, out, err = run_check("def f(a: int, b: int) -> int:\n    return a + b\nf(1, 2, 3)\n")
    check("call arity too many rejected", rc == 2 and "at most" in err, "rc=%r err=%r" % (rc, err))

    rc, out, err = run_check("def f(a: int, b: int) -> int:\n    return a + b\nf(\"s\", 2)\n")
    check("literal argument mismatch rejected", rc == 2 and "argument 1" in err, "rc=%r err=%r" % (rc, err))

    rc, out, err = run_check("def f(a: int, b: int) -> int:\n    return a + b\nf(1, 2)\n")
    check("compatible call accepted", rc == 0, "rc=%r err=%r" % (rc, err))

    rc, out, err = run_check("def f(a: int = 3) -> int:\n    return a\nf()\nf(1)\n")
    check("default param: zero-arg call accepted", rc == 0, "rc=%r err=%r" % (rc, err))

    rc, out, err = run_check("x = 10\ny = x + 1\nprint(y)\n")
    check("unannotated program is a gradual no-op", rc == 0, "rc=%r err=%r" % (rc, err))

    rc, out, err = run_check("def f(:\n")
    check("syntax error exits 65 (compile gate)", rc == 65, "rc=%r err=%r" % (rc, err))

    rc, out, err = run_check("f: int = (x => x + 1)\n")
    check("arrow value skipped gradually (no false positive)", rc == 0, "rc=%r err=%r" % (rc, err))

    rc, out, err = run_check('x: int = "s"\ny: str = 5\n', "two.rdy")
    check("two errors both reported, exit 2", rc == 2 and err.count("[type]") == 2, "rc=%r err=%r" % (rc, err))

    print("SUMMARY: %d / %d" % (ok, total))
    sys.exit(0 if ok == total else 1)


if __name__ == "__main__":
    main()
