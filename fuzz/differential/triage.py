#!/usr/bin/env python3
"""triage.py - compact triage of differential failures (kept fail_s* files).

For every out/fail_s*.rdy: rerun rudy + python twin, then print:
  - first divergent stdout line pair (OUTPUT_DIFF)
  - rudy stderr tail (RUDY_CRASH)
  - twin output tail (RUDY_TIMEOUT context)
"""
import glob
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
ROOT = os.path.dirname(os.path.dirname(HERE))


def norm(s):
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    return [ln.rstrip() for ln in s.split("\n")]


def run(exe, path):
    try:
        p = subprocess.run([exe, path], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=8,
                           cwd=ROOT)
        return p.returncode, norm(p.stdout), (p.stderr or "")[-400:]
    except subprocess.TimeoutExpired:
        return "TIMEOUT", [], ""
    except OSError as e:
        return "OSERROR", [], str(e)


def rudy_exe():
    for c in (os.path.join(ROOT, "build", "Release", "rudy.exe"),
              os.path.join(ROOT, "rudy.exe")):
        if os.path.isfile(c):
            return c
    return "rudy"


def src_line(path, needle_out):
    """Find source lines whose print likely produced needle_out tokens."""
    try:
        src = open(path, encoding="utf-8", errors="replace").read().splitlines()
    except OSError:
        return []
    hits = []
    for i, ln in enumerate(src):
        for tok in re.findall(r"-?\d+", needle_out)[:2]:
            if tok and tok in ln:
                hits.append("%4d: %s" % (i + 1, ln.strip()[:100]))
                break
    return hits[-2:]


def main():
    rudy = rudy_exe()
    pyexe = sys.executable
    files = sorted(glob.glob(os.path.join(OUT, "fail_s*.rdy")),
                   key=lambda p: int(re.search(r"s(\d+)", p).group(1)))
    for f in files:
        seed = re.search(r"s(\d+)", f).group(1)
        twin = f[:-4] + ".py"
        rc, rout, rerr = run(rudy, f)
        pc, pout, _ = run(pyexe, twin)
        print("== seed %s  rudy_code=%s py_code=%s" % (seed, rc, pc))
        if rc == "TIMEOUT":
            print("   rudy TIMEOUT; twin tail: %r" % (pout[-2:],))
            for h in src_line(f, pout[-1] if pout else ""):
                print("   " + h)
        elif rc != 0:
            tail = [ln for ln in rerr.splitlines() if ln.strip()][-3:]
            for ln in tail:
                print("   rudy_err| " + ln.strip()[:110])
        else:
            diff_at = None
            for i in range(max(len(rout), len(pout))):
                a = rout[i] if i < len(rout) else "<none>"
                b = pout[i] if i < len(pout) else "<none>"
                if a != b:
                    diff_at = i
                    print("   first diff @line %d:" % (i + 1))
                    print("   rudy| %r" % a[:110])
                    print("   py  | %r" % b[:110])
                    break
            if diff_at is not None:
                needle = pout[diff_at] if diff_at < len(pout) else ""
                for h in src_line(f, needle):
                    print("   " + h)
        print()


if __name__ == "__main__":
    sys.exit(main())
