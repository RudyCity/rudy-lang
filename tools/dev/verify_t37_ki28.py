#!/usr/bin/env python3
"""verify_t37_ki28.py - KI-28 verify oracle (Task 37).

Repro from KNOWN-ISSUES KI-28: the module chunk's OP_CLOSURE for a `def`
was tagged with the line AFTER the body (parser.previous had advanced past
it), so breakpoints on the def line bound to the following statement.

Probes (written to a temp dir, checked with `rudy --disassemble`):
  p1 def     : def f(): / return 5 / x = f() / print(x) -> OP_CLOSURE <f> line 1
  p2 class   : class C: / def m(self): ... -> OP_METHOD <m> line 2
  p3 lambda  : f = lambda a: a + 1 -> OP_CLOSURE <lambda> line 1
  p4 localdef: def outer(): / def inner(): ... -> inner OP_CLOSURE line 2
               (only checked when the disassembler recurses into chunks)

Row format: "%04d " offset, then either "%4d " line or "   | " (same line
as previous row). OP_CLOSURE/OP_METHOD rows are matched by name; `|`
inherits the previous row's line.

Usage: python tools/dev/verify_t37_ki28.py [path-to-rudy-exe]
Exit 0 = all probes pass.
"""

import os
import re
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUDY = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "rudy.exe")

PROBES = [
    ("p1-def-line1",
     "def f():\n    return 5\nx = f()\nprint(x)\n",
     ("OP_CLOSURE", 1)),
    ("p2-method-line2",
     "class C:\n    def m(self):\n        return 1\n\nC().m()\n",
     ("OP_METHOD", 2)),
    ("p3-lambda-line1",
     "f = lambda a: a + 1\nprint(f(1))\n",
     ("OP_CLOSURE", 1)),
    ("p5-lambda-multiline",
     "x = map(lambda a: a +\n        1, [1, 2])\nprint(list(x))\n",
     ("OP_CLOSURE", 1)),
]

ROW = re.compile(r"^(\d{4}) (.+)$")


def parse_rows(text):
    """Yield (offset, line, rowtext) with `|` continuation resolved."""
    rows = []
    last_line = None
    for raw in text.splitlines():
        m = ROW.match(raw)
        if not m:
            continue
        rest = m.group(2)
        st = rest.strip()
        if st.startswith("|"):
            # continuation row: same line as the previous instruction
            if last_line is None:
                continue
            rows.append((int(m.group(1)), last_line, st))
        else:
            try:
                line = int(st.split(" ", 1)[0])
            except ValueError:
                continue
            last_line = line
            rows.append((int(m.group(1)), line, st))
    return rows


def first_row(rows, opname):
    for off, line, st in rows:
        toks = st.split()
        # numbered rows: [<line>, OP_X, ...]; continuation rows: ["|", OP_X, ...]
        if len(toks) < 2:
            continue
        if toks[1] == opname:
            return line, st
    return None, None


def run_probe(name, src, want_op, want_line, tmpdir):
    path = os.path.join(tmpdir, "t37_%s.rdy" % name)
    with open(path, "w", newline="") as f:
        f.write(src)
    proc = subprocess.run([RUDY, "--disassemble", path],
                          capture_output=True, text=True, timeout=60)
    out = proc.stdout or ""
    rows = parse_rows(out)
    got, rowtext = first_row(rows, want_op)
    ok = got == want_line
    print("[t37-ki28] %s: %s %s-line want=%d got=%s %s"
          % (name, want_op, "line" if ok else "ROW-FAIL", want_line, got,
             "OK" if ok else "| row=%r" % (rowtext,)))
    if not ok:
        print("--- disasm tail ---")
        tail = "\n".join(out.splitlines()[-25:])
        print(tail)
    return ok


def main():
    if not os.path.exists(RUDY):
        print("[t37-ki28] rudy binary not found: %s" % RUDY)
        return 2
    fails = 0
    with tempfile.TemporaryDirectory(prefix="t37_ki28_") as tmpdir:
        for name, src, (want_op, want_line) in PROBES:
            if not run_probe(name, src, want_op, want_line, tmpdir):
                fails += 1
    total = len(PROBES)
    print("[t37-ki28] verify %s (%d/%d passed)"
          % ("PASS" if fails == 0 else "FAIL", total - fails, total))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
