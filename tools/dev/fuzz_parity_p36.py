#!/usr/bin/env python3
"""fuzz_parity_p36.py - deterministic differential fuzz: rudy vs CPython.

Generates random programs from the shared Rudy/Python subset (int arithmetic,
string ops, list/dict literals + indexing, len/str/min/max), runs each on
rudy and on the local Python, and compares normalized stdout exactly.

Usage: python tools/dev/fuzz_parity_p36.py [seeds] [programs-per-seed]
Exit 0 only when every program agrees.
"""

import os
import random
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUDY = os.path.join(REPO, "rudy.exe")


def gen_program(rng, n):
    """Emit n statements over a small set of variables."""
    lines = []
    vars_ = []
    for i in range(n):
        kind = rng.randrange(8)
        if kind == 0 or not vars_:
            v = f"v{i}"
            a = rng.randrange(-1000, 1000)
            b = rng.randrange(-100, 100) or 7
            lines.append(f"{v} = {a} + {b} * {rng.randrange(1, 50)}")
            vars_.append(v)
        elif kind == 1:
            v = f"s{i}"
            words = ["ab", "cd", "xy", "q"]
            lines.append(f'{v} = "{rng.choice(words)}" * {rng.randrange(0, 4)}')
            vars_.append(v)
        elif kind == 2:
            v = rng.choice(vars_)
            lines.append(f"print({v})")
        elif kind == 3:
            lst = "[" + ", ".join(str(rng.randrange(-50, 50))
                                  for _ in range(rng.randrange(1, 6))) + "]"
            lines.append(f"print(len({lst}), {lst}[{rng.randrange(0, 3)}])")
        elif kind == 4:
            d = "{" + ", ".join(f'"{chr(97 + j)}": {rng.randrange(1, 99)}'
                                for j in range(rng.randrange(1, 4))) + "}"
            key = rng.choice("abc")
            lines.append(f"print({d}.get(\"{key}\"))")
        elif kind == 5:
            a = rng.randrange(-100, 100)
            b = rng.randrange(-9, 9) or 3
            lines.append(f"print({a} // {b}, {a} % {b})")
        elif kind == 6:
            a = rng.randrange(-20, 20)
            b = rng.randrange(-20, 20)
            lines.append(f"print(min({a}, {b}), max({a}, {b}), abs({a}))")
        else:
            v = f"s{i}"
            parts = " + ".join(f'"{rng.choice(["x", "y", "zz"])}"'
                               for _ in range(rng.randrange(2, 4)))
            lines.append(f"{v} = {parts}")
            lines.append(f"print(len({v}), {v})")
    return "\n".join(lines) + "\n", vars_


def normalize(out):
    toks = []
    for line in out.strip().splitlines():
        for t in line.split():
            tl = t.lower()
            if tl == "true":
                toks.append("true")
            elif tl == "false":
                toks.append("false")
            else:
                toks.append(t)
    return toks


def run_one(src):
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".rdy", delete=False,
                                     dir=REPO, encoding="utf-8") as f:
        f.write(src)
        path = f.name
    try:
        r = subprocess.run([RUDY, path], capture_output=True, text=True,
                           timeout=30, cwd=REPO, errors="replace")
        return r.stdout
    finally:
        os.unlink(path)


def main():
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    per_seed = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    total = mism = 0
    for seed in range(1000, 1000 + seeds):
        rng = random.Random(seed)
        for i in range(per_seed):
            src, _ = gen_program(rng, rng.randrange(6, 14))
            py = subprocess.run([sys.executable, "-c", src], capture_output=True,
                                text=True, timeout=30, errors="replace").stdout
            ry = run_one(src)
            total += 1
            if normalize(py) != normalize(ry):
                mism += 1
                if mism <= 3:
                    print(f"MISMATCH seed={seed} n={i}")
                    print("SRC:", src)
                    print("PY:", normalize(py)[:12])
                    print("RY:", normalize(ry)[:12])
        print(f"seed {seed}: {per_seed - sum(1 for _ in [0]) * 0} done "
              f"(cum mismatches: {mism}/{total})", flush=True)
    print(f"[t36-fuzz] {'PARITY 100%' if mism == 0 else 'MISMATCHES %d' % mism} "
          f"({total - mism}/{total})")
    return 0 if mism == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
