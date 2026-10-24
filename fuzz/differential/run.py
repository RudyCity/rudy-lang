#!/usr/bin/env python3
"""run.py - differential execution harness (Grand Plan P1-5).

Generates seeded random programs (gen.py), renders each as .rdy and .py,
runs BOTH under Rudy and CPython, and compares stdout (+ exit codes).

Usage:
  python fuzz/differential/run.py --n 200 --seed 1000
  python fuzz/differential/run.py --n 50 --seed 9000 --keep
  python fuzz/differential/run.py --rudy build/Release/rudy.exe

Classification:
  PASS          stdout identical, both exit 0
  OUTPUT_DIFF   both ran, stdout differs        -> semantic divergence
  RUDY_CRASH    rudy exited nonzero             -> engine crash / exception
  RUDY_TIMEOUT  rudy exceeded --timeout
  PY_FAIL       CPython twin exited nonzero     -> GENERATOR bug (must be 0)
  PY_TIMEOUT    CPython twin exceeded timeout

Exit code: 0 iff every case PASS (parity 100%), else 1.

Report JSON: <outdir>/report_s<seed>_n<n>.json
Failing programs are kept as <outdir>/fail_s<seed>.rdy / .py
Passing programs are deleted unless --keep-all.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen  # noqa: E402


def norm(out):
    """Normalize stdout for comparison: unify newlines, strip trailing ws."""
    out = out.replace("\r\n", "\n").replace("\r", "\n")
    lines = [ln.rstrip() for ln in out.split("\n")]
    while lines and lines[-1] == "":
        lines.pop()
    return lines


def find_rudy(explicit):
    if explicit:
        return explicit
    root = os.path.dirname(os.path.dirname(HERE))  # repo root
    cands = [os.path.join(root, "build", "Release", "rudy.exe"),
             os.path.join(root, "build", "rudy.exe"),
             os.path.join(root, "rudy.exe"),
             os.path.join(root, "rudy")]
    for c in cands:
        if os.path.isfile(c):
            return c
    return "rudy"


def run_one(exe, path, timeout, cwd):
    try:
        p = subprocess.run([exe, path], capture_output=True, text=True,
                           encoding="utf-8", errors="replace",
                           timeout=timeout, cwd=cwd)
        return {"code": p.returncode,
                "out": norm(p.stdout),
                "err": (p.stderr or "")[-500:]}
    except subprocess.TimeoutExpired:
        return {"code": "TIMEOUT", "out": [], "err": ""}
    except OSError as e:
        return {"code": "OSERROR", "out": [], "err": str(e)[:200]}


def classify(r, p):
    if p["code"] == "TIMEOUT":
        return "PY_TIMEOUT"
    if p["code"] != 0:
        return "PY_FAIL"
    if r["code"] == "TIMEOUT":
        return "RUDY_TIMEOUT"
    if r["code"] == "OSERROR":
        return "RUDY_MISSING"
    if r["code"] != 0:
        return "RUDY_CRASH"
    if r["out"] != p["out"]:
        return "OUTPUT_DIFF"
    return "PASS"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--timeout", type=float, default=10)
    ap.add_argument("--rudy", default=None)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--keep-all", action="store_true",
                    help="keep .rdy/.py of passing cases too")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    outdir = a.outdir or os.path.join(HERE, "out")
    os.makedirs(outdir, exist_ok=True)
    rudy = find_rudy(a.rudy)
    cwd = os.path.dirname(os.path.dirname(HERE))
    pyexe = sys.executable

    counts = {}
    failures = []
    t0 = time.time()
    for i in range(a.n):
        seed = a.seed + i
        prog = gen.generate_program(seed)
        rdy_src = gen.render_rudy(prog)
        py_src = gen.render_python(prog)
        rdy_path = os.path.join(outdir, "case_s%d.rdy" % seed)
        py_path = os.path.join(outdir, "case_s%d.py" % seed)
        with open(rdy_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(rdy_src)
        with open(py_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(py_src)

        rr = run_one(rudy, rdy_path, a.timeout, cwd)
        rp = run_one(pyexe, py_path, a.timeout, cwd)
        cls = classify(rr, rp)
        counts[cls] = counts.get(cls, 0) + 1

        if cls != "PASS":
            failures.append({
                "seed": seed, "class": cls,
                "rudy_code": rr["code"], "py_code": rp["code"],
                "rudy_out": rr["out"][:40], "py_out": rp["out"][:40],
                "rudy_err": rr["err"][:300],
                "rdy": os.path.relpath(rdy_path, cwd),
                "py": os.path.relpath(py_path, cwd),
            })
            fr = os.path.join(outdir, "fail_s%d.rdy" % seed)
            fp = os.path.join(outdir, "fail_s%d.py" % seed)
            os.replace(rdy_path, fr)
            os.replace(py_path, fp)
        else:
            if a.keep_all:
                pass
            else:
                for pth in (rdy_path, py_path):
                    try:
                        os.remove(pth)
                    except OSError:
                        pass

        if not a.quiet and (i + 1) % 25 == 0:
            print("  [%d/%d] elapsed %.1fs" % (i + 1, a.n, time.time() - t0),
                  flush=True)

    total = a.n
    passed = counts.get("PASS", 0)
    parity = 100.0 * passed / total if total else 0.0
    dur = time.time() - t0

    report = {
        "tool": "fuzz/differential", "grand_plan_task": "P1-5",
        "seed": a.seed, "n": total,
        "rudy_binary": rudy, "python": sys.version.split()[0],
        "duration_s": round(dur, 1),
        "counts": counts,
        "parity_pct": round(parity, 2),
        "failures": failures[:50],
    }
    rpt = os.path.join(outdir, "report_s%d_n%d.json" % (a.seed, a.n))
    with open(rpt, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=1)

    print("")
    print("== differential parity report ==")
    print("rudy binary : %s" % rudy)
    print("cases       : %d (seeds %d..%d)" % (total, a.seed,
                                              a.seed + a.n - 1))
    print("duration    : %.1fs" % dur)
    for k in sorted(counts):
        print("  %-13s %d" % (k, counts[k]))
    print("PARITY      : %.1f%%" % parity)
    print("report      : %s" % os.path.relpath(rpt, cwd))
    if failures:
        print("first failures:")
        for f in failures[:5]:
            print("  seed %d %s (rudy_code=%s py_code=%s)" %
                  (f["seed"], f["class"], f["rudy_code"], f["py_code"]))
            for ln_r, ln_p in zip(f["rudy_out"][:3], f["py_out"][:3]):
                if ln_r != ln_p:
                    print("    rudy: %r" % ln_r)
                    print("    py  : %r" % ln_p)
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
