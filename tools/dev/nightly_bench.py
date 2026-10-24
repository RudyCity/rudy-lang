#!/usr/bin/env python3
"""nightly_bench.py - P1-2 regression gate wrapper for the dev machine.

Runs the micro-suite against the freshly-built binary, gates it against
benchmarks/results/baseline.json, rolls the baseline forward on PASS, and
appends one history line per run.

Usage:
  python tools/dev/nightly_bench.py            # gate current build/Release/rudy.exe
  python tools/dev/nightly_bench.py --build    # rebuild first (cmake --build)
  python tools/dev/nightly_bench.py --capture  # skip gate, just re-capture baseline

Exit codes mirror benchmarks/run.py: 0 pass, 1 regression, 2 harness error.
"""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "benchmarks" / "run.py"
RESULTS = ROOT / "benchmarks" / "results"
BASELINE = RESULTS / "baseline.json"
HISTORY = RESULTS / "history.log"


def sh(cmd, **kw):
    print("+", " ".join(cmd))
    return subprocess.run(cmd, cwd=str(ROOT), **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="rebuild before benching")
    ap.add_argument("--capture", action="store_true",
                    help="skip gate; re-capture baseline from this run")
    args = ap.parse_args()

    if args.build:
        b = sh(["cmake", "--build", "build", "--config", "Release", "--target", "rudy"])
        if b.returncode != 0:
            print("BUILD FAILED")
            return 2

    cmd = [sys.executable, str(RUN), "--rudy", "build/Release/rudy.exe"]
    if args.capture or not BASELINE.exists():
        cmd += ["--save-baseline"]
    else:
        # Gate mode: compare only. The anchor never rolls from a gate run -
        # rolling would let a noisy run degrade the reference (this machine
        # is a live desktop). Re-seed deliberately with --capture instead.
        cmd += ["--baseline", "benchmarks/results/baseline.json"]

    t0 = time.time()
    r = sh(cmd)
    elapsed = time.time() - t0

    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    verdict = "PASS" if r.returncode == 0 else ("REGRESS" if r.returncode == 1 else "ERROR")
    commit = "unknown"
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                cwd=str(ROOT), capture_output=True, text=True,
                                timeout=10).stdout.strip() or "unknown"
    except Exception:
        pass
    line = f"{stamp} {verdict:<8} commit={commit} {elapsed:6.1f}s mode={'capture' if (args.capture or not BASELINE.exists()) else 'gate'}\n"
    with open(HISTORY, "a", encoding="utf-8") as f:
        f.write(line)
    print(line.strip())
    print("history ->", HISTORY.relative_to(ROOT))
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
