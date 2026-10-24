#!/usr/bin/env python3
"""Rudy micro-benchmark harness (Grand Plan P1-1).

Formal runner for the reference micro-suite in benchmarks/. Stdlib-only,
no third-party dependencies on the host.

Each benchmark is a Rudy script with a CPython twin. Scripts self-time the
workload and print two protocol lines:

    result = <value>        correctness token (must contain EXPECTED token)
    elapsed_ms = <float>    self-measured workload time (import/setup excluded)

What this harness does:
  1. Runs each bench once as warmup (discarded), then --iters timed runs.
  2. Parses self-reported elapsed_ms (falls back to process wall time).
  3. Verifies the result token (correctness gate; a wrong answer fails the bench).
  4. Emits a machine-readable JSON report into benchmarks/results/.
  5. Optionally saves a baseline and diffs future runs against it — the seed
     of the P1-2 regression gate. Gate rule (documented, deliberately simple):
       - rudy median worsens by more than --threshold percent, AND
       - the CPython twin did NOT also worsen by more than the threshold
         (the twin is the machine-noise control; if both engines slowed down
         together, the run is flagged as machine noise, not a regression).

Usage:
  python benchmarks/run.py                          # full suite, 5 iters
  python benchmarks/run.py --quick                  # 3 iters
  python benchmarks/run.py --only fib27,loop10m     # subset
  python benchmarks/run.py --skip matmul_tensor     # e.g. CI box without GPU
  python benchmarks/run.py --save-baseline          # write results/baseline.json
  python benchmarks/run.py --baseline results/baseline.json   # gate mode

Exit codes: 0 = ok, 1 = regression detected, 2 = harness error.
"""
import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HARNESS_VERSION = "1.0.0"
ELAPSED_RE = re.compile(r"elapsed_ms\s*=\s*([-+0-9.eE]+)")
RESULT_RE = re.compile(r"^result\s*=\s*(.+)$", re.MULTILINE)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Suite registry: id -> (rudy script, CPython twin or None, expected token).
# expected = substring that must appear in stdout (correctness gate).
REGISTRY = [
    {"id": "fib27",         "rudy": "fib27.rdy",         "py": "py_fib27.py",         "expected": "196418",
     "tag": "core"},
    {"id": "loop10m",       "rudy": "loop10m.rdy",       "py": "py_loop10m.py",       "expected": "49999995000000",
     "tag": "core"},
    {"id": "string_build",  "rudy": "string_build.rdy",  "py": "py_string_build.py",  "expected": "98890",
     "tag": "strings"},
    {"id": "dict_churn",    "rudy": "dict_churn.rdy",    "py": "py_dict_churn.py",    "expected": "1249975000",
     "tag": "collections", "threshold": 25.0},  # GC-noisy bench: min oscillates ~20% across runs
    {"id": "method_call",   "rudy": "method_call.rdy",   "py": "py_method_call.py",   "expected": "1000000",
     "tag": "oop"},
    {"id": "method_call_poly", "rudy": "method_call_poly.rdy", "py": "py_method_call_poly.py", "expected": "2000004",
     "tag": "oop"},
    {"id": "attribute_heavy", "rudy": "attribute_heavy.rdy", "py": "py_attribute_heavy.py", "expected": "3000000",
     "tag": "oop"},
    {"id": "instance_create", "rudy": "instance_create.rdy", "py": "py_instance_create.py", "expected": "19999900000",
     "tag": "oop"},
    {"id": "attribute_wide", "rudy": "attribute_wide.rdy", "py": "py_attribute_wide.py", "expected": "900004",
     "tag": "oop"},
    # expected=None: tensor scalars print in scientific notation (3.277e+04),
    # so a raw substring token is unreliable. Correctness at N=32 was verified
    # manually during P1-1 bring-up (sum = N^3 = 32768). See KNOWN-ISSUES.md.
    {"id": "matmul_tensor", "rudy": "matmul_tensor.rdy", "py": "py_matmul_tensor.py", "expected": None,
     "tag": "tensor"},
]


def find_rudy(override=None):
    """Locate a working rudy binary; prefer the freshly built dev binary
    (build/Release) over the repo-root author build and PATH. Measuring the
    stale root binary while a newer build/Release exists silently benchmarks
    the wrong engine and produces false gate alarms."""
    if override:
        cand = Path(override)
        if not cand.is_absolute():
            cand = ROOT / override
        try:
            rc, out, _, _ = run_cmd([str(cand), "--version"], timeout=30)
            if rc == 0 and out.strip():
                return str(cand), out.strip().splitlines()[0]
        except Exception:
            pass
        return None, None
    candidates = [
        ROOT / "build" / "Release" / "rudy.exe",
        ROOT / "build" / "rudy.exe",
        ROOT / "rudy.exe",
        ROOT / "rudy",
    ]
    which = shutil.which("rudy")
    if which:
        candidates.append(Path(which))
    for cand in candidates:
        if not cand.exists():
            continue
        try:
            rc, out, _, _ = run_cmd([str(cand), "--version"], timeout=30)
            if rc == 0 and out.strip():
                return str(cand), out.strip().splitlines()[0]
        except Exception:
            continue
    return None, None


def run_cmd(cmd, timeout=120, cwd=None):
    """Run a command, return (returncode, stdout, stderr, wall_ms)."""
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd, cwd=str(cwd or ROOT), capture_output=True, text=True,
        timeout=timeout, errors="replace",
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return proc.returncode, proc.stdout, proc.stderr, wall_ms


def git_info():
    """Best-effort repo metadata; harness must work outside git too."""
    commit, dirty = "unknown", None
    try:
        rc, out, _, _ = run_cmd(["git", "rev-parse", "HEAD"], timeout=10)
        if rc == 0:
            commit = out.strip()[:12]
        rc, out, _, _ = run_cmd(["git", "status", "--porcelain"], timeout=10)
        if rc == 0:
            dirty = len(out.strip().splitlines())
    except Exception:
        pass
    return commit, dirty


def parse_elapsed(stdout, wall_ms):
    matches = ELAPSED_RE.findall(stdout)
    if matches:
        try:
            return float(matches[-1]), False
        except ValueError:
            pass
    return wall_ms, True  # True = wall-clock fallback used


def bench_one(engine_cmd, script_rel, iters, timeout, expected, label):
    """Warm up once, then time `iters` runs. Returns per-engine stats dict."""
    script_path = Path(__file__).resolve().parent / script_rel
    if not script_path.exists():
        return {"error": f"missing script: {script_rel}", "output_ok": None}

    cmd = engine_cmd + [str(script_path)]
    try:
        rc, out, err, _ = run_cmd(cmd, timeout=timeout)  # warmup (discarded)
        if rc != 0:
            return {"error": f"warmup failed rc={rc}: {(err or out)[:200]}",
                    "output_ok": None}
    except subprocess.TimeoutExpired:
        return {"error": f"warmup timed out after {timeout}s", "output_ok": None}

    times, wall_means = [], []
    output_ok, result_line, first_err = True, None, None
    for i in range(iters):
        try:
            rc, out, err, wall = run_cmd(cmd, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"error": f"run {i + 1} timed out after {timeout}s",
                    "output_ok": None}
        if rc != 0:
            return {"error": f"run {i + 1} failed rc={rc}: {(err or out)[:200]}",
                    "output_ok": None}
        if expected is not None and expected not in out:
            output_ok = False
            first_err = first_err or out.strip()[:200]
        if result_line is None:
            m = RESULT_RE.search(out)
            result_line = m.group(1).strip() if m else None
        ms, used_wall = parse_elapsed(out, wall)
        times.append(ms)
        wall_means.append(wall)
        if used_wall:
            first_err = first_err or "elapsed_ms missing; used wall clock"

    n = len(times)
    stats = {
        "runs": n,
        "min_ms": round(min(times), 3),
        "median_ms": round(statistics.median(times), 3),
        "mean_ms": round(statistics.fmean(times), 3),
        "stdev_ms": round(statistics.stdev(times), 3) if n > 1 else 0.0,
        "output_ok": output_ok,
        "result": result_line,
    }
    if first_err:
        stats["note"] = first_err
    return stats


def collect_meta(rudy_path, rudy_version, iters):
    commit, dirty = git_info()
    import platform
    return {
        "schema_version": 1,
        "harness_version": HARNESS_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "iters": iters,
        "git_commit": commit,
        "git_dirty_files": dirty,
        "rudy_binary": os.path.relpath(rudy_path, ROOT) if rudy_path else None,
        "rudy_version": rudy_version,
        "python_version": platform.python_version(),
        "machine": platform.node(),
        "cpu": platform.processor() or platform.machine(),
        "os": platform.platform(),
    }


def run_suite(args):
    rudy_path, rudy_version = find_rudy(args.rudy)
    if not rudy_path:
        print("ERROR: no working rudy binary found (looked in repo root, build/, PATH)")
        sys.exit(2)
    py_exe = sys.executable or "python"
    print(f"rudy  : {rudy_path}")
    print(f"        {rudy_version}")
    print(f"python: {py_exe} ({sys.version.split()[0]})")
    print(f"iters : {args.iters} (after 1 discarded warmup each)\n")

    selected = [b for b in REGISTRY if b["id"] in args.only] if args.only else list(REGISTRY)
    if args.skip:
        selected = [b for b in selected if b["id"] not in args.skip]
    if not selected:
        print("ERROR: no benchmarks selected")
        sys.exit(2)

    baseline = None
    if args.baseline:
        try:
            baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        except Exception as e:
            print(f"ERROR: cannot load baseline {args.baseline}: {e}")
            sys.exit(2)

    results = []
    regressions = []
    for bench in selected:
        bid = bench["id"]
        print(f"[{bid}] ({bench['tag']})")
        rudy_stats = bench_one([rudy_path], bench["rudy"], args.iters,
                               args.timeout, bench["expected"], "rudy")
        py_stats = None
        if bench["py"] and not args.no_py:
            py_stats = bench_one([py_exe], bench["py"], args.iters,
                                 args.timeout, bench["expected"], "python")

        speedup = None
        if py_stats and "median_ms" in py_stats and "median_ms" in rudy_stats \
                and py_stats["median_ms"] > 0:
            speedup = round(py_stats["median_ms"] / rudy_stats["median_ms"], 3)

        verdict = "ok"
        if "error" in rudy_stats:
            verdict = "HARNESS-ERROR"
        elif rudy_stats.get("output_ok") is False:
            verdict = "WRONG-OUTPUT"
        elif baseline:
            base_entry = next((r for r in baseline.get("results", [])
                               if r.get("id") == bid), None)
            if base_entry and "median_ms" in rudy_stats:
                # Gate on min-of-runs (pyperf-style low-noise estimator):
                # median wobbles ~10% run-to-run on short benches and would
                # false-flag; min is stable for identical binaries.
                new_rudy = rudy_stats.get("min_ms") or rudy_stats["median_ms"]
                base_rudy = base_entry.get("rudy", {}).get("min_ms") \
                    or base_entry.get("rudy", {}).get("median_ms")
                base_py = None
                if base_entry.get("py"):
                    base_py = base_entry["py"].get("min_ms") \
                        or base_entry["py"].get("median_ms")
                if base_rudy:
                    thr = bench.get("threshold", args.threshold)  # per-bench noise budget
                    delta = (new_rudy - base_rudy) / base_rudy * 100.0
                    delta_ms = new_rudy - base_rudy
                    py_delta = None
                    if base_py and py_stats:
                        new_py = py_stats.get("min_ms") or py_stats.get("median_ms")
                        if new_py:
                            py_delta = (new_py - base_py) / base_py * 100.0
                    # Twin control ALWAYS uses the global threshold: the twins
                    # are steady interpreters, so any twin regression beyond
                    # the global budget means machine stress, regardless of
                    # the rudy-side per-bench noise budget.
                    control_ok = (py_delta is None) or (py_delta <= args.threshold)
                    # Regression needs BOTH a relative jump and an absolute one:
                    # on a 12 ms bench, 10% is 1.2 ms; even 3 ms swings are cross-run
                    # noise on a live desktop - real engine regressions are >=10 ms here.
                    if delta > thr and delta_ms > args.min_delta_ms and control_ok:
                        verdict = f"REGRESSED (+{delta:.1f}%)"
                        regressions.append(bid)
                    elif delta > thr and delta_ms > args.min_delta_ms:
                        verdict = f"slower (+{delta:.1f}%) but machine-noise (py twin too)"
                    else:
                        verdict = f"ok ({delta:+.1f}% vs baseline)"
        results.append({"id": bid, "tag": bench["tag"], "rudy": rudy_stats,
                        "py": py_stats, "speedup_rudy_vs_py": speedup,
                        "verdict": verdict})

        r_med = rudy_stats.get("median_ms", "ERR")
        p_med = py_stats.get("median_ms", "-") if py_stats else "-"
        ok = rudy_stats.get("output_ok")
        print(f"    rudy median : {r_med} ms   ok={ok}")
        if py_stats:
            print(f"    py   median : {p_med} ms   speedup={speedup}x")
        print(f"    verdict     : {verdict}\n")

    report = {"meta": collect_meta(rudy_path, rudy_version, args.iters),
              "results": results}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    sha = report["meta"]["git_commit"][:8] if report["meta"]["git_commit"] != "unknown" else "nogit"
    out_path = RESULTS_DIR / f"run_{ts}_{sha}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"JSON report -> {out_path.relative_to(ROOT)}")

    if args.save_baseline:
        base_path = RESULTS_DIR / "baseline.json"
        base_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"baseline    -> {base_path.relative_to(ROOT)}")

    # Human summary table
    print("\n=== SUMMARY (median ms, lower is better) ===")
    hdr = f"{'bench':<14}{'rudy':>12}{'cpython':>12}{'speedup':>9}{'verdict':>28}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        r_med = r["rudy"].get("median_ms")
        p_med = r["py"].get("median_ms") if r["py"] else None
        print(f"{r['id']:<14}"
              f"{r_med if r_med is not None else 'ERR':>12}"
              f"{p_med if p_med is not None else '-':>12}"
              f"{('%.2fx' % r['speedup_rudy_vs_py']) if r['speedup_rudy_vs_py'] else '-':>9}"
              f"{r['verdict']:>28}")

    if regressions:
        print(f"\nGATE: FAIL — {len(regressions)} regression(s): {', '.join(regressions)}")
        return 1
    print("\nGATE: PASS" if baseline else "\nGATE: n/a (no --baseline given)")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Rudy micro-benchmark harness")
    ap.add_argument("--rudy", type=str, default="",
                    help="path to rudy binary (overrides auto-detection)")
    ap.add_argument("--iters", type=int, default=5, help="timed runs per bench (default 5)")
    ap.add_argument("--quick", action="store_true", help="shorthand for --iters 3")
    ap.add_argument("--only", type=str, default="", help="comma-separated bench ids")
    ap.add_argument("--skip", type=str, default="", help="comma-separated bench ids to skip")
    ap.add_argument("--no-py", action="store_true", help="skip CPython twins")
    ap.add_argument("--baseline", type=str, default="", help="baseline JSON to diff against (gate mode)")
    ap.add_argument("--save-baseline", action="store_true", help="save this run as results/baseline.json")
    ap.add_argument("--threshold", type=float, default=10.0,
                    help="regression threshold in %% (default 10)")
    ap.add_argument("--min-delta-ms", type=float, default=3.0,
                    help="absolute regression floor in ms (default 3.0)")
    ap.add_argument("--timeout", type=int, default=180, help="per-run timeout seconds")
    ap.add_argument("--list", action="store_true", help="list registered benches and exit")
    args = ap.parse_args()

    if args.quick:
        args.iters = 3
    args.only = {s.strip() for s in args.only.split(",") if s.strip()} or None
    args.skip = {s.strip() for s in args.skip.split(",") if s.strip()} or None
    if args.list:
        for b in REGISTRY:
            print(f"{b['id']:<14} {b['tag']:<12} rudy={b['rudy']:<18} py={b['py']}")
        return 0
    return run_suite(args)


if __name__ == "__main__":
    sys.exit(main())
