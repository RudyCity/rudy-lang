#!/usr/bin/env python3
"""Local gate sweep for the GRAND_PLAN priority-C local leg.

Runs, from the repository root, in order:
  1. environment capture      (commit, describe, generator, compiler cache, OS/CPU)
  2. focused suites           (rudy_test.exe --filter=testTraceJitSuite, testOnnxEngineSubsystem)
  3. editor protocol selftests (rudy.exe lsp --selftest, rudy.exe dap --selftest)
  4. full test suite          (rudy_test.exe, or --test-bin override, e.g. an ASan build)
  5. differential fuzz parity (optional, --with-fuzz; needs rudy.exe copied to repo root)
  6. root-artifact cleanup    (tools/dev/cleanup_root_artifacts.py dry-run, then --apply)
  7. tree verification        (git status --porcelain before/after; no NEW tracked changes)

Every step is logged under build/reports/local-gates/<UTC-stamp>-<tag>/ and an
evidence summary in the GRAND_PLAN section 9 format is written to evidence.md
together with SHA256 checksums of the binaries and logs.

Hosted CI (Windows+Linux, ASan/LSan jobs, nightly fuzz) remains a separate,
externally blocked gate; this script evidences only the LOCAL leg and reports
honest outcomes: PASS, FAIL, BLOCKED or SKIPPED per gate.

Usage:
  python tools/dev/run_local_gates.py
  python tools/dev/run_local_gates.py --with-fuzz
  python tools/dev/run_local_gates.py --tag asan --test-bin build-asan/Release/rudy_test.exe --skip-cleanup
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "build" / "reports" / "local-gates"


def sh(args: list[str], timeout: int = 900) -> tuple[int, str]:
    """Run a command, return (returncode, combined output)."""
    try:
        p = subprocess.run(args, cwd=ROOT, capture_output=True, text=True,
                           errors="replace", timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, "TIMEOUT after %ss: %s" % (timeout, " ".join(args))
    except FileNotFoundError as e:
        return 127, "NOT FOUND: %s" % e


def outcome(ok: bool, rc: int) -> str:
    if rc == 127:
        return "BLOCKED"
    return "PASS" if ok and rc == 0 else "FAIL"


def suite_counts(out: str) -> tuple[int | None, int | None]:
    """Parse the rudy_test summary block (Passed Suites / Failed Suites)."""
    p = re.search(r"Passed Suites\s*:\s*(\d+)", out)
    f = re.search(r"Failed Suites\s*:\s*(\d+)", out)
    return (int(p.group(1)) if p else None), (int(f.group(1)) if f else None)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="release", help="label for the report directory")
    ap.add_argument("--test-bin", default="build/Release/rudy_test.exe")
    ap.add_argument("--rudy-bin", default="build/Release/rudy.exe")
    ap.add_argument("--skip-focused", action="store_true")
    ap.add_argument("--skip-cleanup", action="store_true")
    ap.add_argument("--with-fuzz", action="store_true",
                    help="run tools/dev/fuzz_parity_p36.py (rudy.exe copied to root temporarily)")
    args = ap.parse_args()

    test_bin = ROOT / args.test_bin
    rudy_bin = ROOT / args.rudy_bin
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    outdir = REPORTS / f"{stamp}-{args.tag}"
    outdir.mkdir(parents=True, exist_ok=True)

    gates: list[dict] = []

    def record(name: str, cmd: str, rc: int, out: str, log: str, ok: bool):
        (outdir / log).write_text(out, encoding="utf-8", newline="\n")
        gates.append({"gate": name, "command": cmd, "rc": rc,
                      "outcome": outcome(ok, rc), "log": log})
        print(f"[{gates[-1]['outcome']:7s}] {name} (rc={rc}) -> {log}")

    # --- 1. environment -----------------------------------------------------
    env_lines = [f"utc: {datetime.now(timezone.utc).isoformat()}",
                 f"platform: {platform.platform()}",
                 f"processor: {platform.processor()}"]
    rc, out = sh(["git", "rev-parse", "HEAD"])
    env_lines.append(f"commit: {out.strip()}")
    rc2, out2 = sh(["git", "describe", "--tags"])
    env_lines.append(f"describe: {out2.strip()}")
    rc3, out3 = sh(["cmake", "--version"])
    env_lines.append("cmake: " + (out3.splitlines() or ["?"])[0])
    rc4, out4 = sh(["python", "--version"])
    env_lines.append("python: " + out4.strip())
    cache = ROOT / "build" / "CMakeCache.txt"
    if cache.exists():
        for line in cache.read_text(errors="replace").splitlines():
            if line.startswith(("CMAKE_GENERATOR:INTERNAL", "CMAKE_C_COMPILER:FILEPATH",
                                "CMAKE_C_COMPILER_VERSION")):
                env_lines.append("cache." + line)
    for k, v in (("test-bin", test_bin), ("rudy-bin", rudy_bin)):
        env_lines.append(f"{k}: {v} exists={v.exists()}")
    (outdir / "env.txt").write_text("\n".join(env_lines) + "\n", encoding="utf-8", newline="\n")
    print("env captured -> env.txt")

    # pre-run tree snapshot (user WIP must be preserved, never counted against gates)
    rc, out = sh(["git", "status", "--porcelain"])
    pre_status = out
    (outdir / "git_status_before.txt").write_text(pre_status, encoding="utf-8", newline="\n")

    # --- 2. focused suites ----------------------------------------------------
    if not args.skip_focused and test_bin.exists():
        for name, filt in (("focused testTraceJitSuite", "testTraceJitSuite"),
                           ("focused testOnnxEngineSubsystem", "testOnnxEngineSubsystem")):
            rc, out = sh([str(test_bin), f"--filter={filt}"])
            passed, failed = suite_counts(out)
            ok = passed is not None and passed >= 1 and failed == 0
            record(name, f"{args.test_bin} --filter={filt}", rc, out,
                   filt + ".log", ok)
    elif not args.skip_focused:
        gates.append({"gate": "focused suites", "command": "-", "rc": 127,
                      "outcome": "BLOCKED", "log": "-",
                      "note": f"test binary missing: {test_bin}"})
        print("[BLOCKED] focused suites (no test binary)")

    # --- 3. editor protocol selftests -----------------------------------------
    if rudy_bin.exists():
        for name, sub in (("lsp --selftest", "lsp"), ("dap --selftest", "dap")):
            rc, out = sh([str(rudy_bin), sub, "--selftest"])
            m = re.search(r"(\d+)/(\d+)\s+pass", out, re.I)
            ok = bool(m) and m.group(1) == m.group(2)
            record(name, f"{args.rudy_bin} {sub} --selftest", rc, out,
                   f"{sub}_selftest.log", ok)
    else:
        gates.append({"gate": "lsp/dap selftest", "command": "-", "rc": 127,
                      "outcome": "BLOCKED", "log": "-",
                      "note": f"rudy binary missing: {rudy_bin}"})
        print("[BLOCKED] lsp/dap selftest (no rudy binary)")

    # --- 4. full suite ----------------------------------------------------------
    if test_bin.exists():
        t0 = time.time()
        rc, out = sh([str(test_bin)], timeout=1800)
        elapsed = time.time() - t0
        passed, failed = suite_counts(out)
        ok = rc == 0 and passed is not None and failed == 0
        out += f"\n[run_local_gates] elapsed_seconds={elapsed:.2f} suites_passed={passed} suites_failed={failed}\n"
        record("full test suite", str(args.test_bin), rc, out, "full_suite.log", ok)
    else:
        gates.append({"gate": "full test suite", "command": "-", "rc": 127,
                      "outcome": "BLOCKED", "log": "-",
                      "note": f"test binary missing: {test_bin}"})
        print("[BLOCKED] full test suite (no test binary)")

    # --- 5. differential fuzz parity (optional) ---------------------------------
    if args.with_fuzz and rudy_bin.exists():
        root_exe = ROOT / "rudy.exe"  # harness expects rudy.exe at repo root
        shutil.copyfile(rudy_bin, root_exe)
        try:
            rc, out = sh([sys.executable, "tools/dev/fuzz_parity_p36.py"], timeout=1200)
        finally:
            root_exe.unlink(missing_ok=True)
        m = re.search(r"PARITY\s+\d+%\s*\((\d+)/(\d+)\)", out)
        ok = rc == 0 and bool(m) and m.group(1) == m.group(2)
        record("fuzz parity (CPython differential)", "python tools/dev/fuzz_parity_p36.py",
               rc, out + "\n[rudy.exe at root removed]", "fuzz_parity.log", ok)
    elif args.with_fuzz:
        gates.append({"gate": "fuzz parity", "command": "-", "rc": 127,
                      "outcome": "BLOCKED", "log": "-",
                      "note": f"rudy binary missing: {rudy_bin}"})
        print("[BLOCKED] fuzz parity (no rudy binary)")

    # --- 6. root-artifact cleanup (dry-run then apply) ----------------------------
    if not args.skip_cleanup:
        rc, out = sh([sys.executable, "tools/dev/cleanup_root_artifacts.py"])
        record("cleanup dry-run", "python tools/dev/cleanup_root_artifacts.py", rc, out,
               "cleanup_dryrun.log", rc == 0)
        m = re.search(r'"archived":\s*(\d+)', out)
        dry_n = m.group(1) if m else "?"
        rc, out = sh([sys.executable, "tools/dev/cleanup_root_artifacts.py", "--apply"])
        ok = rc == 0
        record("cleanup apply", "python tools/dev/cleanup_root_artifacts.py --apply",
               rc, out, "cleanup_apply.log", ok)
    else:
        print("[SKIPPED] cleanup (--skip-cleanup)")

    # --- 7. tree verification ------------------------------------------------------
    rc, out = sh(["git", "status", "--porcelain"])
    (outdir / "git_status_after.txt").write_text(out, encoding="utf-8", newline="\n")
    pre = {l for l in pre_status.splitlines() if l.strip()}
    post = {l for l in out.splitlines() if l.strip()}
    new = sorted(post - pre)
    gone = sorted(pre - post)
    verdict = "PASS" if not new else "FAIL"
    note = ("no NEW tracked/untracked changes vs pre-run"
            if not new else f"NEW ENTRIES: {new}; disappeared: {gone}")
    (outdir / "git_status_verify.txt").write_text(
        f"verdict: {verdict}\n{note}\n\n--- before ---\n{pre_status}\n--- after ---\n{out}",
        encoding="utf-8", newline="\n")
    gates.append({"gate": "tree verification", "command": "git status --porcelain",
                  "rc": 0 if not new else 1, "outcome": verdict,
                  "log": "git_status_verify.txt", "note": note})
    print(f"[{verdict:7s}] tree verification ({note})")

    # --- checksums -------------------------------------------------------------------
    lines = []
    for rel in [args.test_bin, args.rudy_bin] + sorted(
            p.name for p in outdir.glob("*.log")):
        target = ROOT / rel
        if not target.exists():
            target = outdir / rel
        if target.exists() and target.is_file():
            h = hashlib.sha256(target.read_bytes()).hexdigest()
            lines.append(f"{h}  {rel}")
    (outdir / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    # --- evidence.md (GRAND_PLAN section 9 template) -----------------------------------
    fails = [g for g in gates if g["outcome"] == "FAIL"]
    summary = [
        "# Local gate sweep evidence",
        "",
        f"- Report dir: `{outdir.relative_to(ROOT)}`",
        f"- Tag: `{args.tag}`",
        f"- Overall: {'PASS' if not fails else 'FAIL (' + str(len(fails)) + ' gate(s) failed)'}",
        "",
        "| Gate | Command | rc | Outcome | Log |",
        "|---|---|---|---|---|",
    ]
    for g in gates:
        summary.append(f"| {g['gate']} | `{g['command']}` | {g['rc']} | {g['outcome']} "
                       f"| {g.get('log', '-')}" + (" |" if "note" not in g
                       else f" — {g['note']} |"))
    summary += ["", "## Environment", "```", *(l for l in env_lines), "```", "",
                "## Checksums (SHA256)", "```", *lines, "```", "",
                "Scope note: local leg only. Hosted CI gates (Windows+Linux matrix,",
                "LSan on Linux, nightly scheduled fuzz) remain externally blocked by the",
                "GitHub Actions billing issue — see GRAND_PLAN section 2/3 (priority A)."]
    (outdir / "evidence.md").write_text("\n".join(summary) + "\n", encoding="utf-8", newline="\n")
    print(f"evidence -> {outdir / 'evidence.md'}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
