#!/usr/bin/env python3
"""Task 29 (P2-11): ledger close-out KI-4/KI-5 + KI-3 evidence refresh.

CRLF-aware, idempotent. Run from repo root:
    python tools/dev/patch_t29_docs.py
"""
import re
import sys

FAILURES = []


def load(path):
    with open(path, "rb") as f:
        return f.read().decode("utf-8")


def save(path, text):
    with open(path, "wb") as f:
        f.write(text.encode("utf-8"))


def nl_of(text):
    return "\r\n" if "\r\n" in text else "\n"


def crlf_pattern(anchor):
    return r"\r?\n".join(re.escape(p) for p in anchor.split("\n"))


def sub_edit(name, path, anchor, repl_lines, already_marker):
    try:
        s = load(path)
        if already_marker in s:
            print(f"  {name}: ALREADY")
            return
        nl = nl_of(s)
        repl = nl.join(repl_lines)
        pat = crlf_pattern(anchor)
        new, n = re.subn(pat, lambda m: repl, s)
        if n != 1:
            raise AssertionError(f"matched {n} times (expected 1)")
        save(path, new)
        print(f"  {name}: OK")
    except Exception as e:
        FAILURES.append(f"{name}: {e}")
        print(f"  {name}: FAIL {e}")


LEDGER = "benchmarks/KNOWN-ISSUES.md"

KI4_HEAD = "## KI-4 — tensor scalar rendering is inconsistent — **OPEN**"
KI4_HEAD_NEW = ("## KI-4 — tensor scalar rendering is inconsistent — "
                "**FIXED (2026-10-26 — P2-11)**")
KI4_TAIL = """- Consequence: benchmark correctness tokens cannot rely on tensor output
  strings; the harness registry uses `expected=None` for tensor benches."""
KI4_APPEND = """- Consequence: benchmark correctness tokens cannot rely on tensor output
  strings; the harness registry uses `expected=None` for tensor benches.
- FIXED (P2-11): `str(t)` and `print(t)` now share one renderer
  (`tensorToStringAlloc` in object_print.c), byte-identical to the
  historical printObject output, so stored tokens and expectations are
  unchanged. All four branches unified: 1-D values, 2-D multiline,
  ndim>2 shape form, quantized placeholder. The element format (%.4g) is
  intentionally unchanged. Repro:
  `benchmarks/repro_p31_ki4_tensor_str.rdy` (4/4; was 1/4 pre-fix)."""

KI5_HEAD = "## KI-5 — (from P1-0) stdlib tempfile leaks into CWD — **OPEN**"
KI5_HEAD_NEW = ("## KI-5 — (from P1-0) stdlib tempfile leaks into CWD — "
                "**FIXED (2026-10-26 — P2-11)**")
KI5_TAIL = """stdlib module; `tools/dev/clean_ws.py` mitigates the symptom."""
KI5_APPEND = """stdlib module; `tools/dev/clean_ws.py` mitigates the symptom.
- FIXED (P2-11): `tempfile.NamedTemporaryFile()` now creates its file in
  the system temp dir (gettempdir semantics: `GetTempPathA` on Windows,
  `TMPDIR`/`/tmp` elsewhere) with a collision-resistant clock+pid+seq
  name, and removes it on `close()`, `__exit__` and the GC free path via
  the new `ObjFile.deleteOnClose` flag. No `rudy_tmp_*.tmp` is left in
  the CWD. Repro: `benchmarks/repro_p31_ki5_tempfile.rdy` + host-level
  FS assertions (KI5-CLEAN: True; pre-fix the CWD leak was visible as
  `cwd-files: ['rudy_tmp_47.tmp']`)."""

KI3_STALE = """- The N=100,000 case (process blocked at ~0% CPU) is still unexplained;
  with the GC counts now observable via `RUDY_GC_DEBUG=1` the next step is
  a debugger session (suspect: page-fault/commit storm from ~30GB churn,
  which shows as ~0% CPU)."""
KI3_NEW = """- UPDATE (2026-10-26, P2-11 session): the N=100,000 case completes in
  ~1.7 s on the current build — the old 0%-CPU signature was the P2-10
  heap-lock deadlock class, eliminated by the KI-27 memory tranches. The
  remaining cost is the O(n^2) copy itself: loop times 12.4/62.8/174.9/
  661.1/1666.7 ms at N=5k/10k/20k/50k/100k vs CPython's in-place fast
  path at 1.7/4.7/15.1/47.3/144.1 ms (at 100k rudy memcpy-walks ~5.0 GB,
  matching ~3 GB/s effective throughput — the loop is copy-bound, no
  hidden overhead). Full analysis and options:
  `docs/RFC-string-concat.md` (linear-concat RFC, author decision
  pending; Grand Plan P1-7 full)."""


def main():
    print("== Task 29 docs patch: KI-4/KI-5 close-out + KI-3 refresh ==")
    sub_edit("D1-ki4-heading", LEDGER, KI4_HEAD, [KI4_HEAD_NEW],
             "KI-4 — tensor scalar rendering is inconsistent — **FIXED")
    sub_edit("D2-ki4-resolution", LEDGER, KI4_TAIL, KI4_APPEND.split("\n"),
             "FIXED (P2-11): `str(t)` and `print(t)`")
    sub_edit("D3-ki5-heading", LEDGER, KI5_HEAD, [KI5_HEAD_NEW],
             "KI-5 — (from P1-0) stdlib tempfile leaks into CWD — **FIXED")
    sub_edit("D4-ki5-resolution", LEDGER, KI5_TAIL, KI5_APPEND.split("\n"),
             "FIXED (P2-11): `tempfile.NamedTemporaryFile()`")
    sub_edit("D5-ki3-evidence", LEDGER, KI3_STALE, KI3_NEW.split("\n"),
             "UPDATE (2026-10-26, P2-11 session)")
    print("== done ==")
    if FAILURES:
        print("FAILURES:")
        for f in FAILURES:
            print("  -", f)
        sys.exit(1)
    print("ALL-OK")


if __name__ == "__main__":
    main()
