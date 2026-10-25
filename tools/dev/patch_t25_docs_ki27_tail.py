#!/usr/bin/env python3
"""Task 25 docs: KNOWN-ISSUES KI-27 tranche-3 subsection + GRAND_PLAN 6.1 update."""
import sys

KI_HEADER_OLD = "tranche 1 + systemic tranche 2 landed - long tail remains"
KI_HEADER_NEW = "tranches 1-3 landed - long tail remains"

KI_INSERT_BEFORE = "## KI-26: testDoctorDiagnostics suite run hangs"

KI_TASK25 = """### Task 25 (2026-10-25): tranche 3 - the six ASan-evidenced failure suites fixed; battery 169 -> 180/220

Full-battery rerun (same protocol, `build/zai/t25_b_<suite>.log`):

- `newNative` roots the ObjNative across its name interning (`copyString`
  allocates -> GC may run). This one fix also freed suites 51/147/148/152/160
  (stdlib-registration paths one GC tick away from the same UAF).
- `optimAdamNative` roots the fresh exp_avg/exp_avg_sq tensors across the
  paired allocations (suite 207; `optimAdamWNative` delegates to it).
- `blackenObject`'s ring-buffer case skips a NULL buffer (`newRingBuffer`
  sets capacity before allocating the buffer; a GC inside that allocation
  used to mark `NULL[i]` - SEGV at zero page, suite 209).
- LSan suppression `leak:libpython3` via `__lsan_default_suppressions()`
  in the test runner: the python-bridge suites' ~580 KB "leaks" are
  CPython's own immortal interned-string/module-dict caches, not rudy
  allocations (suites 80/90/212).

Result: **180/220 suites clean under ASan+stress** (was 169/220); the
failure set strictly shrank (no suite regressed - the T25 ASan set is a
strict subset of T31's). Remaining tail: 38 suites with memory-error
windows (markRoots UAF family, `vmExecuteUnpackEx` SEGV,
`gcWriteBarrierSlow` UAF, `isObjType` UAF, ...) plus 2 assertion failures
(26, 77) - evidence per suite in `build/zai/t25_b_<suite>.log`, same fix
discipline.

"""

GP_ANCHOR = "tracked as KI-27's tail."
GP_ADD = (" Task 25 tranche 3 then fixed the six ASan-evidenced failure "
          "suites (newNative name-interning rooting, Adam-optimizer tensor "
          "rooting, ring-buffer blacken NULL guard, libpython LSan "
          "suppression) - five more ASan windows (51/147/148/152/160) came "
          "free with the newNative fix: the full stress battery is now "
          "180/220 clean; the remaining tail (38 memory-error windows + 2 "
          "assertion failures) is evidenced per suite in "
          "`build/zai/t25_b_*.log`.")

def apply(path, edits):
    data = open(path, "rb").read().decode("utf-8")
    crlf = "\r\n" in data
    ok = True
    for tag, old, new, mode in edits:
        if crlf:
            old = old.replace("\n", "\r\n")
            new = new.replace("\n", "\r\n")
        if mode == "contains-skip" and new in data:
            print(f"ALREADY {path}:{tag}")
            continue
        if old not in data:
            print(f"MISS {path}:{tag}")
            ok = False
            continue
        data = data.replace(old, new, 1)
        print(f"OK {path}:{tag}")
    open(path, "wb").write(data.encode("utf-8"))
    return ok

ok = True
ok &= apply("benchmarks/KNOWN-ISSUES.md", [
    ("header", KI_HEADER_OLD, KI_HEADER_NEW, "contains-skip"),
    ("task25", "\n" + KI_INSERT_BEFORE,
     "\n" + KI_TASK25 + KI_INSERT_BEFORE, "contains-skip"),
])
ok &= apply("GRAND_PLAN.md", [
    ("gp61", GP_ANCHOR, GP_ANCHOR + GP_ADD, "contains-skip"),
])
sys.exit(0 if ok else 1)
