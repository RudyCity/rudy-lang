#!/usr/bin/env python3
"""Task 34 docs: KNOWN-ISSUES Task 34 block + KI-27 heading refresh,
CHANGELOG [Unreleased]/Fixed bullet, GRAND_PLAN Task 34 update bullet.
Idempotent via guards; full-new-text-in-text markdown edits."""
import sys

KI = "benchmarks/KNOWN-ISSUES.md"
CL = "CHANGELOG.md"
GP = "GRAND_PLAN.md"

TASK34_BLOCK = """### Task 34 (2026-10-26): the battery is fully green - stress 220/221 with the phantom as the only fail

The last stress reds fell in one remote session, and one of them was not even a
source bug:

- **Suite 26 (`testBase64AndCsv`) - stack-overflow in `printCollectionValue`
  (`src/core/object_print.c:17`), output `['Bob', ['Bob', ['Bob', ...` to
  exhaustion.** `csvReaderNative` (`src/stdlib/builtin_text.c`) built the `rows`
  list and each `row` list as unrooted C locals across many allocation windows
  (`newList` per row, `copyString` per field). Under `DEBUG_STRESS_GC` every one
  of those allocations collects, so the containers were swept mid-build and the
  freelist recycled their slots - `row` aliased `rows`, the printed CSV became a
  self-containing list, and the recursive printer exhausted the C stack. The fix
  roots `rows` for the whole build and each `row` per iteration with the file's
  own proven push/pop pattern (4 anchors, CRLF-aware byte patch, idempotent:
  `tools/dev/patch_t34_ki27_text.py`). Deterministic green x6; the paired
  suite 77 (`testPolymorphicInlineCache`) re-verified green x6.
- **Suite 200 (`testFullstackReactUltimate`) - a stale-object ghost, not a
  regression.** The failing assertion was `final_health_score == 100.0` with no
  ASan/LSan signal (the Task 33 "silent freelist corruption" signature), but
  `react.self_heal` called from RUDY was correct while only the C-to-C call
  through `run_self_healing_cycle` corrupted - and recompiling
  `audit_auto_heal.c` made the bug vanish (heisenbug). The real cause: the
  staged stress binary still carried **pre-Task-33 objects** for
  `src/runtime/vm.c`, `src/tooling/audit_auto_heal.c` and
  `src/web/react_reconciler.c` (sources had moved on without recompiles; the
  ASan build held 6 more stale objects: `builtin_core`, `memory`,
  `vm_ops_collections`, `ai_generation`, `builtin_stdlib_itertools`,
  `react_reconciler`). An object-freshness sweep (`cmp` of a fresh compile
  against every staged `.o`) found them; after rebuild+relink suite 200 is
  deterministically green. **Gate-discipline lesson: incremental gate builds
  must verify object freshness, or a stale binary will burn a session on
  phantom regressions.**
- **Re-verified full gates on the cleaned binaries**: stress battery 220/221
  (fail list: the phantom 221 list entry only - the first battery in which
  every real suite 1..220 is green), normal battery 220/221 (phantom only),
  differential fuzz n=100 seed=1000 = 100/100 parity 100% (CLI rebuilt with the
  patched `builtin_text.c`).

Evidence: `build/zai/t34_f_*.log` (stress per-suite), `build/zai/t34_n_*.log`
(normal per-suite), `build/zai/t34_post_*.log`, `build/zai/t34_s200_*.log` /
`t34_c200_*.log` / `t34_r192.log` (isolation + control runs), harness +
instrumented probes in `build/zai/t34_*.sh`. KI-27 tranches 1-5 complete; the
only remaining battery noise is the pre-existing phantom 221 list entry.

"""

KI27_OLD = "Task 33: stress tail green; tranches 1-4 landed"
KI27_NEW = "Tasks 33-34: stress battery 220/221, phantom only; tranches 1-5 landed"

CHANGELOG_BULLET = """- **The stress battery is fully green - 220/221 with only the phantom list entry failing (Task 34)**: suite 26's `testBase64AndCsv` built its CSV rows in unrooted C locals, so under `DEBUG_STRESS_GC` the row lists were swept mid-construction and freelist recycling aliased a row into its own container - `print` then recursed the self-containing list to a stack overflow (`['Bob', ['Bob', ...`); `csvReaderNative` now roots `rows` and each `row` with the file's standard push/pop windows. The suite-200 "regression" was a stale-object ghost, not a source bug: three objects in the stress build (`vm.c`, `audit_auto_heal.c`, `react_reconciler.c`) and six in the ASan build predated the final Task 33 sources - after an object-freshness sweep and rebuild the self-heal convergence cycle is deterministically green. Normal 220/221, differential fuzz 100/100 parity; object freshness is now part of gate hygiene.
"""

GP_BULLET = """  - **Update (2026-10-26, Task 34): the stress battery is fully green - 220/221, the only fail is the phantom list entry.** Suite 26's cyclic-CSV corruption (unrooted `csvReaderNative` containers under stress) fell to the standard push/pop rooting (`tools/dev/patch_t34_ki27_text.py`); the suite-200 red was diagnosed as stale staged objects (3 in the stress build, 6 in the ASan build) rather than a source bug, and an object-freshness sweep is now part of gate hygiene. Normal 220/221, fuzz 100/100 parity. KI-27 tranches 1-5 complete."""

EDITS = [
    (KI,
     "## KI-26: testDoctorDiagnostics",
     TASK34_BLOCK + "## KI-26: testDoctorDiagnostics",
     "### Task 34 (2026-10-26): the battery is fully green"),
    (KI,
     KI27_OLD,
     KI27_NEW,
     "Tasks 33-34: stress battery 220/221"),
    (CL,
     "### Fixed\n\n",
     "### Fixed\n\n" + CHANGELOG_BULLET,
     "The stress battery is fully green - 220/221"),
    (GP,
     "### 6.2 P3-2",
     GP_BULLET + "\n\n### 6.2 P3-2",
     "Update (2026-10-26, Task 34): the stress battery is fully green"),
]


def main():
    ok = True
    for path, old, new, guard in EDITS:
        data = open(path, "rb").read().decode("utf-8")
        if guard in data:
            print(f"ALREADY {path}: {guard[:60]}")
            continue
        if old in data:
            data = data.replace(old, new, 1)
            open(path, "wb").write(data.encode("utf-8"))
            print(f"OK {path}: {guard[:60]}")
        else:
            print(f"MISS {path}: anchor not found ({old[:60]!r})")
            ok = False
    print("ALL_OK" if ok else "HAD_MISS")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
