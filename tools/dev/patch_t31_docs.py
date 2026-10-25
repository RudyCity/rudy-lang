#!/usr/bin/env python3
"""Task 31 / KI-27 docs: KNOWN-ISSUES tranche-2 update + CHANGELOG +
GRAND_PLAN entry."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MARK = "KI-27 (T31)"


def patch(path, hunks):
    full = os.path.join(ROOT, path)
    with open(full, encoding="utf-8", newline="") as f:
        text = f.read()
    orig = text
    crlf = "\r\n" in text
    for i, hunk in enumerate(hunks):
        old, new, what = hunk[0], hunk[1], hunk[2]
        old_m = old.replace("\n", "\r\n") if crlf else old
        new_m = new.replace("\n", "\r\n") if crlf else new
        if new_m in text:
            print("  [skip] %s (%s)" % (path, what))
            continue
        n = text.count(old_m)
        assert n == 1, "%s: hunk %d (%s) matched %d times, expected 1" % (
            path, i + 1, what, n)
        text = text.replace(old_m, new_m, 1)
        print("  [ ok ] %s (%s)" % (path, what))
    if text != orig:
        with open(full, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        print("  wrote %s" % path)
    else:
        print("  no changes to %s" % path)


H_KI = [
    (
        "## KI-27: Runtime construction windows hold unrooted C temporaries (systemic, OPEN - first tranche fixed)",
        "## KI-27: Runtime construction windows hold unrooted C temporaries (systemic; tranche 1 + systemic tranche 2 landed - long tail remains)",
        "KI-27 title",
    ),
    (
        """Still open under DEBUG_STRESS_GC (evidence captured, ASan+stress builds
`build/zai/rudy30_test_stress_asan` / `rudy30_test_stress`):
- suite 184 (`testSyntaxFundamentalsAndStdlibExt`) SEGVs: wild-pointer read
  in `markObject` during the GC inside `newClass`'s mro allocation - seeded
  by an earlier, not-yet-identified unrooted window somewhere in the first
  ~180 sub-scenarios. Needs a sub-scenario bisect.
- model-export suite under stress: heap-use-after-free in
  `gcWriteBarrierSlow` via `dictSet` at `ai_training.c:243`
  (`nnBatchNorm1dNative`) - the class extends beyond `ai_model_format.c`.
  Recommended follow-up: a systematic audit - every ALLOCATE_OBJ-then-allocate
  constructor, every tableSet/dictSet whose key or value expression builds a
  fresh object, file by file - instead of the current one-crash-at-a-time
  cadence.
""",
        """### Task 31 (2026-10-25): the systematic audit ran; the class is real, wide,
and now largely paid down

A static sweep (tools/dev/sweep_t31_ki27.py, kept as a dev tool) enumerated
the whole surface: 919 both-fresh `dictSet` call sites (key AND value
expressions allocate), 1317 fresh-key-only sites, and 469+ unrooted C-local
construction windows across src/. Layers landed (all uncommitted for review,
`tools/dev/patch_t31_ki27_layer*.py`):

- **Central rooting (the systemic fix)**: `dictSet`/`tableSet`/`setSet`/
  `listAppend`/`listInsert`/`writeValueArray` now root their key/value around
  exactly the growth reallocation, and `gcWriteBarrierSlow` brackets its
  remembered-set-overflow `collectGarbage()` - zero steady-state cost (the
  pushes only run on the amortized-rare growth path). Covers every
  fresh-key-only site without touching call sites, and makes string
  interning (`copyString`'s internal `tableSet`) self-safe.
- **`allocateObject` fresh-path zeroing**: the freelist path always
  `memset(0)`ed recycled objects but the fresh path did not - breaking the
  zeroed-object invariant every push-early constructor relies on. This was
  the REAL root cause of the suite-184 "wild pointer seeded upstream"
  mystery: `newClass` (tranche 1) pushed the class before assigning
  `mro`/`mroCount`/`initializer`, and a GC in the mro allocation blackened
  the half-built class with recycled-heap garbage - nondeterministic by heap
  history, which is why it dodged every bisect. `newClass` now also assigns
  all fields before the push.
- **856 both-fresh `dictSet` sites converted** to the already-proven
  `dictSetByCString` (literal keys) across 79 files (mechanical transform,
  `patch_t31_ki27_layer2.py`), plus key-first rooting for the 7
  variable-key sites (ai_training state_dict, FSDP sharding/schedule,
  enterprise JSON parser, node process.env).
- **Proven-path windows**: `nnBatchNorm1dNative`/Dropout/BatchNorm forward
  tensor rooting; `vmExecuteInherit` installs the (bases, baseCount) pair
  atomically (the old order assigned the count first, so a GC in the bases
  allocation blackened `(bases=NULL, baseCount=N>0)` - SEGV at address
  zero) and `calculateMRO` shrinks the count before swapping the pointer;
  the generator call path copies the slot window into raw memory BEFORE
  creating+rooting the generator (the old order wrote `gen->frameSlots`
  into a swept generator); `callValue`'s `__call__`/`forward` lookup keys;
  `vmExecuteImport`'s synthetic parent name and the `__file__` key;
  `vmExecuteCallKw` parks the popped kwargs dict in a VM-slot root
  (`vm.kwCallDict`, marked unconditionally like `lastTraceback`, bounded
  retention of the most recent dict); and the multi-allocation constructors
  `newRegexMatch`/`allocateBytes`/`allocateByteArray`/`newRecordDef`/
  `newRecord`/`newRingBuffer` bracket their payload allocations.

Measured (ASan+stress, per-suite battery, identical protocol):

- Pre-T31 control (`rudy30_stress_asan`): **0/220 suites pass** - every
  suite in the corpus crashed under stress; the two known evidence sites
  were just the tip.
- T31 tree: **169/220 pass**, including the two evidence suites (184 green
  x8 runs, model-export green). 51 suites still fail; **zero regressions**
  (every remaining failure also fails on the control; normal-mode battery
  unchanged at 220/220 functional, fuzz n=100 at 100/100 parity, JIT
  bench 112ms = baseline).

Remaining long tail (deterministic per-suite windows, evidence captured in
`build/zai/t31_s3_<suite>.log`): constructor-style natives holding fresh
tensors/objects in C locals across later allocations - the same shapes fixed
above, in `nn_extra.c`/`nn.c` (the `nnBatchNorm1dNative` siblings),
`autograd_ops.c`, `torch_*_ops.c`, `object_tensor.c` callers, the web/
enterprise/polyglot module builders, and a `builtinNext` iterator path.
The fix discipline is established and mechanical (root each fresh local /
convert to `dictSetByCString`); the sweep tool enumerates the candidate
sites per file. Expected effort: one focused session with the
stress-battery loop as the oracle.
""",
        "KI-27 tranche-2 section",
    ),
]

H_CHANGELOG = [
    (
        """### Fixed

- **DEBUG_STRESS_GC builds segfaulted at startup, and the runtime held several unrooted construction windows (KI-25 fixed / KI-27 first tranche, Task 30)**:""",
        """### Fixed

- **The unrooted construction-window class was systemic - under DEBUG_STRESS_GC every suite in the corpus crashed; 169/220 now pass with zero regressions (KI-27 systemic tranche, Task 31)**: a full static sweep (919 both-fresh `dictSet` sites, 1317 fresh-key sites, 469 unrooted C-local windows) drove layered fixes: the container mutators (`dictSet`/`tableSet`/`setSet`/`listAppend`/`listInsert`/`writeValueArray`) now root their arguments around exactly the growth reallocation and `gcWriteBarrierSlow` brackets its overflow collect (zero steady-state cost); `allocateObject` zeroes the fresh path like the freelist path always did - the broken zeroed-object invariant was the real root cause of suite 184's nondeterministic "wild pointer seeded upstream" SEGV (a half-built `newClass` visible to `blackenObject`); 856 both-fresh `dictSet` sites across 79 files converted to `dictSetByCString` and the 7 variable-key sites to key-first rooting; `vmExecuteInherit` installs the (bases, count) pair atomically instead of exposing `(bases=NULL, baseCount=N)` to a mid-allocation GC; the generator call path, `callValue`'s `__call__`/`forward` keys, the import path, and `vmExecuteCallKw`'s popped kwargs dict (new `vm.kwCallDict` slot root, `lastTraceback` discipline) are rooted; the multi-allocation constructors (`newRegexMatch`, `allocateBytes`, `allocateByteArray`, `newRecordDef`, `newRecord`, `newRingBuffer`) bracket their payload allocations. Gates: stress battery 0/220 -> 169/220 (both KI-27 evidence suites green, zero new failures vs the pre-fix control), normal-mode 220/220 functional, differential fuzz 100/100 parity, `loop10m` JIT 112ms unchanged. The remaining 51 stress failures are pre-existing long-tail windows (web/polyglot/AI/orm constructor natives) with per-suite ASan evidence captured for the next tranche.
- **DEBUG_STRESS_GC builds segfaulted at startup, and the runtime held several unrooted construction windows (KI-25 fixed / KI-27 first tranche, Task 30)**:""",
        "CHANGELOG T31 entry",
    ),
]

H_PLAN = [
    (
        """  - **Update (2026-10-25, Task 30): KI-25 fixed; the stress-GC acceptance now runs for real.** The stress hook is guarded for the whole C-side boot window (`rudySuppressStressGc()` from `initVM()` until the first `interpret()`), so `DEBUG_STRESS_GC` builds boot; `testTraceJitSuite` passes 100% under native-stress with the JIT live and under ASan+stress+LSan. The wider suite corpus under stress is blocked by the newly documented KI-27 (unrooted construction windows in runtime/AI code); its first tranche - the raise path, `newClass`, and the 62-site `ai_model_format.c` `dictSet` family, which also un-reds `testModelExportAndInferenceSuite` in normal builds - is already fixed.""",
        """  - **Update (2026-10-25, Task 30): KI-25 fixed; the stress-GC acceptance now runs for real.** The stress hook is guarded for the whole C-side boot window (`rudySuppressStressGc()` from `initVM()` until the first `interpret()`), so `DEBUG_STRESS_GC` builds boot; `testTraceJitSuite` passes 100% under native-stress with the JIT live and under ASan+stress+LSan. The wider suite corpus under stress is blocked by the newly documented KI-27 (unrooted construction windows in runtime/AI code); its first tranche - the raise path, `newClass`, and the 62-site `ai_model_format.c` `dictSet` family, which also un-reds `testModelExportAndInferenceSuite` in normal builds - is already fixed.
  - **Update (2026-10-25, Task 31): KI-27's systemic tranche landed - the stress battery went from 0/220 to 169/220 suites passing, zero regressions.** The class turned out to touch every suite in the corpus, not just the two evidence sites: the container mutators now root their arguments around growth reallocations, `allocateObject`'s fresh path is zeroed like the freelist path (the broken invariant behind suite 184's nondeterministic wild-pointer SEGV), 856 both-fresh `dictSet` sites were converted to `dictSetByCString` across 79 files, and the inherit/generator/kwargs/import paths plus six multi-allocation constructors are bracketed. Both evidence suites are green under stress; normal mode stays 220/220 with fuzz at 100/100 parity. The remaining 51 stress failures are the pre-existing long-tail constructor windows (web/polyglot/AI/orm) - deterministic, evidenced per suite in `build/zai/t31_s3_*.log`, fixable with the established discipline; tracked as KI-27's tail.""",
        "GRAND_PLAN T31 update",
    ),
]


def main():
    print("patch_t31_docs: KI-27 tranche-2 + CHANGELOG + GRAND_PLAN")
    patch(os.path.join("benchmarks", "KNOWN-ISSUES.md"), H_KI)
    patch(os.path.join("CHANGELOG.md"), H_CHANGELOG)
    patch(os.path.join("GRAND_PLAN.md"), H_PLAN)
    print("done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
