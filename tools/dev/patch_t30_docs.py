#!/usr/bin/env python3
"""Task 30 / KI-25: documentation updates.

- benchmarks/KNOWN-ISSUES.md: KI-25 -> FIXED (root cause, fix, gates);
  new KI-27 entry (systemic unrooted construction-window class: first
  tranche fixed, remaining stress-mode evidence documented).
- GRAND_PLAN.md 6.1: acceptance-map update - the stress-GC gate now runs
  for real (testTraceJitSuite 100% under native-stress+JIT and
  ASan+stress+LSan); wider corpus blocked by KI-27.
- CHANGELOG.md [Unreleased]/Fixed: new bullet for the whole tranche.
"""
import sys

REPO = "G:/project/rudy-lang" if sys.platform == "win32" else "/mnt/g/project/rudy-lang"
import os
os.chdir(REPO)


def patch(path, edits):
    with open(path, "r", encoding="utf-8", newline="") as f:
        src = f.read()
    for old, new in edits:
        n = src.count(old)
        if n != 1:
            print(f"ABORT: {path}: anchor found {n}x (expected 1):")
            print("  " + old[:120].replace("\n", "\\n"))
            sys.exit(1)
        src = src.replace(old, new)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(src)
    print(f"PATCHED {path}: {len(edits)} edit(s)")


KI25_OLD = """## KI-25: DEBUG_STRESS_GC build segfaults at startup (pre-existing, OPEN)

Observed during Task 29 gate work: any `-DDEBUG_STRESS_GC` build of the
current tree crashes with SIGSEGV ("VM state: idle or pre-initialization")
on a trivial two-line script, with the JIT fully disabled (`-X no-jit` /
`--no-jit`) and with `src/core/memory.c` reverted to HEAD - proven
independent of the P3-1 trace JIT by surgical re-bisect. The GRAND_PLAN
"stress-GC runs clean with JIT active" acceptance was therefore substituted
with a trace-by-GC-churn coexistence gate (traced hot loops interleaved with
allocation-heavy interpreted loops: byte-identical outputs). This
configuration needs triage; prime suspects are in-flight frontend WIP or an
older regression in this rarely-built debug path.
"""

KI25_NEW = """## KI-25: DEBUG_STRESS_GC build segfaults at startup (FIXED 2026-10-25 - Task 30)

Root cause (proven by an ASan+stress build): the builtin-registration pass -
`registerBuiltinOsSys`'s "name"/"sep" family and every other `registerBuiltin*` -
builds its table keys and values as plain C locals:
`tableSet(&mod->globals, copyString("name", 4), ...)`. No GC root covers those
objects until the owning table stores them, so the forced collection inside
`tableSet`'s `adjustCapacity` swept the in-flight key (heap-use-after-free in
`findEntry`, then SIGSEGV while the VM was still "idle or pre-initialization").
Normal builds never trip this: `nextGC`'s 4MB floor keeps major GCs out of the
boot phase - only the DEBUG_STRESS_GC hook fires there. The hook predates the
v7.181.1 source reshuffle, but the mode was never built, so the hazard slept.

Fix (`tools/dev/patch_t30_ki25.py` + `_v2`): a depth-counted suppression
window for the stress hook - `rudySuppressStressGc()` at `initVM()` entry,
re-armed by the first `interpret()` call, the single entry for user code
(script files, -c/-e, REPL lines, init scripts, suite programs). The window
covers the whole C-side boot (builtin registration, `setupSysModule`'s
sys.argv / sys.orig_argv / sys.path construction, cli_init, argument
staging); all pre-interpret staging was audited to be plain-C or GC-rooted,
so the boundary is safe for repeated programs. Normal builds are unaffected
(the guarded call only exists under DEBUG_STRESS_GC).

Gates: stress builds boot and run - trivial script, the 400k-iteration
stress_a program, the r1-r10 trace matrix and the r10 GC-churn coexistence
all byte-identical; `testTraceJitSuite` 100% PASS under native-stress with
the JIT live AND under ASan+stress+LSan (the GRAND_PLAN 6.1 stress-GC
acceptance is now met by the real gate, no substitution needed).
"""

KI27_NEW = """
## KI-27: Runtime construction windows hold unrooted C temporaries (systemic, OPEN - first tranche fixed)

With KI-25 fixed, DEBUG_STRESS_GC runs - and immediately earns its keep.
Several runtime paths create an object, link it into `vm.objects`, and only
root it later - or build fresh table/dict keys as C locals and pass them
straight into `tableSet`/`dictSet`, whose growth or write-barrier can force a
GC that sweeps the not-yet-stored argument. One class, many call sites:

- `exceptions.c baseExceptionInit` - the "args"/"message"/"__notes__"/
  "__cause__"/"__context__" keys (and the message value) were unrooted; every
  raised exception with a message hit this under stress, and the trace-jit
  T4 div-by-zero scenario failed silently (res=0: the raise lost the
  exception mid-propagation). FIXED (Task 30, v3+v4).
- `exceptions.c vmRecordTraceback` - per-frame "file"/"line"/"name" dict
  keys/values and the final "__traceback__" key. FIXED (Task 30, v4).
- `vm_core.c raiseException` - the incoming exception from
  `newExceptionInstance` was unrooted while `vmRecordTraceback` allocated the
  traceback; the forced GC inside the first `dictSet` freed the exception
  itself (native: silently lost; ASan: heap-use-after-free in `hashValue`).
  FIXED (Task 30, v4 - push at raise entry; both exit paths reset the stack,
  so no balanced pop is needed).
- `object_core.c newClass` - `klass->mro` is allocated after the class is
  linked into `vm.objects` but before any root reaches it; a forced GC there
  sweeps the half-built class (suite 184 under stress). FIXED (Task 30, v3).
- `ai_model_format.c` - 62 `dictSet` call sites passed fresh `keyStr`/
  `copyCString` keys and values. This class bites NORMAL builds too through
  plain GC timing: `testModelExportAndInferenceSuite` was red on the pre-fix
  control build (heap-use-after-free in `gcWriteBarrierSlow` via
  `parseModelMetadata`, identical without any Task-30 change). FIXED (Task
  30, v5+v6): a `dictSetRooted` helper for single-fresh sites and a
  `DICT_SET_SS` macro (create-push the key FIRST, then build the value) for
  the 20 double-fresh sites where C's argument evaluation order left the
  first key unrooted during the second `keyStr`'s interning `tableSet`. The
  suite is green again under normal ASan.

Still open under DEBUG_STRESS_GC (evidence captured, ASan+stress builds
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
"""

patch("benchmarks/KNOWN-ISSUES.md", [
    (KI25_OLD, KI25_NEW + KI27_NEW),
])

patch("GRAND_PLAN.md", [
    (
        "Remaining v2 candidates: calls across frames, collections, exception edges (documented out of scope for v1).**",
        "Remaining v2 candidates: calls across frames, collections, exception edges (documented out of scope for v1).**\n"
        "  - **Update (2026-10-25, Task 30):** KI-25 is fixed (stress-GC boot-window guard, see KNOWN-ISSUES) and the stress-GC gate now runs for real: `testTraceJitSuite` passes 100% under native-stress with the JIT live and under ASan+stress+LSan. The wider suite corpus under stress is blocked by the newly documented KI-27 (unrooted construction windows in runtime/AI code); its first tranche - the raise path, `newClass`, and the 62-site `ai_model_format.c` `dictSet` family, which also un-reds `testModelExportAndInferenceSuite` in normal builds - is already fixed.**",
    ),
])

patch("CHANGELOG.md", [
    (
        "### Fixed\n\n- **Re-parsing a companion .gguf vocab",
        "### Fixed\n\n"
        "- **DEBUG_STRESS_GC builds segfaulted at startup, and the runtime held several unrooted construction windows (KI-25 fixed / KI-27 first tranche, Task 30)**: the builtin-registration pass built its table keys and values as plain C locals, so the forced collection inside `tableSet`'s growth swept the in-flight key (heap-use-after-free in `findEntry`, SIGSEGV \"idle or pre-initialization\"). The stress hook is now guarded for the whole C-side boot window (`rudySuppressStressGc()` from `initVM()` until the first `interpret()`), so stress builds boot. With the mode runnable, the same unrooted-temporary class surfaced in the raise path (`baseExceptionInit` keys, `vmRecordTraceback` entries, the unrooted incoming exception in `raiseException` - the trace-jit T4 div-by-zero scenario silently lost its exception under stress), in `newClass`'s mro allocation, and in 62 `dictSet` sites across `ai_model_format.c` - that last one red in normal builds (`testModelExportAndInferenceSuite`: heap-use-after-free in `gcWriteBarrierSlow`) and now green. `testTraceJitSuite` passes 100% under native-stress with the JIT live and under ASan+stress+LSan; the remaining stress-mode findings are documented as KI-27.\n"
        "- **Re-parsing a companion .gguf vocab",
    ),
])

print("KI25_DOCS_DONE")
