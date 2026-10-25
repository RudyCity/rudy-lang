#!/usr/bin/env python3
"""Task 30 / KI-25 docs v2: GRAND_PLAN (corrected anchor) + CHANGELOG only.
KNOWN-ISSUES.md was already patched successfully by patch_t30_docs.py.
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


patch("GRAND_PLAN.md", [
    (
        "Remaining v2 candidates: calls across frames, collections, exception edges (documented out of scope for v1).",
        "Remaining v2 candidates: calls across frames, collections, exception edges (documented out of scope for v1).\n"
        "  - **Update (2026-10-25, Task 30): KI-25 fixed; the stress-GC acceptance now runs for real.** The stress hook is guarded for the whole C-side boot window (`rudySuppressStressGc()` from `initVM()` until the first `interpret()`), so `DEBUG_STRESS_GC` builds boot; `testTraceJitSuite` passes 100% under native-stress with the JIT live and under ASan+stress+LSan. The wider suite corpus under stress is blocked by the newly documented KI-27 (unrooted construction windows in runtime/AI code); its first tranche - the raise path, `newClass`, and the 62-site `ai_model_format.c` `dictSet` family, which also un-reds `testModelExportAndInferenceSuite` in normal builds - is already fixed.",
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

print("KI25_DOCS_V2_DONE")
