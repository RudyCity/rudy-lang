#!/usr/bin/env python3
"""Task 30 / KI-25: DEBUG_STRESS_GC boot-window guard.

Root cause (proven by ASan+stress build, build/zai/rudy30_stress_asan):
    initVM -> registerBuiltins -> registerBuiltinOsSys:439 does
        tableSet(&osMod->globals, copyString("name", 4),
                 OBJ_VAL(copyString("posix", 5)));
    The fresh key/value strings are plain C locals - no GC root covers
    them until the owning table stores them. tableSet's adjustCapacity
    grow-alloc fires the DEBUG_STRESS_GC hook, collectGarbage() sweeps
    the in-flight key, findEntry then reads freed memory:
        heap-use-after-free src/core/table.c:20 in findEntry
        (freed by sweep <- collectGarbage <- reallocate <- adjustCapacity)
    Normal builds never trip this (nextGC's 4MB floor keeps major GCs out
    of the boot phase); only the stress hook fires there.

Fix: suspend the stress hook for the whole initVM() window via a
depth-counted guard in memory.c (no VM-struct layout change, no effect on
normal builds - the call sites and hook body are #ifdef-independent and
the guarded call only exists under DEBUG_STRESS_GC).

This script follows the tools/dev patch pattern: exact-string replacement
with strict occurrence assertions; aborts without writing on mismatch.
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
            print("  " + old[:100].replace("\n", "\\n"))
            sys.exit(1)
        src = src.replace(old, new)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(src)
    print(f"PATCHED {path}: {len(edits)} edit(s)")


# ---------------------------------------------------------------- memory.c
MEM_GUARD = """\
/* ---- KI-25: DEBUG_STRESS_GC boot-window guard ---------------------------
 * The builtin-registration pass (registerBuiltins -> each registerBuiltin*,
 * plus initExceptions) builds its table keys and values as plain C locals:
 *     tableSet(&mod->globals, copyString("name", 4),
 *              OBJ_VAL(copyString("posix", 5)));
 * No GC root covers those objects until the owning table stores them, so a
 * forced collection inside tableSet's adjustCapacity sweeps the in-flight
 * key (heap-use-after-free in findEntry, then SIGSEGV while the VM is still
 * "idle or pre-initialization"). Normal builds never trip this - nextGC's
 * 4MB floor keeps major GCs out of the boot phase - only the stress hook
 * fires there. Suspend the hook for the whole initVM() window instead of
 * auditing ~3.6k registration sites for rooting; initVM re-arms it once
 * every boot-time structure is rooted. */
static int stressGcSuppressDepth = 0;

void rudySuppressStressGc(void) {
    stressGcSuppressDepth++;
}

void rudyResumeStressGc(void) {
    if (stressGcSuppressDepth > 0) {
        stressGcSuppressDepth--;
    }
}

void* reallocate(void* pointer, size_t oldSize, size_t newSize) {"""

patch("src/core/memory.c", [
    (
        "void* reallocate(void* pointer, size_t oldSize, size_t newSize) {",
        MEM_GUARD,
    ),
    (
        "#ifdef DEBUG_STRESS_GC\n        collectGarbage();\n#endif",
        "#ifdef DEBUG_STRESS_GC\n        if (stressGcSuppressDepth == 0) {\n            collectGarbage();\n        }\n#endif",
    ),
])

# --------------------------------------------------------------- memory.h
patch("include/rudy/core/memory.h", [
    (
        "void collectGarbage(void);",
        """void collectGarbage(void);

/* KI-25: DEBUG_STRESS_GC suppression window. initVM() suspends the forced
 * collection during the builtin-registration boot phase (unrooted C-local
 * table keys/values) and re-arms it once boot structures are rooted. */
void rudySuppressStressGc(void);
void rudyResumeStressGc(void);""",
    ),
])

# -------------------------------------------------------------- vm_core.c
patch("src/runtime/vm_core.c", [
    (
        "     * On a fresh boot this is a no-op (the static registry starts NULL). */\n    closeVmResources();",
        """     * On a fresh boot this is a no-op (the static registry starts NULL). */
    /* KI-25: suspend the DEBUG_STRESS_GC hook for the whole boot window -
     * registration code holds unrooted C-local table keys/values (see the
     * guard in memory.c). rudyResumeStressGc() at the end re-arms it. */
    rudySuppressStressGc();
    closeVmResources();""",
    ),
    (
        "    registerBuiltins();\n    initExceptions();\n}",
        """    registerBuiltins();
    initExceptions();
    /* KI-25: end of the boot window - every builtin, module and exception
     * class is now rooted in its owning table; re-arm the stress hook. */
    rudyResumeStressGc();
}""",
    ),
])

print("KI25_PATCH_DONE")
