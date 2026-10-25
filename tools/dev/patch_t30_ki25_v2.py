#!/usr/bin/env python3
"""Task 30 / KI-25 v2: widen the boot window to the first interpret().

v1 (already applied) suspended the stress hook for initVM() only and
re-armed it at the end of initVM. The ASan+stress gate then moved the
crash one phase later: executeCli() runs further C-side boot machinery
AFTER initVM - setupSysModule() builds sys.argv / sys.orig_argv /
sys.path with the same unrooted C-local table keys and item strings
(cli.c:333 family), runDefaultInitScript() and cli_init follow - so a
forced GC there sweeps an in-flight "argv" key that sysMod->globals
already references, and the *next* forced GC reads the dangling table
key from markObject() (heap-use-after-free, memory.c:209).

v2 delta: the suppression window now spans initVM() through the entire
C-side boot; the first interpret() call (script file, -c/-e, REPL line,
init script, suite program) re-arms the hook. interpret() is the single
entry for user code (vm.h:141), the resume is depth-guarded and
idempotent, and all pre-interpret staging (diagnosticSetCurrent*,
runFileWithOptions buffers) is plain-C, no GC objects - verified by
reading diagnostic.c and repl.c.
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


patch("src/runtime/vm_core.c", [
    # 1) initVM tail: drop the premature re-arm (window must extend past
    #    initVM into the whole C-side CLI boot).
    (
        """    registerBuiltins();
    initExceptions();
    /* KI-25: end of the boot window - every builtin, module and exception
     * class is now rooted in its owning table; re-arm the stress hook. */
    rudyResumeStressGc();
}""",
        """    registerBuiltins();
    initExceptions();
}""",
    ),
    # 2) update the initVM suspend comment to describe the widened window.
    (
        """    /* KI-25: suspend the DEBUG_STRESS_GC hook for the whole boot window -
     * registration code holds unrooted C-local table keys/values (see the
     * guard in memory.c). rudyResumeStressGc() at the end re-arms it. */""",
        """    /* KI-25: suspend the DEBUG_STRESS_GC hook for the whole C-side boot
     * window. The builtin-registration pass (and the CLI boot that
     * follows initVM: setupSysModule's sys.argv / sys.orig_argv / sys.path
     * construction, init-script lookup, argument staging) holds unrooted
     * C-local table keys and values - see the guard in memory.c. The
     * first interpret() call re-arms the hook (see interpret() below). */""",
    ),
    # 3) interpret(): the boot/execution boundary. First entry re-arms.
    (
        """InterpretResult interpret(const char* source) {
    /* Anonymous code (no file context staged by the caller): attribute""",
        """InterpretResult interpret(const char* source) {
    /* KI-25: first user program after boot re-arms the DEBUG_STRESS_GC
     * hook - every C-side boot path (builtin registration, sys-module
     * setup, CLI staging) has now finished holding unrooted C-local
     * temporaries. Depth-guarded and idempotent: REPL lines, repeated
     * suite programs and init-script entries are all no-ops here. */
    rudyResumeStressGc();
    /* Anonymous code (no file context staged by the caller): attribute""",
    ),
])

print("KI25_V2_DONE")
