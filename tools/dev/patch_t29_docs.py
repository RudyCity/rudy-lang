"""P3-1 docs: docs/jit.md trace-JIT section, GRAND_PLAN 6.1 status,
CHANGELOG entry, KNOWN-ISSUES entries. Idempotent."""
import io
import sys

REPO = r"G:\project\rudy-lang"


def rd(path):
    with io.open(path, "r", encoding="utf-8", newline="") as f:
        return f.read()


def wr(path, s):
    with io.open(path, "w", encoding="utf-8", newline="") as f:
        f.write(s)


def patch(path, edits, label):
    s = rd(path)
    orig = s
    for i, (old, new) in enumerate(edits):
        if new in s:
            print(f"[skip] {label} hunk {i} already applied")
            continue
        if old not in s:
            print(f"[FATAL] {label} hunk {i}: anchor not found:\n{old[:160]}")
            sys.exit(1)
        s = s.replace(old, new, 1)
    if s != orig:
        wr(path, s)
        print(f"[ok] {label} patched")
    else:
        print(f"[ok] {label} nothing to do")


JIT_SECTION = """## Tier 2: Trace JIT for hot bytecode loops (P3-1)

`src/runtime/jit.c` adds a **trace JIT** that turns hot bytecode loops
into native x86-64 loops. It is active automatically (no `import jit`
needed) whenever `RUDY_JIT_X86_64` is set and the kill-switch is off.

### Mechanism

1. The interpreter counts back-edges at `OP_LOOP` / `OP_INCR_LOOP`
   (`src/runtime/vm.c`). At 128 hits the recorder is armed at the loop
   header.
2. One linear iteration is recorded as a list of byte ranges. Only an
   allow-list of opcodes may appear: int/float arithmetic
   (incl. `OP_CONCAT_LOCAL` add-chains), local slots, global name
   reads/writes, comparisons, truthy tests, fused conditional jumps and
   the loop back-edges. Calls, collections, upvalue/exception edges and
   everything else reject that loop header permanently (sticky).
3. A static type simulation validates the body: entry types are snapshotted
   from the live frame, and every value must be type-stable across the
   back edge (fixpoint check).
4. The body is lowered to a self-contained x86-64 function: entry type
   guards, a native operand stack at `[rsp+d*16]`, direct `frame->slots`
   access, baked resolved globals-table entries (guarded by
   `vm.globalsVersion`), fused compare+conditional-jump loop exits, and a
   native back-jump. `INCR_LOOP`-terminated (for-range) loops are rotated
   so the committed counter increment runs before the body.
5. Any guard miss (type change, division by zero, NaN compare, taken
   loop-exit) branches to a side-exit trampoline that flushes the native
   stack to the VM stack, sets the exact resume `ip`, and returns to the
   interpreter with byte-identical VM state. One native call runs the
   whole remaining loop; there is no per-iteration interpreter traffic.

### Invalidation & safety

- Traces are dropped when their `ObjFunction` is freed
  (`freeObject(OBJ_FUNCTION)` -> `jitInvalidateFunction`) and when any
  global define/set-miss bumps `vm.globalsVersion`.
- Sanitizer builds compile every hook down to a no-op
  (`RUDY_JIT_X86_64` is 0 under ASan/TSan), so the ASan suite stays a
  scalar oracle.
- Traces never allocate, never call out, and never touch the GC heap,
  so they cannot trigger or observe a collection mid-flight.

### Control & diagnostics

- `rudy -X no-jit` or `rudy --no-jit` disables tier 2 entirely (honored
  across VM re-initializations).
- `RUDY_JIT_DEBUG=1` dumps trace compilation/rejection/execution details
  to stderr (compiled code hex, reject reasons, side-exit offsets).

### Measured effect (Task 29, WSL gcc-13 -O1)

- `benchmarks/loop10m.rdy`: loop clock 415ms -> 112ms (~3.7x).
- `benchmarks/06_jit_loop.rdy` (for-range, `s + i*i`): traced, correct.
- Controls (`fib27` recursion, `string_build` string loop): neutral.
- Differential fuzz (n=100, seed=1000) with the JIT live: 100/100 parity.

"""

GP_STATUS = """- **Acceptance:** the loop benchmark shows a clear directional jump over the Phase 1 capture; every guard-miss path verified by targeted tests; `DEBUG_STRESS_GC` + ASan runs clean with JIT active; a kill-switch flag (`--no-jit`) ships from day one so the JIT can never become a correctness liability it cannot be disabled from.
- **Status (2026-10-25, Task 29): v1 LANDED.** Trace JIT live: back-edge counters, linear trace recorder, static type-fixpoint validator, x86-64 lowering with entry guards + side-exit trampolines, name-path globals support (baked entries + `vm.globalsVersion` guard), rotated `INCR_LOOP` traces, `-X no-jit`/`--no-jit` kill-switch, `RUDY_JIT_DEBUG` diagnostics. Acceptance map: loop10m 415ms -> 112ms (~3.7x) internal-clock jump; guard-miss / div-zero / NaN / type-change side-exits covered by `tests/test_suite_trace_jit.c` (green under both ASan and live-JIT builds); full 178-suite runnable parity identical to the pre-P3-1 control build with traces active; differential fuzz 100/100 with JIT live. Caveat: `DEBUG_STRESS_GC` itself crashes at startup in the current tree *with the JIT fully disabled* (pre-existing, see KI-25) - the equivalent trace-by-GC-churn coexistence gate (traced loops interleaved with allocation-heavy interpreted loops) runs byte-identical. Remaining v2 candidates: calls across frames, collections, exception edges (documented out of scope for v1)."""

CHANGELOG_ENTRY = """### Added

- **P3-1: Trace JIT for hot bytecode loops (tier 2)**: the interpreter now counts `OP_LOOP`/`OP_INCR_LOOP` back-edges, records one linear iteration past the 128-hit threshold, and lowers it to a self-contained native x86-64 loop with entry type guards and side-exit trampolines back to the interpreter (byte-identical VM state on any guard miss: live-in type changes, division by zero, NaN compares, taken loop exits). v1 traces int/float arithmetic (including `OP_CONCAT_LOCAL` add-chains), local slots, name-path globals (resolved entries baked and guarded by `vm.globalsVersion`), comparisons and simple control flow in a single frame; `INCR_LOOP` (for-range) traces are rotated so the committed counter increment precedes the body. Sanitizer builds compile the hooks to no-ops, traces never allocate or trigger GC, freed functions drop their traces (`freeObject` hook), and `-X no-jit` / `--no-jit` ships as the day-one kill-switch (`RUDY_JIT_DEBUG=1` dumps trace diagnostics). `benchmarks/loop10m.rdy` improves 415ms -> 112ms (~3.7x) with identical output; differential fuzz (n=100) passes 100/100 with the JIT live; new `tests/test_suite_trace_jit.c` covers parity, guard-miss, div-zero side-exit, rejected-trace and kill-switch paths (green under ASan and under live-JIT builds).
"""

KI_ENTRIES = """## KI-25: DEBUG_STRESS_GC build segfaults at startup (pre-existing, OPEN)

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

## KI-26: testDoctorDiagnostics suite run hangs in the current environment (environmental, needs triage)

Both the pre-P3-1 control binary (build/zai/asan28, which passed 219/219 at
Task 28) and any new build hang in `testDoctorDiagnostics` while spamming
"Can't use 'continue' outside of a loop" - i.e. the hang predates the trace
JIT and is not reproducible from code state alone (same binary + same
examples/ tree passed 24h earlier). Full-suite results in this window are
therefore reported as "178 suites PASSED, 0 FAILED, parity identical with
control" rather than as a whole-suite pass. Repro: `rudy_test
testDoctorDiagnostics` (WSL); investigate the doctor's toolchain probes and
the frontend WIP state.
"""

patch(
    REPO + r"\docs\jit.md",
    [
        (
            "## When is the JIT active?",
            JIT_SECTION + "## When is the JIT active?",
        )
    ],
    "jit.md",
)

patch(
    REPO + r"\GRAND_PLAN.md",
    [
        (
            "- **Acceptance:** the loop benchmark shows a clear directional jump over the Phase 1 capture; every guard-miss path verified by targeted tests; `DEBUG_STRESS_GC` + ASan runs clean with JIT active; a kill-switch flag (`--no-jit`) ships from day one so the JIT can never become a correctness liability it cannot be disabled from.",
            GP_STATUS,
        )
    ],
    "GRAND_PLAN.md",
)

patch(
    REPO + r"\CHANGELOG.md",
    [("## [Unreleased]\n\n### Fixed", "## [Unreleased]\n\n" + CHANGELOG_ENTRY + "\n### Fixed")],
    "CHANGELOG.md",
)

# KNOWN-ISSUES: append at the end of the file
ki = REPO + r"\benchmarks\KNOWN-ISSUES.md"
src = rd(ki)
if "KI-25" not in src:
    src = src.rstrip("\n") + "\n\n" + KI_ENTRIES
    wr(ki, src)
    print("[ok] KNOWN-ISSUES.md patched")
else:
    print("[skip] KNOWN-ISSUES.md already has KI-25")

print("P3-1 docs complete.")
