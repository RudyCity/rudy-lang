# Anatomy of the Specialized Opcode VM

*Part 2 of "Building a Language and an LLM Runtime in C11" — how a 153-opcode interpreter gets fast without stopping being simple.*

**Status:** draft, October 2026 · **Reading time:** ~10 min · **Sources:** `docs/opcodes.md`, `include/rudy/core/opcode.h`, `docs/jit.md`, `benchmarks/README.md`, `GRAND_PLAN.md` §6.1 (Task 29 update)

---

Every language runtime eventually faces the same fork in the road: keep
the interpreter simple and slow, or start carving out special cases until
the simple design is unrecognizable. RudyLang's bytecode VM took a third
path — **specialize the top of the usage distribution, fuse the hot
adjacent pairs, and JIT the loops** — while keeping one generic path that
defines the semantics for everything else. This post walks through the
three layers with the measured numbers attached.

## Layer 0: the instruction set

Every instruction the VM executes is a single byte from the `OpCode`
enum. The authoritative reference is `docs/opcodes.md` (the repo follows
a "doc wins" rule: when code and document disagree, the code is fixed) —
153 distinct `OP_*` mnemonics appear in `include/rudy/core/opcode.h` as
counted by grep. Each entry in the reference carries its operand format
and stack effect, in the classic Crafting Interpreters style: u16
constant-pool indices for globals, u8 stack slots for locals, u16 jump
offsets.

A flat single-byte ISA with fixed operand shapes is what makes every
later optimization possible: dispatch is a `switch` over one byte, and
the compiler can emit any instruction it wants without a variable-length
encoding scheme.

## Layer 1: specialization — `OP_GET_LOCAL_0` through `OP_GET_LOCAL_7`

Open `include/rudy/core/opcode.h` and look at the top of the local-access
group: eight opcodes declared back-to-back:

```c
OP_GET_LOCAL_0,
...
OP_GET_LOCAL_7,
```

These are the workhorses. A local read normally costs two dispatch
decisions: fetch the opcode, *then* fetch and decode its u8 slot operand.
For slots 0–7 — which dominate real code, because the first few locals
are where the loop counters, accumulators, and receivers live — the
operand is folded into the opcode itself. One byte in, one dispatch, no
operand decode. The generic `OP_GET_LOCAL` (u8 slot) stays for the tail
of the distribution; the compiler picks the specialized form whenever the
slot fits.

The same philosophy produced a whole fusion family:

| Opcode | What it fuses |
|--------|---------------|
| `OP_INCR_LOCAL` / `OP_DECR_LOCAL` | read-modify-write of a local in one dispatch (no push/pop round-trip) |
| `OP_INCR_LOOP` | the for-range counter increment fused with the loop back-edge |
| `OP_GET_GLOBAL_SLOT` / `OP_SET_GLOBAL_SLOT` | global access with a *precomputed slot* instead of a name-pool lookup |
| `OP_CONCAT_LOCAL` | string concatenation into a local without intermediate stack traffic |

The rule of thumb: **every dispatch you remove is worth more than making
the remaining dispatches clever.** A dispatch means a fetch, a bounds
check, a jump table hop, and stack churn; fusing `i += 1` with the
back-edge costs one enum entry and saves two full dispatches per
iteration of every counted loop in every program.

## Layer 2: the object fast paths

Opcode specialization only pays if the memory behind the opcodes is also
predictable. Instance layout has already been through one documented
redesign: an early fixed 64-slot inline blob (~1.6 KB per instance, four
slots ever used) was replaced by **exact-fit heap arrays** grown on
demand — a "hidden classes lite" step. Wide instances (5–64 fields) stay
on an interned-pointer scan; beyond 64, a hash table takes over as
dictionary mode.

The measured results from the micro-benchmark suite
(`benchmarks/README.md`, Rudy vs CPython baselines):

| Workload | Before | After | vs CPython |
|----------|--------|-------|------------|
| Method-call dispatch (generation-guarded MIC) | — | 62.9 ms | 1.50x |
| + generation-guarded MIC + `OP_INVOKE` fast path | — | **53.2 ms** | **1.72x** |
| Dedicated fan-out bench (old shared 1-entry memo) | ~46.8 ms (thrashing) | **37.2 ms** (hashed MIC) | 1.62–1.71x |

One deliberate *non*-optimization is documented too: attribute
reads/writes stay on the inline scan because the fast array caps at four
fields, where a pointer-compare scan is already optimal. Knowing where
*not* to add machinery is part of the design.

## Layer 3: the trace JIT

The interpreter's hottest loops never reach the end of this ladder —
they graduate to machine code. The Tier-2 trace JIT (`docs/jit.c`
reference in `src/runtime/jit.c`, `docs/jit.md`) works like this:

1. **Count back-edges** at `OP_LOOP` / `OP_INCR_LOOP`. At 128 hits, the
   recorder arms at the loop header.
2. **Record one linear iteration** as bytecode ranges — but only an
   allow-list of opcodes may appear (integer/float arithmetic, local
   slots, global name reads/writes, comparisons, fused conditional
   jumps, back-edges). Calls, collections, and exception edges reject
   the loop *permanently* (sticky) — no half-supported traces.
3. **Validate statically**: a type simulation checks every value is
   type-stable across the back edge (fixpoint), so the native code needs
   no runtime type tags inside the loop body.
4. **Lower to x86-64**: entry type guards, a native operand stack,
   direct `frame->slots` access, baked global-table entries guarded by
   `vm.globalsVersion`, fused compare-and-exit, and a native back-jump.
   `INCR_LOOP` loops are *rotated* so the committed counter increment
   runs before the body.
5. **Side-exit on guard miss**: type change, division by zero, NaN
   compare, or a taken loop-exit branches to a trampoline that flushes
   the native stack back to the VM stack at the exact resume `ip` —
   byte-identical VM state, as if the interpreter had run every
   iteration.

The headline number from the acceptance record (`GRAND_PLAN.md`, Task 29
update): the 10-million-iteration loop benchmark went **415 ms → 112 ms,
about 3.7x**, with the full 221-suite parity green and the differential
fuzzer at 100/100 *with the JIT live*. A `-X no-jit` / `--no-jit`
kill-switch turns the whole tier off for debugging.

## What the design teaches

1. **Specialize the top of the distribution; keep one generic truth.**
   The generic opcodes define semantics; the specialized ones are pure
   speed with identical observable behavior. When in doubt, the doc-wins
   reference resolves the argument.
2. **Fusion beats cleverness.** The wins in the table came from removing
   dispatches and slot decodes, not from exotic dispatch techniques.
3. **A JIT is a VM design constraint, not a bolt-on.** Side-exits require
   that interpreter state be *exactly* recoverable at any instruction
   boundary — which forces the clean stack discipline the interpreter
   benefits from everywhere else. You cannot retrofit that cheaply.
4. **Measure or it didn't happen.** Every number in this post comes from
   a committed benchmark script or an acceptance record — the same
   reproducibility rule the whole series follows.
