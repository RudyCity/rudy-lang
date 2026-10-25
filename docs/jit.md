# Rudy JIT — Direct-Memory Native Code Compiler

The Rudy JIT compiles selected bytecode sequences to **x86-64 machine
code at runtime**, executes them on the host CPU, and writes the
result back to the VM stack. The JIT is **optional** (compiled in by
default, but no-op if the build is not on x86-64 or the user opts
out). The implementation is in `src/jit.c`.

> **Authority:** This file documents the behavior implemented in
> `src/jit.c` and the API declared in `include/rudy/jit.h`. When the
> source disagrees with this file, this file wins — open a
> `docs:` PR to fix the source.

## Tier 2: Trace JIT for hot bytecode loops (P3-1)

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

## When is the JIT active?

The runtime checks three conditions:

1. `RUDY_JIT_X86_64` is defined at compile time. CMake sets this
   automatically when targeting x86-64 (Intel/AMD 64-bit) on Linux,
   macOS, or Windows. ARM64 builds (Apple Silicon, AWS Graviton) are
   **not** JIT-compiled at present.
2. The `jit` module has been imported by the script (e.g.
   `import jit`).
3. The `isJitSupported()` function returns `true` (same as
   condition 1).

If any of these fail, the script falls back to interpreted execution
with no error.

## What does the JIT compile?

The JIT supports two patterns:

1. **Native binary functions.** `jit.compile_native(fn, argTypes)`:
   given a Rudy function `fn` and its expected argument types, it
   returns a callable that takes those arguments in C-ABI order and
   returns a `Value` in Rudy's tagged-union format.
2. **Hot loop promotion.** A loop that has been executed `JIT_HOT
   _THRESHOLD` times (the current implementation uses an
   interpreter-level counter) is promoted to a native-code body.
   The native body shares the same VM state; on exit, control
   returns to the VM.

## Memory safety

The JIT allocates **executable memory pages** via the platform's
appropriate API:

| Platform | API                                | Default page size |
|----------|------------------------------------|-------------------|
| Windows  | `VirtualAlloc` with `PAGE_READWRITE`, then `VirtualProtect` to `PAGE_EXECUTE_READ` | 64 KiB |
| Linux    | `mmap(PROT_READ\|PROT_WRITE)` then `mprotect(PROT_READ\|PROT_EXEC)` | 4 KiB |
| macOS    | `mmap` + `mprotect` (same as Linux)  | 4 KiB |

Every allocated page is recorded in a fixed-size table
(`JIT_EXEC_MAX = 64`). On `freeJit()`, every page is released. This
fixes the **page-leak bug** that earlier releases had: without the
table, every JIT compile leaked a page until the process exited.

The test `testJitPageLeakRegression` (in `tests/test_runner.c`)
verifies the fix: it compiles two different functions in a row and
asserts the page count is at most 1, not 2.

## API

From Rudy:

```python
import jit

# Compile a function to native code
def add(a, b):
    return a + b

native_add = jit.compile_native(add, [int, int])
print(native_add(2, 3))  # 5

# Check whether JIT is active on this build
if jit.is_supported():
    print("native code will be used for hot paths")
else
    print("falling back to interpreter")
```

From C (e.g. to add a new opcode handler):

```c
#include "rudy/jit.h"

void* page = allocateExecutableMemory(4096);
if (page == NULL) {
    fprintf(stderr, "JIT page allocation failed\n");
    return;
}
/* Write machine code into `page` ... */
finalizeExecutablePage(page, 4096);  /* RW -> RX, flush icache */
((void (*)(void))page)();            /* jump to it */
```

## Hot loop promotion

A "hot loop" is a backward `OP_LOOP` whose source offset has been
executed more than a threshold number of times. When the VM
encounters a hot loop, it:

1. Allocates an executable page.
2. Emits native code that mirrors the loop body (a register-machine
   translation of the stack-machine bytecode).
3. Stores the native address in a side table keyed by the loop's
   chunk pointer + IP.
4. The next iteration of the loop jumps directly to the native
   code; on exit, control returns to the VM with the loop's
   continuation IP set past the `OP_LOOP`.

This is **not** a tracing JIT. It is a per-loop, ahead-of-time
translation of straight-line bytecode. The native code is **not**
recompiled; if a loop's contents change (e.g. by `OP_SET_PROPERTY`
on a captured local), the native code does not track the change
and falls back to the interpreter.

## Disabling the JIT

Two ways:

* **At build time.** Pass `-DCMAKE_C_FLAGS="-DRUDY_JIT_X86_64=0"`.
  The `jit` module still exists but `isJitSupported()` returns
  `false` and `compile_native` is a no-op.
* **At runtime.** Don't `import jit`. Calls to
  `jit.compile_native` raise an `ImportError`-equivalent.

## Tier-2 Bytecode Peephole Optimizer & SIMD Vectorization

Rudy v7.56.0 introduces a dedicated **Tier-2 Bytecode Peephole Optimizer** (`src/jit_opt.c`) and **256-bit SIMD Vector Engine** (`src/simd_vector.c`):

### Features:
1. **Super-Instruction Fusion**: Fuses generic `OP_GET_LOCAL` / `OP_SET_LOCAL` into specialized single-byte instructions (`OP_GET_LOCAL_0..7`, `OP_SET_LOCAL_0..7`).
2. **Constant Folding**: Precomputes constant arithmetic operations at bytecode compilation time.
3. **Dead Bytecode Elimination**: Strips unreachable bytecode sequences following `OP_RETURN`.
4. **256-Bit SIMD Math Vectorization**: Unrolled vector routines for tensor addition, subtraction, elementwise multiplication, dot product, ReLU, Sigmoid, and MatMul.

### Rudy API:
```python
import jit

# 1. Trigger Tier-2 optimization passes
opt_info = jit.optimize()
print("Optimization Tier  :", opt_info["tier"])       # 2
print("AVX2 SIMD Supported:", opt_info["simd_avx2"]) # True

# 2. Inspect JIT optimizer telemetry
stats = jit.stats()
print("Super-instructions fused :", stats["super_instructions_fused"])
print("Constants folded         :", stats["constants_folded"])
print("Dead bytecodes eliminated:", stats["dead_bytecodes_eliminated"])

# 3. Query SIMD vector width
simd_info = jit.simd_info()
print("SIMD Vector Width (Bits):", simd_info["vector_width_bits"]) # 256
```

## See also

* `src/jit.c` & `src/jit_opt.c` — JIT compiler and Tier-2 optimizer.
* `src/simd_vector.c` — 256-bit SIMD vectorized routines.
* `include/rudy/jit_opt.h` & `include/rudy/simd_vector.h` — JIT/SIMD C headers.
* `tests/test_suite_7.c:testJitOptimizerAndSIMD` — JIT & SIMD test suite.
* `docs/opcodes.md` — opcodes that the JIT can compile.
* `docs/gpu.md` — what happens to tensor opcodes.
