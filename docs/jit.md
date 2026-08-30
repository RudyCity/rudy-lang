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

## Limitations

* **x86-64 only.** ARM64 support is on the roadmap. Until then, the
  JIT is a no-op on Apple Silicon and AWS Graviton.
* **No SSE/AVX vectorization.** The emitted code uses scalar x86-64
  instructions only.
* **No deoptimization.** A hot loop that becomes cold is not
  recompiled back to bytecode; it stays native until the chunk
  itself is freed.
* **No cross-chunk inlining.** A hot loop that calls a function in
  another chunk falls back to the VM for the call.
* **Tensors are not JIT-compiled.** The `@` (matmul) opcode is
  handled by the GPU module, not the JIT. See `docs/gpu.md`.

## See also

* `src/jit.c` — the entire JIT, ~260 lines.
* `include/rudy/jit.h` — the public API.
* `tests/test_runner.c:testJitPageLeakRegression` — the regression
  test.
* `examples/25_jit_and_super_instructions.rdy` — a working example.
* `docs/opcodes.md` — opcodes that the JIT can compile.
* `docs/gpu.md` — what happens to tensor opcodes.
