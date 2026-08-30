# Rudy Garbage Collector — Tuning & Internals

Rudy uses a **non-generational mark-and-sweep** collector with an
**experimental minor (nursery) collection** pass. The runtime is
**not** copying, **not** compacting, and **not** concurrent. This file
documents the algorithm, the trigger conditions, and how to reason
about GC pressure in your code.

> **Authority:** This file documents the behavior implemented in
> `src/memory.c` and the fields declared in `include/rudy/vm.h`. When
> the source disagrees with this file, this file wins — open a
> `docs:` PR to fix the source.

## Algorithm

The collector is a classic **tri-color mark-and-sweep** with an
explicit gray stack:

1. **Mark roots.** The VM walks the stack frames, the global table,
   the open-upvalues list, and the compiler's locals. Anything
   reachable is marked.
2. **Gray-stack processing.** For each gray object, scan its
   references and mark them. Newly-marked objects are pushed onto the
   gray stack. When an object is fully scanned, it is "blackened"
   (the implementation tracks this implicitly — once we finish a
   `blackenObject` call, the object is removed from the gray stack).
3. **Sweep.** Walk the linked list of all heap objects. Anything not
   marked is unreachable and is `free()`-ed. Marked objects have their
   mark bit cleared for the next cycle.

There is no compaction. Fragmentation is possible but rare because
all `Obj` headers are the same size and the heap is well-padded.

## Generations

The runtime has **two collection passes**:

* **Major collection** (`collectGarbage` in `src/memory.c`). Walks the
  entire heap. Triggered when `vm.bytesAllocated > vm.nextGC`.
* **Minor collection** (`collectNursery` in `src/memory.c:417`).
  Recycles **only** short-lived nursery objects. Triggered when
  `vm.nurseryAllocated > vm.nextMinorGC && vm.nextMinorGC > 0`.

The nursery threshold starts at **256 KB**. A minor collection
resets `nurseryAllocated` to 0 and resets the threshold to 256 KB. A
major collection grows the heap and resets `nextGC` to
`bytesAllocated * GC_HEAP_GROW_FACTOR` (factor 2).

> **Experimental status.** The nursery is a recent addition. It is
> fully implemented and the regression test in `tests/test_runner.c`
> (`testGcGenerationalOldKeepsYoung`) verifies the "old-keeps-young"
> property: a short-lived object that is still reachable from a
> long-lived object must not be reclaimed by a minor collection.

## When does the GC run?

Every call to `reallocate()` checks the threshold after it bumps
`bytesAllocated`. So a collection can happen at any allocation
boundary. In practice:

* **Allocs from C code** (the compiler, the runtime, the stdlib) go
  through `ALLOCATE`, `GROW_ARRAY`, and the `ValueArray` grow
  macros, all of which call `reallocate`.
* **Allocs from VM code** go through `OP_CONSTANT` and the
  collection-targeted opcodes.

## How to debug GC pressure

### Compile-time flags

In `include/rudy/common.h` (or via `cmake`):

| Flag                  | Effect                                              |
|-----------------------|-----------------------------------------------------|
| `DEBUG_STRESS_GC`     | Force a full collection **on every allocation**. Brutal, but catches dangling references that would otherwise take weeks to trigger. |
| `DEBUG_LOG_GC`        | Print every `mark` and `blacken` call. Very noisy. Useful with a small script. |
| `BENCHMARK_GC`        | Print `[gc] collected N bytes in T ms` after each pass. |

### Example session

```sh
# Build with stress GC
cmake -B build -DCMAKE_C_FLAGS="-DDEBUG_STRESS_GC"
cmake --build build --config Release

# A trivial script that has no bugs but is slow
./build/Release/rudy.exe -e "x = []; for i in range(10000): x.append(i)"
```

If your script is correct, stress-GC produces correct output (just
slowly). If it crashes or returns wrong results, you've found a
premature-reclamation bug.

### Runtime introspection

There is no user-facing `gc` module. To inspect heap state from inside
a Rudy script, use the `memory.*` module (when present) or check the
`vm.bytesAllocated` field from a debugger. The VM does not currently
expose heap metrics to scripts.

## Common patterns to avoid GC pauses

1. **Don't keep large lists alive across hot loops.** A list of
   100,000 ints is ~3 MB of `Value` slots. Once allocated, it lives
   until the GC reclaims it; if the GC is busy with that list, the
   nursery threshold will trip repeatedly.

2. **Reuse lists.** If you build a list in a loop and discard it
   each iteration, prefer `list.clear()` and repopulate over
   rebinding to a new list — the old `ObjList` will be reclaimed at
   the next collection.

3. **Avoid creating new closures in hot loops.** Each closure
   allocates an `ObjClosure` and may allocate upvalues. If you can
   hoist a closure to outer scope, do so.

4. **Tensors go through the GPU allocator.** `tensor.zeros([N])`
   does not consume Rudy-heap bytes; see `docs/gpu.md`.

5. **Strings are interned.** A new string literal allocates one
   `ObjString` that is then deduplicated via the string table.
   Repeated string concatenation still creates new `ObjString`s for
   each `+` operation; for hot paths, use a `StringBuilder`-like
   pattern (`"".join(...)` is implemented in `src/builtin.c`).

## Memory model invariants

* **Write-then-store.** The pattern `push(OBJ_VAL(obj)); tableSet(..., obj); pop();`
  is used in the compiler and the stdlib to keep a freshly-allocated
  object alive across a hash table insertion that could trigger a
  collection. See the `allocateObject` and `tableSet` sites in
  `src/compiler.c` and `src/builtin.c` for examples.

* **The stack is a root.** Every live `Value` on the VM's value stack
  is reachable for the duration it is on the stack.

* **Upvalues outlive their stack frame.** When a local variable is
  captured by a closure, the runtime allocates an `ObjUpvalue` and
  the VM copies the local's value into it. When the function returns,
  the upvalue is "closed" (its value is no longer a pointer into the
  dead stack frame).

## Known limitations

* **Stop-the-world.** All user code pauses during a collection. The
  nursery pass is shorter but still pauses.
* **No finalizers.** Objects do not have `__del__`-like cleanup.
  Files opened with `open()` and not closed by the user are closed
  by the OS when the process exits.
* **No weak references.** A weakref module is on the roadmap but not
  implemented.
* **No incremental/concurrent collection.** The entire heap is marked
  and swept in a single critical section.

## See also

* `src/memory.c` — the entire collector is here, ~500 lines.
* `include/rudy/vm.h` — `VM` struct fields (`bytesAllocated`,
  `nextGC`, `nurseryAllocated`, `nextMinorGC`, `grayStack`).
* `tests/test_runner.c:testGcGenerationalOldKeepsYoung` — the
  regression test.
* `docs/jit.md` — the JIT allocates native code pages that are
  tracked separately.
* `docs/gpu.md` — tensor memory is not GC-managed.
