# Rudy Profiler (`rudy --profile`)

The built-in opcode profiler counts how many times each VM instruction
executes and prints a sorted summary. It is intended for:

* Spotting hot opcodes (often `OP_GET_LOCAL` / `OP_GET_GLOBAL`).
* Verifying that loops were compiled to tight opcode sequences.
* Confirming that the JIT is firing (you'll see `OP_JIT_*` opcodes
  dominating).

## Launching

```sh
rudy --profile examples/06_algorithms.rdy
```

The script runs to completion normally, then the interpreter prints the
profile summary after the script's last line of output.

## Output format

```
=============================== RUDY PROFILER SUMMARY ===============================
Opcode                Executions
--------------------------------------------------------------------------------------
OP_GET_LOCAL          14238812
OP_CONSTANT            9432187
OP_POP                 8102231
OP_CALL                1200432
OP_JUMP                  22194
...
--------------------------------------------------------------------------------------
Total:                29812301 opcodes in 1.842 s (16.2 M opcodes/s)
```

Each row is a single opcode from `include/rudy/opcode.h`. The execution
count is the number of times the dispatch loop executed that opcode.
"Total" is the cumulative count and the throughput in opcodes/sec.

## Interpreting the numbers

| Observation | Likely cause |
|-------------|--------------|
| `OP_GET_GLOBAL` near the top | Hot loop reads a global. Promote to a local. |
| `OP_CALL` dominates | Pure-Python call overhead. Reduce function call depth. |
| `OP_JIT_LOOP_*` present | JIT was engaged; should be faster than baseline. |
| Many `OP_PROPERTY` accesses | Possibly missing a local cache. |
| `OP_INVOKE_*` high | Repeated method dispatch on same object; consider local. |

## Caveats

* The profiler counts **bytecode** dispatches, not source-level statements.
  A single `for i in range(0, n)` becomes ~5 opcodes per iteration.
* The profiler does **not** time I/O, GC, or native FFI calls separately.
  They appear in the elapsed-time denominator but not in the opcode count.
* The summary is a flat histogram — there is no per-function or
  per-line breakdown. (Planned for v7.4.)
* Recompiling a script in the same process resets the counters.

## Profiling tips

1. Run the script under `--profile` once with representative data.
2. Find the top 3 opcodes. If they are not what you expect, your
   compiler is doing something surprising.
3. Move hot reads from globals to locals; move hot writes out of
   list/dict ops.
4. If a tight numeric loop is the bottleneck, look at JIT output with
   `rudy --jit-trace script.rdy` (debugging flag, x86-64 only).

## Roadmap (v7.4+)

* Per-function call-stack samples (deterministic sampling profiler).
* Per-line source attribution.
* JSON output (`--profile --json`) for ingestion into `pprof`/`flamegraph`.
* Integration with the in-source `breakpoint()` to record surrounding
  opcode counts on each hit.
