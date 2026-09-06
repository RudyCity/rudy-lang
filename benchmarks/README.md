# RudyLang Benchmarks (H-3)

A reproducible microbenchmark suite to back up the performance claims in the
README. The runner (`rudy_bench_runner`) loads a `.rdy` script, executes it on
the interpreter, and prints wall-clock seconds.

## How to run

```sh
cmake -B build -DRUDY_BUILD_BENCH=ON
cmake --build build
./build/rudy_bench_runner benchmarks/01_fib.rdy
```

## What each benchmark measures

| File | Feature exercised | README claim validated |
|------|-------------------|------------------------|
| `01_fib.rdy`        | Recursive function calls, arithmetic | "interpreter overhead" baseline |
| `02_matmul.rdy`     | Triple-nested loops, list indexing    | "Near-C performance" |
| `03_listcomp.rdy`   | Range iteration, modulo, integer ops  | "In-Place Arithmetic Engine" |
| `04_string_concat.rdy` | String interning, list+join         | "string builder" idiom |
| `05_actor_mailbox.rdy` | Actor mailbox dispatch              | "Lock-Free Isolated Actor Model" |
| `06_jit_loop.rdy`   | Hot numeric loop                      | "Direct Memory JIT Compiler" |
| `simd_bench.rdy`    | 256-bit AVX2 FMA, reductions, in-place tensor math & autograd | "Hardware SIMD Vectorization" |

## Methodology

* Each script prints `=== START ===` and `=== END ===` around the region to
  be timed. The C runner measures the entire `run()` call (including
  compilation) so the `=== START ===` markers are advisory.
* Run on a cold cache, single CPU, release build (`-O3` on GCC/Clang,
  `/O2` on MSVC).
* Report a median of 3 runs.
* Note the hardware: CPU model, core count, RAM, OS.

## Results template (fill in per release)

| Benchmark        | v7.3.0 (s) | v7.2.4 (s) | Δ %   | Notes |
|------------------|-----------:|-----------:|------:|-------|
| 01_fib           |            |            |       |       |
| 02_matmul        |            |            |       |       |
| 03_listcomp      |            |            |       |       |
| 04_string_concat |            |            |       |       |
| 05_actor_mailbox |            |            |       |       |
| 06_jit_loop      |            |            |       |       |

## Caveats

* The interpreter is single-threaded by default (GIL). Actor benchmarks
  measure message-passing overhead, not parallel speedup.
* The JIT triggers after a threshold of iterations; very short loops will
  not benefit and will look slower than CPython.
* These are microbenchmarks. Production workloads (HTTP servers, parsers,
  numerical code) should be measured with `wrk`, `ab`, or your domain tool.
