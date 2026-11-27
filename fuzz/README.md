# Rudy Fuzzing

This directory contains the **libFuzzer harnesses** for Rudy's untrusted-input
parsers:

| Harness | Fuzz target | Source |
|---|---|---|
| `compile_fuzzer` | `compile()` — lexer, parser, code generator, resolver | `src/frontend/*`, `src/core/*` |
| `gguf_parse_fuzzer` | `convertGgufToRmdl()` — GGUF importer/converter | `src/ai/ai_gguf_converter.c` |
| `rmdl_load_fuzzer` | `rmdlLoadModel()` / `rmdlLoadModelMmap()` — RMDL container | `src/ai/ai_model_format.c` |
| `lora_load_fuzzer` | `rmdlLoraLoad()` — `.lora` / GGUF / RMDL / PEFT adapters | `src/ai/ai_rmdl_lora.c` |
| `onnx_import_fuzzer` | `onnxImportFile()` — ONNX Protobuf importer | `src/ai/onnx_import.c` |

The four model-parser harnesses are Workstream D item 3 of the security plan:
every model format Rudy can open is attacker-controlled bytes, and the loaders
are reachable from `rudy convert`, `rudy run-model`, `torch.load_model()`,
`onnx.load()` and `torch.lora.load()` without any validation layer in front.

> **Scope of `compile_fuzzer`:** it exercises `compile()` only. It does **not**
> execute the bytecode. Running arbitrary bytecode is unsafe by design (the VM
> has `OP_TRY` / `OP_RAISE` but no memory isolation), and a "crash" in the VM
> under fuzzer input is not a meaningful test of the language. The model-parser
> harnesses do *not* run inference either — they only parse a file and drop the
> result.

## Quick start

### Build everything

```sh
CC=clang ./fuzz/build.sh
```

One compile pass produces all five binaries under `fuzz/build/`. Requires
Clang 14+ on Linux (libFuzzer lives in compiler-rt). `CC` defaults to `clang`.

### Run the compiler fuzzer for 60 seconds

```sh
./fuzz/build.sh run 60
```

which is the same as:

```sh
./fuzz/build/compile_fuzzer fuzz/seed/ \
    -max_total_time=60 -print_final_stats=1 -artifact_prefix=fuzz/build/
```

### Run each model-parser fuzzer for 60 seconds

```sh
./fuzz/build.sh run-parsers 60
```

which is the same as:

```sh
./fuzz/build/gguf_parse_fuzzer   fuzz/seed/gguf -max_total_time=60 -artifact_prefix=fuzz/build/
./fuzz/build/rmdl_load_fuzzer    fuzz/seed/rmdl -max_total_time=60 -artifact_prefix=fuzz/build/
./fuzz/build/lora_load_fuzzer    fuzz/seed/lora -max_total_time=60 -artifact_prefix=fuzz/build/
./fuzz/build/onnx_import_fuzzer  fuzz/seed/onnx -max_total_time=60 -artifact_prefix=fuzz/build/
```

Add `-close_fd_mask=3` for long unattended runs: the model parsers print one
diagnostic line per rejected input, which is useful for a 60 s smoke run and
noise for an overnight one. The flag closes stderr too, so re-run a crash
artifact **without** it to get the full AddressSanitizer report.

### What CI should run

The `fuzz` job in `.github/workflows/ci.yml` currently builds with
`CC=clang ./fuzz/build.sh` and runs `compile_fuzzer` for 60 s. To cover the
model parsers as well, the job only needs two extra steps:

```sh
CC=clang ./fuzz/build.sh
./fuzz/build/gguf_parse_fuzzer  fuzz/seed/gguf  -max_total_time=60 -print_final_stats=1 -artifact_prefix=fuzz/build/
./fuzz/build/rmdl_load_fuzzer   fuzz/seed/rmdl  -max_total_time=60 -print_final_stats=1 -artifact_prefix=fuzz/build/
./fuzz/build/lora_load_fuzzer   fuzz/seed/lora  -max_total_time=60 -print_final_stats=1 -artifact_prefix=fuzz/build/
./fuzz/build/onnx_import_fuzzer fuzz/seed/onnx  -max_total_time=60 -print_final_stats=1 -artifact_prefix=fuzz/build/
```

A crash makes libFuzzer exit 77 and drop a `fuzz/build/crash-*` file; ASan/UBSan
aborts exit non-zero as well. Treat any non-zero exit as a failure, exactly like
the existing `compile_fuzzer` step does.

## Model-parser harness design

The four parsers take a **path**, not a byte buffer, so each harness
materialises the fuzzer input on disk before calling the target:

1. `mkstemp()` creates the file (`O_CREAT|O_EXCL` semantics, mode 0600,
   unpredictable name — a symlink planted at a guessable path can never be
   followed),
2. the bytes are written with a short-write-safe `write(2)` loop,
3. the parser runs; its return value is ignored on purpose ("no crash" is the
   oracle — a rejected file is a valid outcome),
4. both the input file and any output file are `unlink()`ed.

That logic lives in `fuzz/fuzz_tempfile.h` (shared by all four harnesses), and
the common VM lifetime in `fuzz/fuzz_vm.h`:

* `rmdlLoadModel()`, `rmdlLoadModelMmap()`, `rmdlLoraLoad()` (its RMDL branch)
  and `onnxImportFile()` allocate GC objects and report failures through
  `runtimeError()`, so they require `initVM()`. The harnesses boot **one** VM
  per process (lazily, on first input) and tear it down from a destructor.
  Per-input `initVM()`/`freeVM()` — the `compile_fuzzer` shape — costs ~3.6k
  builtin registrations and a 1 MiB nursery per input, capping throughput in
  the low hundreds of exec/s, which is too slow for a binary format.
* The RMDL harness calls `rmdlUnmapModel()` after each load so the process does
  not accumulate one mmap handle per input (the handles are otherwise only
  released at `freeVM()`).
* `convertGgufToRmdl()` is a plain stdio/malloc path, but it shares the VM
  contract for uniformity.

Input size is capped at 1 MiB by the harness (`RUDY_FUZZ_MAX_INPUT`); the
harness itself never sizes an allocation from the input, only the parser does.

### Per-target notes

* **gguf_parse_fuzzer** pins `precision="q4_k_m"` (the canonical CLI default)
  and `maxLayers=0` (all layers). Those are trusted argv choices, not file
  bytes; the option grammar (`prune=`, `topic-index`, `dendritic`, ...) is not
  part of this attack surface. The converter writes an RMDL to a second
  `mkstemp()` path, which is unlinked after the call.
* **rmdl_load_fuzzer** calls both entry points on the same bytes.
  `rmdlLoadModel()` tries the mmap reader and only falls back to the buffered
  `fread` path when `mmap()` fails; a regular temp file always mmaps, so the
  buffered reader is **not** the primary coverage target (it is exercised only
  when the kernel refuses the mapping). `rmdlLoadModelMmap()`'s own bounds
  checks are covered directly.
* **lora_load_fuzzer** covers all four container branches in one harness:
  `RLOR` (binary adapter), `GGUF` (llama.cpp adapter), `RMDL` (adapter in a
  model container) and the `rmdlLoraImportPeft()` fallback (safetensors/PEFT).
  Known, benign wart: the RMDL branch drops its model dict without calling
  `rmdlUnmapModel()`, so one mmap handle per RMDL-magic input stays in the VM
  teardown registry until exit. Once `vm.max_map_count` is reached the loader
  degrades to the buffered read path; it does not crash or leak heap. This is
  the loader-teardown class tracked by `fuzz/leak_driver_rmdl.c`.
* **onnx_import_fuzzer** discards the returned dict and the error text. If
  libFuzzer reports `out-of-memory` on an input, treat it as a
  resource-exhaustion finding for the parser (a 100-byte file can declare
  enormous TensorProto dims), not as a harness bug.

## Seed corpus

`fuzz/seed/` holds the compiler seeds (top level) and one directory per model
parser. The model seeds are the hostile fixtures from
`tests/fixtures/security/`, so a fresh run starts on adversarial inputs:

| File | Covers |
|---|---|
| `gguf/bad_tensorcount.gguf` | tensor_count that cannot be backed by the file |
| `gguf/bad_blockcount.gguf` | implausible `block_count` metadata |
| `gguf/gguf_typebytes.gguf` | unconvertible tensor type / element count |
| `gguf/gguf_short_payload.gguf` | payload runs past end of file |
| `gguf/valid_tiny.gguf` | a small well-formed GGUF (deep-path seed) |
| `rmdl/rmdl_shape_mismatch.rmdl` | shape that does not match totalElements |
| `rmdl/rmdl_valid_fp64.rmdl` | a small well-formed FP64 RMDL |
| `lora/test_adapter.lora` | binary `RLOR` adapter branch |
| `lora/valid_tiny.gguf` | GGUF adapter branch |
| `lora/rmdl_valid_fp64.rmdl` | RMDL container branch |
| `lora/t_9dim.safetensors` | PEFT/safetensors import branch |
| `onnx/onnx_add_f32.onnx` | committed ONNX fixture (`tests/fixtures/`) |
| `onnx/onnx_export_linear.onnx` | ONNX exported by Rudy's own exporter: Linear layer plus a raw f32 initializer payload |

`compile_fuzzer` is pointed at `fuzz/seed/` in CI, and libFuzzer recurses, so it
also ingests the model seeds as "source code" — they are one input each, they
fail to compile, and they add no coverage. Harmless, and the alternative
(moving the compiler seeds) would silently change what the existing CI step
fuzzes.

Two seeds were taken from the build tree rather than `tests/fixtures/` because
no committed equivalent exists: `lora/test_adapter.lora` (written by the repo's
own `rmdlLoraSave`) and `onnx/onnx_export_linear.onnx` (written by the repo's own
ONNX exporter). Everything else is a byte-for-byte copy of a committed fixture.

`.gitignore` ignores `*.gguf`, `*.rmdl`, `*.safetensors` and `*.onnx` outside
`tests/fixtures/security/`, so these model seeds need either negation rules in
`.gitignore`, e.g.

```gitignore
!fuzz/seed/**/*.gguf
!fuzz/seed/**/*.rmdl
!fuzz/seed/**/*.safetensors
!fuzz/seed/**/*.onnx
```

or `git add -f fuzz/seed/` when they are committed. `run-parsers` refuses to run
a target whose corpus directory is missing, so a checkout without them fails
loudly rather than fuzzing an empty corpus.

> **Known crash in the corpus (as of this commit):** `rmdl_shape_mismatch.rmdl`
> trips a real heap-use-after-free inside the loader —
> `src/ai/ai_model_format.c:1163` frees `sTensors`, then
> `src/ai/ai_model_format.c:1165` formats the error message with
> `sTensors[t].name`. `rmdl_load_fuzzer` therefore aborts on its own seed until
> that error path is fixed (copy the name before freeing, or raise the error
> before the frees). Keep the seed: it is the reproducer.

After a crash libFuzzer writes a reproducer to
`-artifact_prefix` (default `./crash-<hash>`, this script sets
`fuzz/build/`). Re-run it directly:

```sh
./fuzz/build/rmdl_load_fuzzer fuzz/build/crash-<hash>
```

## After a crash

libFuzzer writes the reproducer to the artifact prefix. Re-running it prints
the full sanitizer report:

```sh
./fuzz/build/compile_fuzzer crash-<hash>
```

```
==12345==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x...
READ of size 4 at 0x...
    #0 0x... in parsePrecedence (src/frontend/compiler.c:1234)
    #1 0x... in expression (src/frontend/compiler.c:567)
    ...
```

Steps to fix:

1. `git add` the reproducer (so the test is preserved).
2. Write a regression test in `tests/test_runner.c` that feeds the same bytes
   to the entry point and asserts it does **not** crash.
3. Fix the bug in the parser.
4. Confirm the regression test fails before the fix and passes after.
5. Add the minimal reproducer to the matching `fuzz/seed/<target>/` directory
   so future runs start from it.

## What is NOT being tested

* The **VM dispatch loop** and **bytecode execution** (see the scope note).
* The **GC** as a target: `compile_fuzzer` only reclaims on `freeVM()`, the
  parser harnesses rely on the ordinary threshold-driven GC. A dedicated
  GC-targeted fuzzer is a roadmap item.
* The **JIT** — not linked into the fuzzers.
* The **bundler** and the **CLI** — different input model (argv/paths); they
  are covered by `fuzz/leak_driver*.c` instead.
* The **RMDL buffered reader** (`rmdlLoadModel`'s `fread` fallback) is only
  reached when `mmap()` fails, which a regular temp file never triggers.
* The **converter option grammar** (precision/`prune=`/`topic-index` strings)
  — trusted argv, not file bytes.

## Tuning

Useful libFuzzer flags:

| Flag | Effect |
|------|--------|
| `-max_total_time=600` | Run for 10 minutes. |
| `-max_len=4096` | Cap input size (the harness also caps at 1 MiB). |
| `-jobs=4 -workers=4` | Parallel fuzzing on 4 cores. |
| `-print_final_stats=1` | Print coverage at the end. |
| `-close_fd_mask=3` | Silence the parsers' per-rejection diagnostics. |
| `-use_value_profile=1` | Track which input bytes affect which branches (slower but more thorough). |

A typical development loop:

```sh
./fuzz/build.sh                                          # build all five
./fuzz/build/gguf_parse_fuzzer fuzz/seed/gguf \
    -max_total_time=300 -print_final_stats=1             # fuzz 5 min
```

## See also

* `fuzz/compile_fuzzer.c` — compiler harness.
* `fuzz/gguf_parse_fuzzer.c`, `fuzz/rmdl_load_fuzzer.c`, `fuzz/lora_load_fuzzer.c`,
  `fuzz/onnx_import_fuzzer.c` — model-parser harnesses.
* `fuzz/fuzz_tempfile.h` — mkstemp input plumbing, `fuzz/fuzz_vm.h` — VM lifetime.
* `fuzz/build.sh` — build script (all targets, one compile pass).
* `fuzz/leak_driver_rmdl.c` — deterministic LeakSanitizer probe for model-load
  teardown, the companion to these harnesses.
* `tests/fixtures/security/` — the hostile fixtures used as model seeds.
* `.github/workflows/ci.yml` — the `fuzz` job.
