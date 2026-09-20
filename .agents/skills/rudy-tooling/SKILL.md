---
name: rudy-tooling
description: Rudy (RudyLang) build, packaging, and developer tooling reference - rudy run, build (standalone executable bundler), transpile (AOT to C11 / WASM), format (auto-formatter with v7.7.0 comment preservation), pkg (package manager: init, install, list), rdb-style --debug (interactive debugger with breakpoints, step, inspect), --profile (GC + perf stats), -c bytecode cache (.rdyc), interactive REPL, and the rudy_modules/ + rudy_packages/ layout. Use when invoking the rudy CLI, setting up a new project, bundling a release, transpiling to native/WASM, debugging, or profiling Rudy code. Do NOT use for: core syntax (use rudy-syntax-fundamentals), async/threading/actor (use rudy-concurrency), stdlib APIs (use rudy-stdlib), performance/JIT/GPU tuning (use rudy-perf-engineering), or compiler/VM internals (use rudy-internals).
---

# Rudy Tooling

Reference for the Rudy (RudyLang v7.7.0) command-line interface, build
system, package manager, debugger, profiler, and REPL. This skill is
about *running* Rudy — not writing it. For language syntax, see
`rudy-syntax-fundamentals`. For module APIs, see `rudy-stdlib`.

## 1. The `rudy` CLI at a glance

The `rudy` binary is the single entry point. Every operation is a
subcommand or flag. Run `rudy --help` to print this list (also in
`src/main.c::printHelp`):

```
Usage: rudy [options] [script [args]]

  -e <code>                     Execute the given code directly
  --strict                      Enforce runtime type annotations strictly
  --profile <file.rdy>          Run script and print execution profile summary
  --debug <file.rdy>            Run script in interactive debugger mode
  -c <file.rdy>                 Compile script to bytecode file (.rdyc)
  build <file.rdy> -o <app.exe> Build self-contained standalone executable (.exe)
  transpile <file.rdy> -o <out.c>  Transpile Rudy to standalone ANSI C / WASM
  format <file.rdy>             Auto-format file to stdout (v7.6.0+)
  format -i <file.rdy>          Auto-format in place
  test [path] [options]         Discover and run tests with unittest (v7.104.0)
  doctor [options]              Diagnose environment, compilers & toolchains (v7.86.0)
  embed [dir] [options]         Semantic codebase AST embedding & vector search (v7.127.0)
  e2e [dir] [options]           Autonomous in-memory headless E2E test runner (v7.127.0)
  model-to-asm <in> [-o <out>]  Compile binary model (.rmdl) to standalone assembly (.rasm)
  run-asm <file.rasm> [options] Execute inference directly from assembly container
  train-asm <file.rasm> [opts]  Train model directly in assembly via in-place SGD optimizer
  run-model <file.rmdl> [opts]  Generate text or execute inference (--gpu, --lora <path>, --draft <d.rmdl>, --mmap, --nvme-cache, --fast, --no-think)
  convert <in> -o <out> [opts]  Unified auto-detecting converter (.rmdl, .gguf, .safetensors, .onnx, Apple MLX, .lora <-> PEFT)
  train-lora <in> -o <out.lora> Train low-rank adapter matrices directly on CPU via SGD
  svd-lora <student> --teacher <t> -o <a> Extract residual LoRA via Truncated SVD
  rsi merge --model <b> --lora <a> -o <f> Fuse LoRA adapter directly into base weights (v7.234.0)
  model info <file>             Universal inspector for .onnx, .safetensors, Apple MLX, .gguf, .rmdl
  model bench <file> [opts]     Universal benchmark across .onnx, .safetensors, Apple MLX, .gguf, .rmdl
  model compress <in> -o <out>  Compress model weights (q4_k_m, int4, int8, bit1, ternary)
  compress-model <in> -o <out>  Compress model weights (int4, int8, bit1, ternary)
  mlx-to-rmdl <in> -o <out>     Convert Apple MLX SafeTensors to .rmdl format (v7.185.0)
  safetensors-to-rmdl <in> -o <out> Convert SafeTensors model to .rmdl format (v7.185.0)
  gguf-to-rmdl <in> -o <out>    Convert GGUF v3 to .rmdl with topic indexing & quantization (v7.206.0)
  rmdl-to-gguf <in> -o <out>    Convert .rmdl to GGUF v3 with block dequantization & streaming (v7.229.0)
  rmdl-to-safetensors <in> -o <out> Convert .rmdl to standard SafeTensors (-q f16|bf16|f32)
  rmdl-to-mlx <in> -o <out_dir> Convert .rmdl to Apple MLX model directory (-q f16|8bit|4bit|f32)
  onnx-to-rmdl <in> -o <out>    Convert ONNX Protobuf graph to .rmdl format
  rmdl-to-onnx <in> -o <out>    Convert .rmdl to standard ONNX Protobuf graph (--dynamic)
  serve <model.gguf|model.rmdl> Run OpenAI-compatible HTTP & SSE server (--api-key, --rate-limit, tools)
  skills [install|examples]     List, inspect, and install 14 AI agent skills (v7.135.0+)
  skill <name>                  Display reference manual for an AI skill from terminal
  --error-format=<fmt>          Diagnostic error format: rich | ai | json | plain
  --ai-errors                   Emit structured AI-remediation error blocks
  pkg init [name]               Initialize a new rudy_package.json manifest
  pkg list                      List installed packages in rudy_modules/
  pkg install <name>            Install a package into rudy_modules/
  -v, --version                 Display Rudy version
  -h, --help                    Display this help message
  <script.rdy>                  Execute script file
  (no args)                     Start interactive REPL
```

## 2. Running a script

```powershell
# run a .rdy file
.\build\Release\rudy.exe examples\01_hello.rdy

# run with strict runtime type verification enabled
.\build\Release\rudy.exe --strict app.rdy

# pass CLI args to the script (accessible via sys.argv)
.\build\Release\rudy.exe my_app.rdy arg1 arg2

# inline code
.\build\Release\rudy.exe -e "print(2 + 2)"

# REPL (interactive shell)
.\build\Release\rudy.exe
```

The REPL has readline-like history and works the same on Windows
(builtin consolehandler) and POSIX (readline). Multi-line input is
automatically detected from open delimiters `()[]{}` , trailing line
continuations `\`, trailing block colons `:`, and active indentation levels.

### Default Runtime Init Script & Configuration (v7.198.0+)

Rudy automatically discovers and executes a user-defined startup script before entering the REPL, running a script, or executing `-c` inline code:

**Search Order (first match wins):**
1. `$RUDY_INIT` environment variable (explicit path override).
2. Per-user init script: `%APPDATA%\rudy\init.rdy` (Windows) / `~/.rudy/init.rdy` (Unix/macOS).
3. `./rudy.config.rdy` in the current working directory.

```powershell
# 1. Set up a persistent user init file (Windows)
New-Item -Path "$env:APPDATA\rudy" -ItemType Directory -Force
Set-Content "$env:APPDATA\rudy\init.rdy" "print('[rudy] user init loaded')"

# 2. Run with environment override
$env:RUDY_INIT = "C:\my_workspace\startup.rdy"
.\build\Release\rudy.exe

# 3. Suppress init script loading for a single invocation
.\build\Release\rudy.exe --no-init

# 4. Isolated mode (-I) also automatically suppresses init scripts
.\build\Release\rudy.exe -I
```

## 3. `rudy format` (v7.6.0+, comment-preserving v7.7.0+)

```powershell
# to stdout
.\build\Release\rudy.exe format src\main.rdy

# in place
.\build\Release\rudy.exe format -i src\main.rdy

# write to different file
.\build\Release\rudy.exe format src\main.rdy -o formatted.rdy

# CI-friendly idempotence check
.\build\Release\rudy.exe format --check src\main.rdy
if ($LASTEXITCODE -ne 0) { exit 1 }

# stdin/stdout
type my.rdy | .\build\Release\rudy.exe format -
```

**What the formatter does:**
- Normalizes indentation to 4 spaces.
- Inserts a single space around binary ops, comparisons, assignments.
- Preserves `#` line comments verbatim (v7.7.0+).
- Strips trailing whitespace on otherwise-empty lines.
- Converts `\` line continuations to physical newlines.
- Normalizes `else` to the same line as `}` — but does not reflow
  unrelated lines.

**What the formatter does NOT do** (per `docs/format.md`):
- No line wrapping (100-char cap is informational).
- No reflow of user line breaks.
- No configuration — there is no `.rudy_format.toml`.

**Idempotence guarantee:** `rudyFormat(rudyFormat(x)) == rudyFormat(x)`
for any well-formed Rudy source, including files with comments. This
is asserted by `tests/test_runner.c::testFormat` case 15.

## 3.1. `rudy test` & `unittest` CLI Runner (v7.104.0)

Rudy provides a native test discovery and execution engine inspired by `pytest` and `python -m unittest`:

```powershell
# Run a specific test script
.\build\Release\rudy.exe test tests\test_math.rdy

# Run test runner via -m unittest flag
.\build\Release\rudy.exe -m unittest tests\test_math.rdy

# Auto-discover all test_*.rdy and *_test.rdy files in a directory
.\build\Release\rudy.exe test tests/

# Verbose output with per-test method status
.\build\Release\rudy.exe test tests/ -v

# Filter test files by pattern
.\build\Release\rudy.exe test tests/ -f "calc"

# Abort immediately on first failure
.\build\Release\rudy.exe test tests/ --fail-fast

# Emit machine-readable JSON results
.\build\Release\rudy.exe test tests/ --json
```

## 3.2. `rudy doctor` — Toolchain & Workspace Diagnostics (v7.86.0)

Probes the host development environment, native compilers, polyglot runtimes, and project syntax health:

```powershell
# Run standard health audit
.\build\Release\rudy.exe doctor

# Verbose mode: inspect paths, architectures, and compiler versions
.\build\Release\rudy.exe doctor -v

# Audit project manifests and validate syntax across all .rdy scripts
.\build\Release\rudy.exe doctor --project ./my-project

# Automatically repair/scaffold missing project manifests
.\build\Release\rudy.exe doctor --fix
```

## 3.3. `rudy skills` — AI Agent Skills & Codebase Examples Manager (v7.102.0 / v7.138.0)

Inspect and install Rudy's 14 specialized agent skills (`.agents/skills/`) and download or set verified example scripts directly into your codebase:

```powershell
# List all 14 registered skills with summaries and aliases
.\build\Release\rudy.exe skills

# Read full skill reference directly in terminal
.\build\Release\rudy.exe skill syntax
.\build\Release\rudy.exe skill stdlib
.\build\Release\rudy.exe skill tooling

# Install all 14 skills into current project (.agents/skills/)
.\build\Release\rudy.exe skills install

# Install skills AND set verified Rudy examples directly to project (examples/)
.\build\Release\rudy.exe skills install --examples
.\build\Release\rudy.exe skills install ./my-project --examples

# Download or set verified Rudy example scripts directly to codebase
.\build\Release\rudy.exe skills examples
.\build\Release\rudy.exe skills examples ./my-project
.\build\Release\rudy.exe skills download-examples ./my-project

# Install specific skill into current project
.\build\Release\rudy.exe skills install syntax
```

### Detailed AI Agent Error Handling (`E0801`–`E0804`)
When executing `rudy skills`, any error emits structured diagnostics with Carets and an embedded `<<<AI_DIAGNOSTIC>>>` machine-readable JSON block containing category, error code, detailed searched paths, Levenshtein typo suggestion, and actionable AI remediation instructions:
- `E0801`: `SkillNotFoundError` with Levenshtein typo suggestion (`Did you mean 'syntax'?`)
- `E0802`: `SkillFileNotFoundError` detailing all candidate filesystem paths searched
- `E0803`: `SkillInstallError` for permission and directory write errors
- `E0804`: `ExampleSyncError` for network download and local example fallback status


## 3.4. AI-Enriched Error Diagnostics & CLI Flags (v7.102.0)

Rustc/Python 3.12-style error reporting with code snippets, visual carets `^^^^`, category codes (`E0001`–`E0901`), Levenshtein typo suggestions, and AI remediation blocks:

```powershell
# Default rich visual output with carets and suggestions
.\build\Release\rudy.exe app.rdy

# Output structured JSON error diagnostics for automated tooling
.\build\Release\rudy.exe --error-format=json app.rdy

# AI-agent optimized format with explicit remediation directives
.\build\Release\rudy.exe --error-format=ai app.rdy

# Force AI diagnostic blocks alongside standard output
.\build\Release\rudy.exe --ai-errors app.rdy
```

## 4. `rudy build` — Standalone executable bundler

```powershell
.\build\Release\rudy.exe build examples\01_hello.rdy -o dist\hello.exe
```

Produces a single-file `.exe` (or platform-native binary) that
embeds:
- The `rudy` VM/interpreter
- The user's script
- All `rudy_modules/` content (third-party packages)
- The runtime standard library

The resulting binary has **no runtime dependency on Rudy**; you can
ship it to a machine without the toolchain installed. The current
implementation is a self-extracting archive that unpacks to a temp
dir on first run and re-execs itself.

## 5. `rudy transpile` — AOT to C11 / WASM

```powershell
# C output (compile with gcc/clang)
.\build\Release\rudy.exe transpile my_app.rdy -o my_app.c
gcc -O2 my_app.c -o my_app

# WASM output (compile with emcc)
.\build\Release\rudy.exe transpile my_app.rdy -o my_app.c
emcc -O2 my_app.c -s WASM=1 -o my_app.html
```

The transpiler emits ANSI C11 that uses the same runtime as the
interpreted mode. Constraints:
- The `actor` module is unavailable in transpiled output (no GIL
  bypass in single-process native code).
- The `gpu` module is unavailable unless you link against a CUDA /
  OpenCL driver.
- `threading` maps to pthreads (POSIX) or native threads (Win32).

## 6. `rudy -c` — Bytecode cache

```powershell
# compile to .rdyc
.\build\Release\rudy.exe -c examples\01_hello.rdy
# produces examples\01_hello.rdyc (binary)
# the next run is a fast path: load cached bytecode, skip lex+parse
.\build\Release\rudy.exe examples\01_hello.rdy
```

`.rdyc` files are not portable across versions — the bytecode format
is tied to the interpreter that produced it. Delete the cache to
force a re-parse.

## 7. `rudy pkg` — Package manager & PubGrub Solver

```powershell
# initialize a new project (creates rudy.toml and rudy_package.json)
.\build\Release\rudy.exe pkg init my_app

# search for packages in the central registry
.\build\Release\rudy.exe pkg search torch

# resolve dependencies with PubGrub and generate rudy.lock
.\build\Release\rudy.exe pkg lock

# verify SHA256 integrity checksums in rudy.lock
.\build\Release\rudy.exe pkg verify

# install all dependencies
.\build\Release\rudy.exe pkg install

# list installed packages
.\build\Release\rudy.exe pkg list
```

`rudy_modules/` is the local install directory (analogous to
`node_modules/` or `site-packages/`). The `rudy.lock` pins exact versions
and SHA-256 hashes for deterministic installs.

## 7.1. `rudy mobile` — Mobile Toolchain

```powershell
# initialize a new mobile project (flutter / android / ios)
.\build\Release\rudy.exe mobile init my_mobile_app flutter

# build release mobile package (APK/AAR or XCFramework)
.\build\Release\rudy.exe mobile build android --release
.\build\Release\rudy.exe mobile build ios --release

# generate cross-platform FFI bridge files
.\build\Release\rudy.exe mobile generate-bridges src/mobile_bridges
```

## 7.2. Neural Model Operations (`rudy model`, `rudy run-model`, `rudy compress-model`) (v7.142.0)

Rudy provides a dedicated CLI suite for inspecting, running, benchmarking, and compressing deep learning models:

```powershell
# 1. Generate text from prompt via .rmdl model
.\build\Release\rudy.exe run-model model.rmdl --prompt "What is machine learning?"

# 2. Inspect model architecture, tensor shapes, and quantization format
.\build\Release\rudy.exe model info model.rmdl

# 3. Micro-benchmark inference throughput (tokens/sec and latency ms)
.\build\Release\rudy.exe model bench model.rmdl --iterations 50

# 4. Compress model with 5-pillar suite (Quantization, Pruning, Low-Rank, KV-Quant)
.\build\Release\rudy.exe model compress model.rmdl -o model_opt.rmdl --quant int4 --prune 0.25 --low-rank 16 --kv-quant int8

# 5. Compress FP32 model to 1-bit binary (31.9x compression)
.\build\Release\rudy.exe model compress model.rmdl -o model_bit1.rmdl --quant bit1

# 6. Convert GGUF to RMDL with topic indexing, pruning, and low-rank factorization
.\build\Release\rudy.exe gguf-to-rmdl model.gguf -o model.rmdl -q q4_0 --prune 0.30 --low-rank 16 --kv-quant int8 --distill "meta-llama/Llama-3-8B"
```

## 7.3. OpenAI-Compatible Model Serving (`rudy serve`) (v7.245.0)

Rudy provides a native high-performance HTTP & SSE streaming inference server compatible with the OpenAI API specification. Supports `.gguf`, `.rmdl`, `.safetensors`, Apple MLX directories, and `.onnx` models natively via automatic multi-tier ephemeral bridging, structured JSON mode, and SSE stream usage tracking:

```powershell
# 1. Start server with GPU acceleration:
rudy serve "models/MiniCPM5-2B-Q4_K_M.gguf" --port 8000 --model-name "minicpm5-2b" --gpu-layers 42

# 2. CLI Options:
#   --port <N>         : HTTP listening port (default: 8000)
#   --host <ip>        : Host address (default: 127.0.0.1)
#   --model-name <str> : Model identifier returned in /v1/models (alias: --alias)
#   --gpu-layers <N>   : Offload N layers to GPU CUDA/Metal (default: 33)
#   --ctx <N>          : Context window token limit (default: 4096)
#   --threads <N>      : Compute thread pool size (default: 8)

# 3. Test non-streaming Chat Completion via cURL:
curl.exe -X POST http://127.0.0.1:8000/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{"model":"minicpm5-2b","messages":[{"role":"user","content":"Hello!"}]}'

# 4. Test Real-time SSE Token Streaming:
curl.exe -N -X POST http://127.0.0.1:8000/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{"model":"minicpm5-2b","messages":[{"role":"user","content":"Write a haiku"}],"stream":true}'
```

Compatible with **Vercel AI SDK** (`@ai-sdk/openai`), Cursor, Cline, OpenWebUI, and official OpenAI Python/Node SDKs.

## 8. `rudy --profile` — Profiler

```powershell
.\build\Release\rudy.exe --profile examples\06_algorithms.rdy
```

Output (abbreviated):

```
=== Rudy Profile Summary ===
Total wall time:        0.084 s
GC pause time (total):  0.012 s
GC pause count:         18
  Gen 0 collections:    16  (avg 0.4 ms)
  Gen 1 collections:    2   (avg 3.1 ms)
Heap high-water mark:   4.2 MB
Allocation rate:        3.4 M allocs/sec
Hot functions (top 3):
  bubblesort  : 0.041 s  (49%)
  comparison  : 0.022 s  (26%)
  swap        : 0.011 s  (13%)
```

Pair with `rudy --profile -- json` (planned) to machine-parse.
For deep dives, write your own instrumentation: `time.time()` deltas
around suspect blocks.

## 9. `rudy --debug` — Interactive debugger

```powershell
.\build\Release\rudy.exe --debug examples\02_control_flow.rdy
```

The debugger (sometimes called `rdb`, named after `gdb`/`pdb`) is an
embedded REPL. It pauses at the first executable line and accepts:

```
(rudy-dbg) help              # show commands
(rudy-dbg) step              # execute one line
(rudy-dbg) next              # execute one line, skip into function calls
(rudy-dbg) continue          # run until next breakpoint
(rudy-dbg) break 25          # set breakpoint at line 25
(rudy-dbg) break foo         # set breakpoint at function entry
(rudy-dbg) print x           # show value of `x`
(rudy-dbg) inspect obj       # show fields and dunder methods
(rudy-dgb) list              # show 5 lines around current line
(rudy-dbg) quit              # abort
```

The debugger does **not** currently support:
- Watchpoints (use `print` after `step` instead).
- Conditional breakpoints (use `if cond: break` in source).
- Postmortem (core-dump-style) analysis.

## 10. Project layout

A typical Rudy project:

```
my_app/
├── rudy_package.json
├── main.rdy
├── lib/
│   ├── helpers.rdy
│   └── parser.rdy
├── tests/
│   ├── test_main.rdy
│   └── test_parser.rdy
├── examples/
│   └── demo.rdy
├── rudy_modules/                 # pkg install target
│   └── requestor/
└── build/                        # CMake build dir (gitignored)
    └── Release/
        └── rudy.exe
```

`import` searches `cwd/` and `rudy_modules/` and `$RUDY_PATH`.

## 11. Build system

The project uses CMake. From the repo root:

```powershell
# configure
cmake -B build

# build (Release)
cmake --build build --config Release

# build with benchmarks enabled
cmake -B build -DRUDY_BUILD_BENCH=ON
cmake --build build --config Release

# clean rebuild
rm -rf build
cmake -B build
cmake --build build --config Release
```

Resulting binaries (in `build/Release/` on Windows, `build/` on
POSIX):

| Binary                       | Purpose                                |
|------------------------------|----------------------------------------|
| `rudy.exe` / `rudy`          | Main CLI: run, format, build, etc.     |
| `rudy_test.exe`              | 38 test suites (5+ for format)         |
| `rudy_test_threads.exe`      | Multi-threading regression suite       |
| `rudy_test_socket_win.exe`   | Winsock regression suite               |
| `rudy_test_socket_posix`     | POSIX socket regression suite          |

## 12. Editor support

There is no first-party LSP yet. The community-maintained
[`rudy-lang/vscode-rudy`](https://github.com/rudy-lang/vscode-rudy)
extension provides:
- Syntax highlighting (TextMate grammar)
- Bracket matching for `()`, `[]`, `{}`
- Indent rules (4 spaces, Python-style)
- Run-on-save (`rudy %file`)

For Vim/Neovim, use `tree-sitter-rudy` (planned).

## 13. CI / pre-commit

A common pre-commit setup (`.pre-commit-config.yaml` or equivalent):

```yaml
- repo: local
  hooks:
    - id: rudy-format
      name: rudy format --check
      entry: rudy format --check
      language: system
      pass_filenames: true
      types: [rudy]
```

And on CI:

```powershell
rudy format --check (Get-ChildItem -Recurse -Filter *.rdy)
if ($LASTEXITCODE -ne 0) { exit 1 }
```

This fails the build on any unformatted file, so PRs that touch
`.rdy` files must run `rudy format -i` first.

## 14. Common workflows

| Goal                                              | Command                                                                       |
|---------------------------------------------------|-------------------------------------------------------------------------------|
| Run a script                                      | `rudy my.rdy`                                                                  |
| Inline expression                                 | `rudy -e "print(2+2)"`                                                         |
| Format and write back                             | `rudy format -i my.rdy`                                                        |
| Check formatting in CI                            | `rudy format --check my.rdy`                                                   |
| Ship a single-file binary                         | `rudy build my.rdy -o dist\my.exe`                                             |
| AOT compile to C                                  | `rudy transpile my.rdy -o my.c && gcc my.c -o my`                             |
| AOT compile to WASM                               | `rudy transpile my.rdy -o my.c && emcc my.c -s WASM=1 -o my.html`              |
| Install a third-party package                     | `rudy pkg install requestor`                                                   |
| Debug a crash                                     | `rudy --debug my.rdy` → step / next / break 42 / print x                       |
| Profile a hot loop                                | `rudy --profile hot.rdy`                                                      |
| Cache bytecode for faster startup                 | `rudy -c my.rdy` (produces `.rdyc`)                                            |
| Run the C test suite                              | `rudy_test`                                                                    |
| Discover and run unit tests                       | `rudy test tests/` (or `rudy -m unittest tests/`)                              |
| Diagnose environment & toolchains                 | `rudy doctor` (or `rudy doctor --project .`)                                   |
| List and read AI agent skills                     | `rudy skills` / `rudy skill syntax`                                            |
| Install agent skills into project                 | `rudy skills install`                                                          |
| Install skills + set/download examples to project | `rudy skills install --examples` / `rudy skills examples`                       |
| Run with structured AI error diagnostics          | `rudy --error-format=ai my.rdy`                                                |
| Compile binary model to assembly                  | `rudy model-to-asm model.rmdl -o model.rasm`                                   |
| Execute native inference from assembly            | `rudy run-asm model.rasm --bench`                                              |
| Train model directly in assembly via SGD          | `rudy train-asm model.rasm --epochs 20 --lr 0.01 --bench`                       |
| Generate text from .rmdl or .gguf model           | `rudy run-model <model.rmdl | model.gguf> --prompt "Hello"`                   |
| Direct in-place GGUF execution (zero temp files)  | `rudy run-model model.gguf --prompt "Hello"`                                   |
| Generate text with NVIDIA CUDA GPU acceleration   | `rudy run-model model.rmdl --prompt "Hello" --gpu`                             |
| Run zero-copy NVMe SSD mmap text generation       | `rudy run-model model.rmdl --prompt "Hello" --mmap --nvme-cache 256`            |
| Benchmark model inference & throughput            | `rudy model bench model.rmdl --iterations 50`                                  |
| Compress model (quant, prune, low-rank, kv-quant) | `rudy model compress in.rmdl -o out.rmdl --quant int4 --prune 0.25 --low-rank 16`|
| Convert GGUF to RMDL with 5-pillar compression     | `rudy gguf-to-rmdl in.gguf -o out.rmdl -q q4_0 --prune 0.30 --low-rank 16`    |
| Convert GGUF with Uniform Stride Layer Pruning    | `rudy gguf-to-rmdl in.gguf -o out.rmdl -l 8 -q int8`                          |
| Run Teacher-Supervised RSI refinement loop        | `rudy ai_rsi/cli.rdy run --teacher teacher.rmdl --generations 5`               |
| Run Uniform Stride Pruning & Teacher RSI demo     | `rudy examples/148_uniform_stride_pruning_and_teacher_rsi.rdy`                |
| Generate text with Speculative Decoding           | `rudy run-model model.rmdl --draft draft.rmdl --prompt "Hello"`                |
| Unified Auto-Detect Model Converter               | `rudy convert input -o output [options]`                                       |
| Convert RMDL to SafeTensors (BF16/FP16/FP32)       | `rudy rmdl-to-safetensors model.rmdl -o model.safetensors -q bf16`             |
| Convert RMDL to Apple MLX (8-bit/FP16/4-bit)      | `rudy rmdl-to-mlx model.rmdl -o mlx_model/ -q 8bit`                            |
| Convert RMDL to ONNX (Dynamic Batch/Seq Axes)     | `rudy rmdl-to-onnx model.rmdl -o model.onnx --dynamic`                         |
| Convert LoRA adapter to Hugging Face PEFT          | `rudy convert adapter.lora -o peft_dir/`                                       |
| Convert Hugging Face PEFT adapter to Native LoRA   | `rudy convert peft_dir/ -o adapter.lora`                                       |
| Serve OpenAI-compatible API (Universal Formats)   | `rudy serve model.safetensors --port 8000 --gpu-layers 42`                    |
| Serve OpenAI API with Auth & Rate Limiting        | `rudy serve model.rmdl --port 8000 --api-key secret --rate-limit 60`          |
| Universal Model Inspector (ONNX/SafeTensors/MLX)  | `rudy model info model.safetensors`                                            |
| Universal Model Benchmark (Multi-Format)          | `rudy model bench model.onnx --iterations 10`                                 |

For deeper coverage of the language, see the other `rudy-*` skills.
