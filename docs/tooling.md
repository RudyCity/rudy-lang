# RudyLang CLI Tooling Reference

RudyLang provides a unified, zero-dependency command-line interface for compiling, running, benchmarking, testing, formatting, and documenting Rudy applications.

---

## ??? CLI Commands & Subcommands

| Command | Purpose | Example |
|---|---|---|
| `rudy <file.rdy>` | Run Rudy script file | `rudy app.rdy` |
| `rudy -e <code>` | Execute inline code | `rudy -e "print(2 + 2)"` |
| `rudy test <file.rdy>` | Execute unit test and assertion runner | `rudy test tests/test_app.rdy` |
| `rudy doc <file.rdy>` | Generate Markdown documentation from docstrings | `rudy doc src/engine.rdy` |
| `rudy bench <file.rdy> [runs]` | Benchmark execution time, throughput, and GC | `rudy bench script.rdy 10` |
| `rudy format [-i] <file.rdy>` | Auto-format source code style | `rudy format -i main.rdy` |
| `rudy build <file.rdy> -o <app.exe>` | Package script into standalone binary executable | `rudy build main.rdy -o main.exe` |
| `rudy transpile <file.rdy> -o <out.c>` | Transpile Rudy to ANSI C / WebAssembly | `rudy transpile main.rdy -o out.c` |
| `rudy pkg [init\|list\|install]` | Package manager | `rudy pkg list` |
| `rudy --profile <file.rdy>` | Profile opcode execution metrics | `rudy --profile main.rdy` |
| `rudy --debug <file.rdy>` | Interactive terminal debugger (rdb) | `rudy --debug main.rdy` |
| `rudy --disassemble <file.rdy>` | Disassemble raw VM bytecode instructions | `rudy --disassemble main.rdy` |
| `rudy --dump-ast <file.rdy>` | Dump Pratt parser Abstract Syntax Tree | `rudy --dump-ast main.rdy` |
| `rudy check <file.rdy>` | Static syntax and type validation | `rudy check main.rdy` |
| `rudy lsp` | Language Server Protocol daemon | `rudy lsp` |
| `rudy pkg lock` | Generate deterministic `rudy.lock` | `rudy pkg lock` |

---

## ?? Built-in Test Runner (`rudy test`)

Zero-configuration test runner that evaluates statements and assertions, outputting structured status summaries:

```powershell
.\build\Release\rudy.exe test examples\30_modern_ergonomics_and_tooling.rdy
```

**Output:**
```
=== RUDY TEST RUNNER ===
Target  : examples\30_modern_ergonomics_and_tooling.rdy
--------------------------------------------------
[PASS] examples\30_modern_ergonomics_and_tooling.rdy (All assertions and tests passed)
Results : 1 passed, 0 failed
==================================================
```

---

## ?? Automated Docstring Generator (`rudy doc`)

Automatically parses function declarations (`def`), class definitions (`class`), record definitions (`record`), enums (`enum`), and inline comments (`# ...`), exporting standardized GitHub Flavored Markdown:

```powershell
.\build\Release\rudy.exe doc examples\30_modern_ergonomics_and_tooling.rdy
```

---

## ?? Benchmark Runner (`rudy bench`)

Measures performance across multiple runs, reporting throughput and garbage collection nursery sweeps:

```powershell
.\build\Release\rudy.exe bench examples\06_algorithms.rdy 5
```
