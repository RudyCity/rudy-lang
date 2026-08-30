# AGENTS.md — Development Guidelines & Workflow Standard for RudyLang

This document establishes the mandatory architectural standards, engineering best practices, and operational workflow rules for all AI agents and contributors working on the **Rudy (RudyLang)** codebase.

---

## 📚 0. Rudy Skills (auto-loadable references)

Six specialized skills cover Rudy from end to end. Load them with
`get_skills(query)` (or `use_skill(name)`) before writing or
reviewing Rudy code. Each skill's `description:` field tells the
agent system when to route to it.

| Skill | When to use |
|---|---|
| `rudy-syntax-fundamentals` | Core syntax, types, control flow, OOP, comprehensions, match/case, lambdas, decorators, with-statements, multi-assignment. |
| `rudy-concurrency` | `asyncio` coroutines, lock-free isolated `actor` model, OS-level `threading`, sockets, HTTP. |
| `rudy-perf-engineering` | JIT, GPU, tensor, super-instructions, generational GC, `--profile` output. |
| `rudy-stdlib` | Module-by-module API for math, json, os, sys, time, random, hashlib, sqlite3, re, base64, csv, socket, http, plus built-in functions. |
| `rudy-tooling` | `rudy run` / `build` / `transpile` / `format` / `pkg` / `rdb --debug` / `--profile` / REPL / project layout / CMake. |
| `rudy-internals` | Compiler (Pratt, ParseRule), VM (frames, IP, dispatch), GC (Gen 0/1, write barriers), opcodes (64 incl. super-instructions), object model, JIT page, GPU dispatch. |

All six skills live under `.agents/skills/<name>/SKILL.md`. They
are validated against `examples/*.rdy` so any code block in a
skill is real, runnable Rudy v7.7.0.

---

## 🎯 1. Core Engineering Principles

Every contribution to RudyLang must adhere to these four foundational pillars:

### A. Best Practices (Clean C Architecture)
- **Standard Compliance**: Write pure, portable **ANSI C (C11)** code using only standard C libraries (`<stdio.h>`, `<stdlib.h>`, `<string.h>`, `<math.h>`, `<time.h>`, `<stdbool.h>`, `<stdint.h>`).
- **Memory Safety & GC Discipline**:
  - Always track heap memory allocations through `reallocate()` and the GC macros (`ALLOCATE`, `GROW_ARRAY`, `FREE_ARRAY`).
  - Protect newly allocated objects from premature GC reclamation by temporarily pushing them to the VM stack (`push(OBJ_VAL(obj))`) before registering them in tables or parent objects.
  - Avoid memory leaks, buffer overruns, or dangling pointers.
- **Compiler Warnings**: Maintain zero warnings on both MSVC (`/W4`) and GCC/Clang (`-Wall -Wextra -pedantic`).

### B. Modularity & Separation of Concerns
- Maintain strict boundaries between subsystems:
  - `lexer.h` / `lexer.c`: Lexical analysis, Python indentation stack (`INDENT`, `DEDENT`, `NEWLINE`), and token generation.
  - `compiler.h` / `compiler.c`: Pratt expression parser, AST statement parsing, bytecode emission, and lexical scoping/closures.
  - `opcode.h` / `chunk.h` / `chunk.c`: Opcode definitions, bytecode streams, and constant pools.
  - `value.h` / `value.c`: Dynamic value representation (`Value` tagged unions).
  - `object.h` / `object.c`: Heap object types (`String`, `List`, `Dict`, `Function`, `Closure`, `Upvalue`, `File`).
  - `table.h` / `table.c`: Hash tables for string interning and global symbols.
  - `memory.h` / `memory.c`: Mark-and-Sweep Garbage Collector.
  - `vm.h` / `vm.c`: Virtual machine instruction dispatch and call frame stack.
  - `builtin.h` / `builtin.c`: Standard library functions and object method dispatch.
  - `repl.h` / `repl.c` / `main.c`: CLI entrypoint and interactive shell.

### C. Scalability & High Performance
- Design data structures with cache efficiency in mind.
- Maintain extensible opcode layouts (supporting 2-byte or multi-byte extensions where necessary).
- Ensure garbage collection pause times remain low by utilizing generational sweeps or efficient gray-stack worklists.

### D. Maintainability & Code Quality
- Self-documenting, concise naming conventions (`camelCase` for functions/variables in C, `PascalCase` for structs/types, `UPPER_SNAKE_CASE` for macros/enums).
- Provide informative runtime error messages that pinpoint line numbers, file names, and stack traces.

---

## 🔄 2. Mandatory Workflow for EVERY Code Change

Whenever an agent or contributor makes ANY modification (adding a feature, fixing a bug, refactoring, or optimizing), the following sequence of steps **MUST ALWAYS** be executed:

```mermaid
graph TD
    A[1. Implement Code / Modular Changes] --> B[2. Build & Run Test Suite]
    B --> C[3. Bump Version in common.h]
    C --> D[4. Update CHANGELOG.md]
    D --> E[5. Update README.md if needed]
    E --> F[6. Git Commit with Conventional Message]
```

### Step 1: Implement Code
Follow best practices, maintain modular separation in `src/` and `include/rudy/`.

### Step 2: Build & Automated Verification
Rebuild the project and execute all unit tests and example scripts:
```powershell
cmake -B build ; cmake --build build --config Release ; .\build\Release\rudy_test.exe
```
Ensure all examples run without regressions:
```powershell
.\build\Release\rudy.exe examples\01_hello.rdy
.\build\Release\rudy.exe examples\02_control_flow.rdy
.\build\Release\rudy.exe examples\03_functions.rdy
.\build\Release\rudy.exe examples\04_data_structures.rdy
.\build\Release\rudy.exe examples\05_file_io.rdy
.\build\Release\rudy.exe examples\06_algorithms.rdy
```

### Step 3: Bump Version
Update `RUDY_VERSION` in [`include/rudy/common.h`](file:///rudy-lang/include/rudy/common.h) following **Semantic Versioning (SemVer)**:
- **PATCH** (`x.y.Z`): Bug fixes, internal refactoring, or minor optimizations.
- **MINOR** (`x.Y.0`): New language features, new built-in functions, or syntax expansions.
- **MAJOR** (`X.0.0`): Breaking architectural or syntax changes.

### Step 4: Update `CHANGELOG.md`
Add a new entry under the new version number using the **Keep a Changelog** standard:
- `### Added`: for new features.
- `### Changed`: for changes in existing functionality.
- `### Deprecated`: for soon-to-be-removed features.
- `### Removed`: for removed features.
- `### Fixed`: for bug fixes.
- `### Performance`: for performance improvements.

### Step 5: Update `README.md`
If the change introduces new syntax, CLI flags, standard library functions, or user-facing APIs, update [`README.md`](file:///rudy-lang/README.md) immediately.

### Step 6: Git Commit
Commit the changes using **Conventional Commits**:
- `feat: ...` for new features
- `fix: ...` for bug fixes
- `refactor: ...` for architectural refactoring
- `perf: ...` for performance improvements
- `docs: ...` for documentation updates
- `test: ...` for test additions

Example:
```powershell
git add -A ; git commit -m "feat(compiler): add list comprehension support v1.1.0"
```

---

## 🛡️ 3. Rules & Quality Checklist for Agents

Before completing any task, verify:
- [ ] No unhandled compiler warnings.
- [ ] All test cases in `tests/test_runner.c` pass.
- [ ] All example files in `examples/` execute properly.
- [ ] Version number in `include/rudy/common.h` was updated.
- [ ] `CHANGELOG.md` reflects all changes accurately.
- [ ] `README.md` is updated if syntax or CLI options changed.
- [ ] Git commit has been made with a clear, descriptive message.
