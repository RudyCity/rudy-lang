# Rudy Programming Language (RudyLang)

**Rudy** is a dynamic, interpreted, and bytecode-compiled programming language written entirely from scratch in **pure ANSI C (C11)**. It features an elegant syntax, significant whitespace indentation, and dynamic semantics inspired by **Python**, with native **OOP**, **Direct Memory JIT Compiler (x86-64 Machine Code)**, **Bytecode Super-Instructions**, **Embedded SQLite3 Database**, **Regular Expressions (`re`)**, **OS Multi-Threading & Mutex Synchronization (`threading`)**, **Data Codecs (`base64`, `csv`)**, **Interactive Terminal Debugger (`rdb`)**, **CLI Package Manager (`rudy pkg`)**, **Context Managers (`with`)**, **Lambdas**, **Decorators**, **Multi-Assignment**, **Generators**, **Pattern Matching**, **C-FFI**, **Sockets/HTTP**, **Standard Modules (`random`, `hashlib`, `math`, `json`, `os`, `sys`, `time`, `jit`)**, **Tensor/GPU Acceleration**, and a **Standalone Binary Bundler**.

---

## 🚀 Key Features of Rudy v6.0.0

### 1. Direct Memory JIT (Just-In-Time) Native Machine Code Engine (`jit`)
- Dynamically generates and executes **raw binary x86-64 CPU assembly instructions directly in memory** (`PAGE_EXECUTE_READWRITE` / `mmap`) with zero interpreter loop overhead.
- Direct execution on CPU hardware ALU registers (`rax`, `rcx`, `rdx`, `rsp`, `rbp`) achieving **100% Pure C Machine Code Speed**.
- Syntax:
  ```python
  import jit

  # Execute native x86-64 CPU machine code loop
  loop_sum = jit.compile_loop(1, 1000000) # 500000500000 in 0.0 ms!

  # Native x86-64 binary operations
  result = jit.compile_binary("+", 100, 250) # 350
  ```

### 2. Bytecode Fusion & Super-Instructions
- **In-place Super-Opcodes**:
  - `OP_INCR_LOCAL`: In-place integer variable increment ($O(1)$ 1 cycle, replacing 4 distinct opcodes: `GET_LOCAL` + `CONSTANT` + `ADD` + `SET_LOCAL`).
  - `OP_DECR_LOCAL`: In-place integer variable decrement.
  - `OP_GET_GLOBAL_SLOT` & `OP_SET_GLOBAL_SLOT`: Direct flat array indexed access for global variables.
- Automatic peephole optimization in `compiler.c` detecting common loop counters and arithmetic patterns (`+= 1`, `-= 1`).

### 3. Embedded SQLite3 Relational Database (`sqlite3`)
- Pure C in-memory and persistent embedded relational database engine.
- Syntax:
  ```python
  import sqlite3

  with sqlite3.connect(":memory:") as db:
      db.execute("CREATE TABLE users (id, name, role)")
      db.execute("INSERT INTO users (id, name, role) VALUES (1, 'Alice', 'Engineer')")
      rows = db.query("SELECT * FROM users")
      print(rows) # [{'id': 1, 'name': 'Alice', 'role': 'Engineer'}]
  ```

### 4. Regular Expressions Engine (`re`) & Raw Strings
- Native regex matcher supporting character classes (`\d`, `\w`, `\s`), wildcards (`.`), repetition (`*`, `+`, `?`), anchors (`^`, `$`), and word extraction.
- Raw string literals syntax: `r"..."` and `r'...'`
- Functions: `re.match()`, `re.search()`, `re.findall()`, `re.sub()`.
  ```python
  import re
  match = re.search(r"\d+", "Version 2026 for production")
  cleaned = re.sub(r"\d+", "***", "Card: 5555-1234")
  ```

### 5. Native OS Multi-Threading & Mutex Synchronization (`threading`)
- Spawns OS-level threads and provides thread-safe mutex locks:
  ```python
  import threading

  lock = threading.Lock()

  def worker_task(worker_id):
      with lock:
          print(f"[Thread {worker_id}] Entering critical section.")

  t1 = threading.Thread(worker_task, [1])
  t2 = threading.Thread(worker_task, [2])
  t1.start()
  t2.start()
  t1.join()
  t2.join()
  ```

### 6. Data Serialization & Formats (`base64` & `csv`)
- `base64`: RFC 4648 standard binary/string encoding and decoding (`base64.b64encode`, `base64.b64decode`).
- `csv`: High-performance delimiter-aware CSV reader and writer (`csv.reader`, `csv.writer`).

### 7. Interactive Terminal Debugger (`(rdb)` & `breakpoint()`)
- Insert `breakpoint()` directly inside any script or run with `rudy --debug <file.rdy>`.
- Debugger commands:
  - `c` / `continue`: Resume program execution.
  - `p <var>` / `print <var>`: Inspect global or local variable values.
  - `l` / `list`: Display the active call stack frames.
  - `q` / `quit`: Abort program execution.

### 8. Package Manager CLI (`rudy pkg`)
- `rudy pkg init [name]`: Initializes a new `rudy_package.json` package manifest.
- `rudy pkg list`: Lists all packages in `rudy_modules/`.
- `rudy pkg install <name>`: Installs external packages into `rudy_modules/`.

### 9. Context Managers (`with` statement)
- `with <expr> [as <var>]:` automatically invokes `__enter__()` and guarantees `__exit__()` execution even on unhandled exceptions.

### 10. Anonymous Lambdas & Function Decorators
- Lambda expressions: `square = lambda x: x * x`
- Function decorators: `@decorator` directly preceding `def` declarations.

### 11. Multiple Assignment & Sequence Unpacking
- `a, b = 10, 20`, `x, y, z = [1, 2, 3]`, and variable swapping `a, b = b, a`.

### 12. Standalone Executable Bundler (`rudy build`)
- Compile any `.rdy` script into a single, standalone `.exe` native binary with zero runtime dependencies:
  ```powershell
  rudy build my_app.rdy -o my_app.exe
  .\my_app.exe
  ```

### 13. Generators & Lazy Iterators
- `yield <expr>` and `next(generator)` built-in function for streaming data pipelines.

### 14. Structural Pattern Matching
- `match <expr>:` and `case <pattern>:` with integer, float, string, and wildcard fallback (`case _:`).

### 15. C Foreign Function Interface (C-FFI)
- `import ffi` to dynamically bind and execute native functions from `.dll`, `.so`, or `.dylib` libraries.

### 16. Tensor & Matrix GEMM Acceleration Engine
- Multi-dimensional tensors (`ObjTensor`), cache-blocked 2D GEMM via `@` operator (`A @ B`), element-wise arithmetic, and fast reductions (`.sum()`, `.mean()`, `.max()`, `.min()`, `.transpose()`).

---

## 📁 Project Directory Structure

```
rudy-lang\
├── CMakeLists.txt              # CMake build configuration (links ws2_32 on Windows)
├── README.md                   # Full language documentation
├── CHANGELOG.md                # Release version history
├── AGENTS.md                   # Development standard & workflow
├── editors\
│   └── vscode-rudy\            # VS Code syntax highlighting extension package
├── include\
│   └── rudy\
│       ├── common.h            # Global types, memory macros, platform definitions (v6.0.0)
│       ├── token.h             # Token definitions and types
│       ├── lexer.h             # Indentation-aware lexer & raw string scanning
│       ├── opcode.h            # Virtual machine opcode instructions & super-opcodes
│       ├── chunk.h             # Instruction array, constants pool, .rdyc serialization
│       ├── value.h             # Dynamic value representation (Tagged Union & 8-byte NaN-Boxing)
│       ├── object.h            # Heap objects (String, List, Dict, Function, Class, Tensor, Generator, FFI, SqliteDb, Thread, Lock)
│       ├── table.h             # Hash table for string interning and global symbols
│       ├── memory.h            # Mark-and-Sweep Garbage Collector (GC)
│       ├── compiler.h          # Pratt expression parser, AST compiler & super-instruction peephole
│       ├── vm.h                # Virtual machine runtime execution engine, global slots & profiler
│       ├── jit.h               # Direct memory x86-64 machine code JIT compiler
│       ├── builtin.h           # Standard modules, built-in functions, and method dispatch
│       └── repl.h              # Interactive REPL shell and script runner
├── src\
│   ├── chunk.c
│   ├── memory.c
│   ├── value.c
│   ├── table.c
│   ├── object.c
│   ├── lexer.c
│   ├── compiler.c
│   ├── builtin.c
│   ├── vm.c
│   ├── repl.c
│   ├── jit.c
│   └── main.c
├── examples\
│   ├── 01_hello.rdy                   # Variables, data types, arithmetic operations
│   ├── 02_control_flow.rdy            # if/elif/else, while, for in range, break/continue
│   ├── 03_functions.rdy               # def, return, recursion, closures
│   ├── 04_data_structures.rdy         # Lists, dictionaries, slicing, methods
│   ├── 05_file_io.rdy                 # Reading and writing files
│   ├── 06_algorithms.rdy              # Bubble sort, binary search, prime sieve
│   ├── 07_oop_classes.rdy             # Classes, instances, methods, inheritance
│   ├── 08_fstrings_comprehensions.rdy # F-strings and list comprehensions
│   ├── 09_exceptions.rdy              # try-except and custom raise
│   ├── 10_standard_modules.rdy        # math, json, os, sys modules
│   ├── 11_tensor_gpu.rdy              # Multi-dimensional tensors and @ matrix multiplication
│   ├── 12_generators.rdy              # Generators (yield / next) & stream processing
│   ├── 13_pattern_matching.rdy        # Structural pattern matching (match / case)
│   ├── 14_c_ffi.rdy                   # Dynamic C-FFI library loading and binding
│   ├── 15_networking_http.rdy         # Socket networking and HTTP client GET requests
│   ├── 16_bytecode_cache.rdy          # from...import and .rdyc binary execution
│   ├── 17_context_managers_with.rdy   # with statement and resource cleanup
│   ├── 18_lambdas_and_decorators.rdy  # Anonymous lambdas & @decorator wrappers
│   ├── 19_random_and_hashlib.rdy      # random PRNG & hashlib SHA256/MD5
│   ├── 20_multi_assignment.rdy        # a, b = 1, 2 unpacking
│   ├── 21_sqlite_database.rdy         # Embedded SQL database operations
│   ├── 22_regex_patterns.rdy          # Regular expressions pattern matching & substitution
│   ├── 23_multithreading_locks.rdy    # Multi-threading & mutex synchronization
│   ├── 24_base64_and_csv.rdy          # Base64 codec & CSV parsing/writing
│   └── 25_jit_and_super_instructions.rdy # Direct Memory JIT x86-64 Machine Code & Super-Instructions
└── tests\
    └── test_runner.c                  # Automated unit test suite (22 test suites)
```

---

## 🛠️ Build & Execution Guide

### 1. Building with CMake (Windows / Linux / macOS)
```powershell
cmake -B build ; cmake --build build --config Release
```

### 2. Interactive REPL
```powershell
.\build\Release\rudy.exe
```

### 3. Package Manager CLI
```powershell
.\build\Release\rudy.exe pkg init my_app
.\build\Release\rudy.exe pkg install requests
.\build\Release\rudy.exe pkg list
```

### 4. Compiling Standalone Executable (.exe)
```powershell
.\build\Release\rudy.exe build examples\25_jit_and_super_instructions.rdy -o my_jit_app.exe
.\my_jit_app.exe
```

### 5. Running Automated Unit Tests
```powershell
.\build\Release\rudy_test.exe
```

---

## 📜 License
RudyLang is released under the **MIT License**.
