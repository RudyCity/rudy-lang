# Rudy Programming Language (RudyLang)

**Rudy** is a dynamic, interpreted, and bytecode-compiled programming language written entirely from scratch in **pure ANSI C (C11)**. It features an elegant syntax, significant whitespace indentation, and dynamic semantics inspired by **Python**, with native **OOP**, **Context Managers (`with`)**, **Lambdas**, **Decorators**, **Multi-Assignment**, **Generators**, **Pattern Matching**, **C-FFI**, **Sockets/HTTP**, **Standard Modules (`random`, `hashlib`, `math`, `json`, `os`, `sys`, `time`)**, **Tensor/GPU Acceleration**, and a **Standalone Binary Bundler**.

---

## 🚀 Key Features of Rudy v4.0.0

### 1. Significant Indentation & Pythonic Syntax
- Code blocks delimited by indentation (`INDENT`, `DEDENT`, `NEWLINE`).
- Block headers: `def`, `class`, `if`, `elif`, `else`, `while`, `for`, `try`, `except`, `match`, `case`, `with`.

### 2. Context Managers (`with` statement)
- Syntax: `with open("file.txt", "w") as f:` or `with Lock() as l:`.
- Automatically calls `__enter__()` on enter and guarantees `__exit__()` on normal exit or runtime exceptions.

### 3. Anonymous Lambdas & Function Decorators
- Lambda expressions: `square = lambda x: x * x`
- Function decorators: `@log_call` directly preceding `def` declarations.

### 4. Multiple Assignment & Sequence Unpacking
- Tuple/List unpacking: `a, b = 10, 20`, `x, y, z = [1, 2, 3]`, `a, b = b, a`.

### 5. Generators & Lazy Iterators
- `yield <expr>` and `next(generator)` built-in function.
- `ObjGenerator` objects capturing instruction pointers and local frame slots for infinite streams and lazy data pipelines.

### 6. Structural Pattern Matching
- `match <expr>:` and `case <pattern>:` with integer, float, string, and wildcard fallback (`case _:`).

### 7. Standalone Executable Bundler (`rudy build`)
- Compile any `.rdy` script into a single, standalone `.exe` binary:
  ```powershell
  rudy build my_app.rdy -o my_app.exe
  .\my_app.exe
  ```

### 8. Standard Cryptography, Random & Utility Modules
- `hashlib`: Pure C SHA-256 (`hashlib.sha256(data)`) and MD5 (`hashlib.md5(data)`).
- `random`: `random.random()`, `random.randint(a, b)`, `random.choice(seq)`, `random.shuffle(list)`, `random.seed(s)`.
- `time`: `time.sleep(seconds)`, `time.time()`, `time.clock()`.
- `math`, `json`, `os`, `sys`.

### 9. C Foreign Function Interface (C-FFI)
- `import ffi`
- Load `.dll` (Windows) / `.so` (Linux) / `.dylib` (macOS) via `ffi.open(path)`, `ffi.bind(lib, name, returnType)`, and `ffi.call(func, ...)`.

### 10. Sockets & HTTP Networking Client
- Cross-platform TCP sockets (`socket` module) and HTTP/1.1 client (`http.get`, `http.post`).

### 11. Object-Oriented Programming (OOP)
- Classes, constructor `__init__(self, ...)`, single inheritance, polymorphic methods, and dynamic instance attributes.

### 12. Tensor & Matrix Acceleration Engine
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
│       ├── common.h            # Global types, memory macros, platform definitions (v4.0.0)
│       ├── token.h             # Token definitions and types
│       ├── lexer.h             # Indentation-aware lexer / tokenizer
│       ├── opcode.h            # Virtual machine opcode instructions
│       ├── chunk.h             # Instruction array, constants pool, .rdyc serialization
│       ├── value.h             # Dynamic value representation (Tagged Union)
│       ├── object.h            # Heap objects (String, List, Dict, Function, Class, Tensor, Generator, FFI)
│       ├── table.h             # Hash table for string interning and global symbols
│       ├── memory.h            # Mark-and-Sweep Garbage Collector (GC)
│       ├── compiler.h          # Pratt expression parser & AST bytecode compiler
│       ├── vm.h                # Virtual machine runtime execution engine & profiler telemetry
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
│   └── 20_multi_assignment.rdy        # a, b = 1, 2 unpacking
└── tests\
    └── test_runner.c                  # Automated unit test suite (17 test suites)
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

### 3. Compiling Standalone Executable (.exe)
```powershell
.\build\Release\rudy.exe build examples\19_random_and_hashlib.rdy -o my_app.exe
.\my_app.exe
```

### 4. Running Bytecode Profiler
```powershell
.\build\Release\rudy.exe --profile examples\06_algorithms.rdy
```

### 5. Running Automated Unit Tests
```powershell
.\build\Release\rudy_test.exe
```

---

## ⚡ Rudy Code Quick Reference

### 1. Context Managers (`with`)
```python
with open("data.txt", "w") as f:
    f.write("Safe I/O in RudyLang!")
```

### 2. Lambdas & Decorators
```python
def logged(fn):
    def wrapper(x):
        print("Calling function with:", x)
        return fn(x)
    return wrapper

@logged
def compute(n):
    return (lambda a: a * 2)(n)
```

### 3. Multiple Assignment
```python
a, b = 10, 20
a, b = b, a
print(a, b) # 20, 10
```

### 4. Cryptography & Random
```python
import hashlib
import random

secret = hashlib.sha256("my_password")
pin = random.randint(1000, 9999)
```

---

## 📜 License
RudyLang is released under the **MIT License**.
