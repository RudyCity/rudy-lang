# Rudy Programming Language (RudyLang)

**Rudy** is a dynamic, interpreted, and bytecode-compiled programming language written entirely from scratch in **pure ANSI C (C11)**. It features an elegant syntax, significant whitespace indentation, and dynamic semantics inspired by **Python**, with native **OOP**, **F-strings**, **List Comprehensions**, **Generators**, **Pattern Matching**, **C-FFI**, **Sockets/HTTP**, **Standard Modules**, and **Tensor/GPU Acceleration**.

---

## 🚀 Key Features of Rudy v3.0.0

### 1. Significant Indentation & Pythonic Syntax
- Code blocks delimited by indentation (`INDENT`, `DEDENT`, `NEWLINE`).
- Colon (`:`) delimiter for block headers (`def`, `class`, `if`, `elif`, `else`, `while`, `for`, `try`, `except`, `match`, `case`).
- Single-line comments using `#`.

### 2. Generators & Lazy Iterators
- `yield <expr>` and `next(generator)` built-in function.
- `ObjGenerator` objects capturing instruction pointers and local frame slots for infinite streams and data pipelines.

### 3. Structural Pattern Matching
- `match <expr>:` and `case <pattern>:` with integer, float, string, and wildcard fallback (`case _:`).

### 4. Advanced Package & Module Imports
- `from <module> import <sym1>, <sym2> as <alias>` for selective symbol importing.
- Multi-file resolution, search paths, and module caching.

### 5. C Foreign Function Interface (C-FFI)
- `import ffi`
- Load native `.dll` (Windows) / `.so` (Linux) / `.dylib` (macOS) dynamically via `ffi.open(path)`.
- Bind native functions (`ffi.bind(lib, "FuncName", "int")`) and call them (`ffi.call(func, ...)`).

### 6. Sockets & HTTP Networking Client
- Cross-platform TCP sockets (`socket.create_connection`, `socket.send`, `socket.recv`, `socket.close`).
- Native HTTP client (`http.get(url)`, `http.post(url, body)`) returning response dictionaries (`status`, `body`, `ok`).

### 7. Object-Oriented Programming (OOP)
- **Class Declarations**: `class Dog(Animal): ...`
- **Constructor & Methods**: `def __init__(self, name): ...` and `def speak(self): ...`
- **Single Inheritance & Polymorphism**: Method overriding and automatic base method resolution.
- **Dynamic Instance Properties**: `dog.age = 3`, `print(dog.color)`.

### 8. Bytecode Compiler & Serialization (`.rdyc`)
- Fast binary chunk compiler (`rudy -c script.rdy` -> `script.rdyc`).
- Instant script execution directly from binary bytecode chunks (`rudy script.rdyc`) in `< 1 ms`.

### 9. Built-in Bytecode & Memory Profiler
- CLI flag `rudy --profile <script.rdy>`.
- Displays opcode execution counts, instruction heatmaps, memory allocations, and GC cycles.

### 10. Tensor & GPU Acceleration Engine
- **Multi-dimensional Tensors**: `tensor.from_list([[1, 2], [3, 4]])`, `tensor.zeros([3, 3])`, `tensor.ones([2, 4])`, `tensor.randn([4, 4])`.
- **Fast Matrix Multiplication**: Cache-blocked 2D GEMM via `@` operator (`A @ B`).
- **Element-wise Arithmetic**: `A + B`, `A - B`, `A * B`, `A / B`.
- **Reductions & Operations**: `A.sum()`, `A.mean()`, `A.max()`, `A.min()`, `A.transpose()`.

---

## 📁 Project Directory Structure

```
rudy-lang\
├── CMakeLists.txt              # CMake build configuration (links ws2_32 on Windows)
├── README.md                   # Full language documentation
├── CHANGELOG.md                # Release version history
├── AGENTS.md                   # Development standard & workflow
├── include\
│   └── rudy\
│       ├── common.h            # Global types, memory macros, platform definitions
│       ├── token.h             # Token definitions and types
│       ├── lexer.h             # Indentation-aware lexer / tokenizer
│       ├── opcode.h            # Virtual machine opcode instructions
│       ├── chunk.h             # Instruction array, constants pool, .rdyc serialization
│       ├── value.h             # Dynamic value representation (Tagged Union)
│       ├── object.h            # Heap objects (String, List, Dict, Function, Closure, Class, Tensor, Generator, FFI)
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
│   ├── 03_functions.rdy               # def, return, recursion (Fibonacci/Factorial), closures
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
│   └── 16_bytecode_cache.rdy          # from...import and .rdyc binary execution
└── tests\
    └── test_runner.c                  # Automated unit test suite (13 test suites)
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
```
Rudy 3.0.0 (Windows x64)
Type expressions or statements. Press Ctrl+C or enter 'exit()' to quit.

>>> name = "Rudy"
>>> print(f"Hello, {name} v3.0!")
Hello, Rudy v3.0!
>>> exit()
```

### 3. Compiling to Bytecode (.rdyc)
```powershell
.\build\Release\rudy.exe -c examples\16_bytecode_cache.rdy
.\build\Release\rudy.exe examples\16_bytecode_cache.rdyc
```

### 4. Running with Profiler Telemetry
```powershell
.\build\Release\rudy.exe --profile examples\06_algorithms.rdy
```

### 5. Running Automated Unit Tests
```powershell
.\build\Release\rudy_test.exe
```

---

## ⚡ Rudy Code Examples

### 1. Generators (`yield` / `next`)
```python
def count_up_to(limit):
    n = 1
    while n <= limit:
        yield n
        n += 1

gen = count_up_to(3)
print(next(gen))  # 1
print(next(gen))  # 2
print(next(gen))  # 3
```

### 2. Structural Pattern Matching
```python
match status:
    case 200:
        print("OK")
    case 404:
        print("Not Found")
    case _:
        print("Other Status")
```

### 3. C Foreign Function Interface (C-FFI)
```python
import ffi

kernel32 = ffi.open("kernel32.dll")
get_ticks = ffi.bind(kernel32, "GetTickCount", "int")
ticks = ffi.call(get_ticks)
print("System Uptime (ms):", ticks)
```

### 4. Sockets & HTTP Client
```python
import http

response = http.get("http://example.com/")
print("Status:", response["status"])
print("Body Length:", len(response["body"]))
```

---

## 📜 License
RudyLang is released under the **MIT License**.
