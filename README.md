# Rudy Programming Language (RudyLang)

**Rudy** is a dynamic, interpreted, and bytecode-compiled programming language written entirely from scratch in **pure ANSI C (C11)**. It features an elegant syntax, significant whitespace indentation, and dynamic semantics inspired by **Python**.

---

## 🚀 Key Features of Rudy

1. **Significant Indentation & Pythonic Syntax**:
   - Code blocks delimited by indentation (`INDENT`, `DEDENT`, `NEWLINE`).
   - Colon (`:`) delimiter for block headers (`def`, `if`, `elif`, `else`, `while`, `for`).
   - Single-line comments using `#`.

2. **Rich Dynamic Type System**:
   - `None` (Nil / Null)
   - `bool` (`True`, `False`)
   - `int` (64-bit signed integer: `42`, `-10`, hex `0xFF`, binary `0b1010`)
   - `float` (64-bit IEEE-754 double precision: `3.14159`)
   - `str` (UTF-8 string with escape sequences, methods like `.upper()`, `.lower()`, `.strip()`, `.split()`, `.find()`, `.startswith()`, `.endswith()`, slicing `s[0:3]`, repetition `'abc' * 3`)
   - `list` (Dynamic arrays: `[1, 2, "three"]`, slicing `lst[1:3]`, negative indexing `lst[-1]`, methods `.append()`, `.pop()`, `.insert()`, `.remove()`, `.clear()`, `.reverse()`, `.join()`)
   - `dict` (Hash table key-value map: `{"name": "Rudy", "age": 25}`, indexing `d["name"]`, methods `.keys()`, `.values()`, `.get()`, `.has()`, `.remove()`)

3. **Control Flow**:
   - `if condition: ... elif condition: ... else: ...`
   - `while condition: ...` (supports `break` and `continue`)
   - `for var in sequence: ...` (iterates over lists, dicts, strings, `range()`, with `break` and `continue`)
   - Logical operators: `and`, `or`, `not`
   - Comparison operators: `==`, `!=`, `<`, `<=`, `>`, `>=`, `is`, `in`
   - Arithmetic operators: `+`, `-`, `*`, `/`, `%`, `**` (exponentiation), `+=`, `-=`, `*=`, `/=`, `%=`

4. **Functions & Closures**:
   - Function declaration: `def function_name(arg1, arg2): ...`
   - *First-Class Functions* & *Lexical Closures* (captures outer variables via upvalues)
   - Recursion (e.g., Factorial, Fibonacci)
   - Lexical scoping and global variables

5. **Built-in Standard Library**:
   - `print(*args)`: Output to stdout with space separation and trailing newline
   - `input([prompt])`: Read user input line from stdin
   - `len(obj)`: Calculate length of string, list, or dict
   - `range(stop)` / `range(start, stop[, step])`: Generate list range of integers
   - `type(obj)`: Query object type
   - `int(val)`, `float(val)`, `str(val)`, `bool(val)`: Type conversion functions
   - `abs(n)`, `min(...)`, `max(...)`, `sum(list)`, `round(num[, digits])`
   - `clock()` / `time()`: High-precision execution benchmarking
   - `open(filepath, mode)` / `readFile(path)` / `writeFile(path, content)`: File I/O
   - `exit([code])`: Terminate runtime with exit code

6. **Interactive REPL & CLI Runner**:
   - Interactive shell REPL (`rudy`)
   - File execution (`rudy script.rdy`)
   - Inline code evaluation (`rudy -e "print(2 ** 10)"`)

---

## 📁 Project Directory Structure

```
rudy-lang\
├── CMakeLists.txt              # CMake build configuration
├── README.md                   # Full language documentation
├── include\
│   └── rudy\
│       ├── common.h            # Global types, memory macros, platform definitions
│       ├── token.h             # Token definitions and types
│       ├── lexer.h             # Indentation-aware lexer / tokenizer
│       ├── opcode.h            # Virtual machine opcode instructions
│       ├── chunk.h             # Instruction array and constants pool
│       ├── value.h             # Dynamic value representation (Tagged Union)
│       ├── object.h            # Heap objects (String, List, Dict, Function, Closure, Upvalue, File)
│       ├── table.h             # Hash table for string interning and global symbols
│       ├── memory.h            # Mark-and-Sweep Garbage Collector (GC)
│       ├── compiler.h          # Pratt expression parser & AST bytecode compiler
│       ├── vm.h                # Virtual machine runtime execution engine
│       ├── builtin.h           # Built-in standard library and method dispatch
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
│   ├── 01_hello.rdy            # Variables, data types, arithmetic operations
│   ├── 02_control_flow.rdy     # if/elif/else, while, for in range, break/continue
│   ├── 03_functions.rdy        # def, return, recursion (Fibonacci/Factorial), closures
│   ├── 04_data_structures.rdy  # Lists, dictionaries, slicing, methods
│   ├── 05_file_io.rdy          # Reading and writing files
│   └── 06_algorithms.rdy       # Bubble sort, binary search, prime sieve
└── tests\
    └── test_runner.c           # Automated unit test suite
```

---

## 🛠️ Build & Execution Guide

### 1. Building with CMake (Windows / Linux / macOS)
```powershell
cmake -B build ; cmake --build build --config Release
```

The resulting executable will be placed in `build/Release/rudy.exe` (or `build/rudy` on Unix).

### 2. Interactive REPL
```powershell
.\build\Release\rudy.exe
```
```
Rudy 1.0.0 (Windows x64)
Type expressions or statements. Press Ctrl+C or enter 'exit()' to quit.

>>> name = "Rudy"
>>> print("Hello,", name)
Hello, Rudy
>>> 2 ** 10
1024
>>> exit()
```

### 3. Running Script Files
```powershell
.\build\Release\rudy.exe examples\01_hello.rdy
.\build\Release\rudy.exe examples\03_functions.rdy
.\build\Release\rudy.exe examples\06_algorithms.rdy
```

### 4. Running Inline Code (-e)
```powershell
.\build\Release\rudy.exe -e "def square(x): return x * x; print(square(12))"
```

### 5. Running Automated Unit Tests
```powershell
.\build\Release\rudy_test.exe
```

---

## ⚡ Rudy Code Examples

### 1. Recursive Functions & Closures
```python
def make_multiplier(factor):
    def multiply(n):
        return n * factor
    return multiply

times_five = make_multiplier(5)
print("10 * 5 =", times_five(10))

def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n - 1) + fibonacci(n - 2)

for i in range(1, 11):
    print("Fib(" + str(i) + ") =", fibonacci(i))
```

### 2. Lists & Dictionaries
```python
user = {
    "name": "Rudy",
    "scores": [95, 88, 92]
}

user["scores"].append(100)
print("User:", user["name"])
print("Average score:", sum(user["scores"]) / len(user["scores"]))
```
