# Rudy Programming Language (RudyLang)

**Rudy** is a dynamic, interpreted, and bytecode-compiled programming language written entirely from scratch in **pure ANSI C (C11)**. It features an elegant syntax, significant whitespace indentation, and dynamic semantics inspired by **Python**, with native **OOP**, **F-strings**, **List Comprehensions**, **Exceptions**, **Standard Modules**, and **GPU/Tensor Acceleration**.

---

## 🚀 Key Features of Rudy v2.0.0

### 1. Significant Indentation & Pythonic Syntax
- Code blocks delimited by indentation (`INDENT`, `DEDENT`, `NEWLINE`).
- Colon (`:`) delimiter for block headers (`def`, `class`, `if`, `elif`, `else`, `while`, `for`, `try`, `except`).
- Single-line comments using `#`.

### 2. Object-Oriented Programming (OOP)
- **Class Declarations**: `class Dog(Animal): ...`
- **Constructor & Methods**: `def __init__(self, name): ...` and `def speak(self): ...`
- **Single Inheritance & Polymorphism**: Method overriding and automatic base method resolution.
- **Dynamic Instance Properties**: `dog.age = 3`, `print(dog.color)`.

### 3. Advanced Syntax & String Interpolation
- **Python-Style F-Strings**: `f"Language: {name}, Version: {version}, 2 + 2 = {2 + 2}"`
- **List Comprehensions**: `squares = [x * x for x in numbers]`
- **Matrix Multiplication Operator**: `C = A @ B`

### 4. Robust Exception Handling
- Structured `try: ... except: ...` blocks.
- Custom exception raising: `raise "Error message"`.
- Stack frame unwinding with CallFrame and TryHandler recovery.

### 5. Standard Library Modules
- **`import math`**: `math.pi`, `math.e`, `math.sin`, `math.cos`, `math.tan`, `math.sqrt`, `math.pow`, `math.exp`, `math.log`, `math.floor`, `math.ceil`, `math.radians`, `math.degrees`.
- **`import json`**: `json.dumps(obj)` (RFC 8259 formatter), `json.loads(string)` (recursive descent parser).
- **`import os`**: `os.getcwd()`, `os.system(cmd)`, `os.getenv(var)`, `os.exists(path)`, `os.remove(path)`, `os.name`.
- **`import sys`**: `sys.version`, `sys.platform`, `sys.exit([code])`.

### 6. Tensor & GPU Acceleration Engine
- **Multi-dimensional Tensors**: `tensor.from_list([[1, 2], [3, 4]])`, `tensor.zeros([3, 3])`, `tensor.ones([2, 4])`, `tensor.randn([4, 4])`.
- **Fast Matrix Multiplication**: Cache-blocked 2D GEMM via `@` operator (`A @ B`).
- **Element-wise Arithmetic**: `A + B`, `A - B`, `A * B`, `A / B`.
- **Reductions & Operations**: `A.sum()`, `A.mean()`, `A.max()`, `A.min()`, `A.transpose()`.

### 7. Rich Dynamic Type System
- `None` (Nil / Null)
- `bool` (`True`, `False`)
- `int` (64-bit signed integer: `42`, `-10`, hex `0xFF`, binary `0b1010`)
- `float` (64-bit IEEE-754 double precision: `3.14159`)
- `str` (UTF-8 string with escape sequences, methods: `.upper()`, `.lower()`, `.strip()`, `.split()`, `.find()`, `.startswith()`, `.endswith()`, slicing `s[0:3]`, repetition `'abc' * 3`)
- `list` (Dynamic arrays: `[1, 2, "three"]`, slicing `lst[1:3]`, negative indexing `lst[-1]`, methods: `.append()`, `.pop()`, `.insert()`, `.remove()`, `.clear()`, `.reverse()`, `.join()`)
- `dict` (Hash table key-value map: `{"name": "Rudy", "age": 25}`, indexing `d["name"]`, methods: `.keys()`, `.values()`, `.get()`, `.has()`, `.remove()`)
- `tensor` (Multi-dimensional numerical tensor with vectorization)

### 8. Built-in Standard Library
- `print(*args)`: Output to stdout with space separation and trailing newline
- `input([prompt])`: Read user input line from stdin
- `len(obj)`: Calculate length of string, list, dict, or tensor
- `range(stop)` / `range(start, stop[, step])`: Generate list range of integers
- `type(obj)`: Query object type
- `int(val)`, `float(val)`, `str(val)`, `bool(val)`: Type conversion functions
- `abs(n)`, `min(...)`, `max(...)`, `sum(list)`, `round(num[, digits])`
- `clock()` / `time()`: High-precision execution benchmarking
- `open(filepath, mode)` / `readFile(path)` / `writeFile(path, content)`: File I/O
- `exit([code])`: Terminate runtime with exit code

---

## 📁 Project Directory Structure

```
rudy-lang\
├── CMakeLists.txt              # CMake build configuration
├── README.md                   # Full language documentation
├── CHANGELOG.md                # Release version history
├── AGENTS.md                   # Development standard & workflow
├── include\
│   └── rudy\
│       ├── common.h            # Global types, memory macros, platform definitions
│       ├── token.h             # Token definitions and types
│       ├── lexer.h             # Indentation-aware lexer / tokenizer
│       ├── opcode.h            # Virtual machine opcode instructions
│       ├── chunk.h             # Instruction array and constants pool
│       ├── value.h             # Dynamic value representation (Tagged Union)
│       ├── object.h            # Heap objects (String, List, Dict, Function, Closure, Class, Instance, Tensor, Module)
│       ├── table.h             # Hash table for string interning and global symbols
│       ├── memory.h            # Mark-and-Sweep Garbage Collector (GC)
│       ├── compiler.h          # Pratt expression parser & AST bytecode compiler
│       ├── vm.h                # Virtual machine runtime execution engine & call frame stack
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
│   └── 11_tensor_gpu.rdy              # Multi-dimensional tensors and @ matrix multiplication
└── tests\
    └── test_runner.c                  # Automated unit test suite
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
Rudy 2.0.0 (Windows x64)
Type expressions or statements. Press Ctrl+C or enter 'exit()' to quit.

>>> name = "Rudy"
>>> print(f"Hello, {name} v2.0!")
Hello, Rudy v2.0!
>>> 2 ** 10
1024
>>> exit()
```

### 3. Running Script Files
```powershell
.\build\Release\rudy.exe examples\07_oop_classes.rdy
.\build\Release\rudy.exe examples\08_fstrings_comprehensions.rdy
.\build\Release\rudy.exe examples\11_tensor_gpu.rdy
```

### 4. Running Inline Code (-e)
```powershell
.\build\Release\rudy.exe -e "import math; print(f'PI is {math.pi}')"
```

### 5. Running Automated Unit Tests
```powershell
.\build\Release\rudy_test.exe
```

---

## ⚡ Rudy Code Examples

### 1. Object-Oriented Programming (OOP)
```python
class Animal:
    def __init__(self, name, sound):
        self.name = name
        self.sound = sound

    def speak(self):
        print(self.name + " says " + self.sound + "!")

class Dog(Animal):
    def __init__(self, name):
        self.name = name
        self.sound = "Woof"

    def fetch(self, item):
        print(self.name + " fetched the " + item + "!")

dog = Dog("Buddy")
dog.speak()        # Output: Buddy says Woof!
dog.fetch("ball")  # Output: Buddy fetched the ball!
```

### 2. F-Strings & List Comprehensions
```python
name = "Rudy"
ver = "2.0.0"
print(f"Welcome to {name} version {ver}!")

numbers = [1, 2, 3, 4, 5]
squares = [x * x for x in numbers]
print("Squares:", squares)  # [1, 4, 9, 16, 25]
```

### 3. Exception Handling
```python
try:
    result = 100 / 0
except:
    print("Caught division by zero exception!")
```

### 4. Tensor & Matrix Multiplication
```python
import tensor

A = tensor.from_list([[1.0, 2.0], [3.0, 4.0]])
B = tensor.from_list([[5.0, 6.0], [7.0, 8.0]])

# Fast matrix multiplication using @
C = A @ B
print(C)
print("Sum:", C.sum())
```

---

## 📜 License
RudyLang is released under the **MIT License**.
