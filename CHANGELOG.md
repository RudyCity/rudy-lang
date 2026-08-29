# Changelog

All notable changes to the **Rudy (RudyLang)** project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [3.0.0] - 2026-08-30

### Added
- **Generators & Lazy Iterators**:
  - `yield` statement and `next(generator)` built-in function.
  - `ObjGenerator` heap object with suspended instruction pointer (`ipOffset`) and local frame slot preservation.
  - Streaming generators for memory-efficient infinite sequences and lazy data pipelining.
- **Structural Pattern Matching**:
  - `match <expr>:` and `case <pattern>:` statement syntax.
  - Number, string, identifier patterns, and wildcard fallback (`case _:`).
- **Advanced Module & Package Imports**:
  - `from <module> import <sym1>, <sym2> as <alias>` syntax for selective symbol importing.
  - Multi-file resolution and caching.
- **Cross-Platform Sockets & Networking**:
  - `socket` module with Windows Winsock & POSIX socket bindings.
  - `socket.create_connection(host, port)`, `socket.send(sock, data)`, `socket.recv(sock, bufsize)`, `socket.close(sock)`.
- **Built-in HTTP Client**:
  - `http` module: `http.get(url, headers)` and `http.post(url, body, headers)` returning response dictionary (`status`, `body`, `ok`).
- **C Foreign Function Interface (C-FFI)**:
  - `ffi` module: `ffi.open(path)` (Windows `LoadLibraryA` / POSIX `dlopen`), `ffi.bind(lib, name, returnType)`, `ffi.call(func, ...)`.
  - Direct calling of native OS system DLLs and C libraries.
- **Bytecode Serialization & Compiled Artifacts (`.rdyc`)**:
  - Fast binary chunk compiler and loader (`serializeChunk` and `deserializeChunk`).
  - CLI flag `-c <script.rdy>` to compile source files to binary `.rdyc`.
  - Direct execution of binary `.rdyc` files in `< 1 ms`.
- **Built-in Bytecode & Memory Profiler**:
  - CLI flag `rudy --profile <script.rdy>`.
  - Renders tabular summary with opcode execution distribution, percentage heatmaps, memory allocations, and GC cycles.
- **New Example Scripts & Tests**:
  - `examples/12_generators.rdy`: Generator functions and lazy stream processing.
  - `examples/13_pattern_matching.rdy`: `match/case` structural patterns.
  - `examples/14_c_ffi.rdy`: Windows Kernel32 DLL dynamic binding and execution.
  - `examples/15_networking_http.rdy`: Sockets & HTTP client GET request.
  - `examples/16_bytecode_cache.rdy`: `from ... import` and `.rdyc` execution.
  - Unit tests covering all v3.0 features in `tests/test_runner.c`.

---

## [2.0.0] - 2026-08-30

### Added
- **Object-Oriented Programming (OOP)**:
  - Class declarations (`class ClassName:` and `class ClassName(SuperClass):`).
  - Class constructor `__init__(self, ...)` with automatic instance binding and arity tracking.
  - Instance methods and dynamic property/field read and write (`obj.field = value`, `obj.method()`).
  - Single inheritance with method inheritance and method overriding.
  - Polymorphic method invocation dispatch in VM (`OP_CLASS`, `OP_INHERIT`, `OP_METHOD`, `OP_INVOKE`, `OP_GET_PROPERTY`, `OP_SET_PROPERTY`).
- **Python-Style F-Strings & Advanced Syntax**:
  - Python-style string interpolation via `f"..."` and `f'...'` literals.
  - Sub-expression parsing within `{expr}` placeholders with automatic `str()` stringification.
  - Matrix multiplication operator `@` (`TOKEN_AT`, `OP_MATMUL`).
- **List Comprehensions**:
  - Full list comprehension syntax: `[<expr> for <var> in <sequence>]`.
  - Nested expressions and transformations evaluated per element.
- **Exception Handling Engine**:
  - `try: ... except: ...` structured error handling.
  - Custom exception raising via `raise <expr>`.
  - Stack frame unwinding with `TryHandler` tracking across nested function calls.
- **Standard Library Modules**:
  - `import <module>` statement with support for built-in modules and user scripts.
  - `math` module: `math.pi`, `math.e`, `math.tau`, `math.sin`, `math.cos`, `math.tan`, `math.sqrt`, `math.pow`, `math.exp`, `math.log`, `math.log10`, `math.floor`, `math.ceil`, `math.radians`, `math.degrees`.
  - `json` module: `json.dumps(obj)` (formatting to RFC 8259 JSON) and `json.loads(str)` (recursive descent JSON parser).
  - `os` module: `os.getcwd()`, `os.system()`, `os.getenv()`, `os.exists()`, `os.remove()`, `os.name`.
  - `sys` module: `sys.version`, `sys.platform`, `sys.exit()`.
- **Tensor & GPU Acceleration Engine**:
  - `ObjTensor` multi-dimensional tensor type with row-major memory layouts and strides.
  - Cache-blocked matrix multiplication (`A @ B` and `tensor.matmul(A, B)`).
  - Element-wise operations: `+`, `-`, `*`, `/`.
  - Fast reductions: `.sum()`, `.mean()`, `.max()`, `.min()`, `.transpose()` (`.T`).
  - Tensor factory helpers: `tensor.zeros()`, `tensor.ones()`, `tensor.randn()`, `tensor.from_list()`.
- **Examples & Test Suite**:
  - Added 5 new example scripts (`examples/07_oop_classes.rdy` to `examples/11_tensor_gpu.rdy`).
  - Updated `tests/test_runner.c` with dedicated test suites covering all v2.0 features.

### Changed
- Refactored VM runtime error handling to integrate with exception unwinding handlers.
- Optimized string concatenation in `OP_ADD` to be GC-safe during active garbage collections.

---

## [1.0.0] - 2026-08-30

### Added
- **Core Engine & Architecture**:
  - Implemented bytecode compiler and stack-based virtual machine in pure ANSI C (C11).
  - Implemented single-pass Pratt expression parser and recursive descent AST compiler with lexical scoping and first-class closures (upvalues).
  - Implemented Mark-and-Sweep Garbage Collector (GC) with gray-stack worklists and dynamic heap threshold adjustments.
  - Implemented open-addressing hash table with linear probing for interned strings and global symbols.
- **Python-like Syntax & Indentation**:
  - Significant whitespace indentation lexer generating synthetic `INDENT`, `DEDENT`, and `NEWLINE` tokens.
  - Colon (`:`) delimiter support for block headers (`def`, `if`, `elif`, `else`, `while`, `for`).
  - Single-line comments (`#`) and triple-quoted multi-line strings (`'''...'''`, `"""..."""`).
  - Literal support for 64-bit integers, floats, hex (`0x...`), binary (`0b...`), and booleans (`True`, `False`, `None`).
- **Control Flow**:
  - Branching: `if`, `elif`, `else`.
  - Loops: `while` and `for ... in ...` with proper `break` and `continue` jump patching.
  - Operators: `and`, `or`, `not`, `is`, `in`, arithmetic (`+`, `-`, `*`, `/`, `%`, `**`), comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`), and compound assignments (`+=`, `-=`, `*=`, `/=`, `%=`).
- **Data Structures & Collections**:
  - Dynamic `list` with indexing, negative indexing (`lst[-1]`), slicing (`lst[1:3]`), `.append()`, `.pop()`, `.insert()`, `.remove()`, `.clear()`, `.reverse()`, `.join()`.
  - Dynamic `dict` with key-value pairs, indexing, `.keys()`, `.values()`, `.get()`, `.has()`, `.remove()`.
- **Standard Library Built-ins**:
  - Functions: `print`, `input`, `len`, `range`, `type`, `str`, `int`, `float`, `bool`, `abs`, `min`, `max`, `sum`, `round`, `clock`, `time`, `open`, `readFile`, `writeFile`, `exit`.
  - String methods: `.upper()`, `.lower()`, `.strip()`, `.split()`, `.find()`, `.startswith()`, `.endswith()`.
  - File I/O: `open()`, `.read()`, `.readline()`, `.write()`, `.close()`, `readFile()`, `writeFile()`.
- **CLI & REPL**:
  - Interactive REPL shell (`>>> `).
  - File execution (`rudy script.rdy`).
  - Inline code execution (`rudy -e "code"`).
  - Version and usage flags (`--version`, `--help`).
- **Documentation & Workflow**:
  - Comprehensive `README.md` and `AGENTS.md` specifying architecture and development standards.
  - Suite of 6 comprehensive example scripts in `examples/`.
  - Automated C unit test suite `tests/test_runner.c`.
