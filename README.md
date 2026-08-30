# Rudy Programming Language (RudyLang)

**Rudy** is a dynamic, interpreted, and bytecode-compiled programming language written entirely from scratch in **pure ANSI C (C11)**. It features an elegant syntax, significant whitespace indentation, and dynamic semantics inspired by **Python**, with native **OOP**, **Direct Memory JIT Compiler (x86-64 Machine Code)**, **GPU Compute Engine & Hybrid Tensor Acceleration (gpu)**, **Bytecode Super-Instructions**, **Embedded SQLite3 Database**, **Regular Expressions (e)**, **OS Multi-Threading & Mutex Synchronization (	hreading)**, **Data Codecs (ase64, csv)**, **Interactive Terminal Debugger (db)**, **CLI Package Manager (udy pkg)**, **Context Managers (with)**, **Lambdas**, **Decorators**, **Multi-Assignment**, **Generators**, **Pattern Matching**, **C-FFI**, **Sockets/HTTP**, **Standard Modules (gpu, 	ensor, andom, hashlib, math, json, os, sys, 	ime, jit)**, and a **Standalone Binary Bundler**.

---

## 🚀 Key Features of Rudy v6.3.0

### 1. GPU Compute Engine & Hybrid Tensor Acceleration (gpu, 	ensor)
- Implements the **Industry Best Practice Host-Device Hybrid Architecture**: CPU VM orchestrates logic and control flow while massive data-parallel Matrix Multiplication (A @ B) and activation vectors are offloaded to the GPU Compute Engine.
- Syntax:
  `python
  import gpu
  import tensor

  print("GPU Device:", gpu.device_name())
  print("Available :", gpu.is_available())

  # Allocate on GPU Device
  A = tensor.ones([128, 128]).to_gpu()
  B = tensor.ones([128, 128]).to_gpu()

  # Parallel MatMul on GPU GEMM kernel
  C = A @ B
  print("Sum:", C.sum())

  # GPU Activation functions
  relu_out = A.relu()
  sig_out  = A.sigmoid()

  # Transfer back to CPU host
  C_cpu = C.to_cpu()
  `

### 2. Direct Memory JIT (Just-In-Time) Native Machine Code Engine (jit)
- Dynamically generates and executes **raw binary x86-64 CPU assembly instructions directly in memory** (PAGE_EXECUTE_READWRITE / mmap) with zero interpreter loop overhead.
- Direct execution on CPU hardware ALU registers (ax, cx, dx, sp, bp) achieving **100% Pure C Machine Code Speed**.
- Syntax:
  `python
  import jit

  # Execute native x86-64 CPU machine code loop
  loop_sum = jit.compile_loop(1, 1000000) # 500000500000 in 0.0 ms!

  # Native x86-64 binary operations
  result = jit.compile_binary("+", 100, 250) # 350
  `

### 3. Bytecode Fusion & Super-Instructions
- **In-place Super-Opcodes**:
  - OP_INCR_LOCAL: In-place integer variable increment (1 cycle, replacing 4 distinct opcodes: GET_LOCAL + CONSTANT + ADD + SET_LOCAL).
  - OP_DECR_LOCAL: In-place integer variable decrement.
  - OP_GET_GLOBAL_SLOT & OP_SET_GLOBAL_SLOT: Direct flat array indexed access for global variables.
- Automatic peephole optimization in compiler.c detecting common loop counters and arithmetic patterns (+= 1, -= 1).

### 4. Embedded SQLite3 Relational Database (sqlite3)
- Pure C in-memory and persistent embedded relational database engine.
- Syntax:
  `python
  import sqlite3

  with sqlite3.connect(":memory:") as db:
      db.execute("CREATE TABLE users (id, name, role)")
      db.execute("INSERT INTO users (id, name, role) VALUES (1, 'Alice', 'Engineer')")
      rows = db.query("SELECT * FROM users")
      print(rows) # [{'id': 1, 'name': 'Alice', 'role': 'Engineer'}]
  `

### 5. Regular Expressions Engine (e) & Raw Strings
- Native regex matcher supporting character classes (\d, \w, \s), wildcards (.), repetition (*, +, ?), anchors (^, $), and word extraction.
- Raw string literals syntax: "..." and '...'
- Functions: e.match(), e.search(), e.findall(), e.sub().
  `python
  import re
  match = re.search(r"\d+", "Version 2026 for production")
  cleaned = re.sub(r"\d+", "***", "Card: 5555-1234")
  `

### 6. Native OS Multi-Threading & Mutex Synchronization (	hreading)
- Spawns OS-level threads and provides thread-safe mutex locks:
  `python
  import threading

  lock = threading.Lock()

  def worker_task(worker_id):
      with lock:
          print("Thread inside critical section:", worker_id)

  t1 = threading.Thread(worker_task, [1])
  t2 = threading.Thread(worker_task, [2])
  t1.start()
  t2.start()
  t1.join()
  t2.join()
  `

### 7. Base64 & CSV Data Codecs (ase64, csv)
- **Base64**: ase64.b64encode(str) and ase64.b64decode(str).
- **CSV**: csv.reader(csv_str) and csv.writer(row_list).

### 8. Interactive Terminal Debugger (db) & Profiler
- CLI flag --debug <file.rdy> initiates an interactive terminal debugger with breakpoints, step-over (s), continue (c), locals inspection (l), and quit (q).
- CLI flag --profile <file.rdy> provides an execution frequency and timing summary for every bytecode opcode.

---

## 📁 Repository Structure

`
rudy-lang\
├── CMakeLists.txt
├── include\rudy\
│   ├── common.h
│   ├── chunk.h
│   ├── memory.h
│   ├── value.h
│   ├── object.h
│   ├── table.h
│   ├── lexer.h
│   ├── token.h
│   ├── compiler.h
│   ├── opcode.h
│   ├── builtin.h
│   ├── vm.h
│   ├── repl.h
│   ├── jit.h
│   └── gpu.h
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
│   ├── gpu.c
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
│   ├── 25_jit_and_super_instructions.rdy # Direct Memory JIT x86-64 Machine Code & Super-Instructions
│   └── 26_gpu_acceleration.rdy        # GPU Compute Engine & Hybrid Tensor Acceleration
└── tests\
    └── test_runner.c                  # Automated unit test suite (23 test suites)
`

---

## 🛠️ Build & Execution Guide

### 1. Building with CMake (Windows / Linux / macOS)
`powershell
cmake -B build ; cmake --build build --config Release
`

### 2. Interactive REPL
`powershell
.\build\Release\rudy.exe
`

### 3. Package Manager CLI
`powershell
.\build\Release\rudy.exe pkg init my_app
.\build\Release\rudy.exe pkg install requests
.\build\Release\rudy.exe pkg list
`

### 4. Compiling Standalone Executable (.exe)
`powershell
.\build\Release\rudy.exe build examples\26_gpu_acceleration.rdy -o my_gpu_app.exe
.\my_gpu_app.exe
`

### 5. Running Automated Unit Tests
`powershell
.\build\Release\rudy_test.exe
`

---

## 📜 License
RudyLang is released under the **MIT License**.
