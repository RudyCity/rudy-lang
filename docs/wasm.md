# WebAssembly Engine & Runtime (wasm) in RudyLang

RudyLang features a native **`wasm`** runtime engine written in ANSI C (C11). It allows Rudy applications to load, validate, decode, and execute compiled **WebAssembly (`.wasm`)** binary modules directly within the Rudy VM.

---

## ⚡ Key Highlights

* **Pure C11 WebAssembly Runtime**: Direct binary deserialization and execution of WASM MVP and extensions.
* **Bi-Directional Host Interop**: Call exported WASM functions from Rudy and pass primitive types (`i32`, `i64`, `f32`, `f64`) seamlessly.
* **Linear Memory Access**: Safe inspection and manipulation of WASM linear memory buffers.

---

## 📦 API Reference & Guide

### 1. Checking Availability & Decoding Modules

```python
import wasm

print("WASM Engine Available:", wasm.is_available()) # True

# Read binary wasm file
wasm_bytes = readFile("math_module.wasm")

# Decode WASM sections & metadata
module_info = wasm.decode(wasm_bytes)
print("WASM Magic    :", module_info['magic'])
print("WASM Version  :", module_info['version'])
print("Exports Found :", module_info['exports']) # e.g. ['add', 'fibonacci', 'memory']
```

---

### 2. Instantiating & Executing WASM Functions

```python
import wasm

# 1. Instantiate WASM binary
instance = wasm.instantiate("math_module.wasm")

# 2. Call exported WASM functions
result = instance.exports.add(40, 2)
print("Result from WASM add(40, 2):", result) # 42

fib_res = instance.exports.fibonacci(10)
print("Fibonacci(10) from WASM   :", fib_res) # 55
```

---

### 3. Linear Memory Bridging

```python
import wasm

instance = wasm.instantiate("string_processor.wasm")

# Access WASM linear memory
memory = instance.memory
print("Initial memory size in pages (64KB):", memory.size())

# Write data into WASM linear memory
memory.write_bytes(offset=1024, data="Hello from RudyLang")

# Execute WASM function that processes the memory buffer
instance.exports.process_string(1024, 19)

# Read transformed output from memory
processed = memory.read_bytes(offset=1024, length=19)
print("Processed Memory String:", processed)
```

### 4. Compiling Rudy/Expressions to WebAssembly & Web Playground

```python
import wasm

# 1. Compile source code to WASM module
compiled = wasm.compile("def add(a, b): return a + b")
print("WASM Format :", compiled['format'])  # 'wasm32'
print("WASM Size   :", compiled['size'])    # 41 bytes
print("WASM Valid  :", compiled['is_valid'])# True
```

### 5. Interactive Browser Playground (`web/playground/`)

Rudy includes a standalone client-side web playground powered by WebAssembly (`wasm32-wasi`):
- **Location**: `web/playground/index.html`
- **Assets**: `playground.js`, `playground.css`
- **Building WASM Binary**: Run `bash tools/build_wasm.sh` using Emscripten (`emcc`) to generate `rudy.wasm` and `rudy.js`.

---

## 🔒 Safety Model

* **Sandboxed Execution**: WASM binaries execute within isolated linear memory spaces. Out-of-bounds memory accesses raise standard Rudy runtime exceptions without crashing the host process.
* **Deterministic Resource Limits**: Stack depth and memory growth limits prevent uncontrolled consumption.

---

## 🔗 See Also

* [`polyglot.md`](polyglot.md) — Multi-language execution across JS, JSX, Dart, and Rudy.
* [`ffi.md`](ffi.md) — C Foreign Function Interface for native shared libraries.
