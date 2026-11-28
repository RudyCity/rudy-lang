# WebAssembly Runtime (`wasm`)

The `wasm` module parses WebAssembly MVP binaries and executes their exported
functions inside the Rudy VM. There is no external toolchain, no JIT and no
dependency: the parser and interpreter are plain C11 in
`src/polyglot/wasm_runtime.c`.

> **Support tier:** T3 Best-effort — see [SUPPORT.md](../SUPPORT.md).
>
> **Supported subset:** `i32`/`i64`/`f32`/`f64` values, one result per function,
> `block`/`loop`/`if`/`else`/`br`/`br_if`, direct `call` (recursion works),
> locals, memory loads/stores with bounds checks, and `memory.size`. Modules
> that import functions, use tables/globals, or rely on reference types,
> `br_table` or bulk-memory opcodes are rejected at parse time with an explicit
> error — they are not silently ignored.

---

## 📦 API

| Call | Returns |
|---|---|
| `wasm.is_available()` | `True` |
| `wasm.instantiate(path_or_byte_list)` | instance dict: `is_wasm`, `exports` (name → `function`/`memory`/`global`), `memory_pages` |
| `wasm.call(instance, "name", ...args)` | int/float result of the exported function |
| `wasm.memory_pages(instance)` | current linear-memory page count (64 KiB pages) |
| `wasm.memory_read(instance, offset, length)` | string of `length` bytes |
| `wasm.memory_write(instance, offset, data)` | `True` |
| `wasm.decode(byte_list)` | raw section table (`valid`, `version`, `size`, `sections`) |
| `wasm.compile(source)` | metadata stub (`format: "wasm32"`, `size`, `is_valid`) |

---

### 1. Load and call

```python
import wasm

instance = wasm.instantiate("math_module.wasm")
print(instance["exports"])      # {'add': 'function', 'memory': 'memory'}
print(wasm.call(instance, "add", 40, 2))   # 42
```

Arguments are coerced to the function's signature (`int`/`bool`/`float`); an
arity or type mismatch raises a normal Rudy exception naming the function.

Recursion works — a `fib(n)` export:

```python
print(wasm.call(instance, "fib", 20))      # 6765
```

---

### 2. Linear memory

```python
pages = wasm.memory_pages(instance)        # e.g. 1
wasm.memory_write(instance, 16, "Hello WASM")
print(wasm.memory_read(instance, 16, 10))  # "Hello WASM"
```

Reads and writes are bounds-checked against `pages * 65536`; an out-of-range
access raises instead of touching host memory. Guest code that uses
`i32.load`/`i32.store` sees the same buffer.

---

### 3. Inspect without executing

```python
import pathlib
import wasm

raw = pathlib.Path("math_module.wasm").read_bytes()
info = wasm.decode([ord(ch) for ch in raw])
print(info["valid"], info["version"], info["sections"])
```

`decode()` reports the section table only (ids and lengths); use
`instantiate()` to validate the code and export table.

---

### 4. CLI

`rudy module.wasm` decodes the module and prints its exports:

```text
[RUDY WASM RUNTIME] Module: math_module.wasm
Exported symbols: 2
  - add
  - memory
Note: running a module from the CLI only reports it. To invoke exports use
`wasm.instantiate()` + `wasm.call()` in a .rdy script.
```

---

## 🔒 Safety model

* Parsing validates magic/version, section bounds and every LEB128 field before
  any execution.
* The interpreter runs on a fixed value stack and a bounded call depth (256);
  traps raise Rudy exceptions, they do not crash the host.
* Linear memory is allocated on the host heap and every access is bounds
  checked.
* No WASI, imports or syscalls are reachable from guest code.

---

## 🔗 See Also

* [polyglot.md](polyglot.md) — JavaScript/JSX execution via QuickJS.
* [cloudflare-workers.md](cloudflare-workers.md) — edge packaging (`edge build` is not implemented).
