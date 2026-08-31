# Universal Polyglot Runtime in RudyLang

RudyLang introduces the **Universal Polyglot Runtime** — direct execution, seamless interoperability, and zero-copy data bridging across **JavaScript/React JSX (`.js`, `.jsx`, `.ts`, `.tsx`)**, **Flutter/Dart (`.dart`)**, **WebAssembly (`.wasm`)**, and **Rudy/Python (`.rdy`, `.py`)** in a single unified binary executable.

---

## 🏗️ Polyglot Architecture

```
                       +------------------------+
                       ¦     rudy (C11 CLI)     ¦
                       +------------------------+
                                   ¦
                    Multi-Extension Dispatcher
     +-------------------+-------------------+-------------------+
     ¦                   ¦                   ¦                   ¦
.rdy / .py         .js / .jsx / .ts        .dart               .wasm
     ¦                   ¦                   ¦                   ¦
+----+----+         +----+----+         +----+----+         +----+----+
¦ Rudy VM ¦<------->¦ Embedded¦<------->¦ Flutter ¦<------->¦  WASM   ¦
¦ Bytecode¦         ¦JS Engine¦         ¦Embedder ¦         ¦ Engine  ¦
+---------+         +---------+         +---------+         +---------+
```

---

## ⚡ 1. JavaScript & React JSX Execution (Bun-Style)

### Running JavaScript Files Directly
```powershell
.\build\Release\rudy.exe app.js
.\build\Release\rudy.exe Component.jsx
.\build\Release\rudy.exe js script.js
```

### Direct Interop in Rudy Scripts (`import js`)
```python
import js

# 1. Evaluate JavaScript expressions
sum_res = js.eval("10 + 20 * 3")
print("JS Result:", sum_res) # 70

# 2. Parse and evaluate React JSX to Virtual DOM (VNode)
vdom = js.eval_jsx("<button class='primary' onClick={handleClick}>Submit</button>")
print("VNode Tag  :", vdom['tag'])      # "button"
print("VNode Props:", vdom['props'])    # {'class': 'primary'}

# 3. Server-Side Rendering (SSR) of JSX Components
html_output = js.render_to_string("<div class='hero'><h1>Hello Rudy Polyglot</h1></div>")
print("SSR HTML Output:", html_output)

# 4. Require JavaScript & Node.js modules
react = js.require("react")
print("React Version:", react['version'])
```

---

## ⚡ 2. QuickJS Isolated Runtimes (`import quickjs`)

For scenarios requiring sandboxed, multi-tenant JavaScript execution:

```python
import quickjs

# Initialize an isolated JS runtime sandbox
runtime = quickjs.Runtime(memory_limit_mb=64)

# Set variables into JS runtime from Rudy
runtime.set_global("max_retries", 5)

# Execute sandboxed code
res = runtime.eval("let total = 0; for (let i=0; i<max_retries; i++) total += i; total;")
print("Sandboxed JS Result:", res) # 10
```

---

## ⚡ 3. Flutter & Dart Engine Integration (`import flutter`)

### Launching Dart Files Directly
```powershell
.\build\Release\rudy.exe main.dart
.\build\Release\rudy.exe flutter main.dart
```

### Two-Way Platform Channel in Rudy
```python
import flutter

print("Flutter Available:", flutter.is_available()) # True

# Initialize embedded engine instance
engine = flutter.Engine("./flutter_app")
print("Is Running:", engine.is_running()) # True

# Send data over platform channel to Flutter UI
engine.send_message("user_channel", {'user': 'Rudy', 'balance': 500000})

# Receive data from Flutter
msg = engine.recv_message("user_channel")
print("Received from Flutter:", msg)
```

---

## ⚡ 4. CLI File Extension Dispatch Matrix

| Extension | Target Engine | Execution Mechanism |
|---|---|---|
| `.rdy`, `.py` | Rudy Bytecode VM | Native AST & Pratt Compiler |
| `.js`, `.ts` | Embedded JS Engine | C11 Lexical Evaluator & Runtime |
| `.jsx`, `.tsx` | React JSX Transformer | Native Virtual DOM compiler & SSR |
| `.dart` | Flutter C-Embedder | Metal / Vulkan / OpenGL Canvas |
| `.wasm` | WebAssembly Runtime | MVP WASM Bytecode Execution |
| `.rdyc` | Serialized Bytecode | Instant Deserialization & VM Call |

---

## 🔗 See Also

* [`wasm.md`](wasm.md) — WebAssembly runtime engine.
* [`mobile.md`](mobile.md) — Mobile and Flutter device APIs.
* [`ffi.md`](ffi.md) — Native C Foreign Function Interface.
