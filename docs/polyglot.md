# Universal Polyglot Runtime in RudyLang

RudyLang ships a **polyglot runtime** in one binary: JavaScript/TypeScript runs
on the embedded QuickJS engine with a React JSX/SSR bridge, Dart/Flutter files
delegate to a local SDK, and `.wasm` modules are decoded (not executed). Rudy
and Python sources run on the native bytecode VM.

> **Support tier:** T3 Best-effort — see [SUPPORT.md](../SUPPORT.md). The JS
> engine and JSX transpiler are real; the `flutter` bridge is an in-process
> message channel and the `wasm` runtime implements the MVP subset documented in
> [wasm.md](wasm.md).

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
.\build\Release\rudy.exe js script.js
```

### JSX / TSX files

`rudy Component.jsx` runs the file through the built-in JSX transpiler first:
markup becomes `__rudy_jsx(tag, props, ...children)` calls and a small runtime
helper is prepended, so the result is plain JavaScript for QuickJS.

```jsx
const title = "Hello JSX";
function Item(props) {
  return <li className="item">{props.label}</li>;
}
const view = (
  <div className="hero" data-id={42}>
    <h1>{title}</h1>
    <Item label="nested" />
  </div>
);
console.log(JSON.stringify(view));
```

```text
{"tag":"div","props":{"className":"hero","data-id":42},
 "children":[{"tag":"h1","props":{},"children":["Hello JSX"]},
             {"tag":"li","props":{"className":"item"},"children":["nested"]}]}
```

Supported: elements, fragments (`<>…</>`), string/expression/spread
attributes, expression children, nested elements, and component tags (a
capitalised tag that names a top-level function is invoked with
`{...props, children}`).

**Not supported:** TypeScript type syntax is not stripped, so `.tsx` files must
be plain JS + JSX. Set `RUDY_JSX_DEBUG=1` to print the transpiled source.

### Direct Interop in Rudy Scripts (`import js`)
```python
import js

# 1. Evaluate JavaScript expressions
sum_res = js.eval("10 + 20 * 3")
print("JS Result:", sum_res) # 70

# 2. Parse and evaluate React JSX to Virtual DOM (VNode)
# Attribute expressions are evaluated as JavaScript, so handlers/props must be
# defined (or inline):
js.eval("function handleClick() { return 1; }")
vdom = js.eval_jsx("<button class='primary' onClick={handleClick}>Submit</button>")
print("VNode Tag  :", vdom['tag'])      # "button"
print("VNode Props:", vdom['props'])    # {'class': 'primary', 'onClick': '[Function: handleClick]'}

# Inline expressions and object literals work too:
styled = js.eval_jsx("<div style={{color: 'red'}}>{1 + 1}</div>")
print(styled['props'])                  # {'style': {'color': 'red'}}
print(styled['children'])               # [2]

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

# Each Runtime() creates an isolated QuickJS context with its own globals.
a = quickjs.Runtime(memory_limit_mb=64)
b = quickjs.Runtime(memory_limit_mb=64)

a.set_global("who", "sandbox-A")
b.set_global("who", "sandbox-B")

print(a.eval("who"))          # sandbox-A
print(b.eval("who"))          # sandbox-B
print(a.eval("2 + 3 * 4"))    # 14
print(a.stringify({"x": 1}))  # {"x":1}
a.close()

# Module-level helpers target the process-wide default runtime that `import js`
# shares: eval, eval_file, call, require, stringify, parse, set_global,
# get_global, run_event_loop, is_promise, await_promise, validate_syntax.
quickjs.set_global("max_retries", 5)
print(quickjs.eval("max_retries + 1"))    # 6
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
| `.js`, `.mjs`, `.cjs`, `.ts` | QuickJS-NG | Direct script evaluation |
| `.jsx`, `.tsx` | JSX transpiler → QuickJS-NG | Markup is rewritten to `__rudy_jsx(...)` calls, then evaluated (TypeScript types are not stripped) |
| `.dart` | External Dart/Flutter SDK | Delegates to a local `dart`/`flutter` on `PATH`; exits 70 with an install hint when absent |
| `.wasm` | WASM runtime | Validates and lists exports; invoke them with `wasm.call()` from a `.rdy` script (see [wasm.md](wasm.md)) |
| `.rdyc` | Serialized Bytecode | Instant Deserialization & VM Call |

---

## 🔗 See Also

* [`wasm.md`](wasm.md) — WebAssembly runtime engine.
* [`mobile.md`](mobile.md) — Mobile and Flutter device APIs.
* [`ffi.md`](ffi.md) — Native C Foreign Function Interface.
