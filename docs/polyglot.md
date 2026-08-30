# Universal Polyglot Runtime in RudyLang

RudyLang v7.11.0 introduces the **Universal Polyglot Runtime** — direct execution, seamless interoperability, and zero-copy data bridging across **JavaScript/React JSX (`.js`, `.jsx`, `.ts`, `.tsx`)**, **Flutter/Dart (`.dart`)**, and **Rudy/Python (`.rdy`, `.py`)** in a single binary executable.

---

## ??? Polyglot Architecture

```
                       +------------------------+
                       ¦     rudy (C11 CLI)     ¦
                       +------------------------+
                                   ¦
                    Multi-Extension Dispatcher
          +------------------------+------------------------+
          ¦                        ¦                        ¦
    .rdy / .py               .js / .jsx / .ts             .dart
          ¦                        ¦                        ¦
+---------?---------+    +---------?---------+    +---------?---------+
¦  Rudy Bytecode VM ¦?--?¦ Embedded JS / JSX ¦?--?¦  Flutter Embedder ¦
¦  + Generational GC¦    ¦      Engine       ¦    ¦     C-Bridge      ¦
+-------------------+    +-------------------+    +-------------------+
```

---

## ? 1. JavaScript & React JSX Execution (Bun-Style)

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

# 3. Require JavaScript modules
react = js.require("react")
print("React Version:", react['version']) # "18.3.1"
```

---

## ?? 2. Flutter & Dart Engine Integration

### Launching Dart Files Directly
```powershell
.\build\Release\rudy.exe main.dart
.\build\Release\rudy.exe flutter main.dart
```

### Two-Way Platform Channel in Rudy (`import flutter`)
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

## ?? CLI File Extension Dispatch Matrix

| Extension | Target Engine | Execution Mechanism |
|---|---|---|
| `.rdy`, `.py` | Rudy Bytecode VM | Native AST & Pratt Compiler |
| `.js`, `.ts` | Embedded JS Engine | C11 Lexical Evaluator & Runtime |
| `.jsx`, `.tsx` | React JSX Transformer | Native Virtual DOM compiler |
| `.dart` | Flutter C-Embedder | Metal / Vulkan / OpenGL Canvas |
| `.rdyc` | Serialized Bytecode | Instant Deserialization & VM Call |
