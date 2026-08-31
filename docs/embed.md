# Embedding RudyLang in C and C++ Host Applications

RudyLang is designed to be easily embedded as a high-performance scripting and AI execution engine inside host C and C++ applications (game engines, database plugins, server gateways, desktop software) using the lightweight **`rudy_embed.h`** C API.

---

## ⚡ Key Highlights

* **Pure C11 Clean API**: Zero external dependencies beyond standard C libraries (`<stdio.h>`, `<stdlib.h>`).
* **Header-Only Embedder SDK**: Include `#include "rudy/rudy_embed.h"` directly into your host C/C++ project.
* **Low Footprint (< 1MB)**: Tiny memory overhead and instantaneous VM initialization.
* **Bi-Directional Bridging**: Call Rudy code from C, and invoke C functions from Rudy with automatic type marshalling.

---

## 📦 API Reference & Guide

### 1. Minimal C Embedding Example

```c
// main.c - Host C Application
#include <stdio.h>
#include "rudy/rudy_embed.h"

int main(void) {
    // 1. Initialize the Rudy Virtual Machine
    rudy_init();

    // 2. Set global variables from C
    rudy_set_global_num("score", 9500.0);
    rudy_set_global_str("player", "Alice");

    // 3. Execute a Rudy script snippet
    const char* script = 
        "print('Player:', player)\n"
        "bonus = score * 0.15\n"
        "final_score = score + bonus\n"
        "print('Final Score:', final_score)\n";

    int status = rudy_eval(script);
    if (status != 0) {
        printf("Rudy execution error occurred.\n");
    }

    // 4. Retrieve modified state back into C
    double finalScore = 0.0;
    if (rudy_get_global_num("final_score", &finalScore)) {
        printf("Retrieved in C: final_score = %.2f\n", finalScore);
    }

    // 5. Clean up and free VM memory
    rudy_free();
    return 0;
}
```

---

### 2. Registering Custom Native C Functions

Host applications can expose high-performance native C functions directly to the Rudy scripting environment:

```c
#include <stdio.h>
#include <math.h>
#include "rudy/rudy_embed.h"

// Custom C function exposed to Rudy
static Value nativeHostCompute(int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("host_compute() requires two numeric arguments.");
        return NIL_VAL;
    }

    double a = AS_NUMBER(args[0]);
    double b = AS_NUMBER(args[1]);
    double result = sqrt(a * a + b * b); // Hypotenuse

    return FLOAT_VAL(result);
}

int main(void) {
    rudy_init();

    // Register native C function (name, function pointer, arity)
    rudy_register_fn("host_compute", nativeHostCompute, 2);

    // Call registered C function from Rudy script
    rudy_eval("res = host_compute(3.0, 4.0)\nprint('Computed Hypotenuse in C:', res)\n");

    rudy_free();
    return 0;
}
```

---

### 3. Compilation & Linking

To compile host C applications with embedded Rudy:

#### GCC / Clang (Linux / macOS):
```bash
gcc -std=c11 -O3 -I./include main.c -L./build -lrudy_lib -lm -o host_app
./host_app
```

#### MSVC (Windows):
```powershell
cl.exe /std:c11 /O2 /I include main.c /link /LIBPATH:build\Release rudy_lib.lib /OUT:host_app.exe
.\host_app.exe
```

---

## 🔒 Memory Safety & GC Discipline

* **GC Root Protection**: When allocating Rudy objects (`newString`, `newTensor`, `newList`) within custom native C functions, always temporarily push them to the VM stack using `push(OBJ_VAL(obj))` before registering them, and `pop()` them before returning.
* **Thread Isolation**: The Rudy VM instance is thread-local. To execute Rudy across multiple OS threads, initialize a distinct VM instance per thread or use the built-in `actor` / `threading` concurrency modules.

---

## 🔗 See Also

* [`ffi.md`](ffi.md) — Dynamic C Foreign Function Interface for loading `.so` / `.dll` libraries at runtime.
* [`opcodes.md`](opcodes.md) — Bytecode instruction architecture and execution dispatch.
* [`gc.md`](gc.md) — Generational Mark-and-Sweep Garbage Collector internals.
