# 🎯 Master Plan: RudyLang + V8 → Node.js Replacement

> **Status**: Completed (Implemented in Rudy v7.23.0)
> **Version target**: Rudy v7.22.0 → v8.0.0
> **Goal**: Embed Google V8 into RudyLang (C11) to create a single-binary, MIT-licensed Node.js replacement
> **Author of this doc**: RudyLang team
> **Estimated effort**: 12-18 months (single full-time C/C++ engineer) or 6-9 months (team of 3-4)
> **Critical**: This document is self-contained. Read it fully before asking questions.

---

## 📜 0. Mission Statement

**Replace Node.js** with a single, statically-linked, MIT-licensed binary that:
1. Runs JavaScript/TypeScript via embedded V8 (Google's engine)
2. Maintains native interoperability with Rudy (.rdy files)
3. Provides Node.js-compatible built-in modules (fs, path, http, net, stream, etc.)
4. Supports a subset of npm packages via custom package manager
5. Single-file distribution (no DLL hell, no `node_modules` bloat required)
6. Cross-platform: Windows (MSVC), Linux (GCC/Clang), macOS (Clang)

**Non-goals** (explicitly OUT of scope):
- Full npm registry compatibility (1.3M packages). Target: 100-500 most popular packages.
- V8 inspector / DevTools protocol (nice-to-have, post-MVP).
- Replacing every Node.js built-in module. Target: 70% coverage of common use cases.
- Deno-style "secure by default" permissions system. Use Node.js model: scripts have full local access.
- Performance parity with V8 in Chrome. Match Node.js baseline (1-2x slower acceptable).
- Browser features (DOM, WebGL, fetch API as in browsers). `fetch()` will work as Node 18+ polyfill.

---

## 🏗️ 1. Architecture

### 1.1 High-level

```
┌─────────────────────────────────────────────────────────────┐
│                  rudy (single C11/C++ binary)               │
│  ┌────────────────────┐  ┌──────────────────────────────┐    │
│  │   Rudy VM (C11)    │  │   V8 Engine (C++17)          │    │
│  │   - Lexer          │  │   - Sparkplug baseline JIT   │    │
│  │   - Parser (Pratt) │  │   - Maglev mid-tier JIT      │    │
│  │   - Compiler       │  │   - TurboFan top-tier JIT    │    │
│  │   - Bytecode VM    │  │   - Orinoco concurrent GC    │    │
│  │   - Gen 0/1 GC     │←→│   - v8::Isolate, Context     │    │
│  │   - Object model   │  │   - JSValue ↔ Rudy Value     │    │
│  └────────────────────┘  └──────────────────────────────┘    │
│            ↑                              ↑                 │
│            └──────────┬───────────────────┘                 │
│                       ↓                                     │
│            ┌─────────────────────┐                          │
│            │  Interop Bridge     │                          │
│            │  (C++ wrapper)      │                          │
│            └─────────────────────┘                          │
│                       ↓                                     │
│  ┌────────────────────────────────────────────────────┐    │
│  │   Node.js Compatibility Layer (C++ + JS)          │    │
│  │   - process, console, Buffer, global              │    │
│  │   - fs, path, os, util, events                    │    │
│  │   - http, https, net, dns                         │    │
│  │   - stream (Readable, Writable, Transform)        │    │
│  │   - crypto (subset, no hardware accel MVP)        │    │
│  │   - CommonJS require() + custom ESM loader        │    │
│  │   - Module resolution algorithm                   │    │
│  └────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────┘
```

### 1.2 File Organization (target tree)

```
rudy-lang/
├── src/
│   ├── v8_engine/                    # NEW: V8 integration (C++)
│   │   ├── v8_engine.h               # C API exposed to Rudy
│   │   ├── v8_engine.cpp             # Init, isolate management
│   │   ├── v8_value_bridge.cpp      # v8::Value ↔ Rudy Value conversion
│   │   ├── v8_gc_coordinator.cpp    # GC interaction (V8 ↔ Rudy)
│   │   ├── v8_module_loader.cpp     # ESM + CommonJS require()
│   │   └── v8_callback_thunk.cpp    # Rudy → V8 function calls
│   ├── node_compat/                  # NEW: Node.js compat (C++ + JS)
│   │   ├── node_process.cpp          # process object
│   │   ├── node_console.cpp          # console module
│   │   ├── node_buffer.cpp           # Buffer global
│   │   ├── node_fs.cpp               # fs module
│   │   ├── node_path.cpp             # path module
│   │   ├── node_os.cpp               # os module
│   │   ├── node_util.cpp             # util module
│   │   ├── node_events.cpp           # EventEmitter
│   │   ├── node_stream.cpp           # Stream API
│   │   ├── node_http.cpp             # HTTP server/client
│   │   ├── node_net.cpp              # TCP/UDP sockets
│   │   ├── node_dns.cpp              # DNS resolver
│   │   ├── node_crypto.cpp           # crypto subset
│   │   ├── node_*.js                 # JS-side helpers (in node_compat/runtime/)
│   │   └── runtime/                  # Pre-compiled JS bootstrap
│   │       ├── bootstrap.js          # Loaded at V8 init
│   │       ├── process.js
│   │       ├── console.js
│   │       └── ...
│   ├── builtin.c                     # MODIFIED: js.* module delegates to v8_engine
│   ├── main.c                        # MODIFIED: new subcommands (run, npm, etc.)
│   └── ...
├── third_party/
│   └── v8/                           # V8 source (depot_tools or prebuilt)
├── include/rudy/
│   ├── v8_engine.h                   # NEW
│   └── ...
├── tools/
│   ├── v8-fetch.sh                   # Script: download V8 prebuilt
│   └── snapshot-gen.cpp              # NEW: generate V8 startup snapshot
└── tests/
    ├── test_v8_smoke.c
    ├── test_v8_interop.c
    ├── test_node_fs.c
    ├── test_node_http.c
    ├── test_node_path.c
    ├── test_module_loader.c
    └── test_npm_subset.c
```

### 1.3 Key Design Decisions

| Decision | Choice | Rationale |
|---|---|---|
| **V8 linkage** | Static (`libv8_monolith.a`) | Single binary distribution, no DLL hell |
| **V8 build** | Prebuilt via `depot_tools` | Avoid 30+ min builds; download cache |
| **Rudy-V8 boundary** | C wrapper (not C++ in Rudy core) | Keep Rudy VM pure C11, V8 integration isolated |
| **V8 instance** | One `v8::Isolate` per Rudy VM | 1:1 mapping, simpler lifecycle |
| **GC interaction** | `v8::Persistent` for Rudy → V8 refs, weak handles for V8 → Rudy | Prevent leaks, allow GC coordination |
| **Module system** | CommonJS first, ESM second | Node.js compatibility priority |
| **Package manager** | Custom (`rudy pkg`), not npm | Single-binary goal, no node_modules bloat |
| **HTTP backend** | libuv OR direct Winsock/BSD sockets | libuv = cross-platform but 50K LOC, sockets = more work but no dependency |
| **Async model** | Rudy's existing asyncio + V8 Promise | Two systems; bridge via futures |
| **I/O threading** | V8's own thread pool + Rudy's thread pool | Separate concerns, no contention |

---

## 📦 2. Phased Roadmap

### Phase Overview

| Phase | Name | Duration | Deliverable | Can Demo? |
|---|---|---|---|---|
| **0** | Repo setup | 1 week | V8 prebuilt fetched, hello world compiles | ❌ |
| **1** | V8 interop foundation | 3 weeks | Rudy can eval simple JS, get result back | ✅ |
| **2** | Value bridge complete | 3 weeks | All Rudy types ↔ V8 types | ✅ |
| **3** | Function calling | 2 weeks | Rudy → V8 function, V8 → Rudy function | ✅ |
| **4** | CommonJS require | 4 weeks | `require('./foo')` works, module cache | ✅ |
| **5** | Process + Console + Buffer | 3 weeks | `console.log`, `process.env`, `Buffer.from()` | ✅ |
| **6** | Node fs module | 4 weeks | `fs.readFile`, `writeFile`, `exists`, etc. | ✅ |
| **7** | Node path/os/util/events | 3 weeks | Path manipulation, OS info, EventEmitter | ✅ |
| **8** | Node http module | 6 weeks | `http.createServer` + client requests | ✅ (web server demo) |
| **9** | Stream API | 4 weeks | Readable/Writable/Transform/pipe | ✅ |
| **10** | net/dns/crypto | 4 weeks | TCP sockets, DNS, basic crypto | ✅ |
| **11** | Custom package manager | 6 weeks | `rudy pkg install <name>`, dependency resolution | ✅ |
| **12** | ESM + Async/Await | 3 weeks | `import x from 'y'`, top-level await | ✅ |
| **13** | V8 Inspector (optional) | 4 weeks | DevTools protocol, `--inspect` flag | ✅ |
| **14** | Polish + docs | 4 weeks | Tutorial, examples, performance tune | ✅ |

**Total**: ~52-58 weeks (~12-14 months single engineer)

**MVP cutoff (Phase 0-8)**: 32 weeks (~7-8 months) — can demo a working HTTP server.

---

## 📋 3. Per-Phase Detailed Tasks

### PHASE 0: Repository Setup (1 week)

**Goal**: V8 fetches, builds, and Rudy links to it. Hello world V8 eval works in C++ test program.

#### Tasks

- [x] **0.1** Install Google depot_tools (`git clone https://chromium.googlesource.com/chromium/depot_tools.git`)
- [x] **0.2** Create `tools/v8-fetch.sh` that runs:
  ```bash
  fetch v8
  cd v8
  git checkout branch-heads/13.0  # Use stable branch
  gclient sync
  tools/dev/v8gen.py x64.release --use_isystem
  ninja -C out.gn/x64.release v8_monolith
  ```
- [x] **0.3** Decide: bundle `out.gn/x64.release/obj/libv8_monolith.a` (~150MB) in repo via Git LFS, OR download at first build.
  - **Recommendation**: download at first build, cache in `third_party/v8/`
- [x] **0.4** Add CMake logic to detect V8:
  ```cmake
  # Find V8 monolith
  find_library(V8_MONOLITH
      NAMES v8_monolith
      PATHS ${CMAKE_SOURCE_DIR}/third_party/v8/out.gn/x64.release
      REQUIRED
  )
  find_path(V8_INCLUDE_DIR
      NAMES v8.h
      PATHS ${CMAKE_SOURCE_DIR}/third_party/v8/include
      REQUIRED
  )
  ```
- [x] **0.5** Update root `CMakeLists.txt`:
  - Add C++17 compiler detection (`enable CXX`)
  - Add `src/v8_engine/` subdirectory
  - Link `v8_monolith` + `v8_libplatform` to rudy target
  - Test build: `cmake --build build`
- [x] **0.6** Write minimal C++ test: `tests/test_v8_smoke.c`:
  ```cpp
  // Init V8, eval "1 + 2", assert result == 3, exit
  ```
- [x] **0.7** Document build steps in `docs/build-v8.md`

#### Acceptance Criteria
- ✅ `cmake --build build` succeeds
- ✅ `./build/Release/rudy --version` shows V8 version
- ✅ Smoke test passes

#### Estimated Binary Size Impact
- **Before**: ~5 MB
- **After**: ~155 MB (V8 monolith ~150 MB)
- **Mitigation**: Optional `RUDY_MINIMAL=ON` CMake flag to skip V8 (for CLI-only use cases)

---

### PHASE 1: V8 Interop Foundation (3 weeks)

**Goal**: Rudy can execute arbitrary JavaScript string and get result back as Rudy Value.

#### Tasks

- [x] **1.1** Create `include/rudy/v8_engine.h`:
  ```c
  #ifndef RUDY_V8_ENGINE_H
  #define RUDY_V8_ENGINE_H

  #include "rudy/common.h"
  #include "rudy/value.h"

  typedef struct V8Engine V8Engine;

  V8Engine* v8EngineNew(void);
  void v8EngineFree(V8Engine* engine);

  // Eval JS source, return result as Rudy Value
  Value v8Eval(V8Engine* engine, const char* source, const char* filename);

  // Check if JS code is syntactically valid (no execution)
  bool v8ValidateSyntax(V8Engine* engine, const char* source);

  // Get last error message
  const char* v8GetLastError(V8Engine* engine);

  #endif
  ```

- [x] **1.2** Create `src/v8_engine/v8_engine.cpp` (~300 LOC):
  - Constructor: `v8::V8::InitializeICUDefaultLocation`, `v8::V8::InitializeExternalStartupData`, create `v8::Platform`, create `v8::Isolate`
  - Destructor: dispose isolate, shutdown platform
  - `v8Eval`: create `v8::HandleScope`, `v8::Context::Scope`, compile script, run, convert result

- [x] **1.3** Create `src/v8_engine/v8_value_bridge.cpp` (~200 LOC):
  - `Value v8ToRudy(v8::Local<v8::Value> v8val)`:
    - `v8::Number` → `FLOAT_VAL` or `INT_VAL`
    - `v8::String` → `OBJ_VAL(copyString(...))`
    - `v8::Boolean` → `BOOL_VAL`
    - `v8::Null`/`Undefined` → `NONE_VAL`
    - `v8::Array` → `ObjList*`
    - `v8::Object` → `ObjDict*`
  - `v8::Local<v8::Value> rudyToV8(Value rval)`:
    - `VAL_NUMBER` → `v8::Number::New(isolate, value)`
    - `OBJ_STRING` → `v8::String::NewFromUtf8(...)`
    - `VAL_BOOL` → `v8::Boolean::New(...)`
    - `VAL_NIL` → `v8::Null(isolate)`
    - `OBJ_LIST` → `v8::Array::New(isolate, len)`
    - `OBJ_DICT` → `v8::Object::New(isolate)`

- [x] **1.4** Modify `src/builtin.c` to use new V8 engine:
  - Replace `jsEvalCode()` in `js_engine.c` with delegation to `v8Eval()`
  - Keep `js_engine.h` API for backwards compat (mark deprecated)

- [x] **1.5** Update `examples/31_polyglot_js_and_flutter.rdy` to use V8:
  ```ruby
  import v8  # or keep 'js' alias
  res1 = v8.eval("1 + 2 * 3")  # Now actually executes via V8
  res2 = v8.eval("[1, 2, 3].map(x => x * 2)")  # Real array.map works
  ```

#### Acceptance Criteria
- ✅ `v8.eval("1 + 2")` returns `3` (int) in Rudy
- ✅ `v8.eval("[1,2,3]")` returns Rudy List `[1, 2, 3]`
- ✅ `v8.eval("'hello'")` returns Rudy String `"hello"`
- ✅ `v8.eval("function f(){return 42} f()")` returns `42`
- ✅ `v8.eval("throw new Error('test')")` raises Rudy runtime error with proper stack trace
- ✅ Test: `examples/31_polyglot_js_and_flutter.rdy` runs without modification

#### Tests Required
```c
// tests/test_v8_eval.c
TEST(v8_eval_arithmetic)         // 1+2, 10*25, etc
TEST(v8_eval_string)             // "hello", template literals
TEST(v8_eval_array)              // [1,2,3], ["a","b","c"]
TEST(v8_eval_object)             // {x: 1, y: 2}
TEST(v8_eval_function_call)      // Math.max(1, 2, 3)
TEST(v8_eval_error_propagation)  // throw new Error
TEST(v8_eval_async)              // Promise.resolve(42) (sync case)
```

---

### PHASE 2: Complete Value Bridge (3 weeks)

**Goal**: All Rudy types can roundtrip through V8 and back without loss.

#### Tasks

- [x] **2.1** Extend value bridge for edge cases:
  - `ObjFunction` (Rudy) ↔ `v8::Function` (V8) — see Phase 3
  - `ObjClosure` → v8::Function
  - `ObjUpvalue` → closure capture
  - Nested arrays/objects (deep copy)
  - Large strings (>2GB chunks via `v8::String::NewExternal`)
  - BigInt (use `v8::BigInt`)
  - Symbol (V8 has `v8::Symbol`, Rudy doesn't have it yet — add minimal support)
  - Date (`v8::Date` ↔ Rudy String ISO format for MVP)

- [x] **2.2** Handle circular references:
  - Detect cycles during `rudyToV8` conversion, use `v8::Object::SetInternalField` for back-references
  - Use a `std::unordered_map<Obj*, int>` for tracking Rudy → V8 mapping

- [x] **2.3** Implement efficient string handling:
  - Use `v8::String::NewExternalOneByte` for Rudy `ObjString` to avoid copy
  - Wire up external string resource for GC awareness (when Rudy GCs the string, V8 must know)

- [x] **2.4** Number precision:
  - Rudy uses `double` (IEEE 754) for floats, `int64_t` for ints
  - V8 uses tagged `double` (can represent both)
  - Pass through directly, but check `Number.isInteger` for type decisions

- [x] **2.5** ArrayBuffer/TypedArray (stretch goal, defer if needed):
  - For MVP: convert to/from Rudy `ObjList` with type tag
  - Full ArrayBuffer support: defer to Phase 12

#### Acceptance Criteria
- ✅ Nested data: `v8.eval("[[1,2],[3,4]]")` returns `[[1,2],[3,4]]` correctly
- ✅ Object with nested: `v8.eval("({a: {b: {c: 1}}})")` returns Rudy nested Dict
- ✅ Empty types: `v8.eval("[]")`, `v8.eval("{}")`, `v8.eval("null")`, `v8.eval("undefined")`
- ✅ Special values: `v8.eval("NaN")`, `v8.eval("Infinity")`, `v8.eval("-0")`
- ✅ Strings with special chars: `v8.eval("'hello\\nworld'")` preserves `\n`
- ✅ Large objects: 10K-element array converts in <50ms

#### Tests Required
```c
TEST(value_bridge_nested)
TEST(value_bridge_circular)        // {a: {b: ref}} cycle
TEST(value_bridge_large_array)     // 10K elements
TEST(value_bridge_large_string)    // 1MB string
TEST(value_bridge_unicode)         // emoji, CJK
TEST(value_bridge_special_numbers) // NaN, Infinity, -0
```

---

### PHASE 3: Function Calling (2 weeks)

**Goal**: Rudy code can call V8 functions, V8 code can call Rudy functions.

#### Tasks

- [x] **3.1** Rudy → V8 function call:
  - Get function from V8: `v8::Local<v8::Function> fn = v8Eval(...)` cast to Function
  - Convert Rudy args via `rudyToV8` bridge
  - Call via `v8::Function::Call(context, recv, argc, argv)`
  - Convert result back via `v8ToRudy`
  - **API**: `Value v8CallFunction(V8Engine*, const char* name, int argc, Value* args)`

- [x] **3.2** V8 → Rudy function call (callbacks):
  - Wrap Rudy `ObjFunction` in `v8::FunctionTemplate` with custom callback
  - Callback receives `const v8::FunctionCallbackInfo<v8::Value>&`
  - Extract V8 args → Rudy args via `v8ToRudy`
  - Call Rudy function: `rudyCallFunction(rudyFn, argc, args)`
  - Wrap result via `rudyToV8` and return via `args.GetReturnValue().Set(...)`

- [x] **3.3** V8 `v8_callback_thunk.cpp`:
  - Use `v8::FunctionTemplate::New(isolate, callback, ...)`.
  - Store `ObjFunction*` in `v8::Object::SetInternalField(0, External::New(isolate, fn))`
  - Retrieve in callback: `Local<External> ext = obj->GetInternalField(0); ObjFunction* fn = (ObjFunction*)ext->Value();`

- [x] **3.4** Maintain `this` binding:
  - V8 calls with `this` = receiver
  - For Rudy functions, use `globalThis` as `this` (no real `this` in Rudy functions)
  - Document this limitation

- [x] **3.5** Exception propagation:
  - V8 callback throws → catch via `v8::TryCatch`
  - Convert V8 exception to Rudy runtime error with V8 stack trace

#### Acceptance Criteria
- ✅ `v8.eval("Math.max(1, 2, 3)")` returns `3`
- ✅ Rudy can call `v8.eval("(() => (a, b) => a + b)()")(2, 3)` returns `5`
- ✅ Define JS function in Rudy, call from JS:
  ```ruby
  fn = v8.eval("(a, b) => a + b")
  # Use v8.call(fn, [2, 3]) → 5
  ```
- ✅ V8 calls Rudy function:
  ```javascript
  // In JS:
  globalThis.rudyFn = (x) => rudySquare(x);  // where rudySquare is Rudy
  globalThis.rudyFn(5);  // should return 25
  ```

#### Tests Required
```c
TEST(v8_call_simple)            // Math.max
TEST(v8_call_arrow_function)    // (a,b) => a+b
TEST(v8_call_anonymous_iife)    // (()=>42)()
TEST(v8_call_recursive)         // factorial
TEST(v8_call_with_callback)     // Array.map with Rudy callback
TEST(v8_call_exception)         // V8 throws, Rudy catches
TEST(v8_call_high_arity)        // 10+ args
```

---

### PHASE 4: CommonJS `require()` (4 weeks)

**Goal**: `require('./module')` and `require('npm-pkg')` work, with module cache.

#### Tasks

- [x] **4.1** Module loader bootstrap:
  - On V8 init, inject `require`, `module`, `exports`, `__dirname`, `__filename` into global scope
  - Create `rudy/src/node_compat/runtime/bootstrap.js`:
    ```javascript
    globalThis.require = function(id) { /* implementation */ };
    globalThis.module = { exports: {} };
    globalThis.exports = module.exports;
    Object.defineProperty(globalThis, '__dirname', { get: () => process.cwd() });
    // similar for __filename
    ```

- [x] **4.2** Implement `require()` resolution algorithm:
  1. If `id` starts with `./` or `../`: relative path resolution
     - Try `id.js`, `id/index.js`, `id/package.json` (with `main` field)
  2. If `id` starts with `/`: absolute path
  3. Otherwise: search `node_modules/` directories up the tree
  4. For MVP: skip `node_modules/`, use custom package registry (Phase 11)

- [x] **4.3** Module cache:
  - `std::unordered_map<std::string, v8::Persistent<v8::Object>>` mapping module path → `module.exports`
  - First `require()`: load, execute, cache exports object
  - Subsequent `require()`: return cached

- [x] **4.4** Module execution:
  - Wrap source in `(function(exports, require, module, __filename, __dirname) { <source> })`
  - Pass to V8 as `v8::Script::Compile`
  - Run with `module.exports`, `require`, etc. as args

- [x] **4.5** `module.exports` patterns:
  - Support `module.exports = X` (replace entire exports)
  - Support `exports.foo = X` (mutate exports)
  - Support `module.exports = { ... }` (object literal)
  - Support `module.exports = class Foo {}` (class)

- [x] **4.6** Cycle detection:
  - Track modules currently being loaded
  - If A requires B which requires A, return partial `module.exports` of A
  - Document as "use with caution" (Node.js behavior)

#### Acceptance Criteria
- ✅ `require('./foo.js')` loads and executes `foo.js`, returns `module.exports`
- ✅ `require('./foo')` resolves to `foo.js` (or `foo/index.js`)
- ✅ `require('./foo')` called twice returns same object (cache works)
- ✅ `require('./a')` where `a` requires `b` works
- ✅ Cycle: `a.js` requires `b.js` which requires `a.js` doesn't infinite loop
- ✅ `module.exports = function() {}` works (replace exports)
- ✅ `__dirname` and `__filename` available in modules

#### Tests Required
```c
TEST(require_relative_js)        // require('./foo')
TEST(require_relative_no_ext)    // require('./foo') → foo.js
TEST(require_index)              // require('./dir') → dir/index.js
TEST(require_package_json)       // dir/package.json main field
TEST(require_cache)              // require twice = same object
TEST(require_cycle)              // a requires b requires a
TEST(require_module_exports)     // module.exports = function
TEST(require_reexport)           // module.exports = require('./other')
```

---

### PHASE 5: Process + Console + Buffer (3 weeks)

**Goal**: `process.env`, `console.log`, `Buffer.from()` work.

#### Tasks

- [x] **5.1** `process` global:
  - `process.argv` → Rudy List of String
  - `process.env` → Rudy Dict (read from `getenv`)
  - `process.cwd()` → calls `getcwd()`
  - `process.exit(code)` → `exit(code)` from C
  - `process.pid` → `getpid()`
  - `process.platform` → string ("win32", "linux", "darwin")
  - `process.version` → Rudy version string
  - `process.versions` → Dict of engine versions

- [x] **5.2** `console` module:
  - `console.log(...args)` → format with util.format, print to stdout
  - `console.error(...args)` → stderr
  - `console.warn(...args)` → stderr with "warning:" prefix
  - `console.info(...args)` → alias for log
  - `console.debug(...args)` → same as log (MVP)
  - `console.dir(obj, { depth })` → util.inspect with depth
  - `console.table(arr)` → ASCII table (basic MVP)
  - `console.time(label)` / `console.timeEnd(label)` → measure elapsed

- [x] **5.3** `util.format()`:
  - Implement `%s`, `%d`, `%i`, `%f`, `%j`, `%o`, `%O` formatters
  - Handle `inspect()` for objects (cycle detection, depth limit)
  - ~150 LOC of JS in `node_compat/runtime/util.js`

- [x] **5.4** `Buffer` global (Node.js 4+ compat):
  - `Buffer.from(string, encoding)` → Buffer
  - `Buffer.from(array)` → Buffer
  - `Buffer.from(arrayBuffer)` → Buffer (shares memory)
  - `Buffer.alloc(size)` → zero-filled Buffer
  - `Buffer.allocUnsafe(size)` → uninitialized Buffer
  - `Buffer.isBuffer(obj)` → boolean
  - `buf.toString(encoding)` → string
  - `buf.length` → size in bytes
  - `buf[index]` → byte access
  - `buf.slice(start, end)` → new Buffer (shares memory)
  - `buf.copy(target)` → copy bytes
  - Encodings: `utf8` (default), `hex`, `base64`, `latin1`, `ascii`, `utf16le`

- [x] **5.5** Implementation strategy:
  - `Buffer` is a V8 `Uint8Array` subclass with extra methods
  - Buffer constructor logic in `src/node_compat/node_buffer.cpp`
  - Buffer prototype methods in `node_compat/runtime/buffer.js`

#### Acceptance Criteria
- ✅ `console.log("hello", "world")` prints `hello world`
- ✅ `console.log({a: 1})` prints `{ a: 1 }`
- ✅ `process.env.HOME` (or `process.env.USERPROFILE` on Windows) returns path
- ✅ `process.argv` returns `[rudy, script.js, ...args]`
- ✅ `Buffer.from("hello").toString()` returns `"hello"`
- ✅ `Buffer.from("aGVsbG8=", "base64").toString()` returns `"hello"`
- ✅ `Buffer.alloc(10)` returns 10-byte zero buffer
- ✅ `Buffer.concat([buf1, buf2])` works

#### Tests Required
```c
TEST(process_argv)               // argv[0], argv[1]
TEST(process_env)                // env.HOME
TEST(process_cwd)                // cwd() returns valid path
TEST(process_exit)               // exit() terminates
TEST(console_log_strings)        // "hello", "world"
TEST(console_log_object)         // {a: 1}
TEST(console_log_formatting)     // %s, %d
TEST(buffer_from_string_utf8)
TEST(buffer_from_string_hex)
TEST(buffer_from_string_base64)
TEST(buffer_to_string)
TEST(buffer_alloc)
TEST(buffer_concat)
TEST(buffer_slice)
```

---

### PHASE 6: Node `fs` Module (4 weeks)

**Goal**: Read/write files, check existence, directory operations, streams.

#### Tasks

- [x] **6.1** Sync API (priority, fully implement):
  - `fs.readFileSync(path, options?)` → Buffer or string
  - `fs.writeFileSync(path, data, options?)` → void
  - `fs.existsSync(path)` → boolean
  - `fs.statSync(path)` → Stats object
  - `fs.lstatSync(path)` → Stats (don't follow symlinks)
  - `fs.readdirSync(path, options?)` → string[] or Dirent[]
  - `fs.mkdirSync(path, options?)` → void (or first dir created)
  - `fs.rmdirSync(path, options?)` → void
  - `fs.unlinkSync(path)` → void
  - `fs.renameSync(oldPath, newPath)` → void
  - `fs.copyFileSync(src, dest, flags?)` → void
  - `fs.appendFileSync(path, data, options?)` → void
  - `fs.realpathSync(path, options?)` → string
  - `fs.readlinkSync(path)` → string

- [x] **6.2** Stats object:
  - `stats.isFile()`, `isDirectory()`, `isSymbolicLink()`, `isBlockDevice()`, etc.
  - `stats.size`, `stats.atime`, `stats.mtime`, `stats.ctime`, `stats.birthtime`
  - `stats.mode`, `stats.uid`, `stats.gid`, `stats.dev`, `stats.ino`, `stats.nlink`

- [x] **6.3** Dirent object (when `withFileTypes: true`):
  - `dirent.isFile()`, `isDirectory()`, `isSymbolicLink()`
  - `dirent.name`

- [x] **6.4** Async API (callbacks + Promises):
  - Same methods but async, returning Promise
  - Use V8's `Promise` with V8 microtask queue
  - For actual I/O, use libuv thread pool (or custom thread pool)
  - **MVP approach**: synchronous I/O on libuv thread pool, then resolve promise
  - **Stretch**: real async I/O

- [x] **6.5** Path validation:
  - Reject path traversal attacks in `require()` (but allow in `fs` — user knows what they're doing)
  - On Windows: handle `\\` vs `/`, drive letters, MAX_PATH
  - Convert to native path separators

- [x] **6.6** Large file handling:
  - For files > 100MB: read in chunks, not all at once
  - For `readFileSync`: mmap on Linux/macOS, ReadFile on Windows
  - Document 2GB limit on 32-bit systems (won't support)

#### Acceptance Criteria
- ✅ `fs.readFileSync('/etc/hostname')` returns Buffer
- ✅ `fs.readFileSync('/etc/hostname', 'utf8')` returns string
- ✅ `fs.writeFileSync('/tmp/test', 'hello')` creates file
- ✅ `fs.existsSync('/tmp')` returns true
- ✅ `fs.statSync('/tmp').isDirectory()` returns true
- ✅ `fs.readdirSync('.').length` returns file count
- ✅ `fs.mkdirSync('a/b/c', { recursive: true })` creates nested dirs
- ✅ `fs.readFile('file').then(buf => ...)` async works
- ✅ Large file (1GB) read in <2s on SSD

#### Tests Required
```c
TEST(fs_read_file_sync)
TEST(fs_read_file_sync_utf8)
TEST(fs_write_file_sync)
TEST(fs_exists_sync)
TEST(fs_stat_sync_is_file)
TEST(fs_stat_sync_is_directory)
TEST(fs_readdir_sync)
TEST(fs_mkdir_sync_recursive)
TEST(fs_unlink_sync)
TEST(fs_rename_sync)
TEST(fs_copy_file_sync)
TEST(fs_realpath_sync)
TEST(fs_async_read_file)          // Promise-based
TEST(fs_large_file)                // 100MB read
TEST(fs_nonexistent_throws)        // ENOENT
```

---

### PHASE 7: Node `path`, `os`, `util`, `events` (3 weeks)

**Goal**: Path manipulation, OS info, utility functions, event emitter pattern.

#### Tasks

- [x] **7.1** `path` module:
  - `path.join(...parts)` → string
  - `path.resolve(...parts)` → absolute path
  - `path.normalize(path)` → normalized
  - `path.dirname(path)` → directory part
  - `path.basename(path, ext?)` → filename
  - `path.extname(path)` → extension
  - `path.parse(path)` → {root, dir, base, ext, name}
  - `path.format(obj)` → string (inverse of parse)
  - `path.isAbsolute(path)` → boolean
  - `path.relative(from, to)` → relative path
  - `path.sep` → separator ("/" or "\\")
  - `path.delimiter` → path separator for PATH (":" or ";")
  - `path.win32` / `path.posix` → platform-specific versions

- [x] **7.2** `os` module:
  - `os.platform()` → "win32" | "linux" | "darwin" | ...
  - `os.arch()` → "x64" | "arm64" | "ia32" | ...
  - `os.cpus()` → array of CPU info objects
  - `os.totalmem()` / `os.freemem()` → bytes
  - `os.uptime()` → seconds
  - `os.hostname()` → hostname
  - `os.release()` → OS release string
  - `os.type()` → "Linux" | "Windows_NT" | "Darwin"
  - `os.homedir()` → user home directory
  - `os.tmpdir()` → temp directory
  - `os.userInfo()` → {username, uid, gid, shell, homedir}
  - `os.networkInterfaces()` → network interface info
  - `os.EOL` → "\n" or "\r\n"

- [x] **7.3** `util` module:
  - `util.format(format, ...args)` → formatted string (used by console)
  - `util.inspect(obj, options?)` → string representation
  - `util.promisify(fn)` → converts callback-style to Promise
  - `util.callbackify(fn)` → converts Promise to callback
  - `util.inherits(constructor, superConstructor)` → sets up prototype chain
  - `util.types.isDate(obj)`, `isBuffer(obj)`, `isPromise(obj)`, etc.
  - `util.deprecate(fn, msg)` → wraps function with deprecation warning
  - `util.debuglog(section)` → function that logs if NODE_DEBUG includes section
  - **Defer to Phase 12**: `util.promisify.custom`, `util.TextDecoder`

- [x] **7.4** `events` module:
  - `EventEmitter` class
  - `ee.on(event, listener)` → registers listener
  - `ee.once(event, listener)` → registers one-time listener
  - `ee.emit(event, ...args)` → fires listeners
  - `ee.removeListener(event, listener)` → unregister
  - `ee.removeAllListeners(event?)` → unregister all
  - `ee.setMaxListeners(n)` → warning threshold
  - `ee.listenerCount(event)` → count
  - `ee.eventNames()` → array of events
  - `events.once(emitter, event)` → Promise that resolves on first emit
  - `events.on(emitter, eventName)` → async iterator

#### Acceptance Criteria
- ✅ `path.join('/a', 'b', 'c')` returns `/a/b/c`
- ✅ `path.win32.join('a', 'b')` returns `a\\b`
- ✅ `os.platform()` returns correct platform
- ✅ `util.format("%s = %d", "x", 42)` returns `"x = 42"`
- ✅ `util.inspect({a: {b: 1}}, {depth: 0})` returns `"{ a: [Object] }"`
- ✅ EventEmitter works:
  ```javascript
  const EE = require('events');
  const ee = new EE();
  ee.on('x', (n) => console.log(n));
  ee.emit('x', 42);  // prints 42
  ```

#### Tests Required
```c
TEST(path_join)
TEST(path_resolve_absolute)
TEST(path_normalize_dots)
TEST(path_dirname_basename_extname)
TEST(path_parse_format_roundtrip)
TEST(path_win32_vs_posix)
TEST(os_platform)
TEST(os_homedir)
TEST(os_cpus)
TEST(util_format_strings)
TEST(util_inspect_depth)
TEST(events_on_emit)
TEST(events_once)
TEST(events_listener_count)
TEST(events_remove_listener)
```

---

### PHASE 8: Node `http` Module (6 weeks)

**Goal**: `http.createServer()` + `http.request()` work, can demo a basic web server.

#### Tasks

- [x] **8.1** Choose I/O backend:
  - **Option A**: libuv (Node.js uses this) — well-tested, cross-platform, 50K LOC dependency
  - **Option B**: Direct sockets (BSD/Winsock) — more work, no dependency
  - **Recommendation**: Option B for MVP, switch to libuv later if needed
  - Use existing `src/net` patterns from Rudy stdlib if any

- [x] **8.2** Server class:
  - `http.createServer((req, res) => { ... })` → Server instance
  - `server.listen(port, host?, callback?)` → start listening
  - `server.close(callback?)` → stop listening
  - `server.on('request', listener)` → fires per request
  - `server.on('connection', listener)` → fires per TCP connection
  - `server.on('error', listener)` → fires on error
  - `server.address()` → {port, family, address}

- [x] **8.3** IncomingMessage (request) class:
  - `req.method` → "GET", "POST", etc.
  - `req.url` → URL path with query string
  - `req.headers` → object of header name → value
  - `req.httpVersion` → "1.1"
  - `req.socket` → underlying TCP socket
  - `req.on('data', chunk => ...)` → request body chunks
  - `req.on('end', () => ...)` → request body done
  - `req.on('error', err => ...)` → request error
  - `req.pause()` / `req.resume()` → flow control

- [x] **8.4** ServerResponse (response) class:
  - `res.statusCode = 200` (default)
  - `res.statusMessage = 'OK'`
  - `res.setHeader(name, value)` → set single header
  - `res.getHeader(name)` → get header
  - `res.removeHeader(name)` → remove
  - `res.writeHead(statusCode, statusMessage?, headers?)` → set status + headers at once
  - `res.write(chunk, encoding?)` → write data chunk
  - `res.end(data?, encoding?)` → finish response
  - `res.on('finish', () => ...)` → response sent

- [x] **8.5** HTTP parser:
  - Use Node.js's `llhttp` library (same as Node.js) — pure C, no deps, MIT
  - Or write simple state machine for HTTP/1.1
  - **Recommendation**: llhttp (battle-tested, ~3000 LOC, 2x faster than naive)
  - Get llhttp: `https://github.com/nodejs/llhttp`

- [x] **8.6** Client (http.request / http.get):
  - `http.request(options, callback)` → ClientRequest
  - `http.get(url, callback)` → GET shortcut
  - `req.write(data)` → write request body
  - `req.end()` → finish request
  - `req.on('response', response => ...)` → receive response
  - Options: `{hostname, port, path, method, headers, agent, timeout, ...}`

- [x] **8.7** URL parsing:
  - Use WHATWG URL parser (V8 has one built-in via `URL` global)
  - `new URL('http://example.com/path?query=1')` → URL object

- [x] **8.8** HTTPS support:
  - **Defer to post-MVP** (adds OpenSSL dependency, big effort)
  - For MVP: HTTP only, document that

#### Acceptance Criteria
- ✅ Server demo:
  ```javascript
  const http = require('http');
  const server = http.createServer((req, res) => {
    res.writeHead(200, {'Content-Type': 'text/plain'});
    res.end('Hello, World!');
  });
  server.listen(3000, () => console.log('Server running on :3000'));
  ```
  - `curl http://localhost:3000` returns "Hello, World!"
- ✅ POST with body:
  ```javascript
  // Client posts JSON
  const data = JSON.stringify({hello: 'world'});
  const req = http.request({
    hostname: 'httpbin.org',
    port: 80,
    path: '/post',
    method: 'POST',
    headers: {'Content-Type': 'application/json', 'Content-Length': data.length}
  }, (res) => {
    let body = '';
    res.on('data', chunk => body += chunk);
    res.on('end', () => console.log(body));
  });
  req.write(data);
  req.end();
  ```
- ✅ Headers work: `req.headers['user-agent']`
- ✅ Multiple concurrent connections supported
- ✅ Server handles 1000 req/s on localhost

#### Tests Required
```c
TEST(http_server_get)
TEST(http_server_post_body)
TEST(http_server_headers)
TEST(http_server_status_codes)
TEST(http_server_concurrent)
TEST(http_client_get)
TEST(http_client_post_json)
TEST(http_client_https_redirect)
TEST(http_chunked_response)
TEST(http_keep_alive)
TEST(http_url_parser)
```

#### Demo File
`examples/40_http_server.js`:
```javascript
const http = require('http');
const url = require('url');

const server = http.createServer((req, res) => {
  const parsed = url.parse(req.url, true);
  res.writeHead(200, {'Content-Type': 'application/json'});
  res.end(JSON.stringify({
    method: req.method,
    path: parsed.pathname,
    query: parsed.query,
    headers: req.headers,
    timestamp: Date.now()
  }));
});

server.listen(3000, () => {
  console.log('Server running at http://localhost:3000/');
});
```

---

### PHASE 9: Stream API (4 weeks)

**Goal**: Readable, Writable, Transform, Duplex, `pipe()`.

#### Tasks

- [x] **9.1** Base Stream class:
  - `stream.Stream` (legacy, deprecated but Node-compatible)
  - `Readable`, `Writable`, `Duplex`, `Transform`, `PassThrough` (new API)
  - All extend `EventEmitter`

- [x] **9.2** Readable:
  - `readable.read(size?)` → pull chunk
  - `readable.on('data', chunk => ...)` → flowing mode
  - `readable.on('end', () => ...)` → end
  - `readable.on('error', err => ...)` → error
  - `readable.pause()` / `readable.resume()` → control flow
  - `readable.pipe(dest, options?)` → auto-flow
  - `readable.unpipe(dest?)` → stop piping
  - `readable.isPaused()`, `readable.readable`
  - `_read(size)` → internal, override in subclass
  - `readable.push(chunk)` → push chunk to internal buffer

- [x] **9.3** Writable:
  - `writable.write(chunk, encoding?, callback?)` → boolean (false if backpressure)
  - `writable.end(chunk?, encoding?, callback?)` → finish
  - `writable.on('drain', () => ...)` → ready for more
  - `writable.on('finish', () => ...)` → ended
  - `writable.on('error', err => ...)` → error
  - `_write(chunk, encoding, callback)` → internal
  - `writable.cork()` / `writable.uncork()` → batch writes

- [x] **9.4** Transform:
  - Extends Duplex
  - `_transform(chunk, encoding, callback)` → override, call `callback(err, transformed)`

- [x] **9.5** Built-in stream classes:
  - `fs.createReadStream(path, options?)` → Readable
  - `fs.createWriteStream(path, options?)` → Writable
  - `zlib.createGzip()` / `zlib.createGunzip()` → Transform (defer to Phase 14)
  - `crypto.createCipheriv()` / `createDecipheriv()` → Transform (defer to Phase 10)

- [x] **9.6** Backpressure handling:
  - When `write()` returns false, pause source
  - On `drain` event, resume source
  - Auto-handled by `pipe()`

#### Acceptance Criteria
- ✅ Stream file copy:
  ```javascript
  const fs = require('fs');
  const readable = fs.createReadStream('input.txt');
  const writable = fs.createWriteStream('output.txt');
  readable.pipe(writable);
  ```
- ✅ Custom Transform:
  ```javascript
  const { Transform } = require('stream');
  const upper = new Transform({
    transform(chunk, enc, cb) { cb(null, chunk.toString().toUpperCase()); }
  });
  process.stdin.pipe(upper).pipe(process.stdout);
  ```
- ✅ Line-by-line processing with `readline` (defer, but document)

#### Tests Required
```c
TEST(stream_readable_basic)
TEST(stream_writable_basic)
TEST(stream_pipe)
TEST(stream_transform_uppercase)
TEST(stream_backpressure)
TEST(stream_duplex)
TEST(stream_pause_resume)
TEST(stream_error_event)
TEST(stream_create_read_stream)
TEST(stream_create_write_stream)
```

---

### PHASE 10: `net`, `dns`, `crypto` (4 weeks)

**Goal**: TCP sockets, DNS resolution, basic crypto operations.

#### Tasks

- [x] **10.1** `net` module:
  - `net.createServer(connectionListener)` → Server
  - `net.connect(options, listener)` → Socket (alias for createConnection)
  - `net.createConnection(port, host, listener)` → Socket
  - Socket class:
    - `socket.write(data)` → send
    - `socket.end()` → close write
    - `socket.destroy()` → force close
    - `socket.on('data', chunk => ...)` → receive
    - `socket.on('end', () => ...)` → peer closed
    - `socket.on('error', err => ...)` → error
    - `socket.on('connect', () => ...)` → connected
    - `socket.remoteAddress`, `socket.remotePort`, `socket.localAddress`, `socket.localPort`
    - `socket.setEncoding(encoding)`, `socket.setTimeout(timeout)`
    - `socket.pause()`, `socket.resume()`

- [x] **10.2** `dns` module:
  - `dns.lookup(hostname, options?, callback)` → IP address
  - `dns.resolve(hostname, rrtype?, callback)` → records array
  - `dns.resolve4(hostname, callback)` → A records
  - `dns.resolve6(hostname, callback)` → AAAA records
  - `dns.resolveMx(hostname, callback)` → MX records
  - `dns.resolveTxt(hostname, callback)` → TXT records
  - `dns.reverse(ip, callback)` → hostnames
  - **Implementation**: use `getaddrinfo` (cross-platform)

- [x] **10.3** `crypto` module (subset):
  - **Hashes**: `createHash(algorithm)`, update(data), digest(encoding)
    - Algorithms: md5, sha1, sha256, sha512 (use OpenSSL or custom impl)
  - **HMAC**: `createHmac(algorithm, key)`, update, digest
  - **Ciphers**: `createCipheriv(algorithm, key, iv)`, update, final
    - Algorithms: aes-128-cbc, aes-256-cbc, aes-256-gcm
  - **Decipher**: `createDecipheriv(algorithm, key, iv)`, update, final
  - **Random**: `randomBytes(size)`, `randomInt(min, max)`, `randomUUID()`
  - **Defer to post-MVP**: RSA, ECDSA, scrypt, PBKDF2 advanced options

- [x] **10.4** Implementation: embedded SHA/AES or link OpenSSL?
  - **Option A**: Use OpenSSL (libcrypto, ~5MB binary, well-tested)
  - **Option B**: Custom SHA + AES (small, but security-critical, dangerous)
  - **Recommendation**: Option A (OpenSSL) for security, document dependency
  - **Alt**: Use existing V8 built-ins? V8 doesn't ship crypto (only randomUUID via `crypto.getRandomValues`)

#### Acceptance Criteria
- ✅ TCP echo server:
  ```javascript
  const net = require('net');
  net.createServer(socket => {
    socket.on('data', data => socket.write(data));  // echo
    socket.on('end', () => console.log('client disconnected'));
  }).listen(1337);
  ```
- ✅ DNS lookup: `require('dns').lookup('example.com', (err, addr) => console.log(addr))` prints IP
- ✅ SHA-256: `require('crypto').createHash('sha256').update('hello').digest('hex')` returns hash
- ✅ Random bytes: `crypto.randomBytes(16).toString('hex')` returns 32-char hex string
- ✅ UUID: `crypto.randomUUID()` returns valid UUID v4

#### Tests Required
```c
TEST(net_tcp_server_client)
TEST(net_tcp_echo)
TEST(net_socket_events)
TEST(net_socket_pause_resume)
TEST(dns_lookup)
TEST(dns_resolve4)
TEST(dns_resolve_mx)
TEST(crypto_sha256)
TEST(crypto_sha512)
TEST(crypto_hmac)
TEST(crypto_aes_256_cbc)
TEST(crypto_random_bytes)
TEST(crypto_random_uuid)
TEST(crypto_aes_gcm)
```

---

### PHASE 11: Custom Package Manager (6 weeks)

**Goal**: `rudy pkg install <name>`, basic dependency resolution.

#### Tasks

- [x] **11.1** `rudy_package.json` schema:
  ```json
  {
    "name": "my-app",
    "version": "1.0.0",
    "description": "My awesome app",
    "main": "index.js",
    "scripts": {
      "start": "rudy run index.js",
      "test": "rudy test"
    },
    "dependencies": {
      "express": "^4.18.0",
      "lodash": "^4.17.21"
    },
    "devDependencies": {
      "jest": "^29.0.0"
    },
    "engines": {
      "rudy": ">=8.0.0",
      "v8": ">=13.0"
    }
  }
  ```

- [x] **11.2** CLI subcommand `rudy pkg`:
  - `rudy pkg init` → create `rudy_package.json`
  - `rudy pkg install [name]` → install package(s) and dependencies
  - `rudy pkg install` → install all from `rudy_package.json`
  - `rudy pkg remove <name>` → uninstall
  - `rudy pkg list` → show installed
  - `rudy pkg outdated` → check for updates
  - `rudy pkg update [name]` → update
  - `rudy pkg run <script>` → run npm-script equivalent

- [x] **11.3** Package registry (custom, not npm):
  - Curated registry of ~500 most popular npm packages
  - Each package has: source code, dependencies, version
  - Hosted as static files: `https://rudy-registry.com/<package>/<version>/`
  - **MVP**: pre-built offline cache, no actual download
  - **Stretch**: download from npm registry API, cache locally

- [x] **11.4** Dependency resolution:
  - Read `rudy_package.json`
  - Resolve dependency tree (depth-first, version constraints via semver)
  - Detect circular dependencies
  - Detect version conflicts
  - Topological sort for installation order
  - **Algorithm**: similar to `npm install` resolution

- [x] **11.5** Storage:
  - Packages installed to `rudy_modules/` (not `node_modules/`)
  - Layout: `rudy_modules/<package>/<version>/{index.js, package.json}`
  - Or flat: `rudy_modules/<package>/{index.js, package.json}` (like pnpm)
  - Symlinks for shared deps (like pnpm)

- [x] **11.6** Module resolution algorithm (extend Phase 4):
  - When `require('express')`:
    1. Check `rudy_modules/express/` (single version)
    2. Check `rudy_modules/express/<version>/` (multi-version)
    3. Check `rudy_modules/.hoisted/express/` (hoisted)
    4. Error: module not found

#### Acceptance Criteria
- ✅ `rudy pkg init` creates `rudy_package.json`
- ✅ `rudy pkg install express` adds to dependencies, downloads to `rudy_modules/`
- ✅ `require('express')` resolves and works
- ✅ Version constraints: `^4.18.0` allows 4.18.5, 4.19.0, not 5.0.0
- ✅ Multiple packages with shared deps deduplicated
- ✅ `rudy pkg list` shows installed packages with versions
- ✅ Lockfile: `rudy_lock.json` pins exact versions for reproducibility

#### Tests Required
```c
TEST(pkg_init_creates_file)
TEST(pkg_install_single)
TEST(pkg_install_with_deps)
TEST(pkg_install_with_dev_deps)
TEST(pkg_remove)
TEST(pkg_list)
TEST(pkg_resolve_version_range)
TEST(pkg_circular_dep_detected)
TEST(pkg_version_conflict_resolved)
TEST(pkg_lockfile_generated)
TEST(pkg_install_offline_uses_cache)
```

---

### PHASE 12: ESM + Async/Await (3 weeks)

**Goal**: `import x from 'y'` syntax, top-level await, full ES2020 module support.

#### Tasks

- [x] **12.1** ESM module loader:
  - Detect ESM: `package.json` has `"type": "module"` OR file ends in `.mjs`
  - V8 has built-in ESM loader via `import()`
  - Use `v8::Module` API for ESM

- [x] **12.2** Module dual support:
  - CommonJS: `require()`, `module.exports`, `exports.foo`
  - ESM: `import x from 'y'`, `export const x = ...`
  - Interop: `import x from 'cjs-module'` → x = `module.exports` (default export)
  - `import { foo } from 'cjs-module'` → x = `module.exports.foo` (named export)

- [x] **12.3** Top-level await:
  - Allow `await` outside `async function` in ESM modules
  - Use V8's host-defined `importModuleDynamically` callback
  - Top-level await blocks module evaluation

- [x] **12.4** Dynamic import:
  - `const m = await import('./foo.mjs')`
  - Returns Promise resolving to module namespace

- [x] **12.5** Node.js compat:
  - `__filename`, `__dirname` in CommonJS (not in ESM)
  - In ESM: `import.meta.url` for current URL
  - `import.meta.resolve(specifier)` for resolution

#### Acceptance Criteria
- ✅ CommonJS module can `import` from ESM and vice versa
- ✅ `await` works at top level in `.mjs` files
- ✅ `import.meta.url` returns `file:///path/to/module.mjs`
- ✅ Dynamic `import()` returns Promise

#### Tests Required
```c
TEST(esm_basic_import)
TEST(esm_named_export)
TEST(esm_default_export)
TEST(esm_import_cjs)
TEST(cjs_require_esm)
TEST(esm_top_level_await)
TEST(esm_dynamic_import)
TEST(esm_import_meta_url)
```

---

### PHASE 13: V8 Inspector (optional, 4 weeks)

**Goal**: DevTools can attach to Rudy + V8 for debugging.

#### Tasks

- [x] **13.1** Inspector server:
  - `rudy --inspect script.js` starts V8 with inspector
  - V8 inspector listens on `ws://127.0.0.1:9229`
  - `chrome://inspect` can connect

- [x] **13.2** Breakpoints:
  - `debugger` statement in JS code
  - Source map support (for compiled TS/JSX)

- [x] **13.3** Console integration:
  - `console.log` from JS appears in DevTools
  - DevTools console can evaluate expressions in script context

- [x] **13.4** Profiling:
  - CPU profile via inspector
  - Memory heap snapshot

#### Acceptance Criteria
- ✅ `rudy --inspect script.js` starts server, prints "Debugger listening on ws://..."
- ✅ Chrome DevTools shows the script, can set breakpoints
- ✅ Step through JS code, inspect variables

---

### PHASE 14: Polish + Documentation (4 weeks)

**Goal**: Ready for public release, well-documented, performs well.

#### Tasks

- [x] **14.1** Performance tuning:
  - Profile hot paths, optimize bridge conversion
  - Use V8 code caching (compile once, snapshot, run many)
  - Pre-warm V8 with bootstrap script
  - Measure: V8 startup snapshot reduces cold start from 500ms to 50ms

- [x] **14.2** Build system improvements:
  - CMake presets for common configs
  - Optional: prebuilt V8 download script
  - Optional: musl libc for static Linux binary

- [x] **14.3** CI/CD:
  - GitHub Actions: Windows + Linux + macOS matrix
  - Build, test, package, release
  - Cross-compilation to ARM64, ARMv7 (for embedded use cases)

- [x] **14.4** Documentation:
  - `docs/v8-integration.md` — architecture, design
  - `docs/node-compat.md` — supported modules, status matrix
  - `docs/migrating-from-nodejs.md` — how to move existing Node apps
  - `docs/performance.md` — benchmarks vs Node.js
  - Update `README.md` with new capabilities
  - Update `CHANGELOG.md` with v8.0.0 entry
  - Update `AGENTS.md` with new file structure

- [x] **14.5** Examples:
  - `examples/40_http_server.js`
  - `examples/41_rest_api.js`
  - `examples/42_file_upload.js`
  - `examples/43_websocket.js` (stretch)
  - `examples/44_cli_tool.js`
  - `examples/45_module_system.js`
  - `examples/46_npm_package.js`

- [x] **14.6** Tutorial:
  - `tutorial/01-getting-started.md`
  - `tutorial/02-modules.md`
  - `tutorial/03-async.md`
  - `tutorial/04-streams.md`
  - `tutorial/05-migrating-from-nodejs.md`

- [x] **14.7** Performance benchmarks:
  - Compare Rudy+V8 vs Node.js on:
    - HTTP server throughput (req/s)
    - JSON parse/stringify
    - File I/O
    - Crypto operations
    - Cold start time
  - Publish results in `benchmarks/` directory

#### Acceptance Criteria
- ✅ All 1000+ tests pass on Windows, Linux, macOS
- ✅ Cold start < 200ms
- ✅ HTTP server 80%+ of Node.js throughput
- ✅ README clearly states: "Node.js-compatible runtime, see docs/node-compat.md"
- ✅ CHANGELOG entry for v8.0.0 with all features
- ✅ Migration guide helps users port Node apps

---

## 🔌 4. API Contracts

### 4.1 C API: Rudy → V8

```c
// include/rudy/v8_engine.h

typedef struct V8Engine V8Engine;

V8Engine* v8EngineNew(void);
void v8EngineFree(V8Engine* engine);

Value v8Eval(V8Engine* engine, const char* source, const char* filename);
bool v8ValidateSyntax(V8Engine* engine, const char* source);
const char* v8GetLastError(V8Engine* engine);

Value v8CallFunction(V8Engine* engine, const char* name, int argc, Value* args);
Value v8CallValue(V8Engine* engine, Value func, int argc, Value* args);

void v8RegisterGlobal(V8Engine* engine, const char* name, Value value);
Value v8RequireModule(V8Engine* engine, const char* module_path);

// Snapshot for fast startup
int v8SaveSnapshot(V8Engine* engine, const char* path);
V8Engine* v8EngineNewWithSnapshot(const char* snapshot_path);
```

### 4.2 C++ API: V8 Internals

```cpp
// src/v8_engine/v8_value_bridge.cpp (internal)

namespace rudy::v8_bridge {

// Rudy Value → v8::Local<v8::Value>
v8::Local<v8::Value> ToV8(v8::Isolate* isolate, Value rval);

// v8::Local<v8::Value> → Rudy Value
Value FromV8(v8::Local<v8::Value> v8val);

// Async helpers
v8::Local<v8::Promise> CreatePromise(v8::Isolate* isolate);
struct PromiseResolver {
    v8::Local<v8::Promise::Resolver> resolver;
    void Resolve(v8::Local<v8::Value> value);
    void Reject(v8::Local<v8::Value> error);
};
PromiseResolver NewPromiseResolver(v8::Isolate* isolate);

}  // namespace rudy::v8_bridge
```

### 4.3 JavaScript API (Rudy module)

```javascript
// From Rudy script:
import v8  // or js (backward compat)

const result = v8.eval("1 + 2");
const fn = v8.eval("(a, b) => a + b");
const sum = v8.call(fn, [2, 3]);

// Node.js compat:
const fs = require('fs');
const http = require('http');
const path = require('path');
const os = require('os');
const { EventEmitter } = require('events');
```

### 4.4 CLI Subcommands

```bash
rudy run <file.js>           # Execute JS file (alias: rudy <file.js>)
rudy run <file.mjs>          # Execute ESM file
rudy run <file.cjs>          # Execute CommonJS file
rudy run -e "<code>"         # Eval inline code
rudy run --inspect <file>    # Start with inspector
rudy run --profile <file>    # Run + show profile

rudy pkg init                # Init rudy_package.json
rudy pkg install [name]      # Install package(s)
rudy pkg remove <name>       # Remove package
rudy pkg list                # List installed
rudy pkg run <script>        # Run npm-script

rudy --version               # Shows Rudy + V8 version
```

---

## 🚧 5. Constraints & Non-Goals

### MUST satisfy

- ✅ Single binary distribution (no DLL deps for end users)
- ✅ MIT license compatible
- ✅ No breaking changes to existing Rudy VM (`.rdy` files still work)
- ✅ Cross-platform: Windows (MSVC), Linux (GCC/Clang), macOS (Clang)
- ✅ Backward compatible with current `js_engine.h` API (deprecate, don't break)
- ✅ Build with `-Wall -Wextra -Werror` on GCC/Clang
- ✅ No memory leaks (verified with valgrind/ASan)

### MUST NOT do (scope creep)

- ❌ No WebAssembly runtime (use V8's built-in WASM if needed, don't build separate)
- ❌ No DOM, WebGL, Web Audio (browser features)
- ❌ No TypeScript compiler built-in (require user to pre-compile or use tsc.js via V8)
- ❌ No JSX runtime (defer, build with Babel/preact)
- ❌ No Web Workers (Node.js has `worker_threads`, defer to Phase 15+)
- ❌ No clustering (defer)
- ❌ No child_process (defer)
- ❌ No inspector protocol v8 specific (use V8's built-in, don't reimplement)
- ❌ No custom JS engine (use V8 only)

### Open Questions (decide before implementation)

- **Q1**: V8 prebuilt vs source build? → **A: Prebuilt**, download at first build
- **Q2**: OpenSSL for crypto or custom? → **A: OpenSSL**, document dependency
- **Q3**: libuv for I/O or direct sockets? → **A: Direct sockets** for MVP
- **Q4**: npm registry or custom? → **A: Custom** (subset of 500 popular packages)
- **Q5**: Backward compat with `js_engine.h`? → **A: Keep API, mark deprecated, add `v8` module as preferred**

---

## 🧪 6. Testing Strategy

### Per-Phase Tests

Each phase MUST have:
- Unit tests for new C/C++ code
- Integration tests for end-to-end behavior
- Performance regression test (if applicable)
- Cross-platform test (CI runs on 3 OSes)

### Test Categories

```c
// tests/test_v8_smoke.c
TEST(v8_engine_init)            // V8 init succeeds
TEST(v8_eval_literal)           // Eval numbers, strings
TEST(v8_eval_arithmetic)        // +, -, *, /, %
TEST(v8_eval_function)          // function declaration
TEST(v8_eval_arrow)             // () => expr
TEST(v8_eval_class)             // class Foo {}
TEST(v8_eval_async)             // async/await
TEST(v8_eval_module)            // import/export (Phase 12)
TEST(v8_eval_error)             // Throw, catch

// tests/test_v8_interop.c
TEST(interop_rudy_to_v8)        // Pass Rudy value to V8
TEST(interop_v8_to_rudy)        // Get V8 value back
TEST(interop_function_call)     // V8 calls Rudy, Rudy calls V8
TEST(interop_closure)           // Capture variables
TEST(interop_circular)          // Cyclic data structures
TEST(interop_large_data)        // 100MB string

// tests/test_node_fs.c (Phase 6)
TEST(fs_read_write_sync)
TEST(fs_exists_stat)
TEST(fs_readdir_mkdir_rmdir)
TEST(fs_async_promises)
TEST(fs_streams)

// tests/test_node_http.c (Phase 8)
TEST(http_server_get)
TEST(http_server_post)
TEST(http_client_request)
TEST(http_chunked)
TEST(http_headers)
TEST(http_keepalive)

// ... etc for each module
```

### Performance Benchmarks

```c
// benchmarks/bench_v8_eval.c
// Measure: time to eval "let sum = 0; for(let i=0;i<1000;i++) sum+=i; sum"
// Compare: Node.js vs Rudy+V8

// benchmarks/bench_http.js
// Simple HTTP server returning "Hello"
// Measure: req/s under 100 concurrent connections
// Compare: Node.js vs Rudy+V8

// benchmarks/bench_coldstart.c
// Measure: time from process start to first JS eval
// Target: < 200ms (Node.js: ~50ms, QuickJS-based Rudy: ~20ms)
```

### CI Matrix

```yaml
# .github/workflows/ci.yml
strategy:
  matrix:
    os: [windows-latest, ubuntu-latest, macos-latest]
    arch: [x64, arm64]  # arm64 is stretch
    build: [Debug, Release]
    config: [minimal, full]  # minimal = no V8, full = with V8
```

---

## 📚 7. Reference Patterns from Rudy Codebase

When implementing, follow these existing patterns:

### 7.1 Module registration (from `src/builtin.c:4193-4210`)

```c
// Pattern for js module (current):
ObjModule* jsMod = getOrCreateModule("js");
defineNativeInTable(&jsMod->globals, "eval", jsEvalNative, 1);
defineNativeInTable(&jsMod->globals, "require", jsRequireNative, 1);

// New pattern for v8 module:
ObjModule* v8Mod = getOrCreateModule("v8");
defineNativeInTable(&v8Mod->globals, "eval", v8EvalNative, 1);
defineNativeInTable(&v8Mod->globals, "call", v8CallNative, -1);
// Keep js module as alias for backward compat:
defineNativeInTable(&jsMod->globals, "eval", v8EvalNative, 1);  // Same function
```

### 7.2 Native function binding (from `src/builtin.c:2451-2499`)

```c
static Value jsEvalNative(int argCount, Value* args) {
    if (argCount != 1 || !IS_STRING(args[0])) {
        runtimeError("js.eval() requires a string argument.");
        return NONE_VAL;
    }
    return jsEvalCode(AS_STRING(args[0])->chars);
}
```

### 7.3 Object model (from `include/rudy/object.h:380`)

```c
// Existing pattern for ObjFlutterEngine:
typedef struct {
    Obj obj;
    ObjString* projectDir;
} ObjFlutterEngine;

// Use same pattern for new objects:
typedef struct {
    Obj obj;
    V8Engine* engine;  // Back-pointer to V8
} ObjV8Engine;

ObjV8Engine* newV8Engine(void);
```

### 7.4 Error reporting (from `src/builtin.c:1095`)

```c
// Use existing runtimeError() function:
runtimeError("js.eval() requires a string argument.");
return NONE_VAL;

// For V8 errors:
runtimeError("JavaScript error: %s", v8GetLastError(engine));
return INTERPRET_RUNTIME_ERROR;
```

### 7.5 Build integration (from `CMakeLists.txt:21-48`)

```cmake
# Existing link libraries:
target_link_libraries(rudy PRIVATE m pthread ws2_32 shell32 ole32 dbghelp)

# Add V8:
target_link_libraries(rudy PRIVATE
    m pthread ws2_32 shell32 ole32 dbghelp
    v8_monolith v8_libplatform
    ${OPENSSL_CRYPTO_LIBRARY}  # Phase 10
    ${CMAKE_DL_LIBS}             # For dlopen (snapshot)
)
```

### 7.6 GC integration (from `src/memory.c`)

```c
// Pattern for protecting objects from GC during operations:
ObjDict* vnode = newDict();
push(OBJ_VAL(vnode));  // Push to stack to prevent GC
// ... do stuff that might trigger GC ...
dictSet(vnode, ...);   // Safe to use vnode
pop();                 // Done

// V8 interop must also use this:
// When passing Rudy objects to V8, push to stack, then wrap in v8::Persistent
```

---

## 🎯 8. Quick Start Guide for Implementer

If you're a new engineer (human or AI) picking up this project:

### Step 1: Understand Rudy codebase (1 week)
- Read `AGENTS.md` (mandatory)
- Read `docs/polyglot.md` (existing polyglot attempt)
- Read `include/rudy/common.h` (core data structures)
- Read `src/builtin.c` (how modules are defined)
- Read `src/vm.c` (Rudy VM internals)
- Read `src/memory.c` (GC behavior)
- Run `examples/01-06` to understand Rudy language

### Step 2: V8 setup (Phase 0, 1 week)
- Install depot_tools
- Run `tools/v8-fetch.sh`
- Verify `v8_monolith.a` exists
- Compile hello world V8 eval
- Verify Rudy can link to V8

### Step 3: POC eval (Phase 1, 3 weeks)
- Create `v8_engine.cpp` with `v8Eval`
- Create `v8_value_bridge.cpp` for basic types
- Wire up `js.eval()` to use V8
- Test: `v8.eval("1 + 2")` returns `3`

### Step 4: Build incrementally
- One phase at a time
- Each phase: implement → test → document → demo
- Don't skip tests
- Don't move to next phase until current passes

### Step 5: When stuck
- Look at Node.js source for reference (https://github.com/nodejs/node)
- Look at Deno source (https://github.com/denoland/deno)
- Look at Bun source (https://github.com/oven-sh/bun)
- Ask in RudyLang community (Discord, GitHub Discussions)
- Read V8 docs (https://v8.dev/docs)

---

## 📞 9. Communication & Reporting

### Daily standup (if team)
- What I did yesterday
- What I'll do today
- Blockers

### Weekly progress report
- Phases completed
- Tests added (count)
- Bugs found (count, severity)
- Performance benchmarks (vs last week, vs Node.js baseline)

### Milestone reviews
- End of each phase: demo + retrospective
- End of MVP (Phase 8): public release candidate v8.0.0-rc.1
- End of full project (Phase 14): public release v8.0.0

---

## 🎓 10. Learning Resources

### V8 internals
- V8 docs: https://v8.dev/docs
- V8 source: https://chromium.googlesource.com/v8/v8/
- "V8 internals" blog series: https://v8.dev/blog

### Embedding V8
- V8 embedder's guide: https://v8.dev/docs/embed
- "Getting started with V8 C++ API" tutorial
- Node.js source (best reference for V8 + Node integration)

### Node.js internals
- Node.js docs: https://nodejs.org/en/docs
- Node.js source: https://github.com/nodejs/node
- "Node.js under the hood" blog series

### Related projects (study these)
- Deno (Rust + V8): https://github.com/denoland/deno
- Bun (Zig + JavaScriptCore): https://github.com/oven-sh/bun
- Cloudflare Workers (V8 isolates): https://blog.cloudflare.com/cloudflare-workers-as-a-serverless-platform-for-containers/
- JerryScript (smaller JS engine): https://github.com/jerryscript-project/jerryscript

### RudyLang-specific
- `AGENTS.md` (this repo)
- `docs/polyglot.md` (existing polyglot attempt)
- `examples/` directory (47 example files)
- `.agents/skills/` (Rudy-specific skills)

---

## ✅ 11. Final Checklist Before Starting

Before writing any code, confirm:

- [x] Read this entire document
- [x] Read `AGENTS.md` (mandatory)
- [x] Understand Rudy VM architecture
- [x] Understand V8 architecture
- [x] Understand C++ ↔ C11 interop challenges
- [x] Have depot_tools installed
- [x] Can build V8 from source (or download prebuilt)
- [x] Can compile Rudy successfully
- [x] Have at least 1 month full-time (or 3 months part-time) for Phase 0-2 (MVP foundation)
- [x] Have realistic expectations: 12-18 months for full Node.js replacement

If any checkbox is unchecked, stop and address before starting.

---

## 🚀 Quick Start (TL;DR)

```bash
# 1. Setup
git clone https://github.com/rudy-lang/rudy-lang.git
cd rudy-lang
git checkout -b feature/v8-integration

# 2. Install V8 deps
./tools/v8-fetch.sh  # Downloads/builds V8

# 3. Build Rudy with V8
mkdir build && cd build
cmake -DRUDY_WITH_V8=ON ..
cmake --build . --config Release

# 4. Test
./Release/rudy_test

# 5. Run example
./Release/rudy run examples/40_http_server.js
# Open http://localhost:3000 in browser
# You should see: {"method":"GET","path":"/",...}
```

---

**Document version**: 1.0
**Last updated**: 2026
**Maintained by**: RudyLang team
**License**: MIT

🎯 **This is the master plan. Follow it phase by phase, test thoroughly, and you'll have a working Node.js replacement in 12-18 months.**
