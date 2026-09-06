---
name: rudy-internals
description: Rudy (RudyLang) compiler, VM, and runtime internals reference - source layout (include/rudy/, src/), build system (CMake, MSVC + GCC, RUDY_BUILD_BENCH), Token system (TOKEN_* enum, lexer, emitComments flag), Pratt parser, ParseRule table, Value tagged union, Obj object hierarchy (String/List/Dict/Function/Closure/Upvalue/Class/Instance/Thread/Actor/Task/Tensor), bytecode Chunk + 64-opcode set + super-instructions, generational GC (Gen 0/1, write barriers, remembered sets), VM call frame stack + IP register + dispatch loop, table-based string interning, JIT memory page, GPU compute dispatch, builtin dispatch. Use when contributing to the compiler/VM/GC, debugging a segfault, designing a new builtin, or understanding the bytecode semantics. Do NOT use for: writing Rudy code (use rudy-syntax-fundamentals), async/threading/actor semantics (use rudy-concurrency), performance tuning of Rudy code (use rudy-perf-engineering), or stdlib API (use rudy-stdlib).
---

# Rudy Internals

Reference for the **Rudy (RudyLang v7.7.0)** compiler, virtual machine,
garbage collector, and object system. This skill is for contributors
working on the C source. For writing Rudy code, see
`rudy-syntax-fundamentals`. For module APIs, see `rudy-stdlib`.

## 1. Source layout

```
rudy-lang/
├── include/rudy/         # public C headers (the SDK)
│   ├── common.h          # RUDY_VERSION, stdlib includes, common typedefs
│   ├── token.h           # TokenType enum, Token struct
│   ├── value.h           # Value tagged union
│   ├── object.h          # ObjType enum, Obj hierarchy
│   ├── chunk.h           # Chunk (bytecode stream + constant pool)
│   ├── opcode.h          # OP_* enum (64 opcodes incl. super-instructions)
│   ├── table.h           # Hash table (globals, string interning)
│   ├── lexer.h           # initLexer, initLexerForFormat, Lexer struct
│   ├── compiler.h        # compile(), CompileRule
│   ├── memory.h          # reallocate(), GC stats
│   ├── vm.h              # VM struct, CallFrame, run()
│   ├── builtin.h         # registerBuiltins()
│   ├── format.h          # rudyFormat()
│   ├── jit.h             # compileLoop()
│   ├── gpu.h             # gpuDispatch()
│   ├── simd_vector.h     # 256-bit AVX2 hardware SIMD vector kernels
│   ├── torch_ops.h       # PyTorch tensor slicing, chunking, and statistics
│   └── model_asm.h       # Neural assembly (.rasm) AOT container & runner
├── src/                  # implementation
│   ├── main.c            # CLI dispatch (run, build, transpile, format, pkg, --debug, --profile)
│   ├── lexer.c           # tokenizer w/ indent stack
│   ├── compiler.c        # Pratt parser + codegen
│   ├── chunk.c           # bytecode buffer growth
│   ├── value.c           # Value helpers
│   ├── object.c          # Obj allocation + dunder
│   ├── table.c           # hash table
│   ├── memory.c          # GC mark/sweep + generational
│   ├── vm.c              # dispatch loop + call frames
│   ├── builtin.c         # ~all built-in functions
│   ├── format.c          # auto-formatter
│   ├── repl.c            # interactive shell
│   ├── jit.c             # machine-code emit into RWX page
│   ├── gpu.c             # GPU device probe + dispatch
│   ├── simd_vector.c     # AVX2 FMA, reductions, statistics, and activations
│   ├── torch_ops.c       # torch.split, torch.chunk, torch.var, torch.std, torch.cumsum
│   ├── model_asm.c       # Neural assembly parser and inference engine
│   └── model_asm_train.c # In-place SGD neural assembly backpropagation
├── tests/
│   ├── test_runner.c     # 200 test suites + format cases
│   └── platform/         # cross-platform regression (threads, sockets)
├── examples/             # 96+ demo programs and neural pipelines
├── docs/                 # docs/format.md, docs/spec.md, ...
├── CMakeLists.txt        # build entry
└── .agents/skills/       # this and 5 other rudy-* skills
```

**Header rule**: `include/rudy/` is the public SDK. Anything in `src/`
that needs to be called from another `src/` file uses an internal
header (there are no `src/internal/` headers today; convention is
"private functions are `static` in the .c file that defines them").

## 2. Build system

```powershell
# configure
cmake -B build

# build Release
cmake --build build --config Release

# build with benchmarks
cmake -B build -DRUDY_BUILD_BENCH=ON

# build with sanitizers (POSIX)
cmake -B build -DCMAKE_C_FLAGS="-fsanitize=address,undefined -g"
cmake --build build
```

- **MSVC** (Windows): `/W4`, no exceptions, no RTTI.
- **GCC/Clang** (POSIX): `-Wall -Wextra -pedantic`, no exceptions.
- **C standard**: C11. `RUDY_VERSION` is a `const char*` in
  `include/rudy/common.h`.

## 3. Token system (`include/rudy/token.h`)

`TokenType` is a flat enum (no auto-numbering) with explicit values
to make bytecode serialization stable:

```c
typedef enum {
    // single-char
    TOKEN_LPAREN, TOKEN_RPAREN, TOKEN_LBRACE, TOKEN_RBRACE,
    TOKEN_LBRACKET, TOKEN_RBRACKET,
    TOKEN_COMMA, TOKEN_DOT, TOKEN_MINUS, TOKEN_PLUS,
    TOKEN_SLASH, TOKEN_STAR, TOKEN_STAR_STAR,
    TOKEN_PERCENT, TOKEN_SEMICOLON, TOKEN_COLON, TOKEN_AT,
    TOKEN_BANG, TOKEN_BANG_EQUAL, TOKEN_EQUAL, TOKEN_EQUAL_EQUAL,
    TOKEN_GREATER, TOKEN_GREATER_EQUAL, TOKEN_LESS, TOKEN_LESS_EQUAL,
    TOKEN_AMPERSAND, TOKEN_PIPE, TOKEN_CARET, TOKEN_TILDE,
    TOKEN_LEFT_SHIFT, TOKEN_RIGHT_SHIFT,
    // literals
    TOKEN_IDENTIFIER, TOKEN_STRING, TOKEN_NUMBER,
    // keywords
    TOKEN_AND, TOKEN_OR, TOKEN_NOT, TOKEN_TRUE, TOKEN_FALSE, TOKEN_NONE,
    TOKEN_IF, TOKEN_ELIF, TOKEN_ELSE,
    TOKEN_WHILE, TOKEN_FOR, TOKEN_IN, TOKEN_BREAK, TOKEN_CONTINUE, TOKEN_PASS,
    TOKEN_DEF, TOKEN_RETURN, TOKEN_CLASS, TOKEN_SUPER, TOKEN_SELF,
    TOKEN_IMPORT, TOKEN_FROM, TOKEN_AS,
    TOKEN_TRY, TOKEN_EXCEPT, TOKEN_FINALLY, TOKEN_RAISE,
    TOKEN_WITH, TOKEN_YIELD, TOKEN_LAMBDA, TOKEN_MATCH, TOKEN_CASE,
    TOKEN_GLOBAL, TOKEN_NONLOCAL, TOKEN_ASSERT, TOKEN_DEL,
    // structural
    TOKEN_NEWLINE, TOKEN_INDENT, TOKEN_DEDENT,
    // misc
    TOKEN_EOF, TOKEN_ERROR,
    TOKEN_WALRUS,            // :=
    TOKEN_FSTRING,           // raw f-string body
    TOKEN_COMMENT,           // v7.7.0: gated on lexer.emitComments
    TOKEN_ARROW              // -> for type hints
} TokenType;
```

`Token` is `{ type, start, length, line, column }` — pure pointer
into the source buffer, no copy.

**`emitComments` flag** (v7.7.0). The `Lexer` struct has a
`bool emitComments` field. When `false` (the default, set by
`initLexer()`), the lexer's two `case '#':` sites silently skip
comments — same behavior as every version before v7.7.0. When
`true` (set by `initLexerForFormat()`), they emit `TOKEN_COMMENT`
with the original byte range. **No other subsystem is affected**:
the compiler's ParseRule table has a defensive `NULL` entry for
`TOKEN_COMMENT` so the table is full, but the compiler's lexer
never sees it.

## 4. The `Value` tagged union (`include/rudy/value.h`)

```c
typedef enum {
    VAL_BOOL, VAL_NONE, VAL_NUMBER, VAL_OBJ
} ValueType;

typedef struct {
    ValueType type;
    union {
        bool   boolean;
        double number;
        Obj*   obj;      // points to an Obj* on the heap
    } as;
} Value;
```

`isBool(v)`, `isNumber(v)`, `isObj(v)`, `BOOL_VAL`, `NIL_VAL`,
`NUMBER_VAL`, `OBJ_VAL` macros and the inverse `asBool`,
`asNumber`, `asObj` are all in `value.h`. **All non-tagged reads are
bugs** — there is no NaN-boxing; values are 16 bytes (type tag +
union).

`VAL_NUMBER` is `double` (not int). Integers are stored as doubles
when they fit; for `int` semantics the VM uses `asInteger(v)` which
truncates. Large integer arithmetic beyond 2^53 silently loses
precision — same as JS.

## 5. The `Obj` hierarchy (`include/rudy/object.h`)

```c
typedef enum {
    OBJ_STRING, OBJ_LIST, OBJ_DICT, OBJ_FUNCTION, OBJ_CLOSURE,
    OBJ_UPVALUE, OBJ_NATIVE, OBJ_FILE, OBJ_CLASS, OBJ_INSTANCE,
    OBJ_BOUND_METHOD, OBJ_MODULE, OBJ_TENSOR, OBJ_GENERATOR,
    OBJ_FFI_LIB, OBJ_FFI_FUNC, OBJ_SQLITE_DB, OBJ_THREAD,
    OBJ_LOCK, OBJ_ACTOR, OBJ_TASK
} ObjType;
```

All heap-allocated types share an `Obj` header:

```c
struct Obj {
    ObjType type;
    bool isMarked;     // for the mark phase of GC
    struct Obj* next;  // intrusive linked list (vm.objects)
};
```

Notable layouts:

- `ObjString`: `int length, char* chars, uint32_t hash` (FNV-1a),
  `bool isInterned`. Immutable, interned in `vm.strings` table if `isInterned` is true.
- `ObjList`: `ValueArray items` (a growable `Value[]`).
- `ObjDict`: open-addressed hash table; empty dict uses
  `EMPTY_DICT` sentinel (no allocation); contains `bool isPyHandle`
  flag for fast bypass of handle checks on native dicts.
- `ObjFunction`: `int arity, int minArity, int upvalueCount, Chunk chunk,
  ObjString* name, bool isGenerator, bool hasVarargs, bool hasKwargs,
  Value defaults[MAX_FUNCTION_PARAMS], int defaultCount,
  ObjString* paramNames[MAX_FUNCTION_PARAMS], int paramNameCount,
  int posOnlyCount` (`MAX_FUNCTION_PARAMS = 128`). Compiled but not yet closed.
- `ObjClosure`: wraps `ObjFunction*` plus an `ObjUpvalue**`
  array — one slot per captured local.
- `ObjUpvalue`: `Value* location, Value closed, struct ObjUpvalue*
  next`. When a local goes out of scope, the upvalue "closes" —
  copies the value out of the dead stack slot and into
  `closed`.
- `ObjClass`: `ObjString* name, Table methods, Table fields,
  ObjClass* superclass`. Methods live in a hash table keyed by
  name.
- `ObjInstance`: `ObjClass* klass, Table fields`.
- `ObjThread`: native-thread handle, mailbox, state.
- `ObjActor`: dedicated VM context, inbox (ValueArray), `void*
  handle` (the OS thread), `void* mutex` (mailbox lock).
- `ObjTensor`: row-major multi-dim array of doubles; `int* shape,
  int ndim, bool onGpu, void* gpu_handle`.

**Allocation rule** (memory safety, mandated by `AGENTS.md`):
when you call `allocate(size)` you get an uninitialized `Obj*` that
**is not yet on any GC root**. If your function might trigger
allocation (which can trigger GC), you must `push(OBJ_VAL(obj))`
to the VM stack to root it, then register it in its parent
container (e.g. set `instance.klass = klass` while `instance` is
on the stack).

## 6. The bytecode chunk (`include/rudy/chunk.h`)

```c
typedef struct {
    int count;
    int capacity;
    uint8_t* code;        // opcode stream
    int* lines;           // parallel array, for error messages
    ValueArray constants; // constant pool
} Chunk;
```

Bytecode is a flat array of `uint8_t` opcodes, each followed by
zero or more operand bytes. `OP_CONSTANT` is followed by a single
byte (the constant index). Two-byte operands (e.g. for large
constant pools) are handled by `OP_CONSTANT_LONG`.

The compiler maintains a parallel `lines[]` array so runtime
errors can report a source line number without re-parsing.

## 7. The opcode set (`include/rudy/opcode.h`)

64 opcodes total. Major groups:

- **Constants**: `OP_CONSTANT`, `OP_CONSTANT_LONG`, `OP_NONE`,
  `OP_TRUE`, `OP_FALSE`.
- **Stack manipulation**: `OP_POP`, `OP_POP_N`, `OP_DUP`,
  `OP_SWAP`, `OP_ROT3`.
- **Locals and globals**: `OP_GET_LOCAL`, `OP_SET_LOCAL`,
  `OP_GET_GLOBAL`, `OP_SET_GLOBAL`, `OP_DEFINE_GLOBAL`,
  `OP_GET_GLOBAL_SLOT` (super-instruction), `OP_GET_UPVALUE`,
  `OP_SET_UPVALUE`.
- **Compound assignment super-instructions**: `OP_INCR_LOCAL`,
  `OP_DECR_LOCAL`, `OP_INCR_GLOBAL`, `OP_DECR_GLOBAL`. These
  collapse `i = i + 1` into a single opcode.
- **Arithmetic**: `OP_ADD`, `OP_SUBTRACT`, `OP_MULTIPLY`,
  `OP_DIVIDE`, `OP_FLOOR_DIVIDE`, `OP_MODULO`, `OP_POWER`,
  `OP_NEGATE`, `OP_INCREMENT`, `OP_DECREMENT`.
- **Comparison**: `OP_EQUAL`, `OP_NOT_EQUAL`, `OP_GREATER`,
  `OP_GREATER_EQUAL`, `OP_LESS`, `OP_LESS_EQUAL`.
- **Logical**: `OP_JUMP`, `OP_JUMP_IF_FALSE`, `OP_JUMP_IF_TRUE`,
  `OP_LOOP`, `OP_AND`, `OP_OR`, `OP_NOT`.
- **Containers**: `OP_BUILD_LIST`, `OP_BUILD_DICT`, `OP_SUBSCRIPT`,
  `OP_SUBSCRIPT_ASSIGN`, `OP_SUBSCRIPT_PUSH`, `OP_GET_ITER`,
  `OP_FOR_ITER`, `OP_INVOKE_METHOD`, `OP_INVOKE`.
- **Calls and closures**: `OP_CALL`, `OP_INVOKE`, `OP_CLOSURE`,
  `OP_CLOSE_UPVALUE`, `OP_RETURN`, `OP_RETURN_NONE`.
- **OOP**: `OP_CLASS`, `OP_INHERIT`, `OP_METHOD`, `OP_GET_PROPERTY`,
  `OP_SET_PROPERTY`, `OP_INVOKE`, `OP_SUPER_INVOKE`.
- **I/O and modules**: `OP_IMPORT`, `OP_IMPORT_FROM`,
  `OP_PRINT`, `OP_OPEN_FILE`, `OP_READ_LINE`, `OP_WRITE`.
- **Concurrency**: `OP_CREATE_TASK`, `OP_YIELD_TO`,
  `OP_AWAIT_TASK`, `OP_ACTOR_SPAWN`, `OP_ACTOR_SEND`,
  `OP_ACTOR_RECV`.

**Super-instructions** (e.g. `OP_INCR_LOCAL` for `i += 1` where `i`
is a local) are emitted automatically by `compiler.c` when the
pattern fits. They are not user-controllable; the optimizer does
not run on the bytecode — super-instructions are picked at parse
time. See `compiler.c::parsePrecedence` and the `ParseRule` table
in `compiler.c` for the exact rules.

## 8. The Pratt parser (`src/compiler.c`)

```
expression    := assignment
assignment    := (call "." IDENTIFIER | call | walrus) "=" assignment | logic_or
logic_or      := logic_and ("or" logic_and)*
logic_and     := equality ("and" equality)*
equality      := comparison (("!=" | "==") comparison)*
comparison    := term ((">" | ">=" | "<" | "<=") term)*
term          := factor (("+" | "-") factor)*
factor        := unary (("/" | "*" | "//" | "%" | "**") unary)*
unary         := ("-" | "+" | "not" | "~") unary | call
call          := primary ("(" args ")" | "." IDENTIFIER | "[" expr "]" | subscript-assign)*
primary       := NUMBER | STRING | FSTRING | "True" | "False" | "None"
              |  "(" expression ")" | list-literal | dict-literal
              |  IDENTIFIER | "super" "." IDENTIFIER
```

Each precedence level has a row in the `ParseRule` table:

```c
typedef struct {
    ParseFn prefix;
    ParseFn infix;
    Precedence precedence;
} ParseRule;
```

`compiler.c` defines one `ParseRule` per `TokenType`. Adding a new
operator = adding a row to the table + implementing the two
functions.

## 9. The VM (`src/vm.c`)

```c
typedef struct {
    ObjClosure* closure;
    uint8_t* ip;
    Value* slots;     // points into vm.stack at the frame's first slot
} CallFrame;

typedef struct {
    CallFrame frames[FRAMES_MAX];
    int frameCount;
    Value stack[STACK_MAX];
    Value* stackTop;
    // globals, strings, open upvalues, ...
    Table globals;
    Table strings;        // string interning
    ObjUpvalue* openUpvalues;
    // GC
    Obj* objects;
    size_t bytesAllocated;
    size_t nextGC;
    // Gen 0/1
    int grayCount;
    int grayCapacity;
    Obj** grayStack;
    // ...
} VM;
```

`run()` is a tight switch over `OP_*`. Hot-path opcodes
(`OP_GET_LOCAL`, `OP_CONSTANT`, etc.) are inlined cases in the
switch — there is no computed-goto or threaded-code dispatch yet,
though the JIT module can emit machine code for tight numeric
loops (see `jit.c`).

**Call frame limit:** `FRAMES_MAX` (default 64). Recursion beyond
that raises `StackOverflowError`.

## 10. Garbage collection

**Mark-sweep** is the basic algorithm. The collector walks
`vm.objects` (the intrusive list of all allocated `Obj*`),
follows references, marks reachable objects, sweeps the rest.

**Generational** (v6+): two generations. New allocations go to
**Gen 0** (the nursery). When `bytesAllocated > nextGC`, a nursery
collection runs. Objects that survive a few nursery collections
are tenured into **Gen 1**; Gen 1 is collected infrequently.

**Write barriers**: when a Gen 1 object gets a reference to a Gen
0 object, the Gen 0 object is recorded in the
`vm.rememberedSet` so a Gen 0 collection can find it via the
barrier rather than scanning all Gen 1 objects. The barrier is
inserted in the `OP_SET_PROPERTY`, `OP_SET_SUBSCRIPT`, and
`OP_SUBSCRIPT_ASSIGN` opcode handlers in `vm.c` (and a few more).

**Stat-collection**: `gc_stats()` (declared in `memory.h`)
returns bytes allocated, object count, gen-0/1 collection count,
last pause ms. The `--profile` CLI flag calls this on exit and
prints a summary.

**Allocation rule** (memory safety): `reallocate()`-grown
objects are NOT automatically rooted. If a function:
1. Allocates an `Obj*`
2. Might trigger another allocation (which might trigger GC)

You must `push(OBJ_VAL(obj))` to the VM stack before step 2.
There are `ALLOCATE()`, `GROW_ARRAY()`, `FREE_ARRAY()` macros in
`memory.h` that wrap `reallocate()` for the common cases.

## 11. The hash table (`include/rudy/table.h`)

Open-addressed, linear probing, 50% load factor cap. Used for:

- `vm.globals` — global variable table.
- `vm.strings` — string interning (every `ObjString*` is unique).
- `ObjDict` — per-dict.
- `ObjClass.methods`, `ObjClass.fields`, `ObjInstance.fields`.

FNV-1a hash. The table stores `TableEntry {ObjString* key; Value
value;}` and a `isEmpty` flag (tombstone support: `isTombstone`).

## 12. Closures and upvalues

When the compiler sees a function literal that references an
enclosing local, it records an "upvalue index" for that capture.
At function-creation time the runtime walks the enclosing
function's locals, and for each one that is being captured,
creates an `ObjUpvalue` whose `location` field points to the
local's stack slot.

When the enclosing function returns, its frame is popped — but
the upvalue's `location` pointer is now dangling. The VM's
`OP_RETURN` handler walks the popped frame and **closes** any
open upvalues that point into the dead frame, copying the value
out into `upvalue->closed`.

## 13. Builtins (`src/builtin.c`)

Each builtin is a C function:

```c
static Value clockNative(int argCount, Value* args) {
    return NUMBER_VAL((double)clock() / CLOCKS_PER_SEC);
}
```

Registered in a `globals` table at boot via
`defineNative("clock", clockNative)`. The VM looks up the name
when it sees `clock()` and dispatches to the C function.

**Method dispatch** (e.g. `"hello".upper()`) goes through a
different path: `OP_GET_PROPERTY` looks up the field name in the
class's method table, and `OP_INVOKE` calls it with the right
`this`.

## 14. The bytecode cache (`.rdyc`)

A separate compile path (`src/compiler.c::compileToCache` or
similar — search `compiler.c` for `cache_` to find the exact
entry) serializes a `Chunk` (code + line numbers + constants) to
a binary file. `rudy -c foo.rdy` produces `foo.rdyc`. The
runtime's startup checks for `foo.rdyc` next to `foo.rdy` and
loads it if the version magic matches.

The cache is **not portable across interpreter versions**. A
newly-built `rudy.exe` invalidates the cache by version. There
is no auto-cleanup; stale `.rdyc` files just fail to load and
the interpreter re-parses.

## 15. The JIT (`src/jit.c`)

`jit.compile_loop(iterations, fn, [args])` walks the function's
bytecode once, identifies a "tight" loop (no calls into other Rudy
functions, no list allocation, no I/O), and emits x86_64 / ARM64
machine code into a memory page marked RWX
(`VirtualAlloc(... PAGE_EXECUTE_READWRITE)` on Win32,
`mmap(..., PROT_READ|PROT_WRITE|PROT_EXEC)` on POSIX). Then
it calls the emitted code `iterations` times.

**What JIT is good for**: pure numeric loops over `range(n)`.
**What JIT rejects**: anything that calls a Rudy function,
allocates, or does I/O. The compiler marks such loops as
"un-JIT-able" and the JIT module refuses to compile them.

**Safety**: the RWX page is one per process. The JIT refuses to
compile if it cannot allocate a fresh page or if ASLR / W^X
protections block execution. The page is freed on VM teardown.

## 16. The GPU module (`src/gpu.c`)

A thin wrapper that:
- At init: probes for a CUDA / OpenCL device. If found, sets
  `vm.gpuAvailable = true`.
- `gpu.is_available()` returns the cached bool.
- `gpu.device_name()` returns the device name (cached string).
- Tensor dispatch (`tensor.to_gpu`, `tensor.matmul` on a
  `Tensor(onGpu=true)`) is a function-pointer call into the
  driver. See `gpu.c::gpuMatmul` for the dispatch path.

When GPU is unavailable, `tensor.to_gpu` falls back to a no-op
(the tensor stays on host, `onGpu = false`).

## 17. The actor model (`src/vm.c` + actor object)

Each `actor.spawn(handler)` allocates a new `ObjActor`, a new
`VM` (with its own stack, frames, globals), and a new OS thread
(`pthread_create` / `CreateThread`). The actor's VM runs the
handler in a loop:

```c
while (actor->isRunning) {
    Value msg = actor_recv(actor);   // blocks on mailbox
    if (msg.type == VAL_NONE && !actor->isRunning) break;
    push(msg);
    interpret(actor->vm);            // run a single "step" against msg
}
```

Mailbox is a `ValueArray` protected by a mutex. `actor.send` is
non-blocking (always returns immediately). `actor.recv` blocks
until a message arrives.

**Why it's lock-free**: each actor has its own VM and own stack.
The only shared state is the mailbox, and the mailbox is
protected by a single mutex per actor. There is no shared global
state — globals belong to the actor's VM, not the process.

## 18. How to add a new builtin (a worked example)

Suppose you want `math.prod([1,2,3,4])` to exist:

1. **Declare** in `include/rudy/builtin.h` (or wherever
   builtins are declared — search for `clockNative`):
   ```c
   Value mathProdNative(int argCount, Value* args);
   ```
2. **Implement** in `src/builtin.c`:
   ```c
   Value mathProdNative(int argCount, Value* args) {
       if (argCount != 1 || !isObjType(args[0], OBJ_LIST)) {
           // runtime error: wrong arity or type
           runtimeError("prod() expects (list)");
           return EMPTY_VAL;
       }
       ObjList* list = asList(args[0]);
       double acc = 1.0;
       for (int i = 0; i < list->items.count; i++) {
           if (!isNumber(list->items.values[i])) {
               runtimeError("prod() expects list of numbers");
               return EMPTY_VAL;
           }
           acc *= asNumber(list->items.values[i]);
       }
       return NUMBER_VAL(acc);
   }
   ```
3. **Register** in `defineBuiltins()` (search for `"clock"` in
   `builtin.c`):
   ```c
   defineNative("math_prod", mathProdNative);
   ```
4. **Document** in `rudy-stdlib` skill (math section).
5. **Test** in `tests/test_runner.c`.

## 19. Debugging tips

- A segfault during compilation is almost always an unrooted
  `Obj*` getting swept mid-allocation. Check the `push(OBJ_VAL(x))`
  discipline.
- A segfault during execution is often a dangling `ObjUpvalue`.
  Check the `OP_CLOSE_UPVALUE` path.
- "Stack overflow" is a `FrameCountError`. Increase `FRAMES_MAX`
  in `vm.h` if you really need deep recursion, or rewrite the
  code iteratively.
- "Bad index" in `OP_SUBSCRIPT` is an out-of-bounds. Check
  that the loop bound is computed before the loop, not inside.
- "Undefined variable" on a name you just defined usually means
  a typo or a missing `OP_DEFINE_GLOBAL` for a top-level `=`
  (the compiler emits `OP_DEFINE_GLOBAL` only for *new* globals).
- Use `rudy --debug my.rdy` to step through the Rudy code. Use
  a C debugger (`lldb`, `gdb`, MSVC) to step through the VM.

## 20. Where to look when ... 

| You want to ...                       | File                        |
|---------------------------------------|-----------------------------|
| Add a new token                       | `include/rudy/token.h`, `src/lexer.c` |
| Add a new opcode                      | `include/rudy/opcode.h`, `src/compiler.c` (emit), `src/vm.c` (handle) |
| Add a new Obj type                    | `include/rudy/object.h`, `src/object.c` (alloc), `src/memory.c` (GC walk) |
| Add a new builtin                     | `src/builtin.c`, `include/rudy/builtin.h` |
| Add a new stdlib module               | `src/builtin.c` (register), `include/rudy/builtin.h` |
| Change GC policy                      | `src/memory.c`             |
| Change opcode encoding                | `include/rudy/opcode.h`, `src/chunk.c` (write), `src/vm.c` (read) |
| Add a super-instruction               | `src/compiler.c` (detect pattern, emit) + `src/vm.c` (handle) |
| Add a JIT optimization                | `src/jit.c`                 |
| Add a GPU kernel                      | `src/gpu.c`                 |
| Add a SIMD vector kernel              | `include/rudy/simd_vector.h`, `src/simd_vector.c`, `src/builtin_stdlib_simd.c` |
| Add PyTorch tensor / nn ops           | `include/rudy/torch_ops.h`, `src/torch_ops.c`, `src/torch.c`, `src/nn.c` |
| Add Neural Assembly (.rasm) instruction | `include/rudy/model_asm.h`, `src/model_asm.c`, `src/model_asm_train.c` |

For deeper coverage of writing Rudy (not contributing to it), see
the other `rudy-*` skills.
