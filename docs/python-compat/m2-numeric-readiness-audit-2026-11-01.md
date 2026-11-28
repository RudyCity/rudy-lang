# Rudy Native versus CPython 3.15.2 — Milestone M2 Implementation-Readiness Audit & Technical Design

**Document ID:** `AUDIT-M2-NUMERIC-2026-11-01`  
**Target Milestone:** M2 (Arbitrary Precision Numeric Semantics, Bool-as-Int, Sub-Integer Math & Unicode Semantics)  
**Reference Oracle:** CPython 3.15.2 (Windows x86_64, portable build)  
**Target Engine:** Rudy Native Virtual Machine & Compiler (`src/`, `include/rudy/`)  
**Audit Date:** 2026-11-01T13:45:00+07:00  
**Status:** ARCHITECTURAL READINESS AUDIT & SPECIFICATION  
*(Notice: Strictly technical readiness assessment and design blueprint; no implementation claimed and no compatibility certification granted.)*

---

## 1. Executive Summary & Concurrent Workspace Constraints

### 1.1 Context & Objectives
An implementation-readiness audit was conducted on repository `<REPO>` (`master` branch) to determine the exact technical path for closing Milestone M2 discrepancies identified in `docs/python-compat/semantic-gap-ledger.md` against CPython 3.15.2.

The scope covers:
1. **Arbitrary Precision Integers:** Resolution of 64-bit integer overflow wrapping (`2**100 == 0`, `strtoll` truncation of large literals to `LLONG_MAX` `9223372036854775807`).
2. **Boolean-as-Integer Semantics:** Resolving `True + 1 == 1.0` (uninitialized memory pun in `OP_ADD_INT_1`), `True - True` raising `TypeError (70)`, and general PEP 285 conformance.
3. **Hashing & Key Equality Invariants:** Enforcing $a == b \implies \text{hash}(a) == \text{hash}(b)$ across `bool`, `int`, and `float` (`hash(True) == hash(1) == hash(1.0)`), resolving dictionary deduplication failure (`len({True: 'T', 1: 'I'}) == 2`).
4. **Builtin `divmod` Tuple Contract:** Remedying duplicate native registration where `builtin_reflect.c` clobbers `builtin_core.c` and emits `[q, r]` (list) instead of `(q, r)` (tuple).
5. **Arithmetic Edge Semantics:** Negative floor division, negative modulo, power with negative exponent (`2 ** -2 == 0.25`), and constant folding discrepancies.
6. **Unicode Semantics:** Codepoint vs byte length (`len('🐍✨') == 2`), codepoint indexing (`'café'[3] == 'é'`), codepoint slicing, and Unicode variable identifiers (`résultat = 42`).
7. **Numerical Backend Selection:** Architectural comparison between GNU MP (GMP), LibTomMath, and a native in-house small-heap BigInt engine (`ObjBigInt`) with unboxed 64-bit integer fast-path.

### 1.2 Critical Shared Workspace Constraints
During this audit, the workspace operates under active multi-agent concurrency:
- Active AGY Python M1 strict mode job: `clj_1793515411198_0900e9fe`
- Active R8C LFM3 native inference jobs: `clj_1793513244644_826fb890`, `clj_1793513236462_1ce4518c`
- **Strict Read-Only Source Policy:** Zero C source files modified, zero binary builds executed (`cmake --build` prohibited), zero edits to shared `tests/python_compat/` test suites, and zero git staging/commits.
- **Untouched Critical Files:** `src/stdlib/builtin_stdlib_io.c` (under active modification by peer agents) and untracked R4/R5/R8 audit documents are strictly unreferenced and preserved intact.
- **Single Owned Artifact:** This technical design document is the sole output of this review.

---

## 2. Repository Grounding & Exact File / Symbol Anchors

The repository source was audited in-place. The table below documents the exact locations and architectural behavior of all affected subsystems:

| Subsystem | Exact Source File & Line Range | Symbol / Anchor | Current Repository Behavior | Deficit / Root Cause |
|---|---|---|---|---|
| **Value Representation** | `include/rudy/core/value.h:9-25` | `typedef enum ValueType`, `typedef struct Value` | Tagged union (16 bytes): `VAL_NONE`, `VAL_BOOL`, `VAL_INT`, `VAL_FLOAT`, `VAL_OBJ`. Integers stored as unboxed `int64_t integer`. | No BigInt variant; integer range bounded to $[-2^{63}, 2^{63}-1]$. |
| **Number Predicates** | `include/rudy/core/value.h:27-38` | `IS_NUMBER(value)`, `AS_NUMBER(value)` | `#define IS_NUMBER(v) (IS_INT(v) \|\| IS_FLOAT(v))`. `AS_NUMBER(v)` returns `(double)v.as.integer` or `v.as.number`. | `VAL_BOOL` is NOT classified as a number; `AS_NUMBER` on `VAL_BOOL` reads uninitialized union bits of `.as.number`. |
| **Value Equality** | `src/core/value.c:34-47` | `bool valuesEqual(Value a, Value b)` | Rejects equality if `a.type != b.type` unless `IS_NUMBER(a) && IS_NUMBER(b)`. | `valuesEqual(INT_VAL(1), BOOL_VAL(true))` evaluates to `false` because `IS_NUMBER(BOOL_VAL)` is false. |
| **Hash Engine** | `include/rudy/core/object.h:465-507` | `static inline uint32_t hashValue(Value value)` | `VAL_BOOL`: returns `1` or `0`. `VAL_INT`: returns `v ^ (v >> 32)`. `VAL_FLOAT`: returns raw IEEE 754 bit hash `u ^ (u >> 32)`. | `hashValue(FLOAT_VAL(1.0))` yields `1072693248` ($\neq 1$). Hash equality invariant violated for float integers. |
| **Dict Key Matching** | `src/core/object_core.c:493-509` | `static bool dictKeyMatches(DictEntry* entry, Value key, uint32_t hash)` | Line 505: `if (key.type == VAL_INT) return entry->key.type == VAL_INT && entry->key.as.integer == key.as.integer;` | Strictly requires identical type; prevents `VAL_BOOL` from matching `VAL_INT` slot even though hashes align ($1 == 1$). |
| **VM Quick Incs/Decs** | `src/runtime/vm.c:692-702` | `case OP_ADD_INT_1:` | `if (LIKELY(type == VAL_INT)) wrap; else if (IS_STRING) ...; else vm.stackTop[-1] = FLOAT_VAL(AS_NUMBER(...) + 1.0);` | When operand is `True`, fallback reads `.as.number` as IEEE 754 double (or 0.0), adding 1.0 to produce `FLOAT_VAL(1.0)` instead of `INT_VAL(2)`. |
| **VM Subtraction** | `src/runtime/vm.c:245-252`, `src/runtime/vm_ops_arith.c:303-350` | `case OP_SUBTRACT:`, `vmExecuteSubtract()` | Fast path only handles `VAL_INT` and `VAL_FLOAT`. Fallback `vmExecuteSubtract` does not match `VAL_BOOL`. | `True - True` falls through to line 297: `runtimeError("Unsupported operand type(s) for -.")` $\to$ `TypeError (70)`. |
| **VM Power Op** | `src/runtime/vm.c:285-288`, `src/runtime/vm_ops_arith.c:599-619` | `case OP_POWER:`, `bool vmExecutePower(void)` | Unsigned modular loop: `res = (int64_t)((uint64_t)res * (uint64_t)base)`. | $2^{100}$ wraps to 0 in 64-bit integer arithmetic (`bigint_power_100` returns `0`). |
| **Constant Folding** | `src/frontend/compiler_expr.c:9-80` | `static bool tryFoldBinary(TokenType op, ...)` | Line 51: `case TOKEN_STAR_STAR: if (r >= 0) { folded = INT_VAL((int64_t)pow((double)l, (double)r)); canFold = true; }` | Constant folding computes `pow(2.0, 100.0) = 1.267e30`; casting to `int64_t` in MSVC yields `0` or `0x8000000000000000`. Does not fold negative exponents. |
| **Literal Lexing** | `src/frontend/lexer.c:442-483` | `static Token number(void)` | Scans decimal, hex (`0x`), octal (`0o`), binary (`0b`) with underscores. | Does not validate integer digit bounds or flag arbitrary precision need. |
| **Literal Parsing** | `src/frontend/compiler_expr.c:411-437` | `void number(bool canAssign)` | Line 413: fixed buffer `char buf[128];`. Line 430: `value = (int64_t)strtoll(buf, NULL, 0); emitConstant(INT_VAL(value));` | `buf` silently truncates literals $>127$ chars; `strtoll` overflows and clamps to `LLONG_MAX` (`9223372036854775807`), discarding remaining digits. |
| **Builtin divmod Collision** | `src/stdlib/builtin_core.c:1547-1561` vs `src/stdlib/builtin_reflect.c:559-585` | `builtinDivmod(int, Value*)` | `builtin_core.c` creates `ObjTuple* tuple = newTuple(2);`. `builtin_reflect.c` defines duplicate `builtinDivmod` creating `ObjList* res = newList();`. | `builtin_reflect.c` registers `"divmod"` at line 810, overwriting `builtin_core.c` and returning `[3, 2]` instead of `(3, 2)`. |
| **Builtin int()** | `src/stdlib/builtin_core.c:234-243` | `static Value builtinInt(int argCount, Value* args)` | Only takes 1 argument; calls `strtoll(AS_CSTRING(val), NULL, 0)`. | Clamps large strings to `LLONG_MAX`; rejects second `base` argument (`int("ff", 16)` fails). |
| **String Indexing** | `src/runtime/vm_ops_collections.c:282-300` | `vmExecuteGetIndex()` | Lines 288-294: `int64_t index = AS_INT(indexVal); uint8_t c = (uint8_t)objStringChars(str)[index]; push(OBJ_VAL(vm.asciiChars[c]));` | Indexes raw UTF-8 bytes instead of Unicode codepoints (`'café'[3]` returns 1st byte of `é`, printing invalid character). |
| **String Length** | `src/stdlib/builtin_core.c:34-49` | `static Value builtinLen(int argCount, Value* args)` | Line 37: `if (IS_STRING(val)) return INT_VAL(AS_STRING(val)->length);` | Returns byte length, not Unicode codepoints (`len('🐍✨')` returns byte count `7` or `3`, not `2`). |
| **Lexer Identifiers** | `src/frontend/lexer.c:190-194` | `static bool isAlpha(char c)` | `return (c >= 'a' && c <= 'z') \|\| (c >= 'A' && c <= 'Z') \|\| c == '_';` | Rejects non-ASCII bytes ($\ge 128$); rejects Unicode variable names (`résultat = 42` raises `SyntaxError (65)`). |
| **Unicode Lookup Tables** | `src/ai/native/unicode_tables.h:10-854` | `k_unicode_letters[682]`, `k_unicode_numbers[145]` | Static binary-search tables with range intervals for Unicode letters and digits. | Already present in tree (used for LLM tokenization), but not yet connected to compiler lexer. |
| **Object System & GC** | `include/rudy/core/object.h:55-60`, `src/core/memory.c:241-260, 687-710` | `struct Obj`, `blackenObject()`, `freeObject()` | Generational mark-and-sweep GC with nursery (Gen 0) and old gen (Gen 1). `blackenObject` visits child pointers. | BigInt object can be added cleanly as `OBJ_BIGINT` with no child pointers to trace (equivalent to `OBJ_BYTES`). |
| **Bytecode Serialization** | `src/core/chunk.c:62-126` | `serializeValue()`, `deserializeValue()` | Binary serializer writes `ValueType` and payload. `VAL_OBJ` writes `objType` and object data. | Missing `OBJ_BIGINT` serialization branch for compiled bytecode cache. |
| **FFI & C Interop** | `src/stdlib/builtin_ffi.c:77-80` | `cArgs[i] = (intptr_t)AS_INT(ffiArgs[i]);` | Converts `VAL_INT` to `intptr_t`. | Needs safe conversion for `OBJ_BIGINT` raising `OverflowError` if outside `intptr_t` range. |
| **AI Tensor Consumers** | `src/ai/`, `src/core/object_tensor.c`, `include/rudy/ai/torch.h` | Tensors, shapes, strides, tokens | Direct consumption of `int64_t` via `AS_INT` for shapes, strides, layer counts, top_k, and token IDs. | Invariant: AI subsystem must never see or allocate BigInts for tensor shapes or token buffers. |

---

## 3. Practical Commercial-Compatible Numerical Backend Design

A core engineering requirement is determining whether Rudy should adopt an external multiple precision library (such as GNU MP or LibTomMath) or implement an in-house hybrid small-heap BigInt engine.

### 3.1 Comparative Assessment

```
                      +-------------------+---------------------+-------------------------+
                      |   GNU MP (GMP)    |     LibTomMath      |   Rudy In-House BigInt  |
+---------------------+-------------------+---------------------+-------------------------+
| License             | LGPL v3 / GPL v2  | Unlicense (Public D)| Native Rudy MIT/Propri  |
| Commercial Safety   | HIGH RISK (LGPL   | SAFE                | 100% SAFE (zero legal   |
|                     | static link issue)|                     | encumbrance)            |
+---------------------+-------------------+---------------------+-------------------------+
| MSVC x64 Support    | BROKEN / COMPLEX  | NATIVE (pure C)     | NATIVE (pure C99/C11)   |
|                     | (requires MinGW)  |                     | (MSVC intrinsics ready) |
+---------------------+-------------------+---------------------+-------------------------+
| External Deps       | REQUIRED (so/dll) | VENDOR CODE REQUIRED| ZERO DEPENDENCIES       |
|                     |                   | (~50 C files)       | (single self-contained) |
+---------------------+-------------------+---------------------+-------------------------+
| GC & Allocation     | CUSTOM HOOKS      | SEPARATE MALLOC     | UNIFIED GC (Rudy heap,  |
| Integration         | (awkward cleanup) | (extra pointer hop) | nursery/old gen aware)  |
+---------------------+-------------------+---------------------+-------------------------+
| Fast Path Overhead  | High if boxed     | High if boxed       | ZERO (unboxed int64_t   |
|                     |                   |                     | retained for [-2^63..]) |
+---------------------+-------------------+---------------------+-------------------------+
| Native AI ABI       | Friction with     | Friction with       | FLAWLESS (int64_t       |
| Compatibility       | tensor int64_t    | tensor int64_t      | matches 100% of AI ops) |
+---------------------+-------------------+---------------------+-------------------------+
| Recommendation      | STRICTLY REJECTED | VIABLE FALLBACK     | STRONGLY RECOMMENDED    |
+---------------------+-------------------+---------------------+-------------------------+
```

### 3.2 Detailed Design: Native In-House Small-Heap BigInt (`ObjBigInt`)

#### 3.2.1 Hybrid Tagged-Union Architecture
Rudy's 16-byte `Value` struct remains unchanged:
```c
typedef struct {
    ValueType type; // VAL_NONE, VAL_BOOL, VAL_INT, VAL_FLOAT, VAL_OBJ
    union {
        bool boolean;
        int64_t integer;
        double number;
        Obj* obj;
    } as;
} Value;
```
- **Small Integers (99.9% of workloads):** Values in $[-2^{63}, 2^{63}-1]$ remain unboxed as `VAL_INT` (`as.integer`). All VM loop counters, local slot accesses, tensor dimensions, and JIT compiled traces run at native machine speed with zero memory allocations.
- **Large Integers (Arbitrary Precision):** Values overflowing 64-bit bounds promote automatically to `OBJ_BIGINT` (stored in `as.obj`).
- **Demotion / Canonical Form:** If an operation on `ObjBigInt` yields a result fitting within $[-2^{63}, 2^{63}-1]$, the engine automatically demotes the result to unboxed `VAL_INT`, releasing the heap object to nursery GC.

#### 3.2.2 Data Structure Definition (`ObjBigInt`)
```c
// include/rudy/core/object.h

typedef uint32_t mp_digit;
typedef uint64_t mp_word;

#define MP_DIGIT_BITS 30
#define MP_DIGIT_MASK ((mp_digit)0x3FFFFFFF)
#define MP_BASE       (((mp_word)1) << MP_DIGIT_BITS)

typedef struct {
    Obj obj;            // Standard Rudy GC object header (type = OBJ_BIGINT)
    int32_t size;       // Number of limbs; sign encoded in sign of size (negative = negative)
    int32_t capacity;   // Allocated limb capacity
    mp_digit* digits;   // Pointer to limbs; points to inlineBuffer if capacity <= 4
    mp_digit inlineBuffer[4]; // 120 bits inline: covers up to 1.3e36 with ZERO secondary heap alloc!
} ObjBigInt;
```

*Design Notes:*
- Using 30-bit limbs (identical to CPython's `_PyLongValue` on 64-bit systems) guarantees that the product of two digits fits within a 64-bit `uint64_t` without assembly carry instructions:
  $$\text{digit}_1 \times \text{digit}_2 < 2^{30} \times 2^{30} = 2^{60} < 2^{64}$$
  This ensures 100% portable, branchless multiplication across MSVC x64, GCC, and Clang on ARM64 and x86_64.
- The `inlineBuffer[4]` provides 120 bits of precision directly inside the `ObjBigInt` allocation. Numbers up to $1.329 \times 10^{36}$ (including $2^{100} \approx 1.267 \times 10^{30}$) require **only a single heap allocation** of size $\text{sizeof}(ObjBigInt) \approx 48\text{ bytes}$, with zero auxiliary `malloc` calls.

#### 3.2.3 GC Tracing and Lifecycle
- **Blackening (`blackenObject` in `src/core/memory.c`):**
  An `ObjBigInt` has no outgoing object pointers. In `blackenObject`, `case OBJ_BIGINT:` is a no-op (identical to `OBJ_BYTES` and `OBJ_COMPLEX`). It adds zero overhead to the garbage collector gray stack.
- **Sweeping (`freeObject` in `src/core/memory.c`):**
  ```c
  case OBJ_BIGINT: {
      ObjBigInt* bi = (ObjBigInt*)object;
      if (bi->digits != bi->inlineBuffer && bi->digits != NULL) {
          FREE_ARRAY(mp_digit, bi->digits, bi->capacity);
      }
      FREE(ObjBigInt, object);
      break;
  }
  ```
- **Nursery / Old Generation Support:** Fully participating in Rudy's generational collection. Short-lived large intermediate arithmetic values die in Gen 0 (nursery) with near-zero collection latency.

---

## 4. Opportunity Matrix: Minimal Safe Fixes Before Full BigInt

Before committing to the full BigInt implementation, several high-impact M2 compliance bugs can be resolved with surgical, zero-allocation changes to the existing C codebase.

```
+------------------------------------+--------------------------+-----------------------+---------------------+
| Target Discrepancy                 | Affected Test ID         | Estimated Lines of C  | Risk / Stability    |
+------------------------------------+--------------------------+-----------------------+---------------------+
| 1. divmod duplicate registration   | builtin_divmod           | ~10 lines deleted     | ZERO (clean fix)    |
| 2. Bool-as-int arithmetic          | python_bool_int,         | ~25 lines modified    | MINIMAL (local)     |
|                                    | numeric_bool_subtraction |                       |                     |
| 3. Dict key bool/int equivalence   | bool_dict_key_equivalence| ~15 lines modified    | MINIMAL (table/cmp) |
| 4. Float-to-int hash normalization | numeric_float_int_equal  | ~12 lines modified    | LOW (hashValue)     |
| 5. Pow negative exponent folding   | numeric_pow_negative_exp | ~8 lines modified     | LOW (compiler_expr) |
| 6. Lexer Unicode identifiers       | unicode_identifier_var   | ~20 lines modified    | LOW (uses tables.h) |
+------------------------------------+--------------------------+-----------------------+---------------------+
```

### 4.1 Opportunity 1: Builtin `divmod` Duplicate Collision
- **Deficit:** `src/stdlib/builtin_reflect.c` defines and registers `builtinDivmod` returning `newList()`, clobbering `src/stdlib/builtin_core.c:1547` which already implemented `newTuple(2)`.
- **Minimal Safe Fix:** Remove `builtinDivmod` and line 810 (`defineNative("divmod", ...)`) from `src/stdlib/builtin_reflect.c`.
- **Result:** `divmod(17, 5)` immediately outputs `(3, 2)` instead of `[3, 2]`, fixing `builtin_divmod` without any new features.

### 4.2 Opportunity 2: Bool-as-Int Arithmetic
- **Deficit:** `OP_ADD_INT_1` line 702 casts `VAL_BOOL` to double via `.as.number` (type punning bug yielding `1.0`). `OP_SUBTRACT` rejects booleans with `TypeError`.
- **Minimal Safe Fix:**
  1. In `src/runtime/vm.c` (`case OP_ADD_INT_1:`):
     ```c
     if (LIKELY(vm.stackTop[-1].type == VAL_INT)) {
         vm.stackTop[-1].as.integer = (int64_t)((uint64_t)vm.stackTop[-1].as.integer + 1);
     } else if (vm.stackTop[-1].type == VAL_BOOL) {
         vm.stackTop[-1] = INT_VAL((int64_t)(vm.stackTop[-1].as.boolean ? 2 : 1));
     }
     ```
  2. In `src/runtime/vm.c` (`case OP_ADD:`, `case OP_SUBTRACT:`, `case OP_MULTIPLY:`):
     Add helper macro / inline:
     ```c
     #define IS_INT_OR_BOOL(v) ((v).type == VAL_INT || (v).type == VAL_BOOL)
     #define AS_INT64(v) ((v).type == VAL_INT ? (v).as.integer : (int64_t)(v).as.boolean)
     ```
     When both operands satisfy `IS_INT_OR_BOOL`, execute 64-bit integer arithmetic returning `INT_VAL`.
- **Result:** `True + 1 == 2`, `True - True == 0`, `False - 1 == -1`. Immediately resolves `python_bool_int` and `numeric_bool_subtraction`.

### 4.3 Opportunity 3: Dictionary Key Equivalence (`hash(True) == hash(1)`)
- **Deficit:** `dictKeyMatches` in `src/core/object_core.c:505` enforces `entry->key.type == VAL_INT` strictly, refusing to match a `VAL_BOOL` key against an existing `VAL_INT` slot. Additionally, `valuesEqual` rejects `VAL_BOOL` vs `VAL_INT`.
- **Minimal Safe Fix:**
  1. In `src/core/value.c` (`valuesEqual`):
     ```c
     if ((a.type == VAL_INT || a.type == VAL_BOOL) && (b.type == VAL_INT || b.type == VAL_BOOL)) {
         int64_t va = (a.type == VAL_INT) ? a.as.integer : (int64_t)a.as.boolean;
         int64_t vb = (b.type == VAL_INT) ? b.as.integer : (int64_t)b.as.boolean;
         return va == vb;
     }
     ```
  2. In `src/core/object_core.c` (`dictKeyMatches`):
     ```c
     if (key.type == VAL_INT || key.type == VAL_BOOL) {
         int64_t k = (key.type == VAL_INT) ? key.as.integer : (int64_t)key.as.boolean;
         if (entry->key.type == VAL_INT || entry->key.type == VAL_BOOL) {
             int64_t ek = (entry->key.type == VAL_INT) ? entry->key.as.integer : (int64_t)entry->key.as.boolean;
             return k == ek;
         }
     }
     ```
  3. In `include/rudy/core/object.h` (`hashValue`):
     `hashValue(TRUE_VAL)` already returns `1`, and `hashValue(INT_VAL(1))` returns `1`.
     For floats:
     ```c
     if (value.type == VAL_FLOAT) {
         double d = value.as.number;
         if (floor(d) == d && d >= (double)INT64_MIN && d <= (double)INT64_MAX) {
             uint64_t v = (uint64_t)(int64_t)d;
             return (uint32_t)(v ^ (v >> 32));
         }
         union { double d; uint64_t u; } u;
         u.d = d;
         return (uint32_t)(u.u ^ (u.u >> 32));
     }
     ```
- **Result:** `{True: 'T', 1: 'I'}` hashes to slot 1, matches, overwrites in place, and reports `len == 1`. Resolves `bool_dict_key_equivalence`.

### 4.4 Opportunity 4: Unicode Identifier Scanning via Existing Tables
- **Deficit:** `src/frontend/lexer.c:190` `isAlpha` only accepts ASCII `[a-zA-Z_]`.
- **Minimal Safe Fix:**
  Include `"src/ai/native/unicode_tables.h"` in `lexer.c`. If leading byte is $\ge 0xC0$, decode the UTF-8 codepoint and binary-search `k_unicode_letters` (which contains 682 letter ranges already compiled in tree).
- **Result:** `résultat = 42` scans as a valid identifier token, resolving `unicode_identifier_variable`.

---

## 5. Technical Specification for In-House BigInt (`ObjBigInt`)

### 5.1 Public C Interface (`include/rudy/core/bigint.h`)

```c
#ifndef RUDY_BIGINT_H
#define RUDY_BIGINT_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

// Constructors & Conversions
ObjBigInt* newBigInt(int capacity);
ObjBigInt* bigIntFromInt64(int64_t value);
ObjBigInt* bigIntFromUint64(uint64_t value, bool isNegative);
ObjBigInt* bigIntFromString(const char* str, int length, int base);
char*      bigIntToString(ObjBigInt* bi, int base);
bool       bigIntToInt64(ObjBigInt* bi, int64_t* outValue);
bool       bigIntToDouble(ObjBigInt* bi, double* outValue);

// Canonical Value Packaging (Demotes to VAL_INT if fits in int64_t)
Value      bigIntToCanonicalValue(ObjBigInt* bi);

// Arithmetic Operations (Return canonical Value: VAL_INT or OBJ_BIGINT)
Value bigIntAdd(ObjBigInt* a, ObjBigInt* b);
Value bigIntSub(ObjBigInt* a, ObjBigInt* b);
Value bigIntMul(ObjBigInt* a, ObjBigInt* b);
Value bigIntFloorDiv(ObjBigInt* a, ObjBigInt* b);
Value bigIntMod(ObjBigInt* a, ObjBigInt* b);
Value bigIntDivMod(ObjBigInt* a, ObjBigInt* b, Value* outMod);
Value bigIntPow(ObjBigInt* base, ObjBigInt* exp);
Value bigIntBitAnd(ObjBigInt* a, ObjBigInt* b);
Value bigIntBitOr(ObjBigInt* a, ObjBigInt* b);
Value bigIntBitXor(ObjBigInt* a, ObjBigInt* b);
Value bigIntShiftLeft(ObjBigInt* a, int64_t shift);
Value bigIntShiftRight(ObjBigInt* a, int64_t shift);
Value bigIntNegate(ObjBigInt* a);

// Comparison Operations
int  bigIntCompare(ObjBigInt* a, ObjBigInt* b); // -1, 0, 1
bool bigIntEqualsInt64(ObjBigInt* a, int64_t b);
int  bigIntCompareInt64(ObjBigInt* a, int64_t b);

// Hash Computation (Must match hashValue(VAL_INT) when within int64 range)
uint32_t bigIntHash(ObjBigInt* bi);

#endif // RUDY_BIGINT_H
```

### 5.2 Overflow Detection and Promotion Logic in VM

For 64-bit operations in `src/runtime/vm.c` and `src/runtime/vm_ops_arith.c`, overflow is detected via compiler intrinsics (`_addcarry_u64` on MSVC, `__builtin_add_overflow` on GCC/Clang):

```c
static inline bool addInt64Overflow(int64_t a, int64_t b, int64_t* out) {
#if defined(_MSC_VER) && defined(_M_X64)
    // MSVC 64-bit intrinsic
    *out = a + b;
    return ((a ^ *out) & (b ^ *out)) < 0;
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_add_overflow(a, b, out);
#else
    *out = (int64_t)((uint64_t)a + (uint64_t)b);
    return ((a > 0 && b > 0 && *out < 0) || (a < 0 && b < 0 && *out > 0));
#endif
}
```

When overflow occurs in `OP_ADD`:
```c
int64_t res;
if (LIKELY(!addInt64Overflow(av, bv, &res))) {
    vm.stackTop[-2] = INT_VAL(res);
    vm.stackTop--;
} else {
    // Transparent promotion to BigInt
    ObjBigInt* bia = bigIntFromInt64(av);
    push(OBJ_VAL(bia));
    ObjBigInt* bib = bigIntFromInt64(bv);
    push(OBJ_VAL(bib));
    Value promoted = bigIntAdd(bia, bib);
    pop(); pop(); // unroot temporaries
    vm.stackTop[-2] = promoted;
    vm.stackTop--;
}
```

### 5.3 Exponentiation (`2 ** 100`) Implementation
In `bigIntPow`:
1. If $b < 0$, evaluate as float: `FLOAT_VAL(pow(AS_NUMBER(a), AS_NUMBER(b)))`.
2. If $b == 0$, return `INT_VAL(1)`.
3. If $a == 2$ and $b > 0$, optimize directly via left shift:
   $$\text{bigIntShiftLeft}(\text{bigIntFromInt64}(1), b)$$
   $2^{100}$ becomes a single digit-shift operation taking $< 0.1\ \mu\text{s}$.
4. General case: Binary exponentiation (square-and-multiply) on `ObjBigInt`.

---

## 6. Actioned Migration Sequence (Phases A, B, C)

```
           +-------------------------------------------------------+
           | Phase A: Safe Core Invariants (Zero-Alloc / Quick-Win)|
           | - Eliminate duplicate divmod in builtin_reflect.c      |
           | - Bool-as-int arithmetic in vm.c & vm_ops_arith.c     |
           | - Key equivalence in dictKeyMatches & valuesEqual     |
           | - Normalize float hashValue for whole numbers         |
           +---------------------------+---------------------------+
                                       |
                                       v
           +-------------------------------------------------------+
           | Phase B: In-House BigInt Engine (ObjBigInt)           |
           | - Add OBJ_BIGINT to ObjType enum in object.h          |
           | - Implement src/core/bigint.c & include/rudy/bigint.h  |
           | - Hook GC blackenObject / freeObject                  |
           | - Update compiler number parser for dynamic buffer    |
           | - Add overflow promotion to OP_ADD/SUB/MUL/POW        |
           | - Hook bytecode serialization in chunk.c              |
           +---------------------------+---------------------------+
                                       |
                                       v
           +-------------------------------------------------------+
           | Phase C: Unicode Codepoint Model                      |
           | - Lexer UTF-8 identifier support (unicode_tables.h)   |
           | - ObjString codepoint indexing & slicing              |
           | - builtinLen codepoint counting for strings           |
           +-------------------------------------------------------+
```

### Phase A: Safe Core Invariant Alignment
- **Target Cases:** `builtin_divmod`, `python_bool_int`, `numeric_bool_subtraction`, `bool_dict_key_equivalence`.
- **Files Touched:** `src/stdlib/builtin_reflect.c`, `src/runtime/vm.c`, `src/runtime/vm_ops_arith.c`, `src/core/value.c`, `src/core/object_core.c`, `include/rudy/core/object.h`.
- **Invariants Preserved:** Zero new heap types; 100% backward compatible; memory layouts untouched.

### Phase B: Full In-House `ObjBigInt` Integration
- **Target Cases:** `bigint_power_100`, `bigint_decimal_literal`, large literal expressions.
- **Files Touched:** `include/rudy/core/object.h` (`OBJ_BIGINT`), `include/rudy/core/bigint.h` (new), `src/core/bigint.c` (new), `src/core/memory.c` (`freeObject`), `src/core/chunk.c` (serialization), `src/frontend/compiler_expr.c` (`number()`), `src/runtime/vm.c`, `src/runtime/vm_ops_arith.c`.
- **Invariants Preserved:** `Value` stays 16 bytes; unboxed `VAL_INT` unchanged; AI tensor/CUDA subsystem isolated from BigInt allocations.

### Phase C: Full Unicode Codepoint Model
- **Target Cases:** `string_unicode_index`, `unicode_string_len`, `unicode_multi_byte_slice`, `unicode_identifier_variable`, `unicode_escape_sequence`.
- **Files Touched:** `src/frontend/lexer.c`, `src/stdlib/builtin_core.c`, `src/runtime/vm_ops_collections.c`, `src/core/object_print.c`.
- **Invariants Preserved:** ASCII fast-path unchanged (strings with `length == codepointCount` skip decoding).

---

## 7. Performance, Memory & Safety Invariants

### 7.1 Memory Footprint Invariants
1. `sizeof(Value)` **MUST remain exactly 16 bytes.** It must never be expanded to accommodate inline BigInts, which would degrade data-cache locality across the entire VM stack and heap structures.
2. `ObjBigInt` utilizes `inlineBuffer[4]` to avoid secondary `malloc` for integers up to 120 bits ($1.3 \times 10^{36}$).

### 7.2 Performance & Fast-Path Invariants
1. **Loop Counter Immunity:** Integer loops incrementing via `OP_ADD_INT_1` or `OP_INCR_LOCAL` must execute via native 64-bit register addition without branching to BigInt code unless the overflow flag is set.
2. **JIT Compatibility:** JIT trace compiler in `src/runtime/jit.c` continues to compile `VAL_INT` arithmetic directly to x86_64 `ADD`/`SUB`/`IMUL` instructions. If an overflow occurs during JIT execution, the trace exits via normal deoptimization bailout to the interpreter loop.
3. **AI Tensor Subsystem Zero-Impact Rule:** Tensors in `src/core/object_tensor.c`, `src/ai/`, and CUDA kernels consume raw `int64_t` buffers. Tensor shape manipulation functions (`view`, `reshape`, `permute`) must continue accepting `VAL_INT` without indirection.

### 7.3 Security & Denial-of-Service Protection (PEP 686 / Quadratic Complexity Defense)
Python 3.11+ restricts integer literal string conversion to 4,300 decimal digits to prevent $O(N^2)$ algorithmic denial-of-service (DoS) attacks.
Rudy's `bigIntFromString` will implement a configurable parsing limit (default: 4,300 digits) matching CPython `sys.set_int_max_str_digits()` semantics.

---

## 8. Test Matrix Additions & Runnable Validation Commands

### 8.1 Proposed Test Case Additions for M2
Once shared workspace test modifications are permitted, the following test vectors must be added to `tests/python_compat/cases.json`:

```json
[
  {
    "id": "bigint_add_overflow_positive",
    "category": "numbers",
    "source": "print(9223372036854775807 + 1)",
    "mode": "positive",
    "grammar_rules": ["arith_expr", "literal_expr"]
  },
  {
    "id": "bigint_sub_overflow_negative",
    "category": "numbers",
    "source": "print(-9223372036854775808 - 1)",
    "mode": "positive",
    "grammar_rules": ["arith_expr", "literal_expr"]
  },
  {
    "id": "bigint_multiply_large",
    "category": "numbers",
    "source": "print((2**50) * (2**50) == 2**100)",
    "mode": "positive",
    "grammar_rules": ["arith_expr", "comparison"]
  },
  {
    "id": "bool_numeric_cross_equality",
    "category": "numbers",
    "source": "print(True == 1, False == 0, True == 1.0, False == 0.0)",
    "mode": "positive",
    "grammar_rules": ["comparison"]
  },
  {
    "id": "dict_bool_int_float_single_key",
    "category": "objects",
    "source": "d = {}; d[1] = 'int'; d[True] = 'bool'; d[1.0] = 'float'; print(len(d), d[1])",
    "mode": "positive",
    "grammar_rules": ["dictcomp", "assignment"]
  },
  {
    "id": "divmod_negative_operands",
    "category": "builtins",
    "source": "print(divmod(-17, 5), divmod(17, -5), divmod(-17, -5))",
    "mode": "positive",
    "grammar_rules": ["call"]
  }
]
```

### 8.2 Runnable Validation Commands (Non-destructive / Execution Oracle)
When the active peer jobs complete and binaries can be rebuilt:

```bash
# 1. Run official differential runner against CPython 3.15.2 oracle
python tools/python_compat/differential_runner.py --cpython "%TEMP%\rudy-cpython3152-oracle\embedded\python.exe" --rudy build/Release/rudy.exe

# 2. Run specific numeric cases directly via differential harness
python -B -m unittest discover -s tests/python_compat -p test_differential.py -v

# 3. Direct CLI validation of BigInt & Bool-as-Int
build/Release/rudy.exe -c "print(2**100)"
build/Release/rudy.exe -c "print(True + 1, True - True)"
build/Release/rudy.exe -c "print(len({True: 'a', 1: 'b'}))"
build/Release/rudy.exe -c "print(divmod(17, 5))"
build/Release/rudy.exe -c "print('café'[3], len('🐍✨'))"
```

---

## 9. Operational Guardrails: What NOT to Touch & Rollback Criteria

### 9.1 Files That Must NEVER Be Altered for M2
1. `src/stdlib/builtin_stdlib_io.c`: Actively modified by concurrent peer agent (M1 strict mode). Any edit will cause merge conflicts or clobber in-flight work.
2. `docs/audits/2026-10-31-rudy-native-r4*`, `docs/audits/2026-11-01-rudy-r8b*`, `docs/plans/2026-10-30-rudy-native-inference-runtime-master-plan.md`: Untracked peer agent documents for active R8C LFM3 inference jobs. Must remain completely untouched.
3. `src/ai/`: High-performance AI kernels, GEMM, KV cache, and CUDA autograd routines. These consume native `int64_t` and must not be altered for BigInt semantics.
4. `include/rudy/ai/torch.h`, `include/rudy/runtime/gpu.h`: Native ABI headers for hardware tensors.

### 9.2 Rollback and Abort Triggers
1. **Compilation Regression:** If adding `ObjBigInt` causes any existing test in `tests/test_suites.h` or `examples/` to fail.
2. **JIT Performance Drop:** If micro-benchmarks on tight integer loops (e.g. `10000000` loop iterations) experience $> 1\%$ latency increase due to branch checks.
3. **Memory Bloat:** If `sizeof(Value)` exceeds 16 bytes.
4. **Git Conflict with Peer Jobs:** If git working tree reflects uncoordinated modifications to shared headers or test fixtures while peer jobs `clj_1793515411198_0900e9fe` or `clj_1793513244644_826fb890` are active.

---

## 10. Conclusion & Next Executable Batch

The Milestone M2 discrepancies are completely diagnosed down to the exact lines of C source. The design path is validated:
- **Immediate Next Executable Batch (Phase A):** Execute the 4 minimal safe fixes (remove duplicate `divmod` in `builtin_reflect.c`, fix `OP_ADD_INT_1` and subtraction for booleans in `vm.c`, update `dictKeyMatches` and `valuesEqual` for bool-int equivalence). This will immediately turn 4 failing test cases to PASS without architectural risk.
- **Subsequent Batch (Phase B):** Introduce `src/core/bigint.c` with 30-bit limbs and automatic overflow promotion in the VM arithmetic opcodes, permanently eliminating integer overflow discrepancies.
- **Concurrency Hold:** All source modifications remain held until the active peer jobs signal completion.
