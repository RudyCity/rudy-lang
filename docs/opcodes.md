# Rudy Opcodes — Reference

Every instruction executed by the Rudy VM is a single byte from the
[OpCode enum](../include/rudy/opcode.h). This document is the
authoritative reference: when the source disagrees with this file, this
file wins.

> **Reading the tables.** Each entry shows the **mnemonic** (the enum
> name), the **operand** format (if any), and the **stack effect** in
> the form `[ before ] -> [ after ]`. The stack grows upward; "consume"
> means pop, "produce" means push.

## 1. Literals and stack manipulation

| Opcode              | Operands | Stack effect        | Description |
|---------------------|----------|---------------------|-------------|
| `OP_CONSTANT`       | u16 idx  | `... -> ..., c`     | Push the constant at `chunk.constants[idx]`. |
| `OP_NONE`           | —        | `... -> ..., None`  | Push the singleton `None`. |
| `OP_TRUE`           | —        | `... -> ..., True`  | Push `True`. |
| `OP_FALSE`          | —        | `... -> ..., False` | Push `False`. |
| `OP_POP`            | —        | `..., v -> ...`     | Pop and discard the top value. |
| `OP_DUP`            | —        | `..., v -> ..., v, v` | Duplicate the top value. |

## 2. Local, global, and upvalue access

| Opcode              | Operands | Stack effect | Description |
|---------------------|----------|--------------|-------------|
| `OP_GET_LOCAL`      | u8 slot  | `... -> ..., v`     | Push the local at `stack[slot]`. |
| `OP_SET_LOCAL`      | u8 slot  | `..., v -> ..., v`  | Write the top value to `stack[slot]` (does not pop). |
| `OP_INCR_LOCAL`     | u8 slot  | `... -> ...`        | `stack[slot] += 1` in place. |
| `OP_DECR_LOCAL`     | u8 slot  | `... -> ...`        | `stack[slot] -= 1` in place. |
| `OP_GET_GLOBAL`     | u16 idx  | `... -> ..., v`     | Push `globals[name(idx)]`. |
| `OP_SET_GLOBAL`     | u16 idx  | `..., v -> ..., v`  | Write `globals[name(idx)] = v` (does not pop). |
| `OP_GET_GLOBAL_SLOT`| u16 idx  | `... -> ..., v`     | Fast-path global read; `idx` is a precomputed slot. |
| `OP_SET_GLOBAL_SLOT`| u16 idx  | `..., v -> ..., v`  | Fast-path global write. |
| `OP_DEFINE_GLOBAL`  | u16 idx  | `..., v -> ...`     | Define a new global; throws if it already exists. |
| `OP_GET_UPVALUE`    | u8 idx   | `... -> ..., v`     | Read the enclosing-function upvalue at `idx`. |
| `OP_SET_UPVALUE`    | u8 idx   | `..., v -> ..., v`  | Write the enclosing-function upvalue at `idx`. |

## 3. Comparisons

All comparison opcodes pop **two** values and push a single boolean.

| Opcode              | Operands | Stack effect | Description |
|---------------------|----------|--------------|-------------|
| `OP_EQUAL`          | —        | `..., a, b -> ..., (a == b)` | Numeric / structural equality. |
| `OP_NOT_EQUAL`      | —        | `..., a, b -> ..., (a != b)` | |
| `OP_GREATER`        | —        | `..., a, b -> ..., (a > b)`  | |
| `OP_GREATER_EQUAL`  | —        | `..., a, b -> ..., (a >= b)` | |
| `OP_LESS`           | —        | `..., a, b -> ..., (a < b)`  | |
| `OP_LESS_EQUAL`     | —        | `..., a, b -> ..., (a <= b)` | |
| `OP_IN`             | —        | `..., a, b -> ..., (a in b)` | Membership test. |

## 4. Arithmetic

| Opcode         | Operands | Stack effect | Description |
|----------------|----------|--------------|-------------|
| `OP_ADD`       | —        | `..., a, b -> ..., (a + b)`  | `+` |
| `OP_SUBTRACT`  | —        | `..., a, b -> ..., (a - b)`  | `-` |
| `OP_MULTIPLY`  | —        | `..., a, b -> ..., (a * b)`  | `*` |
| `OP_DIVIDE`    | —        | `..., a, b -> ..., (a / b)`  | `/` (always float result) |
| `OP_MODULO`    | —        | `..., a, b -> ..., (a % b)`  | `%` |
| `OP_POWER`     | —        | `..., a, b -> ..., (a ** b)` | `**` |
| `OP_MATMUL`    | —        | `..., a, b -> ..., (a @ b)`  | `@` (matrix multiply for tensors) |
| `OP_NEGATE`    | —        | `..., a -> ..., (-a)`        | Unary `-` |
| `OP_NOT`       | —        | `..., a -> ..., (not a)`     | Unary `not` |

## 5. Control flow

| Opcode              | Operands     | Stack effect | Description |
|---------------------|--------------|--------------|-------------|
| `OP_JUMP`           | u16 offset   | `... -> ...`             | Unconditional forward jump. |
| `OP_JUMP_IF_FALSE`  | u16 offset   | `..., v -> ...`          | Pop; if falsy, jump. |
| `OP_JUMP_IF_TRUE`   | u16 offset   | `..., v -> ...`          | Pop; if truthy, jump. |
| `OP_LOOP`           | u16 offset   | `... -> ...`             | Unconditional **backward** jump. |

Jump offsets are **byte offsets from the next instruction**, not the
current one.

## 6. Functions, closures, calls

| Opcode            | Operands             | Stack effect | Description |
|-------------------|----------------------|--------------|-------------|
| `OP_CALL`         | u8 argc              | `..., callee, args... -> ..., result` | Invoke `callee` with `argc` arguments. |
| `OP_CLOSURE`      | u16 const, u8 nu, [u8]×2×nu | `... -> ..., closure` | Build a closure object. The two u8s per upvalue are (isLocal, index). |
| `OP_CLOSE_UPVALUE`| —                    | `..., v -> ...` | Close the upvalue pointing at `v`. |
| `OP_RETURN`       | —                    | `..., v -> ...` | Pop current frame; push `v` to caller. |
| `OP_YIELD`        | —                    | `..., v -> caller_frame, v` | Suspend the current generator; the value is the next element of the iteration. |

## 7. Collections and indexing

| Opcode          | Operands     | Stack effect | Description |
|-----------------|--------------|--------------|-------------|
| `OP_BUILD_LIST` | u8 n         | `..., v1, ..., vn -> ..., list` | Build a list from the top `n` values. |
| `OP_BUILD_DICT` | u8 n         | `..., k1, v1, ..., kn, vn -> ..., dict` | Build a dict from the top `2n` values (k/v pairs). |
| `OP_GET_INDEX`  | —            | `..., obj, idx -> ..., value` | `obj[idx]`. |
| `OP_SET_INDEX`  | —            | `..., obj, idx, v -> ..., v` | `obj[idx] = v`. |
| `OP_SLICE`      | u8 n         | `..., obj, [start, stop, step] -> ..., sub` | Three-item slice (any may be `None`). |
| `OP_UNPACK`     | u8 n         | `..., iterable -> ..., v1, ..., vn` | Unpack an iterable of length `n`. |

## 8. OOP, classes, methods

| Opcode            | Operands | Stack effect | Description |
|-------------------|----------|--------------|-------------|
| `OP_CLASS`        | u16 name | `..., superclass? -> ..., class` | Create a class with the named global as the class name. |
| `OP_INHERIT`      | —        | `..., subclass, superclass -> ...` | Wire `superclass` into `subclass.methods`. |
| `OP_METHOD`       | u16 name | `..., class, closure -> ...` | Bind `closure` as a method on `class`. |
| `OP_GET_PROPERTY` | u16 name | `..., instance -> ..., value` | `instance.name`. |
| `OP_SET_PROPERTY` | u16 name | `..., instance, v -> ..., v` | `instance.name = v`. |
| `OP_GET_SUPER`    | u16 name | `..., instance -> ..., value` | Look up `name` in `instance.klass.super`. |
| `OP_INVOKE`       | u16 name, u8 argc | `..., instance, args... -> ..., result` | `instance.name(args)`. |
| `OP_SUPER_INVOKE` | u16 name, u8 argc | `..., instance, args... -> ..., result` | Like `OP_INVOKE` but skips the receiver's own method table. |
| `OP_GET_ATTR`     | u16 name | `..., obj -> ..., value` | Generic attribute access (used by FFI and modules). |
| `OP_CALL_METHOD`  | u8 argc  | `..., obj, name, args... -> ..., result` | Dynamic-dispatch method call. |

Method dispatch on these opcodes is served by a generation-guarded monomorphic
inline cache (P1-3): `MicMethodEntry vm.micMethods[512]`, keyed by (class,
interned method name), valid while `vm.methodGen` is unchanged. Every
class-method-table mutation (`OP_METHOD`, attribute set on a class,
inheritance, reflect `setattr`) bumps the generation, so redefined methods are
picked up on the very next access. Instance-field access is intentionally NOT
cached: the `ObjInstance` fast array holds at most 4 fields (an inline
pointer-compare scan, already optimal at that size) and overflow fields live
in a hash table.

## 9. Exceptions

| Opcode         | Operands | Stack effect | Description |
|----------------|----------|--------------|-------------|
| `OP_TRY`       | u16 from, u16 to, u16 handler | `... -> ...` | Push a try-frame covering `[from, to)`, jumping to `handler` on raise. |
| `OP_POP_TRY`   | —        | `... -> ...` | Pop the most recent try-frame. |
| `OP_RAISE`     | —        | `..., v -> ...` | Raise `v` as an exception. |

## 10. Module system and I/O

| Opcode           | Operands | Stack effect | Description |
|------------------|----------|--------------|-------------|
| `OP_PRINT`       | —        | `..., v -> ...` | Call `print(v)` (with newline). |
| `OP_IMPORT`      | u16 name | `... -> ..., module` | `import name`. |
| `OP_IMPORT_FROM` | u16 name | `... -> ..., value` | `from module import name`. |

---

## Operand encoding

* **u8** — single byte, unsigned. Used for slot indices and small
  integer counts (e.g. number of arguments in a call).
* **u16** — two bytes, **little-endian**, unsigned. Used for constant
  pool indices and jump offsets. Allows a chunk to address up to 65,536
  constants and to jump ±32,767 bytes. If a chunk needs more than 65,536
  constants, the compiler fails at compile time with "too many
  constants in one chunk".

## See also

* `include/rudy/opcode.h` — the canonical enum.
* `src/vm.c` — the dispatch loop (`run()`).
* `src/compiler.c` — bytecode emission.
* `src/chunk.c` — chunk/constant-pool management.
* `docs/jit.md` — how the JIT rewrites opcodes to native code.
