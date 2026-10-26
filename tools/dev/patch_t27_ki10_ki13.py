#!/usr/bin/env python3
"""Task 27 / P2-7: KI-10 (int * str both orders) + KI-13 (string relational compare).

CRLF-aware, idempotent, exactly-once pattern enforcement per edit.
"""
import sys

EDITS = [
    ("src/runtime/vm_ops_arith.c",
     "strcmp(AS_CSTRING(a), AS_CSTRING(b)) > 0",
     """        if (vmInvokeDunder1(a, "__gt__", b, &res)) {
            push(res);
            return true;
        }
    }
    if (IS_INT(a) && IS_INT(b)) {
        push(BOOL_VAL(AS_INT(a) > AS_INT(b)));
    } else if (IS_NUMBER(a) && IS_NUMBER(b)) {
        push(BOOL_VAL(AS_NUMBER(a) > AS_NUMBER(b)));
    } else {
        runtimeError("Operands must be numbers.");
        return false;
    }""",
     """        if (vmInvokeDunder1(a, "__gt__", b, &res)) {
            push(res);
            return true;
        }
    }
    if (IS_INT(a) && IS_INT(b)) {
        push(BOOL_VAL(AS_INT(a) > AS_INT(b)));
    } else if (IS_NUMBER(a) && IS_NUMBER(b)) {
        push(BOOL_VAL(AS_NUMBER(a) > AS_NUMBER(b)));
    } else if (IS_STRING(a) && IS_STRING(b)) {
        /* KI-13: Python compares strings lexicographically by code point;
         * UTF-8 byte order (strcmp) preserves code-point order. */
        push(BOOL_VAL(strcmp(AS_CSTRING(a), AS_CSTRING(b)) > 0));
    } else {
        runtimeError("Operands must be numbers.");
        return false;
    }"""),

    ("src/runtime/vm_ops_arith.c",
     "strcmp(AS_CSTRING(a), AS_CSTRING(b)) >= 0",
     """        if (vmInvokeDunder1(a, "__ge__", b, &res)) {
            push(res);
            return true;
        }
    }
    if (IS_INT(a) && IS_INT(b)) {
        push(BOOL_VAL(AS_INT(a) >= AS_INT(b)));
    } else if (IS_NUMBER(a) && IS_NUMBER(b)) {
        push(BOOL_VAL(AS_NUMBER(a) >= AS_NUMBER(b)));
    } else {
        runtimeError("Operands must be numbers.");
        return false;
    }""",
     """        if (vmInvokeDunder1(a, "__ge__", b, &res)) {
            push(res);
            return true;
        }
    }
    if (IS_INT(a) && IS_INT(b)) {
        push(BOOL_VAL(AS_INT(a) >= AS_INT(b)));
    } else if (IS_NUMBER(a) && IS_NUMBER(b)) {
        push(BOOL_VAL(AS_NUMBER(a) >= AS_NUMBER(b)));
    } else if (IS_STRING(a) && IS_STRING(b)) {
        /* KI-13: lexicographic <= */
        push(BOOL_VAL(strcmp(AS_CSTRING(a), AS_CSTRING(b)) >= 0));
    } else {
        runtimeError("Operands must be numbers.");
        return false;
    }"""),

    ("src/runtime/vm_ops_arith.c",
     "strcmp(AS_CSTRING(a), AS_CSTRING(b)) < 0",
     """        if (vmInvokeDunder1(a, "__lt__", b, &res)) {
            push(res);
            return true;
        }
    }
    if (IS_INT(a) && IS_INT(b)) {
        push(BOOL_VAL(AS_INT(a) < AS_INT(b)));
    } else if (IS_NUMBER(a) && IS_NUMBER(b)) {
        push(BOOL_VAL(AS_NUMBER(a) < AS_NUMBER(b)));
    } else {
        runtimeError("Operands must be numbers.");
        return false;
    }""",
     """        if (vmInvokeDunder1(a, "__lt__", b, &res)) {
            push(res);
            return true;
        }
    }
    if (IS_INT(a) && IS_INT(b)) {
        push(BOOL_VAL(AS_INT(a) < AS_INT(b)));
    } else if (IS_NUMBER(a) && IS_NUMBER(b)) {
        push(BOOL_VAL(AS_NUMBER(a) < AS_NUMBER(b)));
    } else if (IS_STRING(a) && IS_STRING(b)) {
        /* KI-13: lexicographic < */
        push(BOOL_VAL(strcmp(AS_CSTRING(a), AS_CSTRING(b)) < 0));
    } else {
        runtimeError("Operands must be numbers.");
        return false;
    }"""),

    ("src/runtime/vm_ops_arith.c",
     "strcmp(AS_CSTRING(a), AS_CSTRING(b)) <= 0",
     """        if (vmInvokeDunder1(a, "__le__", b, &res)) {
            push(res);
            return true;
        }
    }
    if (IS_INT(a) && IS_INT(b)) {
        push(BOOL_VAL(AS_INT(a) <= AS_INT(b)));
    } else if (IS_NUMBER(a) && IS_NUMBER(b)) {
        push(BOOL_VAL(AS_NUMBER(a) <= AS_NUMBER(b)));
    } else {
        runtimeError("Operands must be numbers.");
        return false;
    }""",
     """        if (vmInvokeDunder1(a, "__le__", b, &res)) {
            push(res);
            return true;
        }
    }
    if (IS_INT(a) && IS_INT(b)) {
        push(BOOL_VAL(AS_INT(a) <= AS_INT(b)));
    } else if (IS_NUMBER(a) && IS_NUMBER(b)) {
        push(BOOL_VAL(AS_NUMBER(a) <= AS_NUMBER(b)));
    } else if (IS_STRING(a) && IS_STRING(b)) {
        /* KI-13: lexicographic <= on the flipped pair */
        push(BOOL_VAL(strcmp(AS_CSTRING(a), AS_CSTRING(b)) <= 0));
    } else {
        runtimeError("Operands must be numbers.");
        return false;
    }"""),

    ("src/runtime/vm_ops_arith.c",
     "KI-10: Python accepts int * str in both operand orders.",
     """    } else if (IS_STRING(a) && IS_INT(b)) {
        ObjString* str = AS_STRING(a);
        int64_t count = AS_INT(b);
        if (count <= 0) {
            vm.stackTop--;
            vm.stackTop[-1] = OBJ_VAL(copyString("", 0));
        } else {
            int length = (int)(str->length * count);
            char* chars = ALLOCATE(char, length + 1);
            for (int64_t i = 0; i < count; i++) {
                memcpy(chars + (i * str->length), str->chars, str->length);
            }
            chars[length] = '\\0';
            ObjString* result = takeDynamicString(chars, length);
            vm.stackTop--;
            vm.stackTop[-1] = OBJ_VAL(result);
        }
    } else if (IS_LIST(a) && IS_INT(b)) {""",
     """    } else if (IS_STRING(a) && IS_INT(b)) {
        ObjString* str = AS_STRING(a);
        int64_t count = AS_INT(b);
        if (count <= 0) {
            vm.stackTop--;
            vm.stackTop[-1] = OBJ_VAL(copyString("", 0));
        } else {
            if (str->length > 0 && count > 2147483647 / (int64_t)str->length) {
                runtimeError("String repetition result too large.");
                return false;
            }
            int length = (int)(str->length * count);
            char* chars = ALLOCATE(char, length + 1);
            for (int64_t i = 0; i < count; i++) {
                memcpy(chars + (i * str->length), str->chars, str->length);
            }
            chars[length] = '\\0';
            ObjString* result = takeDynamicString(chars, length);
            vm.stackTop--;
            vm.stackTop[-1] = OBJ_VAL(result);
        }
    } else if (IS_INT(a) && IS_STRING(b)) {
        /* KI-10: Python accepts int * str in both operand orders. */
        ObjString* str = AS_STRING(b);
        int64_t count = AS_INT(a);
        if (count <= 0) {
            vm.stackTop--;
            vm.stackTop[-1] = OBJ_VAL(copyString("", 0));
        } else {
            if (str->length > 0 && count > 2147483647 / (int64_t)str->length) {
                runtimeError("String repetition result too large.");
                return false;
            }
            int length = (int)(str->length * count);
            char* chars = ALLOCATE(char, length + 1);
            for (int64_t i = 0; i < count; i++) {
                memcpy(chars + (i * str->length), str->chars, str->length);
            }
            chars[length] = '\\0';
            ObjString* result = takeDynamicString(chars, length);
            vm.stackTop--;
            vm.stackTop[-1] = OBJ_VAL(result);
        }
    } else if (IS_LIST(a) && IS_INT(b)) {"""),
]


VMC_EDITS = [
    ("src/runtime/vm.c",
     "KI-13: lexicographic compare in the fused path too",
     """#define FUSED_JUMP_OP(op, cond, numCond) \\
            case op: { \\
                uint16_t offset = READ_SHORT(); \\
                Value b = *(--vm.stackTop); \\
                Value a = *(--vm.stackTop); \\
                if (a.type == VAL_INT && b.type == VAL_INT) { \\
                    if (cond) frame->ip += offset; \\
                } else if (IS_NUMBER(a) && IS_NUMBER(b)) { \\
                    if (numCond) frame->ip += offset; \\
                } else if (!valuesEqual(a, b)) { \\
                    frame->ip += offset; \\
                } \\
                break; \\
            }
            FUSED_JUMP_OP(OP_JUMP_IF_NOT_GREATER, a.as.integer <= b.as.integer, AS_NUMBER(a) <= AS_NUMBER(b))
            FUSED_JUMP_OP(OP_JUMP_IF_NOT_LESS, a.as.integer >= b.as.integer, AS_NUMBER(a) >= AS_NUMBER(b))
            FUSED_JUMP_OP(OP_JUMP_IF_NOT_GREATER_EQUAL, a.as.integer < b.as.integer, AS_NUMBER(a) < AS_NUMBER(b))
            FUSED_JUMP_OP(OP_JUMP_IF_NOT_LESS_EQUAL, a.as.integer > b.as.integer, AS_NUMBER(a) > AS_NUMBER(b))""",
     """#define FUSED_JUMP_OP(op, cond, numCond, strCond) \\
            case op: { \\
                uint16_t offset = READ_SHORT(); \\
                Value b = *(--vm.stackTop); \\
                Value a = *(--vm.stackTop); \\
                if (a.type == VAL_INT && b.type == VAL_INT) { \\
                    if (cond) frame->ip += offset; \\
                } else if (IS_NUMBER(a) && IS_NUMBER(b)) { \\
                    if (numCond) frame->ip += offset; \\
                } else if (IS_STRING(a) && IS_STRING(b)) { \\
                    /* KI-13: lexicographic compare in the fused path too */ \\
                    const char* sa = AS_CSTRING(a); \\
                    const char* sb = AS_CSTRING(b); \\
                    if (strCond) frame->ip += offset; \\
                } else if (!valuesEqual(a, b)) { \\
                    frame->ip += offset; \\
                } \\
                break; \\
            }
            /* KI-13: strCond is the negation of the relational test on strcmp */
            FUSED_JUMP_OP(OP_JUMP_IF_NOT_GREATER, a.as.integer <= b.as.integer, AS_NUMBER(a) <= AS_NUMBER(b), strcmp(sa, sb) <= 0)
            FUSED_JUMP_OP(OP_JUMP_IF_NOT_LESS, a.as.integer >= b.as.integer, AS_NUMBER(a) >= AS_NUMBER(b), strcmp(sa, sb) >= 0)
            FUSED_JUMP_OP(OP_JUMP_IF_NOT_GREATER_EQUAL, a.as.integer < b.as.integer, AS_NUMBER(a) < AS_NUMBER(b), strcmp(sa, sb) < 0)
            FUSED_JUMP_OP(OP_JUMP_IF_NOT_LESS_EQUAL, a.as.integer > b.as.integer, AS_NUMBER(a) > AS_NUMBER(b), strcmp(sa, sb) > 0)"""),
]


DOCS_EDITS = [
    ("benchmarks/KNOWN-ISSUES.md",
     "KI-10 FIXED header",
     """### KI-10 — `int * str` order unsupported (OPEN)
- `"ab" * 3` works (matches Python); `3 * "ab"` raises TypeError E0201.
- Python allows both orders. Repro: probes/p17_strmul.rdy""",
     """### KI-10 — `int * str` order unsupported (FIXED 2026-10-26 — P2-7)
- `"ab" * 3` works (matches Python); `3 * "ab"` raises TypeError E0201.
- Python allows both orders. Repro: probes/p17_strmul.rdy
- FIXED (P2-7): vmExecuteMultiply handles IS_INT(a) && IS_STRING(b)
  (mirrored repeat path; both orders share an INT_MAX overflow guard -
  oversized repeats now raise a clean runtimeError instead of silent
  UB). Repro: benchmarks/repro_p27_ki10_ki13_string_ops.rdy"""),

    ("benchmarks/KNOWN-ISSUES.md",
     "KI-13 FIXED header",
     """### KI-13 — relational comparison of strings raises TypeError (OPEN)
- `"abc" < "abd"` -> TypeError E0201 "Operands must be numbers".
- Python compares lexicographically. Equality `==` on strings works.
- Repro: probes/p20_strcmp.rdy""",
     """### KI-13 — relational comparison of strings raises TypeError (FIXED 2026-10-26 — P2-7)
- `"abc" < "abd"` -> TypeError E0201 "Operands must be numbers".
- Python compares lexicographically. Equality `==` on strings works.
- Repro: probes/p20_strcmp.rdy
- FIXED (P2-7): vmExecute{Greater,GreaterEqual,Less,LessEqual} compare
  strings with strcmp (UTF-8 byte order preserves code-point order).
  The fused condition-jump opcodes (FUSED_JUMP_OP) needed the same fix:
  their valuesEqual fallback judged every non-equal non-number pair
  "condition false" (e.g. `if "a" > "":` always took the else branch).
  The JIT trace simulator already rejects non-numeric compares, so
  compiled traces are unaffected. Repro:
  benchmarks/repro_p27_ki10_ki13_string_ops.rdy"""),
]


def apply(path, marker, old, new):
    data = open(path, "rb").read().decode("utf-8")
    if marker in data:
        print(f"ALREADY {path} :: {marker}")
        return True
    crlf = "\r\n" in data
    if crlf:
        old = old.replace("\n", "\r\n")
        new = new.replace("\n", "\r\n")
    n = data.count(old)
    if n != 1:
        print(f"MISS {path} :: {marker} (pattern found {n}x)")
        return False
    data = data.replace(old, new, 1)
    open(path, "wb").write(data.encode("utf-8"))
    print(f"OK{'(crlf)' if crlf else ''} {path} :: {marker}")
    return True


def main():
    ok = True
    for path, marker, old, new in EDITS:
        ok &= apply(path, marker, old, new)
    for path, marker, old, new in VMC_EDITS:
        ok &= apply(path, marker, old, new)
    for path, marker, old, new in DOCS_EDITS:
        ok &= apply(path, marker, old, new)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
