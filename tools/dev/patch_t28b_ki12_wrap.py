#!/usr/bin/env python3
"""T28b / KI-12: int64 wrap-around by design, UB eliminated.

Interpreter int fast paths (add/sub/mul/negate/inc/dec), the fused add
helper, the power square-and-multiply loop, compile-time folding and
INT64_MIN // -1 all previously relied on C signed-overflow UB. They now
define the two's-complement wrap explicitly (C/Go/Java semantics; the
JIT already wraps in hardware and side-exits floor-div).

CRLF-aware and idempotent (ALREADY detection; exactly-once edits).
"""
import os
import sys


def load(path):
    raw = open(path, "rb").read().decode("utf-8")
    crlf = "\r\n" in raw
    return (raw.replace("\r\n", "\n") if crlf else raw), crlf


def save(path, text, crlf):
    if crlf:
        text = text.replace("\n", "\r\n")
    open(path, "wb").write(text.encode("utf-8"))


def find1(text, marker, label):
    n = text.count(marker)
    if n != 1:
        raise SystemExit("MISS %s: count=%d" % (label, n))
    return text.index(marker)


def sub(text, old, new, label):
    find1(text, old, label)
    return text.replace(old, new, 1)


def subn(text, old, new, n, label):
    c = text.count(old)
    if c != n:
        raise SystemExit("MISS %s: count=%d expected=%d" % (label, c, n))
    return text.replace(old, new)


def main():
    base = sys.argv[1] if len(sys.argv) > 1 else "."

    # ---------------- vm.c: inline fast paths ----------------
    p = os.path.join(base, "src/runtime/vm.c")
    text, crlf = load(p)
    if "0 - (uint64_t)top->as.integer" in text:
        print("ALREADY vm.c")
    else:
        text = sub(text,
                   "if (LIKELY(a.type == VAL_INT && b.type == VAL_INT)) { vm.stackTop[-2].as.integer += b.as.integer; vm.stackTop--; break; }",
                   "if (LIKELY(a.type == VAL_INT && b.type == VAL_INT)) { vm.stackTop[-2].as.integer = (int64_t)((uint64_t)vm.stackTop[-2].as.integer + (uint64_t)b.as.integer); vm.stackTop--; break; } /* KI-12: wrap */",
                   "vm.c:OP_ADD")
        text = sub(text,
                   "if (LIKELY(a.type == VAL_INT && b.type == VAL_INT)) { vm.stackTop[-2].as.integer -= b.as.integer; vm.stackTop--; break; }",
                   "if (LIKELY(a.type == VAL_INT && b.type == VAL_INT)) { vm.stackTop[-2].as.integer = (int64_t)((uint64_t)vm.stackTop[-2].as.integer - (uint64_t)b.as.integer); vm.stackTop--; break; } /* KI-12: wrap */",
                   "vm.c:OP_SUBTRACT")
        text = sub(text,
                   "if (LIKELY(a.type == VAL_INT && b.type == VAL_INT)) { vm.stackTop[-2] = INT_VAL(a.as.integer * b.as.integer); vm.stackTop--; break; }",
                   "if (LIKELY(a.type == VAL_INT && b.type == VAL_INT)) { vm.stackTop[-2] = INT_VAL((int64_t)((uint64_t)a.as.integer * (uint64_t)b.as.integer)); vm.stackTop--; break; } /* KI-12: wrap */",
                   "vm.c:OP_MULTIPLY")
        text = sub(text,
                   "top->as.integer = -top->as.integer;",
                   "top->as.integer = (int64_t)(0 - (uint64_t)top->as.integer); /* KI-12: wrap, INT64_MIN stays INT64_MIN */",
                   "vm.c:OP_NEGATE")
        text = sub(text,
                   "                    int64_t res = av / bv, rem = av % bv;\n"
                   "                    if ((av ^ bv) < 0 && rem != 0) res--;",
                   "                    int64_t res, rem;\n"
                   "                    if (av == INT64_MIN && bv == -1) { res = INT64_MIN; rem = 0; } /* KI-12: 2^63 wraps */\n"
                   "                    else { res = av / bv; rem = av % bv; }\n"
                   "                    if ((av ^ bv) < 0 && rem != 0) res--;",
                   "vm.c:OP_FLOOR_DIVIDE")
        text = sub(text,
                   "if (LIKELY(vm.stackTop[-1].type == VAL_INT)) vm.stackTop[-1].as.integer--;",
                   "if (LIKELY(vm.stackTop[-1].type == VAL_INT)) vm.stackTop[-1].as.integer = (int64_t)((uint64_t)vm.stackTop[-1].as.integer - (uint64_t)1); /* KI-12: wrap */",
                   "vm.c:OP_SUB_INT_1")
        text = sub(text,
                   "if (LIKELY(vm.stackTop[-1].type == VAL_INT)) vm.stackTop[-1].as.integer -= 2;",
                   "if (LIKELY(vm.stackTop[-1].type == VAL_INT)) vm.stackTop[-1].as.integer = (int64_t)((uint64_t)vm.stackTop[-1].as.integer - (uint64_t)2); /* KI-12: wrap */",
                   "vm.c:OP_SUB_INT_2")
        text = sub(text,
                   "if (LIKELY(vm.stackTop[-1].type == VAL_INT)) vm.stackTop[-1].as.integer++;",
                   "if (LIKELY(vm.stackTop[-1].type == VAL_INT)) vm.stackTop[-1].as.integer = (int64_t)((uint64_t)vm.stackTop[-1].as.integer + (uint64_t)1); /* KI-12: wrap */",
                   "vm.c:OP_ADD_INT_1")
        save(p, text, crlf)
        print("APPLIED vm.c")

    # ---------------- vm_ops_arith.c ----------------
    p = os.path.join(base, "src/runtime/vm_ops_arith.c")
    text, crlf = load(p)
    if "KI-12: INT64_MIN / -1" in text:
        print("ALREADY vm_ops_arith.c")
    else:
        text = subn(text,
                    "vm.stackTop[-1] = INT_VAL(a.as.integer - b.as.integer);",
                    "vm.stackTop[-1] = INT_VAL((int64_t)((uint64_t)a.as.integer - (uint64_t)b.as.integer)); /* KI-12: wrap */",
                    2, "arith:subtract-x2")
        text = subn(text,
                    "vm.stackTop[-1] = INT_VAL(a.as.integer * b.as.integer);",
                    "vm.stackTop[-1] = INT_VAL((int64_t)((uint64_t)a.as.integer * (uint64_t)b.as.integer)); /* KI-12: wrap */",
                    2, "arith:multiply-x2")
        text = sub(text,
                   "vm.stackTop[-2].as.integer = a.as.integer + b.as.integer;",
                   "vm.stackTop[-2].as.integer = (int64_t)((uint64_t)a.as.integer + (uint64_t)b.as.integer); /* KI-12: wrap */",
                   "arith:fused-add")
        text = sub(text,
                   "            if (exp % 2 == 1) res *= base;\n"
                   "            base *= base;",
                   "            if (exp % 2 == 1) res = (int64_t)((uint64_t)res * (uint64_t)base); /* KI-12: wrap */\n"
                   "            base = (int64_t)((uint64_t)base * (uint64_t)base); /* KI-12: wrap */",
                   "arith:power")
        text = sub(text,
                   "        int64_t av = AS_INT(a);\n"
                   "        int64_t res = av / bv;\n"
                   "        int64_t rem = av % bv;\n"
                   "        if ((av ^ bv) < 0 && rem != 0) res--;",
                   "        int64_t av = AS_INT(a);\n"
                   "        /* KI-12: INT64_MIN / -1 is C UB; the wrap rule gives INT64_MIN. */\n"
                   "        int64_t res, rem;\n"
                   "        if (av == INT64_MIN && bv == -1) { res = INT64_MIN; rem = 0; }\n"
                   "        else { res = av / bv; rem = av % bv; }\n"
                   "        if ((av ^ bv) < 0 && rem != 0) res--;",
                   "arith:floorDivide")
        save(p, text, crlf)
        print("APPLIED vm_ops_arith.c")

    # ---------------- compiler_expr.c: constant folding ----------------
    p = os.path.join(base, "src/frontend/compiler_expr.c")
    text, crlf = load(p)
    if "(uint64_t)l + (uint64_t)r" in text:
        print("ALREADY compiler_expr.c")
    else:
        text = sub(text,
                   "folded = INT_VAL(l + r); canFold = true; break;",
                   "folded = INT_VAL((int64_t)((uint64_t)l + (uint64_t)r)); canFold = true; break; /* KI-12: wrap */",
                   "fold:plus")
        text = sub(text,
                   "folded = INT_VAL(l - r); canFold = true; break;",
                   "folded = INT_VAL((int64_t)((uint64_t)l - (uint64_t)r)); canFold = true; break; /* KI-12: wrap */",
                   "fold:minus")
        text = sub(text,
                   "folded = INT_VAL(l * r); canFold = true; break;",
                   "folded = INT_VAL((int64_t)((uint64_t)l * (uint64_t)r)); canFold = true; break; /* KI-12: wrap */",
                   "fold:star")
        save(p, text, crlf)
        print("APPLIED compiler_expr.c")

    # ---------------- docs: KNOWN-ISSUES.md ----------------
    p = os.path.join(base, "benchmarks/KNOWN-ISSUES.md")
    text, crlf = load(p)
    if "RESOLVED 2026-10-26" in text and "wrap-around by design" in text:
        print("ALREADY docs")
    else:
        text = sub(text,
                   "### KI-12 — int64 overflow silently produces 0, no bignum (OPEN, by design?)",
                   "### KI-12 — int64 overflow silently produces 0, no bignum (RESOLVED 2026-10-26 \u2014 P2-9: wrap-around by design)",
                   "docs:ki12-header")
        text = sub(text,
                   "- Silent wrap-to-zero is worse than an overflow error. Repro: probes/p19_bigint.rdy\n",
                   "- Silent wrap-to-zero is worse than an overflow error.\n"
                   "- Repro: benchmarks/repro_p29_ki12_int64_wrap.rdy (replaces the\n"
                   "  stale probes/p19_bigint.rdy path, which no longer exists)\n"
                   "- RESOLVED (P2-9) \u2014 design decision: rudy ints are int64 and\n"
                   "  overflow WRAPS two's-complement style (C/Go/Java mainstream\n"
                   "  semantics); it never follows C's undefined-behavior rules.\n"
                   "  Every formerly-UB site now defines the wrap explicitly:\n"
                   "  OP_ADD/SUBTRACT/MULTIPLY inline fast paths, OP_NEGATE,\n"
                   "  OP_ADD_INT_1 / OP_SUB_INT_1 / OP_SUB_INT_2, the int branches in\n"
                   "  vmExecuteSubtract/Multiply, the fused add helper, vmExecutePower's\n"
                   "  square-and-multiply loop, compile-time folding (+,-,*), and\n"
                   "  INT64_MIN // -1 (now INT64_MIN by the wrap rule, in both the\n"
                   "  interpreter fast path and vmExecuteFloorDivide; the fold side was\n"
                   "  already guarded by KI-15). JIT traces wrap in hardware (defined)\n"
                   "  and side-exit floor-div to the interpreter, so traced and\n"
                   "  untraced results agree bit-for-bit. Bignum and an opt-in checked\n"
                   "  mode remain future options; abs(INT64_MIN) in the stdlib is\n"
                   "  noted as a related minor follow-up.\n",
                   "docs:ki12-body")
        save(p, text, crlf)
        print("APPLIED docs")

    print("PATCH-DONE")


if __name__ == "__main__":
    main()
