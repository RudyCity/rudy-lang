#!/usr/bin/env python3
"""Task 23 / P1-8: fix KI-14 (negative range step) and KI-15 (fold // and %).

KI-14: compiler_stmt.c for-range 3-arg condition was hard-coded `var < stop`,
so a negative step iterated zero times. New condition:
    (step < 0) ? (var > stop) : (var < stop)
built from existing ops (JIT-visible, stack-balanced).

KI-15: tryFoldBinary folded `//` with C truncating division and `%` with C
remainder. Python semantics: `//` floors (sign of divisor), `%` follows the
divisor. Guard INT64_MIN / -1 (C UB) and 0 divisor (skip fold, let runtime
raise).
"""
import os, re, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(ROOT))  # tools/dev -> repo root

def read(p):
    with open(p, "r", encoding="utf-8", newline="") as f:
        return f.read()

def write(p, s):
    with open(p, "w", encoding="utf-8", newline="") as f:
        f.write(s)

expr_path = os.path.join(ROOT, "src", "frontend", "compiler_expr.c")
stmt_path = os.path.join(ROOT, "src", "frontend", "compiler_stmt.c")

# ---------- Patch 1: tryFoldBinary floor-correct // and % ----------
expr = read(expr_path)
old_div = """            case TOKEN_SLASH_SLASH:
                if (r != 0) { folded = INT_VAL(l / r); canFold = true; }
                break;"""
new_div = """            case TOKEN_SLASH_SLASH:
                /* KI-15: Python `//` floors toward negative infinity; C `/`
                 * truncates toward zero. Guard INT64_MIN / -1 (C UB). */
                if (r != 0 && !(l == INT64_MIN && r == -1)) {
                    int64_t q = l / r;
                    if ((l % r) != 0 && ((l < 0) != (r < 0))) q -= 1;
                    folded = INT_VAL(q); canFold = true;
                }
                break;"""
old_mod = """            case TOKEN_PERCENT:
                if (r != 0) { folded = INT_VAL(l % r); canFold = true; }
                break;"""
new_mod = """            case TOKEN_PERCENT:
                /* KI-15: Python `%` takes the sign of the divisor; C `%`
                 * takes the sign of the dividend. Guard INT64_MIN % -1 (UB). */
                if (r != 0 && !(l == INT64_MIN && r == -1)) {
                    int64_t m = l % r;
                    if (m != 0 && ((m < 0) != (r < 0))) m += r;
                    folded = INT_VAL(m); canFold = true;
                }
                break;"""

changed = 0
if old_div in expr:
    expr = expr.replace(old_div, new_div, 1); changed += 1
elif new_div in expr:
    print("expr: floor-div fold already patched")
else:
    sys.exit("expr: TOKEN_SLASH_SLASH fold pattern NOT FOUND")
if old_mod in expr:
    expr = expr.replace(old_mod, new_mod, 1); changed += 1
elif new_mod in expr:
    print("expr: modulo fold already patched")
else:
    sys.exit("expr: TOKEN_PERCENT fold pattern NOT FOUND")
write(expr_path, expr)
print(f"expr patched ({changed} hunks)")

# ---------- Patch 2: for-range 3-arg condition ----------
stmt = read(stmt_path)
old_cond = """        } else {
            // Condition: var < stop
            emitBytes(OP_GET_LOCAL, (uint8_t)varSlot);
            emitBytes(OP_GET_LOCAL, (uint8_t)stopSlot);
            emitByte(OP_LESS);
            exitJump = emitJump(OP_JUMP_IF_FALSE);
            emitByte(OP_POP);
        }"""
new_cond = """        } else {
            /* KI-14: a negative step must count DOWN, so the loop condition
             * is (step < 0) ? (var > stop) : (var < stop). Previously the
             * condition was hard-coded `var < stop`, making range(5, 0, -1)
             * iterate zero times. Built from existing ops so the JIT sees
             * only opcodes it already knows; stack-balanced. */
            emitBytes(OP_GET_LOCAL, (uint8_t)stepSlot);
            emitConstant(INT_VAL(0));
            emitByte(OP_LESS);
            int gtJump = emitJump(OP_JUMP_IF_FALSE);
            emitByte(OP_POP);                       /* step < 0 is true */
            emitBytes(OP_GET_LOCAL, (uint8_t)varSlot);
            emitBytes(OP_GET_LOCAL, (uint8_t)stopSlot);
            emitByte(OP_GREATER);
            int condEnd = emitJump(OP_JUMP);
            patchJump(gtJump);
            emitByte(OP_POP);                       /* step < 0 is false */
            emitBytes(OP_GET_LOCAL, (uint8_t)varSlot);
            emitBytes(OP_GET_LOCAL, (uint8_t)stopSlot);
            emitByte(OP_LESS);
            patchJump(condEnd);
            exitJump = emitJump(OP_JUMP_IF_FALSE);
            emitByte(OP_POP);
        }"""

if old_cond in stmt:
    stmt = stmt.replace(old_cond, new_cond, 1)
    write(stmt_path, stmt)
    print("stmt patched (1 hunk)")
elif "KI-14: a negative step must count DOWN" in stmt:
    print("stmt: for-range condition already patched")
else:
    sys.exit("stmt: for-range condition pattern NOT FOUND")

print("OK")
