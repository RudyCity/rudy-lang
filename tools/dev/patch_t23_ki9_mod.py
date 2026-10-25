#!/usr/bin/env python3
"""Task 23 / KI-9: Python-parity `%` for ints (sign of the divisor).

- vm.c OP_MODULO int fast path: C `%` truncates (sign of dividend). Python
  takes the divisor's sign: m += bv when m != 0 and sign(m) != sign(bv).
  Special-case INT64_MIN % -1 (mathematically 0, but C UB).
- jit.c OP_MODULO codegen: x86 IDIV truncates too. Side-exit to the
  interpreter whenever either operand is negative (the interpreter is
  floor-correct); non-negative operands keep the fast native path.
  Also adds the missing CC_S condition-code define.
"""
import os, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(ROOT))

def read(p):
    with open(p, "r", encoding="utf-8", newline="") as f:
        return f.read()

def write(p, s):
    with open(p, "w", encoding="utf-8", newline="") as f:
        f.write(s)

vm_path = os.path.join(ROOT, "src", "runtime", "vm.c")
jit_path = os.path.join(ROOT, "src", "runtime", "jit.c")

# ---------- vm.c: interpreter OP_MODULO ----------
vm = read(vm_path)
old = """            case OP_MODULO: {
                Value b = vm.stackTop[-1];
                Value a = vm.stackTop[-2];
                if (IS_INT(a) && IS_INT(b) && b.as.integer != 0) {
                    vm.stackTop[-2] = INT_VAL(a.as.integer % b.as.integer);
                    vm.stackTop--;
                    break;
                }"""
new = """            case OP_MODULO: {
                Value b = vm.stackTop[-1];
                Value a = vm.stackTop[-2];
                if (IS_INT(a) && IS_INT(b) && b.as.integer != 0) {
                    int64_t av = a.as.integer, bv = b.as.integer;
                    /* KI-9: Python %% takes the divisor's sign; C %% truncates
                     * toward zero. INT64_MIN %% -1 is mathematically 0 (C UB),
                     * so special-case it. */
                    int64_t m = (av == INT64_MIN && bv == -1) ? 0 : av % bv;
                    if (m != 0 && ((m < 0) != (bv < 0))) m += bv;
                    vm.stackTop[-2] = INT_VAL(m);
                    vm.stackTop--;
                    break;
                }"""
if old in vm:
    vm = vm.replace(old, new, 1)
    write(vm_path, vm)
    print("vm.c: OP_MODULO patched")
elif "KI-9: Python" in vm:
    print("vm.c: already patched")
else:
    sys.exit("vm.c: OP_MODULO pattern NOT FOUND")

# ---------- jit.c: CC_S + side-exits ----------
jit = read(jit_path)
if "#define CC_S " not in jit:
    oldcc = "#define CC_E  0x4\n"
    assert oldcc in jit, "CC_E anchor not found"
    jit = jit.replace(oldcc, oldcc + "#define CC_S  0x8\n", 1)
    print("jit.c: CC_S defined")

oldjit = """            case OP_MODULO: {
                emitLoad64(e, RSCRATCH1, RRSP, NAT_OFF_PL(d - 1));
                emitOpRR(e, 0x85, RSCRATCH1, RSCRATCH1);
                size_t jz = emitJcc(e, CC_E);
                if (!exitAdd(off, (uint32_t)d, jz)) return 0;
                emitLoad64(e, RRAX, RRSP, NAT_OFF_PL(d - 2));
                emitCqo(e);
                emitIdivR10(e);"""
newjit = """            case OP_MODULO: {
                emitLoad64(e, RSCRATCH1, RRSP, NAT_OFF_PL(d - 1));
                emitOpRR(e, 0x85, RSCRATCH1, RSCRATCH1);
                size_t jz = emitJcc(e, CC_E);
                if (!exitAdd(off, (uint32_t)d, jz)) return 0;
                /* KI-9: x86 IDIV truncates, Python % follows the divisor's
                 * sign. Side-exit to the interpreter (floor-correct there)
                 * whenever either operand is negative; the native path keeps
                 * handling the common non-negative case. */
                emitOpRR(e, 0x85, RSCRATCH1, RSCRATCH1);   /* test b, b */
                size_t jsb = emitJcc(e, CC_S);
                if (!exitAdd(off, (uint32_t)d, jsb)) return 0;
                emitLoad64(e, RRAX, RRSP, NAT_OFF_PL(d - 2));
                emitOpRR(e, 0x85, RRAX, RRAX);             /* test a, a */
                size_t jsa = emitJcc(e, CC_S);
                if (!exitAdd(off, (uint32_t)d, jsa)) return 0;
                emitCqo(e);
                emitIdivR10(e);"""
if oldjit in jit:
    jit = jit.replace(oldjit, newjit, 1)
    write(jit_path, jit)
    print("jit.c: OP_MODULO codegen patched")
elif "KI-9: x86 IDIV truncates" in jit:
    print("jit.c: already patched")
else:
    sys.exit("jit.c: OP_MODULO codegen pattern NOT FOUND")

if "case OP_FLOOR_DIVIDE" in jit:
    print("NOTE: jit.c also has OP_FLOOR_DIVIDE codegen - check separately")
else:
    print("jit.c: no OP_FLOOR_DIVIDE codegen (interpreter handles it)")
print("OK")
