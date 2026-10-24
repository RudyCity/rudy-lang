#!/usr/bin/env python3
"""P1-3 round 2: extend the OP_INVOKE fast path to all instances.

Round 1 gated PASS but method_call (+7.4%) suggested the mono path paid for
hash+probe without the fast-path saving (the vm.c fast path only fired for
field-less instances; Counter has 1 field). This round:
  - vmInvokeMethodFast now does the shadow checks itself (field array scan +
    overflow-table guard) and is called for EVERY instance receiver.
  - vm.c OP_INVOKE calls it unconditionally for instances; on miss it falls
    back to invoke() exactly as before.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

edits_done = []
misses = []


def read(p):
    with open(p, "rb") as f:
        return f.read()


def write_atomic(p, data):
    tmp = p + ".patchtmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, p)


def sub(path, old, new, label):
    p = os.path.join(ROOT, path)
    data = read(p)
    new_lf = new.encode("utf-8")
    new_crlf = new.replace("\n", "\r\n").encode("utf-8")
    if new_lf in data or new_crlf in data:
        edits_done.append("SKIP (already applied): %s" % label)
        return
    old_lf = old.encode("utf-8")
    if old_lf in data:
        data = data.replace(old_lf, new_lf, 1)
        write_atomic(p, data)
        edits_done.append("OK: %s" % label)
        return
    old_crlf = old.replace("\n", "\r\n").encode("utf-8")
    if old_crlf in data:
        data = data.replace(old_crlf, new_crlf, 1)
        write_atomic(p, data)
        edits_done.append("OK (crlf): %s" % label)
        return
    misses.append("%s: %s" % (path, label))


sub(
    "src/runtime/vm_call.c",
    """int vmInvokeMethodFast(ObjString* name, int argCount) {
    Value receiver = vm.stackTop[-argCount - 1];
    if (!IS_INSTANCE(receiver)) return 0;
    ObjInstance* instance = AS_INSTANCE(receiver);
    MicMethodEntry* e = vmMicMethodProbe(instance->klass, name);
    if (e == NULL || e->gen != vm.methodGen) return 0;
    if (IS_NATIVE(e->method)) {
        return invokeNativeMethod(AS_NATIVE(e->method), argCount) ? 1 : -1;
    }
    return vmCall(AS_CLOSURE(e->method), argCount) ? 1 : -1;
}""",
    """int vmInvokeMethodFast(ObjString* name, int argCount) {
    Value receiver = vm.stackTop[-argCount - 1];
    if (!IS_INSTANCE(receiver)) return 0;
    ObjInstance* instance = AS_INSTANCE(receiver);
    // Shadowing must be resolved before any cached method can dispatch:
    // an instance field with the method's name always wins.
    for (int i = 0; i < instance->fieldCount; i++) {
        if (instance->fieldKeys[i] == name) return 0; // field shadows method
    }
    if (instance->fields.count != 0) return 0;        // overflow table may shadow
    MicMethodEntry* e = vmMicMethodProbe(instance->klass, name);
    if (e == NULL || e->gen != vm.methodGen) return 0;
    if (IS_NATIVE(e->method)) {
        return invokeNativeMethod(AS_NATIVE(e->method), argCount) ? 1 : -1;
    }
    return vmCall(AS_CLOSURE(e->method), argCount) ? 1 : -1;
}""",
    "vm_call.c: vmInvokeMethodFast shadow checks",
)

sub(
    "src/runtime/vm.c",
    """                if (!invoke(method, argCount)) return INTERPRET_RUNTIME_ERROR;
                CHECK_EXCEPTION_RAISED();
                frame = &vm.frames[vm.frameCount - 1];
                break;
            }
            case OP_INVOKE_KW:""",
    """                int fastR = 0;
                if (IS_INSTANCE(receiver)) {
                    fastR = vmInvokeMethodFast(method, argCount);
                }
                if (fastR == 0) {
                    if (!invoke(method, argCount)) return INTERPRET_RUNTIME_ERROR;
                } else if (fastR < 0) {
                    return INTERPRET_RUNTIME_ERROR;
                }
                CHECK_EXCEPTION_RAISED();
                frame = &vm.frames[vm.frameCount - 1];
                break;
            }
            case OP_INVOKE_KW:""",
    "vm.c: OP_INVOKE fast path for all instances",
)

if misses:
    print("PATCH2 FAILED - %d miss(es):" % len(misses))
    for m in misses:
        print("  - %s" % m)
    sys.exit(1)

for line in edits_done:
    print(line)
print("PATCH2 OK")
