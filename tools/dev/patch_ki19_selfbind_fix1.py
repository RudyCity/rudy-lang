#!/usr/bin/env python3
"""KI-19 fix round 2: extra receiver push at every adapted dispatch site.

The round-1 adaptation raised argCount without pushing a slot, so vmCall's
slots[0] aliased one value BELOW the receiver (stealing from the caller's
stack frame on return). Round 2 pushes the receiver an extra time so it
becomes the formal self parameter while slots[0] stays the callee slot.

Idempotent, CRLF-safe, self-verifying.
"""
import sys

EDITS = [
    ("src/runtime/vm_call.c",
     "            case OBJ_BOUND_METHOD: {\n"
     "                ObjBoundMethod* bound = AS_BOUND_METHOD(callee);\n"
     "                vm.stackTop[-argCount - 1] = bound->receiver;\n"
     "                /* KI-19: bound plain functions expect the explicit self. */\n"
     "                if (bound->method->function->includesSelf) {\n"
     "                    return vmCall(bound->method, argCount + 1);\n"
     "                }\n"
     "                return vmCall(bound->method, argCount);\n"
     "            }\n",
     "            case OBJ_BOUND_METHOD: {\n"
     "                ObjBoundMethod* bound = AS_BOUND_METHOD(callee);\n"
     "                vm.stackTop[-argCount - 1] = bound->receiver;\n"
     "                /* KI-19: bound plain functions expect the explicit self;\n"
     "                   the extra receiver push becomes the formal self param. */\n"
     "                if (bound->method->function->includesSelf) {\n"
     "                    push(bound->receiver);\n"
     "                    return vmCall(bound->method, argCount + 1);\n"
     "                }\n"
     "                return vmCall(bound->method, argCount);\n"
     "            }\n"),

    ("src/runtime/vm_call.c",
     "        for (int i = 0; i < instance->fieldCount; i++) {\n"
     "            if (instance->fieldKeys[i] == name) {\n"
     "                /* KI-19: plain-function instance attrs bind the receiver. */\n"
     "                Value fVal = instance->fieldVals[i];\n"
     "                if (IS_CLOSURE(fVal) && AS_CLOSURE(fVal)->function->includesSelf) {\n"
     "                    vm.stackTop[-argCount - 1] = receiver;\n"
     "                    return callValue(fVal, argCount + 1);\n"
     "                }\n"
     "                vm.stackTop[-argCount - 1] = fVal;\n"
     "                return callValue(fVal, argCount);\n"
     "            }\n"
     "        }\n",
     "        for (int i = 0; i < instance->fieldCount; i++) {\n"
     "            if (instance->fieldKeys[i] == name) {\n"
     "                /* KI-19: plain-function instance attrs bind the receiver;\n"
     "                   the extra push becomes the formal self parameter. */\n"
     "                Value fVal = instance->fieldVals[i];\n"
     "                if (IS_CLOSURE(fVal) && AS_CLOSURE(fVal)->function->includesSelf) {\n"
     "                    vm.stackTop[-argCount - 1] = fVal;\n"
     "                    push(receiver);\n"
     "                    return callValue(fVal, argCount + 1);\n"
     "                }\n"
     "                vm.stackTop[-argCount - 1] = fVal;\n"
     "                return callValue(fVal, argCount);\n"
     "            }\n"
     "        }\n"),

    ("src/runtime/vm_call.c",
     "        Value value;\n"
     "        if (instance->fields.count > 0 && tableGet(&instance->fields, name, &value)) {\n"
     "            /* KI-19: bind plain-function instance attrs to the receiver. */\n"
     "            if (IS_CLOSURE(value) && AS_CLOSURE(value)->function->includesSelf) {\n"
     "                vm.stackTop[-argCount - 1] = receiver;\n"
     "                return callValue(value, argCount + 1);\n"
     "            }\n"
     "            vm.stackTop[-argCount - 1] = value;\n"
     "            return callValue(value, argCount);\n"
     "        }\n",
     "        Value value;\n"
     "        if (instance->fields.count > 0 && tableGet(&instance->fields, name, &value)) {\n"
     "            /* KI-19: bind plain-function instance attrs; extra push = self. */\n"
     "            if (IS_CLOSURE(value) && AS_CLOSURE(value)->function->includesSelf) {\n"
     "                vm.stackTop[-argCount - 1] = value;\n"
     "                push(receiver);\n"
     "                return callValue(value, argCount + 1);\n"
     "            }\n"
     "            vm.stackTop[-argCount - 1] = value;\n"
     "            return callValue(value, argCount);\n"
     "        }\n"),

    ("src/runtime/vm_call.c",
     "    /* KI-19: plain-function attribute -> prepend the receiver. */\n"
     "    if (AS_CLOSURE(e->method)->function->includesSelf) {\n"
     "        return vmCall(AS_CLOSURE(e->method), argCount + 1) ? 1 : -1;\n"
     "    }\n"
     "    return vmCall(AS_CLOSURE(e->method), argCount) ? 1 : -1;\n",
     "    /* KI-19: plain-function attribute -> prepend the receiver; the extra\n"
     "       push becomes the formal self parameter. */\n"
     "    if (AS_CLOSURE(e->method)->function->includesSelf) {\n"
     "        push(receiver);\n"
     "        return vmCall(AS_CLOSURE(e->method), argCount + 1) ? 1 : -1;\n"
     "    }\n"
     "    return vmCall(AS_CLOSURE(e->method), argCount) ? 1 : -1;\n"),

    ("src/runtime/vm_call.c",
     "static bool micDispatchMethod(Value method, int argCount, bool bindSelf) {\n"
     "    if (IS_NATIVE(method)) return invokeNativeMethod(AS_NATIVE(method), argCount);\n"
     "    /* KI-19: plain functions stored as attributes expect explicit self. */\n"
     "    if (bindSelf && AS_CLOSURE(method)->function->includesSelf) {\n"
     "        return vmCall(AS_CLOSURE(method), argCount + 1);\n"
     "    }\n"
     "    return vmCall(AS_CLOSURE(method), argCount);\n"
     "}\n",
     "static bool micDispatchMethod(Value method, int argCount, bool bindSelf) {\n"
     "    if (IS_NATIVE(method)) return invokeNativeMethod(AS_NATIVE(method), argCount);\n"
     "    /* KI-19: plain functions stored as attributes expect explicit self;\n"
     "       the receiver (already in the callee slot) is pushed again as the\n"
     "       formal self parameter. */\n"
     "    if (bindSelf && AS_CLOSURE(method)->function->includesSelf) {\n"
     "        push(vm.stackTop[-argCount - 1]);\n"
     "        return vmCall(AS_CLOSURE(method), argCount + 1);\n"
     "    }\n"
     "    return vmCall(AS_CLOSURE(method), argCount);\n"
     "}\n"),

    ("src/runtime/vm_call.c",
     "        if (tableGet(&currentClass->methods, name, &method)) {\n"
     "            vmMicMethodRecord(klass, name, method);\n"
     "            if (IS_NATIVE(method)) return invokeNativeMethod(AS_NATIVE(method), argCount);\n"
     "            /* KI-19: bind explicit-self functions reached via an instance. */\n"
     "            if (bindSelf && AS_CLOSURE(method)->function->includesSelf) {\n"
     "                return vmCall(AS_CLOSURE(method), argCount + 1);\n"
     "            }\n"
     "            return vmCall(AS_CLOSURE(method), argCount);\n"
     "        }\n",
     "        if (tableGet(&currentClass->methods, name, &method)) {\n"
     "            vmMicMethodRecord(klass, name, method);\n"
     "            if (IS_NATIVE(method)) return invokeNativeMethod(AS_NATIVE(method), argCount);\n"
     "            /* KI-19: bind explicit-self functions reached via an instance;\n"
     "               the extra receiver push becomes the formal self parameter. */\n"
     "            if (bindSelf && AS_CLOSURE(method)->function->includesSelf) {\n"
     "                push(vm.stackTop[-argCount - 1]);\n"
     "                return vmCall(AS_CLOSURE(method), argCount + 1);\n"
     "            }\n"
     "            return vmCall(AS_CLOSURE(method), argCount);\n"
     "        }\n"),

    ("src/runtime/vm_call.c",
     "            Value mVal;\n"
     "            if (tableGet(&currentClass->methods, name, &mVal)) {\n"
     "                vmMicMethodRecord(instance->klass, name, mVal);\n"
     "                if (IS_NATIVE(mVal)) return invokeNativeMethod(AS_NATIVE(mVal), argCount);\n"
     "                /* KI-19: bind plain functions reached via an instance. */\n"
     "                if (AS_CLOSURE(mVal)->function->includesSelf) {\n"
     "                    return vmCall(AS_CLOSURE(mVal), argCount + 1);\n"
     "                }\n"
     "                return vmCall(AS_CLOSURE(mVal), argCount);\n"
     "            }\n",
     "            Value mVal;\n"
     "            if (tableGet(&currentClass->methods, name, &mVal)) {\n"
     "                vmMicMethodRecord(instance->klass, name, mVal);\n"
     "                if (IS_NATIVE(mVal)) return invokeNativeMethod(AS_NATIVE(mVal), argCount);\n"
     "                /* KI-19: bind plain functions reached via an instance; the\n"
     "                   extra receiver push becomes the formal self parameter. */\n"
     "                if (AS_CLOSURE(mVal)->function->includesSelf) {\n"
     "                    push(vm.stackTop[-argCount - 1]);\n"
     "                    return vmCall(AS_CLOSURE(mVal), argCount + 1);\n"
     "                }\n"
     "                return vmCall(AS_CLOSURE(mVal), argCount);\n"
     "            }\n"),

    ("src/runtime/vm_call.c",
     "    if (IS_OBJ(callee) && OBJ_TYPE(callee) == OBJ_BOUND_METHOD) {\n"
     "        ObjBoundMethod* bound = AS_BOUND_METHOD(callee);\n"
     "        vm.stackTop[-totalArgs - 1] = bound->receiver;\n"
     "        /* KI-19: bound plain functions expect the explicit self. */\n"
     "        if (bound->method->function->includesSelf) totalArgs++;\n"
     "        return vmCall(bound->method, totalArgs);\n"
     "    }\n",
     "    if (IS_OBJ(callee) && OBJ_TYPE(callee) == OBJ_BOUND_METHOD) {\n"
     "        ObjBoundMethod* bound = AS_BOUND_METHOD(callee);\n"
     "        vm.stackTop[-totalArgs - 1] = bound->receiver;\n"
     "        /* KI-19: bound plain functions expect the explicit self; the extra\n"
     "           receiver push becomes the formal self parameter. */\n"
     "        if (bound->method->function->includesSelf) {\n"
     "            push(bound->receiver);\n"
     "            totalArgs++;\n"
     "        }\n"
     "        return vmCall(bound->method, totalArgs);\n"
     "    }\n"),

    ("src/runtime/vm_core.c",
     "    if (IS_BOUND_METHOD(callee)) {\n"
     "        ObjBoundMethod* bound = AS_BOUND_METHOD(callee);\n"
     "        int arity = bound->method->function->arity;\n"
     "        /* KI-19: bound plain functions receive the receiver as arg 0. */\n"
     "        int selfArgs = bound->method->function->includesSelf ? 1 : 0;\n"
     "        int totalArgs = argCount + selfArgs;\n"
     "        int passCount = (totalArgs > arity && arity >= 0) ? arity : totalArgs;\n"
     "        push(bound->receiver);\n"
     "        for (int i = 0; i < passCount - selfArgs; i++) {\n"
     "            push(args[i]);\n"
     "        }\n",
     "    if (IS_BOUND_METHOD(callee)) {\n"
     "        ObjBoundMethod* bound = AS_BOUND_METHOD(callee);\n"
     "        int arity = bound->method->function->arity;\n"
     "        /* KI-19: bound plain functions receive the receiver twice - once\n"
     "           as the implicit slot 0 and once as the formal self parameter. */\n"
     "        int selfArgs = bound->method->function->includesSelf ? 1 : 0;\n"
     "        int totalArgs = argCount + selfArgs;\n"
     "        int passCount = (totalArgs > arity && arity >= 0) ? arity : totalArgs;\n"
     "        push(bound->receiver);\n"
     "        if (selfArgs) push(bound->receiver);\n"
     "        for (int i = 0; i < passCount - selfArgs; i++) {\n"
     "            push(args[i]);\n"
     "        }\n"),
]


def find(content, text):
    if text in content:
        return text
    crlf = text.replace("\n", "\r\n")
    if crlf in content:
        return crlf
    return None


def main():
    by_path = {}
    for path, old, new in EDITS:
        by_path.setdefault(path, []).append((old, new))

    failures = []
    for path, edits in by_path.items():
        with open(path, "rb") as f:
            content = f.read().decode("utf-8")
        for idx, (old, new) in enumerate(edits):
            if find(content, new) is not None:
                print("  [%2d] already-applied  %s" % (idx, path))
                continue
            hit = find(content, old)
            if hit is None:
                failures.append((path, idx, "anchor not found"))
                print("  [%2d] ANCHOR-MISS     %s" % (idx, path))
                continue
            if content.count(hit) != 1:
                failures.append((path, idx, "anchor not unique (%d)" % content.count(hit)))
                print("  [%2d] ANCHOR-AMBIG    %s (x%d)" % (idx, path, content.count(hit)))
                continue
            if "\r\n" in hit:
                replacement = new.replace("\n", "\r\n")
            else:
                replacement = new
            content = content.replace(hit, replacement, 1)
            print("  [%2d] applied          %s" % (idx, path))
        with open(path, "wb") as f:
            f.write(content.encode("utf-8"))

    if failures:
        print("FAILURES: %d" % len(failures))
        for p, i, why in failures:
            print("  %s [%s]: %s" % (p, i, why))
        sys.exit(1)
    print("ALL EDITS OK")


main()
