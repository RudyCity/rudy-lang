#!/usr/bin/env python3
"""KI-19 fix: includesSelf flag + explicit-self binding at dispatch sites.

Idempotent, CRLF-safe, self-verifying. Exits non-zero on any failed edit.
"""
import sys

EDITS = [
    # (path, old, new)
    ("include/rudy/core/object.h",
     "    bool isGenerator;\n",
     "    bool isGenerator;\n"
     "    /* KI-19: false = class-body method (self arrives via slots[0]);\n"
     "     * true = plain function whose arity includes an explicit self.\n"
     "     * Dispatch sites prepend the receiver for true when called as\n"
     "     * a method through an instance. */\n"
     "    bool includesSelf;\n"),

    ("src/core/object_core.c",
     "    function->isGenerator = false;\n",
     "    function->isGenerator = false;\n"
     "    function->includesSelf = true; /* KI-19: plain-function default */\n"),

    ("src/frontend/compiler_decl.c",
     "    Compiler compiler;\n"
     "    initCompiler(&compiler, type);\n"
     "    beginScope();\n",
     "    Compiler compiler;\n"
     "    initCompiler(&compiler, type);\n"
     "    /* KI-19: class-body methods store self implicitly (slots[0]);\n"
     "     * plain functions keep the explicit-self arity convention. */\n"
     "    compiler.function->includesSelf =\n"
     "        (type == TYPE_METHOD || type == TYPE_INITIALIZER) ? false : true;\n"
     "    beginScope();\n"),

    ("include/rudy/runtime/vm_internal.h",
     "bool invokeFromClass(ObjClass* klass, ObjString* name, int argCount);\n",
     "bool invokeFromClass(ObjClass* klass, ObjString* name, int argCount, bool bindSelf);\n"),

    ("src/runtime/vm_call.c",
     "static bool micDispatchMethod(Value method, int argCount) {\n"
     "    if (IS_NATIVE(method)) return invokeNativeMethod(AS_NATIVE(method), argCount);\n"
     "    return vmCall(AS_CLOSURE(method), argCount);\n"
     "}\n",
     "static bool micDispatchMethod(Value method, int argCount, bool bindSelf) {\n"
     "    if (IS_NATIVE(method)) return invokeNativeMethod(AS_NATIVE(method), argCount);\n"
     "    /* KI-19: plain functions stored as attributes expect explicit self. */\n"
     "    if (bindSelf && AS_CLOSURE(method)->function->includesSelf) {\n"
     "        return vmCall(AS_CLOSURE(method), argCount + 1);\n"
     "    }\n"
     "    return vmCall(AS_CLOSURE(method), argCount);\n"
     "}\n"),

    ("src/runtime/vm_call.c",
     "    return vmCall(AS_CLOSURE(e->method), argCount) ? 1 : -1;\n",
     "    /* KI-19: plain-function attribute -> prepend the receiver. */\n"
     "    if (AS_CLOSURE(e->method)->function->includesSelf) {\n"
     "        return vmCall(AS_CLOSURE(e->method), argCount + 1) ? 1 : -1;\n"
     "    }\n"
     "    return vmCall(AS_CLOSURE(e->method), argCount) ? 1 : -1;\n"),

    ("src/runtime/vm_call.c",
     "bool invokeFromClass(ObjClass* klass, ObjString* name, int argCount) {\n",
     "bool invokeFromClass(ObjClass* klass, ObjString* name, int argCount, bool bindSelf) {\n"),

    ("src/runtime/vm_call.c",
     "    if (e != NULL && e->gen == vm.methodGen) {\n"
     "        return micDispatchMethod(e->method, argCount);\n"
     "    }\n"
     "\n"
     "    Value method;\n",
     "    if (e != NULL && e->gen == vm.methodGen) {\n"
     "        return micDispatchMethod(e->method, argCount, bindSelf);\n"
     "    }\n"
     "\n"
     "    Value method;\n"),

    ("src/runtime/vm_call.c",
     "        if (tableGet(&currentClass->methods, name, &method)) {\n"
     "            vmMicMethodRecord(klass, name, method);\n"
     "            if (IS_NATIVE(method)) return invokeNativeMethod(AS_NATIVE(method), argCount);\n"
     "            return vmCall(AS_CLOSURE(method), argCount);\n"
     "        }\n",
     "        if (tableGet(&currentClass->methods, name, &method)) {\n"
     "            vmMicMethodRecord(klass, name, method);\n"
     "            if (IS_NATIVE(method)) return invokeNativeMethod(AS_NATIVE(method), argCount);\n"
     "            /* KI-19: bind explicit-self functions reached via an instance. */\n"
     "            if (bindSelf && AS_CLOSURE(method)->function->includesSelf) {\n"
     "                return vmCall(AS_CLOSURE(method), argCount + 1);\n"
     "            }\n"
     "            return vmCall(AS_CLOSURE(method), argCount);\n"
     "        }\n"),

    ("src/runtime/vm_call.c",
     "            case OBJ_BOUND_METHOD: {\n"
     "                ObjBoundMethod* bound = AS_BOUND_METHOD(callee);\n"
     "                vm.stackTop[-argCount - 1] = bound->receiver;\n"
     "                return vmCall(bound->method, argCount);\n"
     "            }\n",
     "            case OBJ_BOUND_METHOD: {\n"
     "                ObjBoundMethod* bound = AS_BOUND_METHOD(callee);\n"
     "                vm.stackTop[-argCount - 1] = bound->receiver;\n"
     "                /* KI-19: bound plain functions expect the explicit self. */\n"
     "                if (bound->method->function->includesSelf) {\n"
     "                    return vmCall(bound->method, argCount + 1);\n"
     "                }\n"
     "                return vmCall(bound->method, argCount);\n"
     "            }\n"),

    ("src/runtime/vm_call.c",
     "        for (int i = 0; i < instance->fieldCount; i++) {\n"
     "            if (instance->fieldKeys[i] == name) {\n"
     "                vm.stackTop[-argCount - 1] = instance->fieldVals[i];\n"
     "                return callValue(instance->fieldVals[i], argCount);\n"
     "            }\n"
     "        }\n",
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
     "        }\n"),

    ("src/runtime/vm_call.c",
     "        Value value;\n"
     "        if (instance->fields.count > 0 && tableGet(&instance->fields, name, &value)) {\n"
     "            vm.stackTop[-argCount - 1] = value;\n"
     "            return callValue(value, argCount);\n"
     "        }\n",
     "        Value value;\n"
     "        if (instance->fields.count > 0 && tableGet(&instance->fields, name, &value)) {\n"
     "            /* KI-19: bind plain-function instance attrs to the receiver. */\n"
     "            if (IS_CLOSURE(value) && AS_CLOSURE(value)->function->includesSelf) {\n"
     "                vm.stackTop[-argCount - 1] = receiver;\n"
     "                return callValue(value, argCount + 1);\n"
     "            }\n"
     "            vm.stackTop[-argCount - 1] = value;\n"
     "            return callValue(value, argCount);\n"
     "        }\n"),

    ("src/runtime/vm_call.c",
     "        MicMethodEntry* e = vmMicMethodProbe(instance->klass, name);\n"
     "        if (e != NULL && e->gen == vm.methodGen) {\n"
     "            return micDispatchMethod(e->method, argCount);\n"
     "        }\n",
     "        MicMethodEntry* e = vmMicMethodProbe(instance->klass, name);\n"
     "        if (e != NULL && e->gen == vm.methodGen) {\n"
     "            return micDispatchMethod(e->method, argCount, true);\n"
     "        }\n"),

    ("src/runtime/vm_call.c",
     "            Value mVal;\n"
     "            if (tableGet(&currentClass->methods, name, &mVal)) {\n"
     "                vmMicMethodRecord(instance->klass, name, mVal);\n"
     "                if (IS_NATIVE(mVal)) return invokeNativeMethod(AS_NATIVE(mVal), argCount);\n"
     "                return vmCall(AS_CLOSURE(mVal), argCount);\n"
     "            }\n",
     "            Value mVal;\n"
     "            if (tableGet(&currentClass->methods, name, &mVal)) {\n"
     "                vmMicMethodRecord(instance->klass, name, mVal);\n"
     "                if (IS_NATIVE(mVal)) return invokeNativeMethod(AS_NATIVE(mVal), argCount);\n"
     "                /* KI-19: bind plain functions reached via an instance. */\n"
     "                if (AS_CLOSURE(mVal)->function->includesSelf) {\n"
     "                    return vmCall(AS_CLOSURE(mVal), argCount + 1);\n"
     "                }\n"
     "                return vmCall(AS_CLOSURE(mVal), argCount);\n"
     "            }\n"),

    ("src/runtime/vm_call.c",
     "        return invokeFromClass(instance->klass, name, argCount);\n",
     "        return invokeFromClass(instance->klass, name, argCount, true);\n"),

    ("src/runtime/vm_call.c",
     "        ObjClass* klass = AS_CLASS(receiver);\n"
     "        return invokeFromClass(klass, name, argCount);\n",
     "        ObjClass* klass = AS_CLASS(receiver);\n"
     "        return invokeFromClass(klass, name, argCount, false);\n"),

    ("src/runtime/vm_call.c",
     "    if (IS_OBJ(callee) && OBJ_TYPE(callee) == OBJ_BOUND_METHOD) {\n"
     "        ObjBoundMethod* bound = AS_BOUND_METHOD(callee);\n"
     "        vm.stackTop[-totalArgs - 1] = bound->receiver;\n"
     "        return vmCall(bound->method, totalArgs);\n"
     "    }\n",
     "    if (IS_OBJ(callee) && OBJ_TYPE(callee) == OBJ_BOUND_METHOD) {\n"
     "        ObjBoundMethod* bound = AS_BOUND_METHOD(callee);\n"
     "        vm.stackTop[-totalArgs - 1] = bound->receiver;\n"
     "        /* KI-19: bound plain functions expect the explicit self. */\n"
     "        if (bound->method->function->includesSelf) totalArgs++;\n"
     "        return vmCall(bound->method, totalArgs);\n"
     "    }\n"),

    ("src/runtime/vm_core.c",
     "    if (IS_BOUND_METHOD(callee)) {\n"
     "        ObjBoundMethod* bound = AS_BOUND_METHOD(callee);\n"
     "        int arity = bound->method->function->arity;\n"
     "        int passCount = (argCount > arity && arity >= 0) ? arity : argCount;\n"
     "        push(bound->receiver);\n"
     "        for (int i = 0; i < passCount; i++) {\n"
     "            push(args[i]);\n"
     "        }\n",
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
     "        }\n"),

    ("src/runtime/vm_ops_oop.c",
     "if (invokeFromClass(inst->klass, nameStr, 0)) {",
     "if (invokeFromClass(inst->klass, nameStr, 0, true)) {"),

    ("src/runtime/vm_ops_oop.c",
     "if (invokeFromClass(inst->klass, nameStr, 1)) {",
     "if (invokeFromClass(inst->klass, nameStr, 1, true)) {"),

    ("src/runtime/vm_ops_oop.c",
     "if (invokeFromClass(inst->klass, nameStr, 2)) {",
     "if (invokeFromClass(inst->klass, nameStr, 2, true)) {"),

    ("src/runtime/vm.c",
     "if (!invokeFromClass(AS_CLASS(pop()), method, argCount)) return INTERPRET_RUNTIME_ERROR;",
     "if (!invokeFromClass(AS_CLASS(pop()), method, argCount, false)) return INTERPRET_RUNTIME_ERROR;"),
]


def find(content, text):
    """Return the variant of `text` present in content, else None."""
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
        try:
            with open(path, "rb") as f:
                content = f.read().decode("utf-8")
        except OSError as exc:
            failures.append((path, "?", "read failed: %s" % exc))
            continue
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
        try:
            with open(path, "wb") as f:
                f.write(content.encode("utf-8"))
        except OSError as exc:
            failures.append((path, "?", "write failed: %s" % exc))

    if failures:
        print("FAILURES: %d" % len(failures))
        for p, i, why in failures:
            print("  %s [%s]: %s" % (p, i, why))
        sys.exit(1)
    print("ALL EDITS OK")


main()
