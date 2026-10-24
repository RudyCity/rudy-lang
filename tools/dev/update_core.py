import sys
import re

with open('src/stdlib/builtin_core.c', 'r', encoding='utf-8') as f:
    content = f.read()

new_funcs = r'''
// --- NEW BUILT-INS (divmod, help, compile, frozenset, memoryview) ---
#include "rudy/frontend/compiler.h"

static Value builtinDivmod(int argCount, Value* args) {
    if (argCount != 2) { runtimeError("divmod() takes exactly 2 arguments"); return NONE_VAL; }
    if (!IS_NUMBER(args[0]) || !IS_NUMBER(args[1])) { runtimeError("divmod() requires numbers"); return NONE_VAL; }
    double a = AS_NUMBER(args[0]);
    double b = AS_NUMBER(args[1]);
    if (b == 0.0) { runtimeError("ZeroDivisionError: float divmod()"); return NONE_VAL; }
    double q = floor(a / b);
    double r = a - q * b;
    ObjList* tuple = newList();
    push(OBJ_VAL(tuple));
    listAppend(tuple, IS_INT(args[0]) && IS_INT(args[1]) ? INT_VAL((int64_t)q) : NUMBER_VAL(q));
    listAppend(tuple, IS_INT(args[0]) && IS_INT(args[1]) ? INT_VAL((int64_t)r) : NUMBER_VAL(r));
    tuple->isTuple = true;
    pop();
    return OBJ_VAL(tuple);
}

static Value builtinCompile(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) { runtimeError("compile() requires source string"); return NONE_VAL; }
    ObjString* source = AS_STRING(args[0]);
    ObjString* mode = (argCount >= 3 && IS_STRING(args[2])) ? AS_STRING(args[2]) : copyString("exec", 4);
    if (strcmp(mode->chars, "eval") == 0) {
        ObjFunction* fn = compileExpression(source->chars);
        return fn ? OBJ_VAL(fn) : NONE_VAL;
    } else {
        ObjFunction* fn = compile(source->chars);
        return fn ? OBJ_VAL(fn) : NONE_VAL;
    }
}

static Value builtinHelp(int argCount, Value* args) {
    if (argCount == 0) {
        printf("Welcome to Rudy interactive help utility!\n");
        return NONE_VAL;
    }
    Value target = args[0];
    if (IS_CLASS(target)) {
        printf("Help on class %s:\n", AS_CLASS(target)->name->chars);
    } else if (IS_FUNCTION(target)) {
        printf("Help on function %s:\n", AS_FUNCTION(target)->name->chars);
    } else if (IS_NATIVE(target)) {
        printf("Help on built-in function %s:\n", AS_NATIVE(target)->name);
    } else {
        printf("Help on object of type %s\n", typeName(target));
    }
    return NONE_VAL;
}

static Value builtinFrozenset(int argCount, Value* args) {
    Value setVal = builtinSet(argCount, args);
    return setVal;
}

static Value builtinMemoryview(int argCount, Value* args) {
    if (argCount != 1 || (!IS_BYTES(args[0]) && !IS_BYTEARRAY(args[0]))) {
        runtimeError("memoryview() requires bytes or bytearray"); return NONE_VAL;
    }
    return args[0];
}
'''

content = content.replace('void registerBuiltinCore(void) {', new_funcs + '\nvoid registerBuiltinCore(void) {')

regs = r'''
    defineNativeInTable(&vm.globals, "divmod", builtinDivmod, 2);
    defineNativeInTable(&vm.globals, "help", builtinHelp, -1);
    defineNativeInTable(&vm.globals, "compile", builtinCompile, -1);
    defineNativeInTable(&vm.globals, "frozenset", builtinFrozenset, -1);
    defineNativeInTable(&vm.globals, "memoryview", builtinMemoryview, 1);
'''
content = content.replace('defineNativeInTable(&vm.globals, "exec", builtinExec, -1);', 'defineNativeInTable(&vm.globals, "exec", builtinExec, -1);' + regs)

with open('src/stdlib/builtin_core.c', 'w', encoding='utf-8') as f:
    f.write(content)
