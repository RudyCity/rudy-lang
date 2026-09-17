with open('src/stdlib/builtin_core.c', 'r') as f:
    text = f.read()

text = text.replace('return throwException("ValueError", "negative count");', '{ runtimeError("ValueError: negative count"); return NONE_VAL; }')
text = text.replace('return throwException("TypeError", "cannot convert argument to bytes");', '{ runtimeError("TypeError: cannot convert argument to bytes"); return NONE_VAL; }')
text = text.replace('return throwException("TypeError", "cannot convert argument to bytearray");', '{ runtimeError("TypeError: cannot convert argument to bytearray"); return NONE_VAL; }')

complex_builtins = """
Value builtinComplex(int argCount, Value* args) {
    if (argCount == 0) return OBJ_VAL(allocateComplex(0.0, 0.0));
    if (argCount == 1) {
        if (IS_NUMBER(args[0])) return OBJ_VAL(allocateComplex(AS_NUMBER(args[0]), 0.0));
        if (IS_COMPLEX(args[0])) return args[0];
        runtimeError("complex() arg must be a string or a number");
        return NONE_VAL;
    }
    if (argCount == 2) {
        if (IS_NUMBER(args[0]) && IS_NUMBER(args[1])) return OBJ_VAL(allocateComplex(AS_NUMBER(args[0]), AS_NUMBER(args[1])));
        runtimeError("complex() args must be numbers");
        return NONE_VAL;
    }
    runtimeError("complex() takes at most 2 arguments");
    return NONE_VAL;
}
"""

text = text.replace('Value builtinByteArray(int argCount, Value* args) {', complex_builtins + '\nValue builtinByteArray(int argCount, Value* args) {')

register_complex = """    defineNativeInTable(&vm.globals, "bytearray", builtinByteArray, -1);
    defineNativeInTable(&vm.globals, "complex", builtinComplex, -1);"""
text = text.replace('    defineNativeInTable(&vm.globals, "bytearray", builtinByteArray, -1);', register_complex)

with open('src/stdlib/builtin_core.c', 'w') as f:
    f.write(text)
