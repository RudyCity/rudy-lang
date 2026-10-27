static Value builtinUnwrapOr(int argCount, Value* args) {
    if (argCount != 2) return NONE_VAL;
    if (!IS_DICT(args[0])) return args[0];
    ObjDict* d = AS_DICT(args[0]);
    Value variant;
    if (dictGetByCString(d, "__variant__", &variant) && IS_STRING(variant)) {
        const char* varStr = AS_CSTRING(variant);
        if (strcmp(varStr, "Ok") == 0 || strcmp(varStr, "Some") == 0) {
            Value val;
            if (dictGetByCString(d, "value", &val)) return val;
        }
        if (strcmp(varStr, "Err") == 0 || strcmp(varStr, "None") == 0) {
            return args[1];
        }
    }
    return args[0];
}

static Value builtinUnwrapOrElse(int argCount, Value* args) {
    if (argCount != 2) return NONE_VAL;
    if (!IS_DICT(args[0])) return args[0];
    ObjDict* d = AS_DICT(args[0]);
    Value variant;
    if (dictGetByCString(d, "__variant__", &variant) && IS_STRING(variant)) {
        const char* varStr = AS_CSTRING(variant);
        if (strcmp(varStr, "Ok") == 0 || strcmp(varStr, "Some") == 0) {
            Value val;
            if (dictGetByCString(d, "value", &val)) return val;
        }
        if (strcmp(varStr, "Err") == 0 || strcmp(varStr, "None") == 0) {
            Value fn = args[1];
            if (IS_NATIVE(fn)) {
                return AS_NATIVE(fn)->function(0, NULL);
            } else {
                push(fn);
                if (callValue(fn, 0) && run() == INTERPRET_OK) {
                    return pop();
                } else {
                    return NONE_VAL;
                }
            }
        }
    }
    return args[0];
}

static Value builtinPanic(int argCount, Value* args) {
    if (argCount > 0 && IS_STRING(args[0])) {
        runtimeError("panic: %s", AS_CSTRING(args[0]));
    } else {
        runtimeError("panic: explicit panic called");
    }
    return NONE_VAL;
}
