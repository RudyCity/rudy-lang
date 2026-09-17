// Rust-like Option & Result Types
Value builtinOk(int argCount, Value* args) {
    if (argCount != 1) return NONE_VAL;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "__variant__", OBJ_VAL(copyString("Ok", 2)));
    dictSetByCString(d, "value", args[0]);
    dictSetByCString(d, "is_ok", TRUE_VAL);
    dictSetByCString(d, "is_err", FALSE_VAL);
    pop();
    return OBJ_VAL(d);
}

Value builtinErr(int argCount, Value* args) {
    if (argCount != 1) return NONE_VAL;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "__variant__", OBJ_VAL(copyString("Err", 3)));
    dictSetByCString(d, "error", args[0]);
    dictSetByCString(d, "is_ok", FALSE_VAL);
    dictSetByCString(d, "is_err", TRUE_VAL);
    pop();
    return OBJ_VAL(d);
}

Value builtinSome(int argCount, Value* args) {
    if (argCount != 1) return NONE_VAL;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "__variant__", OBJ_VAL(copyString("Some", 4)));
    dictSetByCString(d, "value", args[0]);
    dictSetByCString(d, "is_some", TRUE_VAL);
    dictSetByCString(d, "is_none", FALSE_VAL);
    pop();
    return OBJ_VAL(d);
}

Value builtinUnwrap(int argCount, Value* args) {
    if (argCount != 1) return NONE_VAL;
    if (!IS_DICT(args[0])) return args[0];
    ObjDict* d = AS_DICT(args[0]);
    Value variant;
    if (dictGetByCString(d, "__variant__", &variant) && IS_STRING(variant)) {
        const char* varStr = AS_CSTRING(variant);
        if (strcmp(varStr, "Ok") == 0 || strcmp(varStr, "Some") == 0) {
            Value val;
            if (dictGetByCString(d, "value", &val)) return val;
        }
        if (strcmp(varStr, "Err") == 0) {
            Value errVal;
            if (dictGetByCString(d, "error", &errVal) && IS_STRING(errVal)) {
                runtimeError("unwrap() called on Err: %s", AS_CSTRING(errVal));
            } else {
                runtimeError("unwrap() called on Err value.");
            }
            return NONE_VAL;
        }
    }
    return args[0];
}
