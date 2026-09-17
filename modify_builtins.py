with open('src/stdlib/builtin_core.c', 'r') as f:
    text = f.read()

bytes_builtins = """Value builtinBytes(int argCount, Value* args) {
    if (argCount == 0) {
        return OBJ_VAL(allocateBytes(NULL, 0));
    }
    Value arg = args[0];
    if (IS_INT(arg)) {
        int length = (int)AS_NUMBER(arg);
        if (length < 0) return throwException("ValueError", "negative count");
        return OBJ_VAL(allocateBytes(NULL, length));
    } else if (IS_STRING(arg)) {
        ObjString* str = AS_STRING(arg);
        return OBJ_VAL(allocateBytes((const uint8_t*)str->chars, str->length));
    } else if (IS_LIST(arg)) {
        ObjList* list = AS_LIST(arg);
        ObjBytes* b = allocateBytes(NULL, list->items.count);
        for (int i = 0; i < list->items.count; i++) {
            b->bytes[i] = (uint8_t)AS_NUMBER(list->items.values[i]);
        }
        return OBJ_VAL(b);
    }
    return throwException("TypeError", "cannot convert argument to bytes");
}

Value builtinByteArray(int argCount, Value* args) {
    if (argCount == 0) {
        return OBJ_VAL(allocateByteArray(0));
    }
    Value arg = args[0];
    if (IS_INT(arg)) {
        int length = (int)AS_NUMBER(arg);
        if (length < 0) return throwException("ValueError", "negative count");
        ObjByteArray* ba = allocateByteArray(length);
        ba->count = length;
        return OBJ_VAL(ba);
    } else if (IS_STRING(arg)) {
        ObjString* str = AS_STRING(arg);
        ObjByteArray* ba = allocateByteArray(str->length);
        ba->count = str->length;
        memcpy(ba->bytes, str->chars, str->length);
        return OBJ_VAL(ba);
    } else if (IS_LIST(arg)) {
        ObjList* list = AS_LIST(arg);
        ObjByteArray* ba = allocateByteArray(list->items.count);
        ba->count = list->items.count;
        for (int i = 0; i < list->items.count; i++) {
            ba->bytes[i] = (uint8_t)AS_NUMBER(list->items.values[i]);
        }
        return OBJ_VAL(ba);
    }
    return throwException("TypeError", "cannot convert argument to bytearray");
}

Value builtinList"""

text = text.replace('Value builtinList', bytes_builtins, 1)

registrations = """    defineNativeInTable(&vm.globals, "list", builtinList, -1);
    defineNativeInTable(&vm.globals, "bytes", builtinBytes, -1);
    defineNativeInTable(&vm.globals, "bytearray", builtinByteArray, -1);"""
text = text.replace('    defineNativeInTable(&vm.globals, "list", builtinList, -1);', registrations, 1)

with open('src/stdlib/builtin_core.c', 'w') as f:
    f.write(text)
