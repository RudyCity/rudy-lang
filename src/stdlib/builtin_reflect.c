#include "rudy/stdlib/builtin_internal.h"
#include "rudy/core/bigint.h"
#include "rudy/runtime/vm_internal.h"

// =============================================================================
// Core Reflection, Introspection & Standard Utilities
// =============================================================================

static bool getObjectAttr(Value receiver, ObjString* name, Value* outVal) {
    if (IS_INSTANCE(receiver)) {
        ObjInstance* instance = AS_INSTANCE(receiver);
        for (int i = 0; i < instance->fieldCount; i++) {
            if (instance->fieldKeys[i] == name || 
                (instance->fieldKeys[i]->length == name->length && 
                 memcmp(objStringChars(instance->fieldKeys[i]), objStringChars(name), name->length) == 0)) {
                *outVal = instance->fieldVals[i];
                return true;
            }
        }
        if (instance->fields.count > 0) {
            if (tableGet(&instance->fields, name, outVal)) return true;
        }
        ObjClass* _startClass = instance->klass;
        for (int _mIdx = 0; _mIdx < _startClass->mroCount; _mIdx++) {
            ObjClass* klass = _startClass->mro[_mIdx];
            Value method;
            if (tableGet(&klass->methods, name, &method)) {
                if (IS_CLOSURE(method)) {
                    *outVal = OBJ_VAL(newBoundMethod(receiver, AS_CLOSURE(method)));
                } else {
                    *outVal = method;
                }
                return true;
            }
            
        }

        if (name->length != 11 || memcmp(objStringChars(name), "__getattr__", 11) != 0) {
            Value getattrResult = NONE_VAL;
            if (vmInvokeDunder1(receiver, "__getattr__", OBJ_VAL(name), &getattrResult)) {
                *outVal = getattrResult;
                return true;
            }
            if (vm.exceptionRaised) return false;
        }

        return false;
    } else if (IS_CLASS(receiver)) {
        ObjClass* _mstart_klass = AS_CLASS(receiver);
        for (int _idx = 0; _idx < _mstart_klass->mroCount; _idx++) {
            ObjClass* klass = _mstart_klass->mro[_idx];
            Value val;
            if (tableGet(&klass->methods, name, &val)) {
                *outVal = val;
                return true;
            }
            
        }
        return false;
    } else if (IS_MODULE(receiver)) {
        ObjModule* mod = AS_MODULE(receiver);
        return tableGet(&mod->globals, name, outVal);
    } else if (IS_DICT(receiver)) {
        ObjDict* dict = AS_DICT(receiver);
        if (dictGetByCString(dict, objStringChars(name), outVal)) {
            return true;
        }
        static const char* dictMethods[] = {
            "keys", "values", "items", "get", "pop", "update", "clear", "copy", "setdefault", NULL
        };
        for (int i = 0; dictMethods[i] != NULL; i++) {
            if (strcmp(objStringChars(name), dictMethods[i]) == 0) {
                *outVal = NONE_VAL;
                return true;
            }
        }
        return false;
    } else if (IS_TENSOR(receiver)) {
        ObjTensor* t = AS_TENSOR(receiver);
        if (strcmp(objStringChars(name), "shape") == 0) {
            ObjList* list = newList();
            push(OBJ_VAL(list));
            for (int i = 0; i < t->ndim; i++) listAppend(list, INT_VAL(t->shape[i]));
            pop();
            *outVal = OBJ_VAL(list);
            return true;
        }
        if (strcmp(objStringChars(name), "data") == 0) {
            *outVal = receiver;
            return true;
        }
        if (strcmp(objStringChars(name), "grad") == 0) {
            *outVal = (t->grad != NULL) ? OBJ_VAL(t->grad) : NONE_VAL;
            return true;
        }
        if (strcmp(objStringChars(name), "ndim") == 0) {
            *outVal = INT_VAL(t->ndim);
            return true;
        }
        static const char* tensorMethods[] = {
            "tolist", "item", "backward", "matmul", "transpose", "T", "sum", "mean",
            "max", "min", "relu", "sigmoid", "tanh", "gelu", "silu", "softmax",
            "to_gpu", "to_cpu", "cpu", "cuda", "is_gpu", "is_cuda", "clone",
            "zero_grad", "detach", "requires_grad", "forward", NULL
        };
        for (int i = 0; tensorMethods[i] != NULL; i++) {
            if (strcmp(objStringChars(name), tensorMethods[i]) == 0) {
                *outVal = NONE_VAL;
                return true;
            }
        }
        return false;
    } else if (IS_LIST(receiver)) {
        static const char* listMethods[] = {
            "append", "clear", "copy", "count", "extend",
            "index", "insert", "pop", "remove", "reverse", "sort", NULL
        };
        for (int i = 0; listMethods[i] != NULL; i++) {
            if (strcmp(objStringChars(name), listMethods[i]) == 0) {
                *outVal = NONE_VAL;
                return true;
            }
        }
        return false;
    } else if (IS_STRING(receiver)) {
        static const char* strMethods[] = {
            "capitalize", "endswith", "find", "format", "isalnum", "isalpha",
            "isdigit", "islower", "isspace", "isupper", "join", "lower",
            "replace", "split", "startswith", "strip", "title", "upper",
            "encode", "decode", NULL
        };
        for (int i = 0; strMethods[i] != NULL; i++) {
            if (strcmp(objStringChars(name), strMethods[i]) == 0) {
                *outVal = NONE_VAL;
                return true;
            }
        }
        return false;
    } else if (IS_RECORD(receiver)) {
        ObjRecord* rec = AS_RECORD(receiver);
        for (int i = 0; i < rec->def->fieldCount; i++) {
            if (rec->def->fieldNames[i] == name ||
                (rec->def->fieldNames[i]->length == name->length &&
                 memcmp(objStringChars(rec->def->fieldNames[i]), objStringChars(name), name->length) == 0)) {
                *outVal = rec->fields[i];
                return true;
            }
        }
        return false;
    } else if (IS_ENUM(receiver)) {
        ObjEnum* ed = AS_ENUM(receiver);
        return tableGet(&ed->values, name, outVal);
    }
    return false;
}

static bool setObjectAttr(Value receiver, ObjString* name, Value val) {
    if (IS_INSTANCE(receiver)) {
        ObjInstance* instance = AS_INSTANCE(receiver);
        for (int i = 0; i < instance->fieldCount; i++) {
            if (instance->fieldKeys[i] == name ||
                (instance->fieldKeys[i]->length == name->length &&
                 memcmp(objStringChars(instance->fieldKeys[i]), objStringChars(name), name->length) == 0)) {
                instance->fieldVals[i] = val;
                gcWriteBarrier((Obj*)instance, val);
                return true;
            }
        }
        if (instanceDefineField(instance, name, val)) { /* P1-4: exact-fit storage */
            gcWriteBarrier((Obj*)instance, val);
            return true;
        }
        tableSet(&instance->fields, name, val);
        gcWriteBarrier((Obj*)instance, val);
        return true;
    } else if (IS_CLASS(receiver)) {
        ObjClass* klass = AS_CLASS(receiver);
        tableSet(&klass->methods, name, val);
        vmInvalidateMethodCaches(); // P1-3: class method table mutated
        gcWriteBarrier((Obj*)klass, val);
        return true;
    } else if (IS_DICT(receiver)) {
        ObjDict* dict = AS_DICT(receiver);
        dictSet(dict, OBJ_VAL(name), val);
        return true;
    } else if (IS_MODULE(receiver)) {
        ObjModule* mod = AS_MODULE(receiver);
        tableSet(&mod->globals, name, val);
        gcWriteBarrier((Obj*)mod, val);
        return true;
    }
    return false;
}

static bool delObjectAttr(Value receiver, ObjString* name) {
    if (IS_INSTANCE(receiver)) {
        ObjInstance* instance = AS_INSTANCE(receiver);
        for (int i = 0; i < instance->fieldCount; i++) {
            if (instance->fieldKeys[i] == name ||
                (instance->fieldKeys[i]->length == name->length &&
                 memcmp(objStringChars(instance->fieldKeys[i]), objStringChars(name), name->length) == 0)) {
                for (int j = i; j < instance->fieldCount - 1; j++) {
                    instance->fieldKeys[j] = instance->fieldKeys[j + 1];
                    instance->fieldVals[j] = instance->fieldVals[j + 1];
                }
                instance->fieldCount--;
                return true;
            }
        }
        return tableDelete(&instance->fields, name);
    } else if (IS_DICT(receiver)) {
        return dictDelete(AS_DICT(receiver), OBJ_VAL(name));
    }
    return false;
}

static Value builtinGetattr(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[1])) {
        runtimeError("getattr(): expected (object, string[, default]).");
        return NONE_VAL;
    }
    ObjString* name = AS_STRING(args[1]);
    Value val = NONE_VAL;
    bool found = getObjectAttr(args[0], name, &val);
    if (vm.exceptionRaised || vm.frameCount == 0) return NONE_VAL;
    if (found) {
        return val;
    }
    if (argCount >= 3) {
        return args[2];
    }
    runtimeError("AttributeError: object has no attribute '%s'.", objStringChars(name));
    return NONE_VAL;
}

static Value builtinHasattr(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[1])) {
        return BOOL_VAL(false);
    }
    ObjString* name = AS_STRING(args[1]);
    Value val = NONE_VAL;
    bool found = getObjectAttr(args[0], name, &val);
    if (vm.exceptionRaised || vm.frameCount == 0) return NONE_VAL;
    return BOOL_VAL(found);
}

static Value builtinSetattr(int argCount, Value* args) {
    if (argCount < 3 || !IS_STRING(args[1])) {
        runtimeError("setattr(): expected (object, string, value).");
        return NONE_VAL;
    }
    ObjString* name = AS_STRING(args[1]);
    if (!setObjectAttr(args[0], name, args[2])) {
        runtimeError("AttributeError: object does not support attribute assignment.");
        return NONE_VAL;
    }
    return NONE_VAL;
}

static Value builtinDelattr(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[1])) {
        runtimeError("delattr(): expected (object, string).");
        return NONE_VAL;
    }
    ObjString* name = AS_STRING(args[1]);
    if (!delObjectAttr(args[0], name)) {
        runtimeError("AttributeError: object has no attribute '%s'.", objStringChars(name));
        return NONE_VAL;
    }
    return NONE_VAL;
}

static Value builtinCallable(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("callable() expected at least 1 argument.");
        return NONE_VAL;
    }
    Value v = args[0];
    if (IS_CLOSURE(v) || IS_NATIVE(v) || IS_CLASS(v) || IS_BOUND_METHOD(v)) {
        return BOOL_VAL(true);
    }
    if (IS_INSTANCE(v)) {
        ObjInstance* inst = AS_INSTANCE(v);
        ObjClass* _mstart_klass = inst->klass;
        for (int _idx = 0; _idx < _mstart_klass->mroCount; _idx++) {
            ObjClass* klass = _mstart_klass->mro[_idx];
            for (int i = 0; i < klass->methods.capacity; i++) {
                Entry* e = &klass->methods.entries[i];
                if (e->key != NULL && e->key->length == 8 && memcmp(objStringChars(e->key), "__call__", 8) == 0) {
                    return BOOL_VAL(true);
                }
            }
            
        }
    }
    return BOOL_VAL(false);
}

static bool isSubclassInternal(ObjClass* sub, ObjClass* sup) {
    for (int _i = 0; _i < sub->mroCount; _i++) {
        if (sub->mro[_i] == sup) return true;
    }
    return false;
}

static const char* getReflectTypeName(Value v) {
    if (IS_CLASS(v)) {
        ObjClass* c = AS_CLASS(v);
        return c->name ? objStringChars(c->name) : "";
    }
    if (IS_NATIVE(v)) {
        ObjNative* n = AS_NATIVE(v);
        return n->name ? objStringChars(n->name) : "";
    }
    if (IS_STRING(v)) {
        return AS_CSTRING(v);
    }
    return NULL;
}

static bool checkSingleSubclass(Value subVal, Value supVal) {
    if (IS_CLASS(subVal) && IS_CLASS(supVal)) {
        return isSubclassInternal(AS_CLASS(subVal), AS_CLASS(supVal));
    }
    const char* subName = getReflectTypeName(subVal);
    const char* supName = getReflectTypeName(supVal);
    if (subName == NULL || supName == NULL) return false;

    if (strcmp(subName, supName) == 0) return true;
    if (strcmp(supName, "object") == 0) return true;
    if (strcmp(subName, "bool") == 0 && strcmp(supName, "int") == 0) return true;
    return false;
}

static bool checkSubclassArg2(Value subVal, Value supVal, bool* validArg2) {
    if (IS_TUPLE(supVal)) {
        ObjTuple* tup = AS_TUPLE(supVal);
        for (int i = 0; i < tup->items.count; i++) {
            bool valid = false;
            if (checkSubclassArg2(subVal, tup->items.values[i], &valid)) return true;
            if (!valid) { *validArg2 = false; return false; }
        }
        *validArg2 = true;
        return false;
    }
    if (IS_LIST(supVal)) {
        ObjList* list = AS_LIST(supVal);
        for (int i = 0; i < list->items.count; i++) {
            bool valid = false;
            if (checkSubclassArg2(subVal, list->items.values[i], &valid)) return true;
            if (!valid) { *validArg2 = false; return false; }
        }
        *validArg2 = true;
        return false;
    }
    const char* supName = getReflectTypeName(supVal);
    if (supName == NULL && !IS_CLASS(supVal)) {
        *validArg2 = false;
        return false;
    }
    *validArg2 = true;
    return checkSingleSubclass(subVal, supVal);
}

static Value builtinIssubclass(int argCount, Value* args) {
    if (argCount < 2) {
        runtimeError("issubclass() expected 2 arguments.");
        return NONE_VAL;
    }
    const char* subName = getReflectTypeName(args[0]);
    if (!IS_CLASS(args[0]) && subName == NULL) {
        runtimeError("TypeError: issubclass() arg 1 must be a class.");
        return NONE_VAL;
    }
    bool validArg2 = true;
    bool res = checkSubclassArg2(args[0], args[1], &validArg2);
    if (!validArg2) {
        runtimeError("TypeError: issubclass() arg 2 must be a class, a tuple of classes, or a union.");
        return NONE_VAL;
    }
    return BOOL_VAL(res);
}

static Value builtinId(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("id() expected 1 argument.");
        return NONE_VAL;
    }
    Value v = args[0];
    if (IS_OBJ(v)) return INT_VAL((int64_t)(uintptr_t)AS_OBJ(v));
    if (IS_INT(v)) return INT_VAL(AS_INT(v));
    if (IS_FLOAT(v)) return INT_VAL((int64_t)AS_FLOAT(v));
    if (IS_BOOL(v)) return INT_VAL(AS_BOOL(v) ? 1 : 0);
    return INT_VAL(0);
}

static Value builtinHash(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("hash() expected 1 argument.");
        return NONE_VAL;
    }
    Value v = args[0];
    if (IS_STRING(v)) return INT_VAL((int64_t)objStringHash(AS_STRING(v)));
    if (IS_INT(v)) return INT_VAL(AS_INT(v));
    if (IS_BIGINT(v)) {
        int64_t iv;
        if (bigIntToInt64(AS_BIGINT(v), &iv)) return INT_VAL(iv);
        return INT_VAL((int64_t)bigIntHash(AS_BIGINT(v)));
    }
    if (IS_FLOAT(v)) {
        double d = AS_FLOAT(v);
        if (floor(d) == d && d >= (double)INT64_MIN && d <= (double)INT64_MAX) {
            return INT_VAL((int64_t)d);
        }
        union { double d; uint64_t u; } u;
        u.d = d;
        uint64_t bits = u.u;
        bits = (bits ^ (bits >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        bits = (bits ^ (bits >> 27)) * UINT64_C(0x94d049bb133111eb);
        bits = bits ^ (bits >> 31);
        return INT_VAL((int64_t)bits);
    }
    if (IS_BOOL(v)) return INT_VAL(AS_BOOL(v) ? 1 : 0);
    if (IS_NONE(v)) return INT_VAL(0);
    if (IS_INSTANCE(v)) {
        int framesBefore = vm.frameCount;
        Value hashVal = NONE_VAL;
        if (vmInvokeDunder0(v, "__hash__", &hashVal)) {
            if (vm.exceptionRaised || vm.frameCount < framesBefore) return NONE_VAL;
            if (IS_INT(hashVal)) return hashVal;
            if (IS_BOOL(hashVal)) return INT_VAL(AS_BOOL(hashVal) ? 1 : 0);
            if (IS_BIGINT(hashVal)) {
                int64_t iv;
                if (bigIntToInt64(AS_BIGINT(hashVal), &iv)) return INT_VAL(iv);
                return INT_VAL((int64_t)bigIntHash(AS_BIGINT(hashVal)));
            }
            runtimeError("TypeError: __hash__ returned non-integer");
            return NONE_VAL;
        }
        if (vm.exceptionRaised || vm.frameCount < framesBefore) return NONE_VAL;
    }
    if (IS_LIST(v)) {
        runtimeError("TypeError: unhashable type: 'list'");
        return NONE_VAL;
    }
    if (IS_DICT(v)) {
        runtimeError("TypeError: unhashable type: 'dict'");
        return NONE_VAL;
    }
    uint64_t ptr = (uint64_t)(uintptr_t)AS_OBJ(v);
    ptr = (ptr ^ (ptr >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    ptr = (ptr ^ (ptr >> 27)) * UINT64_C(0x94d049bb133111eb);
    ptr = ptr ^ (ptr >> 31);
    return INT_VAL((int64_t)ptr);
}

static Value builtinRepr(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("repr() takes exactly 1 argument.");
        return NONE_VAL;
    }
    Value v = args[0];
    if (IS_STRING(v)) {
        ObjString* s = AS_STRING(v);
        int cap = s->length * 4 + 3;
        char* buf = (char*)malloc(cap);
        int idx = 0;
        buf[idx++] = '\'';
        const unsigned char* chars = (const unsigned char*)objStringChars(s);
        const char* hex = "0123456789abcdef";
        for (int i = 0; i < s->length; i++) {
            char c = (char)chars[i];
            /* CPython repr renders isolated surrogate codepoints using
               printable six-byte backslash-u escapes, never invalid UTF-8.
               The three raw bytes are a single WTF-8 codepoint. */
            if ((unsigned char)c == 0xED && i + 2 < s->length &&
                chars[i + 1] >= 0xA0 && chars[i + 1] <= 0xBF &&
                chars[i + 2] >= 0x80 && chars[i + 2] <= 0xBF) {
                unsigned int cp = ((unsigned int)(chars[i] & 0x0F) << 12) |
                                  ((unsigned int)(chars[i + 1] & 0x3F) << 6) |
                                  (unsigned int)(chars[i + 2] & 0x3F);
                buf[idx++] = '\\';
                buf[idx++] = 'u';
                buf[idx++] = hex[(cp >> 12) & 15];
                buf[idx++] = hex[(cp >> 8) & 15];
                buf[idx++] = hex[(cp >> 4) & 15];
                buf[idx++] = hex[cp & 15];
                i += 2;
                continue;
            }
            if (c == '\'') { buf[idx++] = '\\'; buf[idx++] = '\''; }
            else if (c == '\\') { buf[idx++] = '\\'; buf[idx++] = '\\'; }
            else if (c == '\n') { buf[idx++] = '\\'; buf[idx++] = 'n'; }
            else if (c == '\r') { buf[idx++] = '\\'; buf[idx++] = 'r'; }
            else if (c == '\t') { buf[idx++] = '\\'; buf[idx++] = 't'; }
            else { buf[idx++] = c; }
        }
        buf[idx++] = '\'';
        buf[idx] = '\0';
        ObjString* res = copyString(buf, idx);
        free(buf);
        return OBJ_VAL(res);
    }
    /* repr(instance) MUST use __repr__ before any __str__ fallback.
       valueToStringAlloc() is intentionally str-oriented for other APIs. */
    if (IS_INSTANCE(v)) {
        Value reprValue = NONE_VAL;
        if (vmInvokeDunder0(v, "__repr__", &reprValue)) {
            if (vm.exceptionRaised) return NONE_VAL;
            if (!IS_STRING(reprValue)) {
                runtimeError("TypeError: __repr__ returned non-string");
                return NONE_VAL;
            }
            return reprValue;
        }
        if (vm.exceptionRaised) return NONE_VAL;
    }
    char* str = valueToStringAlloc(v);
    ObjString* res = copyString(str, (int)strlen(str));
    free(str);
    return OBJ_VAL(res);
}

static Value builtinChr(int argCount, Value* args) {
    if (argCount < 1 || !IS_INT(args[0])) {
        runtimeError("chr() takes an integer argument.");
        return NONE_VAL;
    }
    int64_t code = AS_INT(args[0]);
    if (code < 0 || code > 0x10FFFF) {
        runtimeError("chr() arg not in range(0x110000).");
        return NONE_VAL;
    }
    char buf[5];
    int len = 0;
    if (code <= 0x7F) {
        buf[0] = (char)code;
        len = 1;
    } else if (code <= 0x7FF) {
        buf[0] = (char)(0xC0 | (code >> 6));
        buf[1] = (char)(0x80 | (code & 0x3F));
        len = 2;
    } else if (code <= 0xFFFF) {
        buf[0] = (char)(0xE0 | (code >> 12));
        buf[1] = (char)(0x80 | ((code >> 6) & 0x3F));
        buf[2] = (char)(0x80 | (code & 0x3F));
        len = 3;
    } else {
        buf[0] = (char)(0xF0 | (code >> 18));
        buf[1] = (char)(0x80 | ((code >> 12) & 0x3F));
        buf[2] = (char)(0x80 | ((code >> 6) & 0x3F));
        buf[3] = (char)(0x80 | (code & 0x3F));
        len = 4;
    }
    buf[len] = '\0';
    return OBJ_VAL(copyString(buf, len));
}

static Value builtinOrd(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("ord() expected a string.");
        return NONE_VAL;
    }
    ObjString* s = AS_STRING(args[0]);
    if (s->length == 0) {
        runtimeError("ord() expected a character, but string of length 0 found.");
        return NONE_VAL;
    }
    const unsigned char* p = (const unsigned char*)objStringChars(s);
    uint32_t code = 0;
    if (p[0] < 0x80) {
        code = p[0];
    } else if ((p[0] & 0xE0) == 0xC0 && s->length >= 2) {
        code = ((p[0] & 0x1F) << 6) | (p[1] & 0x3F);
    } else if ((p[0] & 0xF0) == 0xE0 && s->length >= 3) {
        code = ((p[0] & 0x0F) << 12) | ((p[1] & 0x3F) << 6) | (p[2] & 0x3F);
    } else if ((p[0] & 0xF8) == 0xF0 && s->length >= 4) {
        code = ((p[0] & 0x07) << 18) | ((p[1] & 0x3F) << 12) | ((p[2] & 0x3F) << 6) | (p[3] & 0x3F);
    } else {
        code = p[0];
    }
    return INT_VAL((int64_t)code);
}

static Value builtinBin(int argCount, Value* args) {
    if (argCount < 1 || (!IS_INT(args[0]) && !IS_BIGINT(args[0]))) {
        runtimeError("bin() expected integer argument.");
        return NONE_VAL;
    }
    if (IS_BIGINT(args[0])) {
        char* s = bigIntToString(AS_BIGINT(args[0]), 2);
        if (!s) return OBJ_VAL(copyString("0b0", 3));
        int slen = (int)strlen(s);
        bool neg = (s[0] == '-');
        const char* digits = neg ? s + 1 : s;
        int dlen = neg ? slen - 1 : slen;
        int outLen = (neg ? 3 : 2) + dlen;
        char* out = (char*)malloc(outLen + 1);
        int o = 0;
        if (neg) out[o++] = '-';
        out[o++] = '0';
        out[o++] = 'b';
        memcpy(out + o, digits, dlen);
        out[outLen] = 0;
        free(s);
        return OBJ_VAL(takeString(out, outLen));
    }
    int64_t n = AS_INT(args[0]);
    char buf[70];
    int idx = 0;
    if (n < 0) {
        buf[idx++] = '-';
        n = -n;
    }
    buf[idx++] = '0';
    buf[idx++] = 'b';
    if (n == 0) {
        buf[idx++] = '0';
        idx++;
    } else {
        char bits[65];
        int bidx = 0;
        uint64_t un = (uint64_t)n;
        while (un > 0) {
            bits[bidx++] = (un & 1) ? '1' : '0';
            un >>= 1;
        }
        for (int i = bidx - 1; i >= 0; i--) {
            buf[idx++] = bits[i];
        }
    }
    buf[idx] = '\0';
    return OBJ_VAL(copyString(buf, idx));
}

static Value builtinOct(int argCount, Value* args) {
    if (argCount < 1 || (!IS_INT(args[0]) && !IS_BIGINT(args[0]))) {
        runtimeError("oct() expected integer argument.");
        return NONE_VAL;
    }
    if (IS_BIGINT(args[0])) {
        char* s = bigIntToString(AS_BIGINT(args[0]), 8);
        if (!s) return OBJ_VAL(copyString("0o0", 3));
        int slen = (int)strlen(s);
        bool neg = (s[0] == '-');
        const char* digits = neg ? s + 1 : s;
        int dlen = neg ? slen - 1 : slen;
        int outLen = (neg ? 3 : 2) + dlen;
        char* out = (char*)malloc(outLen + 1);
        int o = 0;
        if (neg) out[o++] = '-';
        out[o++] = '0';
        out[o++] = 'o';
        memcpy(out + o, digits, dlen);
        out[outLen] = 0;
        free(s);
        return OBJ_VAL(takeString(out, outLen));
    }
    int64_t n = AS_INT(args[0]);
    char buf[32];
    int idx = 0;
    if (n < 0) {
        buf[idx++] = '-';
        n = -n;
    }
    buf[idx++] = '0';
    buf[idx++] = 'o';
    if (n == 0) {
        buf[idx++] = '0';
        idx++;
        buf[idx] = '\0';
    } else {
        snprintf(buf + idx, sizeof(buf) - idx, "%llo", (unsigned long long)n);
        idx = (int)strlen(buf);
    }
    return OBJ_VAL(copyString(buf, idx));
}

static Value builtinHex(int argCount, Value* args) {
    if (argCount < 1 || (!IS_INT(args[0]) && !IS_BIGINT(args[0]))) {
        runtimeError("hex() expected integer argument.");
        return NONE_VAL;
    }
    if (IS_BIGINT(args[0])) {
        char* s = bigIntToString(AS_BIGINT(args[0]), 16);
        if (!s) return OBJ_VAL(copyString("0x0", 3));
        int slen = (int)strlen(s);
        bool neg = (s[0] == '-');
        const char* digits = neg ? s + 1 : s;
        int dlen = neg ? slen - 1 : slen;
        int outLen = (neg ? 3 : 2) + dlen;
        char* out = (char*)malloc(outLen + 1);
        int o = 0;
        if (neg) out[o++] = '-';
        out[o++] = '0';
        out[o++] = 'x';
        memcpy(out + o, digits, dlen);
        out[outLen] = 0;
        free(s);
        return OBJ_VAL(takeString(out, outLen));
    }
    int64_t n = AS_INT(args[0]);
    char buf[32];
    int idx = 0;
    if (n < 0) {
        buf[idx++] = '-';
        n = -n;
    }
    buf[idx++] = '0';
    buf[idx++] = 'x';
    if (n == 0) {
        buf[idx++] = '0';
        idx++;
        buf[idx] = '\0';
    } else {
        snprintf(buf + idx, sizeof(buf) - idx, "%llx", (unsigned long long)n);
        idx = (int)strlen(buf);
    }
    return OBJ_VAL(copyString(buf, idx));
}

/* Note: builtinDivmod is canonically implemented and registered in builtin_core.c (returning ObjTuple) */

static Value builtinPow(int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("pow() requires at least 2 numeric arguments.");
        return NONE_VAL;
    }
    if (argCount >= 3) {
        if (!IS_INT(args[0]) || !IS_INT(args[1]) || !IS_INT(args[2])) {
            runtimeError("pow() 3rd argument not allowed unless all arguments are integers.");
            return NONE_VAL;
        }
        int64_t base = AS_INT(args[0]);
        int64_t exp = AS_INT(args[1]);
        int64_t mod = AS_INT(args[2]);
        if (mod == 0) {
            runtimeError("ValueError: pow() 3rd argument cannot be 0.");
            return NONE_VAL;
        }
        if (exp < 0) {
            runtimeError("ValueError: pow() 2nd argument cannot be negative when 3rd argument is specified.");
            return NONE_VAL;
        }
        int64_t res = 1;
        base = ((base % mod) + mod) % mod;
        while (exp > 0) {
            if (exp & 1) res = (int64_t)(((uint64_t)res * (uint64_t)base) % (uint64_t)mod);
            base = (int64_t)(((uint64_t)base * (uint64_t)base) % (uint64_t)mod);
            exp >>= 1;
        }
        return INT_VAL(res);
    }
    if (IS_INT(args[0]) && IS_INT(args[1]) && AS_INT(args[1]) >= 0) {
        int64_t base = AS_INT(args[0]);
        int64_t exp = AS_INT(args[1]);
        int64_t res = 1;
        for (int64_t i = 0; i < exp; i++) res *= base;
        return INT_VAL(res);
    }
    return FLOAT_VAL(pow(AS_NUMBER(args[0]), AS_NUMBER(args[1])));
}

static Value builtinLocals(int argCount, Value* args) {
    (void)argCount; (void)args;
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    if (vm.frameCount > 0) {
        CallFrame* frame = &vm.frames[vm.frameCount - 1];
        ObjFunction* fn = frame->closure->function;
        if (fn->paramNameCount > 0) {
            for (int i = 0; i < fn->paramNameCount; i++) {
                dictSet(dict, OBJ_VAL(fn->paramNames[i]), frame->slots[i + 1]);
            }
        } else {
            for (int i = 0; i < vm.globals.capacity; i++) {
                Entry* entry = &vm.globals.entries[i];
                if (entry->key != NULL) {
                    dictSet(dict, OBJ_VAL(entry->key), entry->value);
                }
            }
        }
    }
    pop();
    return OBJ_VAL(dict);
}

static void dirAppendUnique(ObjList* list, ObjString* str) {
    for (int i = 0; i < list->items.count; i++) {
        if (IS_STRING(list->items.values[i])) {
            ObjString* s = AS_STRING(list->items.values[i]);
            if (s == str || (s->length == str->length && memcmp(objStringChars(s), objStringChars(str), str->length) == 0)) {
                return;
            }
        }
    }
    listAppend(list, OBJ_VAL(str));
}

static void dirSort(ObjList* list) {
    for (int i = 0; i < list->items.count - 1; i++) {
        for (int j = i + 1; j < list->items.count; j++) {
            if (IS_STRING(list->items.values[i]) && IS_STRING(list->items.values[j])) {
                if (strcmp(AS_CSTRING(list->items.values[i]), AS_CSTRING(list->items.values[j])) > 0) {
                    Value tmp = list->items.values[i];
                    list->items.values[i] = list->items.values[j];
                    list->items.values[j] = tmp;
                }
            }
        }
    }
}

static Value builtinDirExt(int argCount, Value* args) {
    ObjList* list = newList();
    push(OBJ_VAL(list));
    if (argCount == 0) {
        for (int i = 0; i < vm.globals.capacity; i++) {
            Entry* entry = &vm.globals.entries[i];
            if (entry->key != NULL) {
                dirAppendUnique(list, entry->key);
            }
        }
    } else {
        Value v = args[0];
        if (IS_DICT(v)) {
            ObjDict* d = AS_DICT(v);
            for (int i = 0; i < d->capacity; i++) {
                if (d->entries[i].isOccupied) {
                    if (IS_STRING(d->entries[i].key)) {
                        dirAppendUnique(list, AS_STRING(d->entries[i].key));
                    } else {
                        char* ks = valueToStringAlloc(d->entries[i].key);
                        dirAppendUnique(list, copyString(ks, (int)strlen(ks)));
                        free(ks);
                    }
                }
            }
        } else if (IS_INSTANCE(v)) {
            ObjInstance* inst = AS_INSTANCE(v);
            for (int i = 0; i < inst->fieldCount; i++) {
                dirAppendUnique(list, inst->fieldKeys[i]);
            }
            for (int i = 0; i < inst->fields.capacity; i++) {
                Entry* e = &inst->fields.entries[i];
                if (e->key != NULL) dirAppendUnique(list, e->key);
            }
            ObjClass* _mstart_klass = inst->klass;
        for (int _idx = 0; _idx < _mstart_klass->mroCount; _idx++) {
            ObjClass* klass = _mstart_klass->mro[_idx];
                for (int i = 0; i < klass->methods.capacity; i++) {
                    Entry* e = &klass->methods.entries[i];
                    if (e->key != NULL) dirAppendUnique(list, e->key);
                }
                
            }
        } else if (IS_CLASS(v)) {
            ObjClass* _startClass = AS_CLASS(v);
            for (int _i = 0; _i < _startClass->mroCount; _i++) {
                ObjClass* klass = _startClass->mro[_i];
                for (int i = 0; i < klass->methods.capacity; i++) {
                    Entry* e = &klass->methods.entries[i];
                    if (e->key != NULL) dirAppendUnique(list, e->key);
                }
            }
        } else if (IS_MODULE(v)) {
            ObjModule* mod = AS_MODULE(v);
            for (int i = 0; i < mod->globals.capacity; i++) {
                Entry* e = &mod->globals.entries[i];
                if (e->key != NULL) dirAppendUnique(list, e->key);
            }
        } else if (IS_RECORD(v)) {
            ObjRecord* rec = AS_RECORD(v);
            for (int i = 0; i < rec->def->fieldCount; i++) {
                dirAppendUnique(list, rec->def->fieldNames[i]);
            }
        } else if (IS_ENUM(v)) {
            ObjEnum* ed = AS_ENUM(v);
            for (int i = 0; i < ed->values.capacity; i++) {
                Entry* e = &ed->values.entries[i];
                if (e->key != NULL) dirAppendUnique(list, e->key);
            }
        } else if (IS_LIST(v)) {
            static const char* listMethods[] = {
                "append", "clear", "copy", "count", "extend",
                "index", "insert", "pop", "remove", "reverse", "sort", NULL
            };
            for (int i = 0; listMethods[i] != NULL; i++) {
                dirAppendUnique(list, copyString(listMethods[i], (int)strlen(listMethods[i])));
            }
        } else if (IS_STRING(v)) {
            static const char* strMethods[] = {
                "capitalize", "endswith", "find", "format", "isalnum", "isalpha",
                "isdigit", "islower", "isspace", "isupper", "join", "lower",
                "replace", "split", "startswith", "strip", "title", "upper", NULL
            };
            for (int i = 0; strMethods[i] != NULL; i++) {
                dirAppendUnique(list, copyString(strMethods[i], (int)strlen(strMethods[i])));
            }
        }
    }
    dirSort(list);
    pop();
    return OBJ_VAL(list);
}

static Value builtinProperty(int argCount, Value* args) {
    Value getter = (argCount > 0) ? args[0] : NONE_VAL;
    Value setter = (argCount > 1) ? args[1] : NONE_VAL;
    Value deleter = (argCount > 2) ? args[2] : NONE_VAL;
    return OBJ_VAL(newProperty(getter, setter, deleter));
}

// =============================================================================
// Registration Entrypoint
// =============================================================================

void registerBuiltinReflect(void) {
    defineNative("getattr", builtinGetattr, -1);
    defineNative("hasattr", builtinHasattr, 2);
    defineNative("setattr", builtinSetattr, 3);
    defineNative("delattr", builtinDelattr, 2);
    defineNative("callable", builtinCallable, 1);
    defineNative("issubclass", builtinIssubclass, 2);
    defineNative("id", builtinId, 1);
    defineNative("hash", builtinHash, 1);
    defineNative("repr", builtinRepr, 1);
    defineNative("chr", builtinChr, 1);
    defineNative("ord", builtinOrd, 1);
    defineNative("bin", builtinBin, 1);
    defineNative("oct", builtinOct, 1);
    defineNative("hex", builtinHex, 1);
    defineNative("pow", builtinPow, -1);
    defineNative("locals", builtinLocals, 0);
    defineNative("dir", builtinDirExt, -1);
    defineNative("property", builtinProperty, -1);
}
