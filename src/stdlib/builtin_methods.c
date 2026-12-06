#include "rudy/stdlib/builtin_internal.h"

/* KI-24: strict UTF-8 validation for bytes.decode(). */
static bool utf8BytesValid(const uint8_t* s, int len) {
    int i = 0;
    while (i < len) {
        uint8_t c = s[i];
        if (c < 0x80) { i++; continue; }
        if ((c & 0xE0) == 0xC0) {
            if (c < 0xC2 || i + 1 >= len || (s[i + 1] & 0xC0) != 0x80) return false;
            i += 2;
        } else if ((c & 0xF0) == 0xE0) {
            if (i + 2 >= len || (s[i + 1] & 0xC0) != 0x80 || (s[i + 2] & 0xC0) != 0x80) return false;
            if ((c == 0xE0 && s[i + 1] < 0xA0) || (c == 0xED && s[i + 1] > 0x9F)) return false;
            i += 3;
        } else if ((c & 0xF8) == 0xF0) {
            if (i + 3 >= len || (s[i + 1] & 0xC0) != 0x80 || (s[i + 2] & 0xC0) != 0x80 || (s[i + 3] & 0xC0) != 0x80) return false;
            if (c > 0xF4 || (c == 0xF0 && s[i + 1] < 0x90) || (c == 0xF4 && s[i + 1] > 0x8F)) return false;
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

/* Grow a bytearray's backing store. The caller keeps the receiver rooted on
 * the VM stack so a GC triggered inside ALLOCATE cannot collect it. */
static void byteArrayEnsure(ObjByteArray* ba, int needed) {
    if (needed <= ba->capacity) return;
    int newCap = ba->capacity < 16 ? 16 : ba->capacity;
    while (newCap < needed) {
        if (newCap > 1073741823) { newCap = needed; break; }
        newCap *= 2;
    }
    uint8_t* nb = ALLOCATE(uint8_t, newCap);
    if (ba->count > 0 && ba->bytes != NULL) {
        memcpy(nb, ba->bytes, (size_t)ba->count);
    }
    if (ba->bytes != NULL) FREE_ARRAY(uint8_t, ba->bytes, ba->capacity);
    ba->bytes = nb;
    ba->capacity = newCap;
}

bool callObjectMethod(Value receiver, ObjString* name, int argCount, Value* args, Value* outResult) {
    const char* methodName = objStringChars(name);

    if (IS_TENSOR(receiver)) return callTensorMethod(receiver, methodName, argCount, args, outResult);
    if (IS_STRING(receiver)) return callStringMethod(receiver, methodName, argCount, args, outResult);
    if (IS_LIST(receiver)) return callListMethod(receiver, methodName, argCount, args, outResult);
    if (IS_TUPLE(receiver)) {
        if (strcmp(methodName, "len") == 0 || strcmp(methodName, "size") == 0) {
            *outResult = INT_VAL(AS_TUPLE(receiver)->items.count);
            return true;
        }
        return false;
    }
    if (IS_BYTES(receiver)) {
        ObjBytes* bytes = AS_BYTES(receiver);
        if (strcmp(methodName, "len") == 0 || strcmp(methodName, "length") == 0) {
            *outResult = INT_VAL(bytes->length);
            return true;
        }
        if (strcmp(methodName, "decode") == 0) {
            const char* codec = "utf-8";
            if (argCount >= 1) {
                if (!IS_STRING(args[0])) {
                    runtimeError("bytes.decode() codec must be a string.");
                    return false;
                }
                codec = AS_CSTRING(args[0]);
            }
            if (strcmp(codec, "utf-8") != 0 && strcmp(codec, "utf8") != 0) {
                runtimeError("bytes.decode() unsupported codec '%s' (only 'utf-8').", codec);
                return false;
            }
            if (bytes->length > 0 && !utf8BytesValid(bytes->bytes, bytes->length)) {
                runtimeError("bytes.decode(): invalid utf-8 byte sequence.");
                return false;
            }
            *outResult = OBJ_VAL(copyString((const char*)bytes->bytes, bytes->length));
            return true;
        }
        return false;
    }
    if (IS_BYTEARRAY(receiver)) {
        ObjByteArray* ba = AS_BYTEARRAY(receiver);
        if (strcmp(methodName, "len") == 0 || strcmp(methodName, "length") == 0) {
            *outResult = INT_VAL(ba->count);
            return true;
        }
        if (strcmp(methodName, "to_bytes") == 0 || strcmp(methodName, "copy") == 0) {
            *outResult = OBJ_VAL(allocateBytes(ba->bytes, ba->count));
            return true;
        }
        if (strcmp(methodName, "append") == 0) {
            if (argCount != 1 || !IS_NUMBER(args[0])) {
                runtimeError("bytearray.append() takes 1 integer argument.");
                return false;
            }
            int64_t n = IS_INT(args[0]) ? AS_INT(args[0]) : (int64_t)AS_NUMBER(args[0]);
            if (n < 0 || n > 255) {
                runtimeError("bytearray.append() item must be in range(0, 256).");
                return false;
            }
            byteArrayEnsure(ba, ba->count + 1);
            ba->bytes[ba->count++] = (uint8_t)n;
            *outResult = NONE_VAL;
            return true;
        }
        if (strcmp(methodName, "extend") == 0) {
            if (argCount != 1) {
                runtimeError("bytearray.extend() takes 1 argument.");
                return false;
            }
            Value src = args[0];
            int count = 0;
            const uint8_t* bytes = NULL;
            if (IS_BYTES(src)) {
                count = AS_BYTES(src)->length;
                bytes = AS_BYTES(src)->bytes;
            } else if (IS_BYTEARRAY(src)) {
                count = AS_BYTEARRAY(src)->count;
                bytes = AS_BYTEARRAY(src)->bytes;
            } else if (IS_STRING(src)) {
                ObjString* s = AS_STRING(src);
                count = s->length;
                bytes = (const uint8_t*)objStringChars(s);
            }
            if (bytes != NULL && count > 0) {
                byteArrayEnsure(ba, ba->count + count);
                memcpy(ba->bytes + ba->count, bytes, (size_t)count);
                ba->count += count;
                *outResult = NONE_VAL;
                return true;
            }
            if (IS_LIST(src)) {
                ObjList* list = AS_LIST(src);
                byteArrayEnsure(ba, ba->count + list->items.count);
                for (int i = 0; i < list->items.count; i++) {
                    Value v = list->items.values[i];
                    int64_t n = IS_NUMBER(v) ? (IS_INT(v) ? AS_INT(v) : (int64_t)AS_NUMBER(v)) : 0;
                    if (n < 0) n = 0;
                    if (n > 255) n = 255;
                    ba->bytes[ba->count++] = (uint8_t)n;
                }
                *outResult = NONE_VAL;
                return true;
            }
            if (count == 0 && bytes != NULL) {
                *outResult = NONE_VAL;
                return true;
            }
            runtimeError("bytearray.extend() expects bytes, bytearray, string or list.");
            return false;
        }
        if (strcmp(methodName, "decode") == 0) {
            const char* codec = "utf-8";
            if (argCount >= 1) {
                if (!IS_STRING(args[0])) {
                    runtimeError("bytearray.decode() codec must be a string.");
                    return false;
                }
                codec = AS_CSTRING(args[0]);
            }
            if (strcmp(codec, "utf-8") != 0 && strcmp(codec, "utf8") != 0) {
                runtimeError("bytearray.decode() unsupported codec '%s' (only 'utf-8').", codec);
                return false;
            }
            if (ba->count > 0 && !utf8BytesValid(ba->bytes, ba->count)) {
                runtimeError("bytearray.decode(): invalid utf-8 byte sequence.");
                return false;
            }
            *outResult = OBJ_VAL(copyString((const char*)ba->bytes, ba->count));
            return true;
        }
        return false;
    }
    if (IS_DICT(receiver)) return callDictMethod(receiver, methodName, argCount, args, outResult);
    if (IS_SET(receiver)) return callSetMethod(receiver, methodName, argCount, args, outResult);
    if (IS_FILE(receiver)) return callFileMethod(receiver, methodName, argCount, args, outResult);
    if (IS_SQLITE_DB(receiver)) return callSqliteMethod(receiver, methodName, argCount, args, outResult);
    if (IS_THREAD(receiver) || IS_LOCK(receiver) || IS_ACTOR(receiver) || IS_TASK(receiver) ||
        IS_CHANNEL(receiver) || IS_ACTOR_POOL(receiver) || IS_SUPERVISOR(receiver) || IS_RING_BUFFER(receiver)) {
        return callConcurrencyMethod(receiver, methodName, argCount, args, outResult);
    }
    if (IS_DATAFRAME(receiver) || IS_FLUTTER_ENGINE(receiver) || IS_WEBSOCKET_SERVER(receiver) ||
        IS_GUI_WINDOW(receiver) || IS_GGUF_MODEL(receiver) || IS_LLAMA_MODEL(receiver) || IS_LLAMA_CONTEXT(receiver)) {
        return callExtraMethods(receiver, methodName, argCount, args, outResult);
    }
    if (IS_REGEX_MATCH(receiver)) {
        return callRegexMatchMethod(receiver, methodName, argCount, args, outResult);
    }
    if (IS_ARG_PARSER(receiver)) {
        return callArgParserMethod(receiver, methodName, argCount, args, outResult);
    }
    if (IS_PROPERTY(receiver)) {
        ObjProperty* prop = AS_PROPERTY(receiver);
        if (strcmp(methodName, "setter") == 0 && argCount == 1) {
            *outResult = OBJ_VAL(newProperty(prop->getter, args[0], prop->deleter));
            return true;
        }
        if (strcmp(methodName, "deleter") == 0 && argCount == 1) {
            *outResult = OBJ_VAL(newProperty(prop->getter, prop->setter, args[0]));
            return true;
        }
        if (strcmp(methodName, "getter") == 0 && argCount == 1) {
            *outResult = OBJ_VAL(newProperty(args[0], prop->setter, prop->deleter));
            return true;
        }
    }
    if (IS_GENERATOR(receiver)) {
        if (strcmp(methodName, "send") == 0) {
            if (argCount != 1) {
                runtimeError("TypeError: generator.send() takes exactly 1 argument.");
                return false;
            }
            Value packed[2] = {receiver, args[0]};
            *outResult = builtinGeneratorSend(2, packed);
            return true;
        }
        if (strcmp(methodName, "__next__") == 0 || strcmp(methodName, "next") == 0) {
            *outResult = builtinNext(1, &receiver);
            return true;
        }
        if (strcmp(methodName, "__iter__") == 0) {
            *outResult = receiver;
            return true;
        }
    }

    if (IS_INT(receiver) || IS_FLOAT(receiver)) {
        int64_t val = IS_INT(receiver) ? AS_INT(receiver) : (int64_t)AS_FLOAT(receiver);
        if (strcmp(methodName, "to_bytes") == 0) {
            if (argCount < 2) {
                runtimeError("to_bytes() requires at least 2 arguments (length, byteorder).");
                return false;
            }
            if (!IS_INT(args[0]) && !IS_FLOAT(args[0])) {
                runtimeError("to_bytes() argument 1 (length) must be an integer.");
                return false;
            }
            int length = (int)(IS_INT(args[0]) ? AS_INT(args[0]) : AS_FLOAT(args[0]));
            if (length < 0 || length > 1024) {
                runtimeError("to_bytes() length must be non-negative and <= 1024.");
                return false;
            }
            if (!IS_STRING(args[1])) {
                runtimeError("to_bytes() argument 2 (byteorder) must be 'little' or 'big'.");
                return false;
            }
            const char* order = objStringChars(AS_STRING(args[1]));
            bool isLittle = (strcmp(order, "little") == 0);
            if (!isLittle && strcmp(order, "big") != 0) {
                runtimeError("to_bytes() byteorder must be 'little' or 'big'.");
                return false;
            }
            uint8_t stackBuf[1024];
            uint64_t uval = (uint64_t)val;
            for (int i = 0; i < length; i++) {
                int byteIdx = isLittle ? i : (length - 1 - i);
                stackBuf[byteIdx] = (uint8_t)((uval >> (i * 8)) & 0xFF);
            }
            *outResult = OBJ_VAL(allocateBytes(stackBuf, length));
            return true;
        }
        if (strcmp(methodName, "bit_length") == 0) {
            uint64_t u = (val < 0) ? (uint64_t)(-val) : (uint64_t)val;
            int bits = 0;
            while (u > 0) {
                bits++;
                u >>= 1;
            }
            *outResult = INT_VAL(bits);
            return true;
        }
    }

    if (strcmp(methodName, "__enter__") == 0 || strcmp(methodName, "__aenter__") == 0) {
        *outResult = receiver;
        return true;
    }

    if (strcmp(methodName, "__exit__") == 0 || strcmp(methodName, "__aexit__") == 0) {
        *outResult = NONE_VAL;
        return true;
    }

    runtimeError("Object has no method or attribute '%s'.", methodName);
    return false;
}
