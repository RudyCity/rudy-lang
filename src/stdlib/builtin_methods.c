#include "rudy/stdlib/builtin_internal.h"
#include "rudy/core/bigint.h"

/* bytes/bytearray method dispatch lives in builtin_methods_bytes.c. */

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
    if (IS_MEMORYVIEW(receiver)) {
        return callMemoryViewMethod(receiver, methodName, argCount, args, outResult);
    }
    if (IS_BYTES(receiver) || IS_BYTEARRAY(receiver)) {
        return callBytesMethod(receiver, methodName, argCount, args, outResult);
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
            bool signedValue = false;
            if (argCount >= 3) {
                if (IS_BOOL(args[2])) signedValue = AS_BOOL(args[2]);
                else if (IS_INT(args[2])) signedValue = AS_INT(args[2]) != 0;
            }
            bool negative = val < 0;
            if (negative && !signedValue) {
                runtimeError("OverflowError: can't convert negative int to unsigned.");
                return false;
            }
            uint64_t uval = negative ? ((uint64_t)(-(val + 1)) + 1) : (uint64_t)val;
            if (length == 0) {
                if (uval != 0) {
                    runtimeError("OverflowError: int too big to convert.");
                    return false;
                }
            } else if (length < 8) {
                uint64_t limit = ((uint64_t)1) << (length * 8);
                if (!negative) {
                    if (uval >= limit || (signedValue && (uval & (limit >> 1)))) {
                        runtimeError("OverflowError: int too big to convert.");
                        return false;
                    }
                } else {
                    uint64_t maxMagnitude = ((uint64_t)1) << (length * 8 - 1);
                    if (uval > maxMagnitude) {
                        runtimeError("OverflowError: int too big to convert.");
                        return false;
                    }
                }
            }
            uint8_t stackBuf[1024];
            for (int i = 0; i < length; i++) {
                int byteIdx = isLittle ? i : (length - 1 - i);
                stackBuf[byteIdx] = (i < 8) ? (uint8_t)((uval >> (i * 8)) & 0xFF) : 0;
            }
            if (negative) {
                for (int i = 0; i < length; i++) stackBuf[i] = (uint8_t)~stackBuf[i];
                int carry = 1;
                if (isLittle) {
                    for (int i = 0; i < length && carry; i++) {
                        int v = stackBuf[i] + carry;
                        stackBuf[i] = (uint8_t)v;
                        carry = v > 0xFF;
                    }
                } else {
                    for (int i = length - 1; i >= 0 && carry; i--) {
                        int v = stackBuf[i] + carry;
                        stackBuf[i] = (uint8_t)v;
                        carry = v > 0xFF;
                    }
                }
            }
            *outResult = OBJ_VAL(allocateBytes(stackBuf, length));
            return true;
        }
        if (strcmp(methodName, "bit_length") == 0) {
            uint64_t u = (val < 0) ? (uint64_t)(-(val + 1)) + 1 : (uint64_t)val;
            int bits = 0;
            while (u > 0) {
                bits++;
                u >>= 1;
            }
            *outResult = INT_VAL(bits);
            return true;
        }
        if (strcmp(methodName, "bit_count") == 0) {
            uint64_t u = (val < 0) ? (uint64_t)(-(val + 1)) + 1 : (uint64_t)val;
            int bits = 0;
            while (u > 0) { bits += (int)(u & 1); u >>= 1; }
            *outResult = INT_VAL(bits);
            return true;
        }
        if (IS_FLOAT(receiver) && strcmp(methodName, "is_integer") == 0) {
            double d = AS_FLOAT(receiver);
            double integral = 0.0;
            *outResult = BOOL_VAL(isfinite(d) && modf(d, &integral) == 0.0);
            return true;
        }
        if (IS_FLOAT(receiver) && strcmp(methodName, "as_integer_ratio") == 0) {
            double d = AS_FLOAT(receiver);
            if (!isfinite(d)) {
                runtimeError("OverflowError: cannot convert non-finite float to an integer ratio.");
                return false;
            }
            int64_t num = 0;
            int64_t den = 1;
            if (d != 0.0) {
                double x = d;
                int guard = 0;
                while (x != floor(x) && guard < 62) {
                    x *= 2.0;
                    den *= 2;
                    guard++;
                }
                if (x > 9.0e18 || x < -9.0e18) {
                    runtimeError("OverflowError: float is too large for a 64-bit integer ratio.");
                    return false;
                }
                num = (int64_t)x;
                while (num != 0 && den > 1 && (num % 2) == 0 && (den % 2) == 0) {
                    num /= 2;
                    den /= 2;
                }
                if (num == 0) den = 1;
            }
            ObjTuple* ratio = newTuple(2);
            push(OBJ_VAL(ratio));
            ratio->items.values[0] = INT_VAL(num);
            ratio->items.values[1] = INT_VAL(den);
            pop();
            *outResult = OBJ_VAL(ratio);
            return true;
        }
    }

    if (IS_BIGINT(receiver)) {
        ObjBigInt* big = AS_BIGINT(receiver);
        if (strcmp(methodName, "to_bytes") == 0) {
            if (argCount < 2) {
                runtimeError("to_bytes() requires at least 2 arguments (length, byteorder).");
                return false;
            }
            if (!IS_INT(args[0])) {
                runtimeError("to_bytes() argument 1 (length) must be an integer.");
                return false;
            }
            int length = (int)AS_INT(args[0]);
            if (length < 0 || length > 4096) {
                runtimeError("to_bytes() length must be non-negative and <= 4096.");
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
            bool signedValue = false;
            if (argCount >= 3) {
                if (IS_BOOL(args[2])) signedValue = AS_BOOL(args[2]);
                else if (IS_INT(args[2])) signedValue = AS_INT(args[2]) != 0;
            }
            bool negative = big->size < 0;
            if (negative && !signedValue) {
                runtimeError("OverflowError: can't convert negative int to unsigned.");
                return false;
            }
            uint8_t* buffer = (uint8_t*)malloc(length > 0 ? (size_t)length : 1);
            if (buffer == NULL) {
                runtimeError("Out of memory in to_bytes().");
                return false;
            }
            if (length > 0) memset(buffer, 0, (size_t)length);
            /* Stack roots: [magnitude, base(256), current]. */
            ObjBigInt* magnitude = negative ? bigIntAbs(big) : bigIntCopy(big);
            push(OBJ_VAL(magnitude));
            ObjBigInt* base = bigIntFromInt64(256);
            push(OBJ_VAL(base));
            ObjBigInt* current = magnitude;
            push(OBJ_VAL(current));
            for (int i = 0; i < length; i++) {
                ObjBigInt* remainder = bigIntMod(current, base);
                push(OBJ_VAL(remainder));
                int64_t byteVal = 0;
                bigIntToInt64(remainder, &byteVal);
                pop(); /* remainder */
                int idx = isLittle ? i : (length - 1 - i);
                buffer[idx] = (uint8_t)(byteVal & 0xFF);
                ObjBigInt* quotient = bigIntFloorDiv(current, base);
                pop(); /* current */
                push(OBJ_VAL(quotient));
                current = quotient;
            }
            bool overflow = !bigIntEqualsInt64(current, 0);
            pop(); /* current */
            pop(); /* base */
            pop(); /* magnitude */
            if (overflow) {
                free(buffer);
                runtimeError("OverflowError: int too big to convert.");
                return false;
            }
            if (negative) {
                /* Two's complement over the requested width. */
                for (int i = 0; i < length; i++) buffer[i] = (uint8_t)~buffer[i];
                int carry = 1;
                if (isLittle) {
                    for (int i = 0; i < length && carry; i++) { int v = buffer[i] + carry; buffer[i] = (uint8_t)v; carry = v > 0xFF; }
                } else {
                    for (int i = length - 1; i >= 0 && carry; i--) { int v = buffer[i] + carry; buffer[i] = (uint8_t)v; carry = v > 0xFF; }
                }
            }
            if (signedValue && length > 0) {
                int msb = isLittle ? (length - 1) : 0;
                bool signSet = (buffer[msb] & 0x80) != 0;
                if (negative != signSet) {
                    free(buffer);
                    runtimeError("OverflowError: int too big to convert.");
                    return false;
                }
            }
            *outResult = OBJ_VAL(allocateBytes(buffer, length));
            free(buffer);
            return true;
        }
    }

    if (IS_NATIVE(receiver)) {
        return callBuiltinTypeMethod(receiver, methodName, argCount, args, outResult);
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
