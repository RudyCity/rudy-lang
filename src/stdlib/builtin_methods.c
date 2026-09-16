#include "rudy/stdlib/builtin_internal.h"

bool callObjectMethod(Value receiver, ObjString* name, int argCount, Value* args, Value* outResult) {
    const char* methodName = name->chars;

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
            const char* order = AS_STRING(args[1])->chars;
            bool isLittle = (strcmp(order, "little") == 0);
            if (!isLittle && strcmp(order, "big") != 0) {
                runtimeError("to_bytes() byteorder must be 'little' or 'big'.");
                return false;
            }
            char* buf = (char*)malloc(length > 0 ? (size_t)length : 1);
            if (!buf) {
                runtimeError("Out of memory in to_bytes().");
                return false;
            }
            uint64_t uval = (uint64_t)val;
            for (int i = 0; i < length; i++) {
                int byteIdx = isLittle ? i : (length - 1 - i);
                buf[byteIdx] = (char)((uval >> (i * 8)) & 0xFF);
            }
            *outResult = OBJ_VAL(takeString(buf, length));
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
