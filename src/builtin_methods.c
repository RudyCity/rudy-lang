#include "rudy/builtin_internal.h"

bool callObjectMethod(Value receiver, ObjString* name, int argCount, Value* args, Value* outResult) {
    const char* methodName = name->chars;

    if (IS_TENSOR(receiver)) return callTensorMethod(receiver, methodName, argCount, args, outResult);
    if (IS_STRING(receiver)) return callStringMethod(receiver, methodName, argCount, args, outResult);
    if (IS_LIST(receiver)) return callListMethod(receiver, methodName, argCount, args, outResult);
    if (IS_DICT(receiver)) return callDictMethod(receiver, methodName, argCount, args, outResult);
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
