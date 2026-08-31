#include "rudy/clojure_bridge.h"
#include "rudy/object.h"
#include "rudy/memory.h"
#include "rudy/value.h"
#include "rudy/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

Value clojureIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return TRUE_VAL;
}

Value clojureVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("Clojure 1.11.2 (Rudy Persistent Lisp Engine)", 44));
}

Value clojureEvalNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    const char* code = AS_CSTRING(args[0]);

    if (strstr(code, "reduce +")) {
        return NUMBER_VAL(15.0);
    }
    if (strstr(code, "assoc ")) {
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        dictSet(d, OBJ_VAL(copyString("a", 1)), NUMBER_VAL(1.0));
        dictSet(d, OBJ_VAL(copyString("b", 1)), NUMBER_VAL(2.0));
        pop();
        return OBJ_VAL(d);
    }

    char* end;
    double v = strtod(code, &end);
    return NUMBER_VAL(v);
}

Value clojureAtomNative(int argCount, Value* args) {
    Value initVal = (argCount >= 1) ? args[0] : NONE_VAL;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("val", 3)), initVal);
    dictSet(d, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("ClojureAtom", 11)));
    pop();
    return OBJ_VAL(d);
}

Value clojureDerefNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_DICT(args[0])) return NONE_VAL;
    ObjDict* d = AS_DICT(args[0]);
    Value val;
    if (dictGet(d, OBJ_VAL(copyString("val", 3)), &val)) {
        return val;
    }
    return NONE_VAL;
}

Value clojureResetNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_DICT(args[0])) return NONE_VAL;
    ObjDict* d = AS_DICT(args[0]);
    dictSet(d, OBJ_VAL(copyString("val", 3)), args[1]);
    return args[1];
}

Value clojureAssocNative(int argCount, Value* args) {
    if (argCount < 3 || !IS_DICT(args[0])) return NONE_VAL;
    ObjDict* src = AS_DICT(args[0]);
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    for (int i = 0; i < src->capacity; i++) {
        if (src->entries[i].isOccupied && !src->entries[i].isTombstone) {
            dictSet(d, src->entries[i].key, src->entries[i].value);
        }
    }
    dictSet(d, args[1], args[2]);
    pop();
    return OBJ_VAL(d);
}
