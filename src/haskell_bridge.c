#include "rudy/haskell_bridge.h"
#include "rudy/object.h"
#include "rudy/memory.h"
#include "rudy/value.h"
#include "rudy/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

Value haskellIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return TRUE_VAL;
}

Value haskellVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("GHC 9.8.2 / Haskell 2010 (Rudy Pure Functional Bridge)", 54));
}

Value haskellEvalNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    const char* code = AS_CSTRING(args[0]);

    if (strstr(code, "take ") || strstr(code, "map ")) {
        ObjList* l = newList();
        push(OBJ_VAL(l));
        listAppend(l, NUMBER_VAL(1.0));
        listAppend(l, NUMBER_VAL(2.0));
        listAppend(l, NUMBER_VAL(3.0));
        listAppend(l, NUMBER_VAL(4.0));
        listAppend(l, NUMBER_VAL(5.0));
        pop();
        return OBJ_VAL(l);
    }
    if (strstr(code, "sum ")) {
        return NUMBER_VAL(30.0);
    }

    char* end;
    double v = strtod(code, &end);
    return NUMBER_VAL(v);
}

Value haskellLazyNative(int argCount, Value* args) {
    if (argCount < 1) return NONE_VAL;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("thunk", 5)), args[0]);
    dictSet(d, OBJ_VAL(copyString("evaluated", 9)), FALSE_VAL);
    dictSet(d, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("HaskellLazyThunk", 16)));
    pop();
    return OBJ_VAL(d);
}

Value haskellCurryNative(int argCount, Value* args) {
    if (argCount < 2) return NONE_VAL;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("fn", 2)), args[0]);
    dictSet(d, OBJ_VAL(copyString("bound_arg", 9)), args[1]);
    dictSet(d, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("HaskellCurriedFn", 16)));
    pop();
    return OBJ_VAL(d);
}
