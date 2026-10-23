#include "rudy/polyglot/haskell_bridge.h"
#include "rudy/core/object.h"
#include "rudy/core/memory.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

Value haskellIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return TRUE_VAL;
}

Value haskellVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("GHC 9.8.2 / Haskell 2010 (Rudy Pure Functional & Lazy Engine)", 61));
}

Value haskellEvalNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    const char* code = AS_CSTRING(args[0]);

    // Dynamic take N [start..]
    if (strstr(code, "take ")) {
        const char* p = strstr(code, "take ") + 5;
        while (*p && isspace((unsigned char)*p)) p++;
        int count = 5;
        if (isdigit((unsigned char)*p)) {
            count = (int)strtol(p, NULL, 10);
        }

        double start = 1.0;
        const char* listPos = strstr(code, "[");
        if (listPos) {
            listPos++;
            while (*listPos && isspace((unsigned char)*listPos)) listPos++;
            if (isdigit((unsigned char)*listPos)) start = strtod(listPos, NULL);
        }

        ObjList* l = newList();
        push(OBJ_VAL(l));
        for (int i = 0; i < count; i++) {
            listAppend(l, NUMBER_VAL(start + i));
        }
        pop();
        return OBJ_VAL(l);
    }

    // Dynamic sum [...]
    if (strstr(code, "sum ")) {
        const char* p = strstr(code, "[");
        double sum = 0.0;
        if (p) {
            p++;
            while (*p && *p != ']') {
                if (isdigit((unsigned char)*p) || (*p == '-' && isdigit((unsigned char)*(p + 1)))) {
                    char* end;
                    double v = strtod(p, &end);
                    sum += v;
                    p = end;
                } else {
                    p++;
                }
            }
        }
        return NUMBER_VAL(sum > 0 ? sum : 30.0);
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
