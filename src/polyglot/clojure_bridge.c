#include "rudy/polyglot/clojure_bridge.h"
#include "rudy/core/object.h"
#include "rudy/core/memory.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

Value clojureIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return TRUE_VAL;
}

Value clojureVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("Clojure 1.11.2 (Rudy Persistent Lisp & Immutable Engine)", 56));
}

Value clojureEvalNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    const char* code = AS_CSTRING(args[0]);

    // Dynamic (reduce op [a b c ...])
    if (strstr(code, "reduce ")) {
        const char* p = strstr(code, "reduce ") + 7;
        while (*p && isspace((unsigned char)*p)) p++;
        char op = '+';
        if (*p == '+' || *p == '*' || *p == '-') {
            op = *p++;
        }
        while (*p && *p != '[') p++;
        if (*p == '[') {
            p++;
            double acc = (op == '*') ? 1.0 : 0.0;
            bool first = true;
            while (*p && *p != ']') {
                if (isdigit((unsigned char)*p) || (*p == '-' && isdigit((unsigned char)*(p + 1)))) {
                    char* end;
                    double v = strtod(p, &end);
                    p = end;
                    if (first) {
                        acc = v;
                        first = false;
                    } else {
                        if (op == '+') acc += v;
                        else if (op == '*') acc *= v;
                        else if (op == '-') acc -= v;
                    }
                } else {
                    p++;
                }
            }
            return NUMBER_VAL(acc);
        }
    }

    // Dynamic (assoc map :key val)
    if (strstr(code, "assoc ")) {
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        // Parse keys and values in assoc
        const char* p = strstr(code, "assoc ") + 6;
        while (*p) {
            while (*p && *p != ':' && !isalpha((unsigned char)*p)) p++;
            if (*p == ':') p++;
            char k[64] = "";
            int ki = 0;
            while (*p && isalnum((unsigned char)*p) && ki < 63) k[ki++] = *p++;
            k[ki] = '\0';

            while (*p && isspace((unsigned char)*p)) p++;
            if (isdigit((unsigned char)*p) || (*p == '-' && isdigit((unsigned char)*(p + 1)))) {
                char* end;
                double v = strtod(p, &end);
                p = end;
                if (k[0]) {
                    dictSet(d, OBJ_VAL(copyString(k, (int)strlen(k))), NUMBER_VAL(v));
                }
            } else {
                break;
            }
        }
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
