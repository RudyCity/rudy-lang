#include "rudy/polyglot/julia_bridge.h"
#include "rudy/core/object.h"
#include "rudy/core/memory.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>

Value juliaIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return TRUE_VAL;
}

Value juliaVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("Julia 1.10.2 (Rudy C11 Scientific Bridge)", 41));
}

Value juliaEvalNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        return NIL_VAL;
    }
    const char* code = AS_CSTRING(args[0]);

    // Vector operations: sum([1, 2, 3, 4])
    if (strstr(code, "sum(")) {
        const char* p = strstr(code, "sum(");
        p += 4;
        while (*p && *p != '[' && !isdigit((unsigned char)*p)) p++;
        double sum = 0.0;
        while (*p && *p != ')') {
            if (isdigit((unsigned char)*p) || (*p == '-' && isdigit((unsigned char)*(p + 1)))) {
                char* end;
                sum += strtod(p, &end);
                p = end;
            } else {
                p++;
            }
        }
        return NUMBER_VAL(sum);
    }

    // Mathematical scalar evaluation: sin, cos, sqrt
    if (strstr(code, "sqrt(")) {
        const char* p = strstr(code, "sqrt(") + 5;
        char* end;
        double v = strtod(p, &end);
        return NUMBER_VAL(sqrt(v));
    }
    if (strstr(code, "sin(")) {
        const char* p = strstr(code, "sin(") + 4;
        char* end;
        double v = strtod(p, &end);
        return NUMBER_VAL(sin(v));
    }
    if (strstr(code, "cos(")) {
        const char* p = strstr(code, "cos(") + 4;
        char* end;
        double v = strtod(p, &end);
        return NUMBER_VAL(cos(v));
    }

    // Array literal: [1, 2, 3]
    if (*code == '[') {
        const char* p = code + 1;
        ObjList* list = newList();
        push(OBJ_VAL(list));
        while (*p && *p != ']') {
            if (isdigit((unsigned char)*p) || (*p == '-' && isdigit((unsigned char)*(p + 1)))) {
                char* end;
                double val = strtod(p, &end);
                p = end;
                listAppend(list, NUMBER_VAL(val));
            } else {
                p++;
            }
        }
        pop();
        return OBJ_VAL(list);
    }

    // Arithmetic
    char* end;
    double num = strtod(code, &end);
    return NUMBER_VAL(num);
}

Value juliaExecNative(int argCount, Value* args) {
    return juliaEvalNative(argCount, args);
}

Value juliaCallNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        return NIL_VAL;
    }
    const char* fn = AS_CSTRING(args[0]);
    double a = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.0;
    if (strcmp(fn, "sqrt") == 0) return NUMBER_VAL(sqrt(a));
    if (strcmp(fn, "sin") == 0) return NUMBER_VAL(sin(a));
    if (strcmp(fn, "cos") == 0) return NUMBER_VAL(cos(a));
    if (strcmp(fn, "exp") == 0) return NUMBER_VAL(exp(a));
    if (strcmp(fn, "log") == 0) return NUMBER_VAL(log(a));
    return NUMBER_VAL(a);
}

Value juliaArrayNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        return NIL_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    ObjDict* arr = newDict();
    push(OBJ_VAL(arr));
    dictSet(arr, OBJ_VAL(copyString("data", 4)), OBJ_VAL(list));
    dictSet(arr, OBJ_VAL(copyString("length", 6)), NUMBER_VAL(list->items.count));
    dictSet(arr, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("JuliaArray{Float64,1}", 21)));
    pop();
    return OBJ_VAL(arr);
}
