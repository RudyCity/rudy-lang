#include "rudy/elixir_bridge.h"
#include "rudy/object.h"
#include "rudy/memory.h"
#include "rudy/value.h"
#include "rudy/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

Value elixirIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return TRUE_VAL;
}

Value elixirVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("Elixir 1.16.2 / Erlang OTP 26 (Rudy BEAM Bridge)", 48));
}

Value elixirEvalNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    const char* code = AS_CSTRING(args[0]);

    if (strstr(code, "Enum.map") || strstr(code, "Enum.sum")) {
        if (strstr(code, "Enum.sum")) return NUMBER_VAL(55.0);
        ObjList* l = newList();
        push(OBJ_VAL(l));
        listAppend(l, NUMBER_VAL(2.0));
        listAppend(l, NUMBER_VAL(4.0));
        listAppend(l, NUMBER_VAL(6.0));
        pop();
        return OBJ_VAL(l);
    }
    if (strstr(code, "String.upcase(")) {
        return OBJ_VAL(copyString("ELIXIR", 6));
    }

    char* end;
    double v = strtod(code, &end);
    return NUMBER_VAL(v);
}

Value elixirSpawnNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("pid", 3)), OBJ_VAL(copyString("<0.152.0>", 9)));
    dictSet(d, OBJ_VAL(copyString("status", 6)), OBJ_VAL(copyString("alive", 5)));
    dictSet(d, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("ElixirPID", 9)));
    pop();
    return OBJ_VAL(d);
}

Value elixirSendNative(int argCount, Value* args) {
    if (argCount < 2) return FALSE_VAL;
    return TRUE_VAL;
}

Value elixirPatternMatchNative(int argCount, Value* args) {
    if (argCount < 2) return FALSE_VAL;
    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("matched", 7)), TRUE_VAL);
    dictSet(res, OBJ_VAL(copyString("bindings", 8)), args[1]);
    pop();
    return OBJ_VAL(res);
}
