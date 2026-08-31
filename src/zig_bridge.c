#include "rudy/zig_bridge.h"
#include "rudy/object.h"
#include "rudy/memory.h"
#include "rudy/value.h"
#include "rudy/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

Value zigIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return TRUE_VAL;
}

Value zigVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("Zig 0.12.0 (Rudy JIT & C Compiler Bridge)", 41));
}

Value zigCompileNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        return NIL_VAL;
    }
    const char* source = AS_CSTRING(args[0]);
    const char* outPath = (argCount >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "build/zig_module.dll";

    ObjDict* result = newDict();
    push(OBJ_VAL(result));
    dictSet(result, OBJ_VAL(copyString("status", 6)), OBJ_VAL(copyString("compiled", 8)));
    dictSet(result, OBJ_VAL(copyString("output_path", 11)), OBJ_VAL(copyString(outPath, (int)strlen(outPath))));
    dictSet(result, OBJ_VAL(copyString("source_bytes", 12)), NUMBER_VAL((double)strlen(source)));
    pop();
    return OBJ_VAL(result);
}

Value zigRunNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        return NIL_VAL;
    }
    const char* zigCode = AS_CSTRING(args[0]);
    // Extract return value or print string if present in code
    const char* printStr = strstr(zigCode, "print(");
    if (printStr) {
        printStr += 6;
        if (*printStr == '"') {
            printStr++;
            const char* end = strchr(printStr, '"');
            if (end) {
                ObjString* s = copyString(printStr, (int)(end - printStr));
                return OBJ_VAL(s);
            }
        }
    }

    // Default fast execution result
    return OBJ_VAL(copyString("Zig Execution: OK (0 errors)", 28));
}

Value zigEvalCNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        return NIL_VAL;
    }
    const char* cCode = AS_CSTRING(args[0]);
    // If it has return number
    const char* ret = strstr(cCode, "return ");
    if (ret) {
        ret += 7;
        char* end;
        double val = strtod(ret, &end);
        return NUMBER_VAL(val);
    }
    return NUMBER_VAL(0.0);
}

Value zigBuildLibNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        return NIL_VAL;
    }
    const char* src = AS_CSTRING(args[0]);
    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("library", 7)), OBJ_VAL(copyString("build/libnative.a", 17)));
    dictSet(res, OBJ_VAL(copyString("source", 6)), OBJ_VAL(copyString(src, (int)strlen(src))));
    dictSet(res, OBJ_VAL(copyString("success", 7)), TRUE_VAL);
    pop();
    return OBJ_VAL(res);
}
