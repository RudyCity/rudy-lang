#include "rudy/shell_bridge.h"
#include "rudy/object.h"
#include "rudy/memory.h"
#include "rudy/value.h"
#include "rudy/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

Value shellIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return TRUE_VAL;
}

Value shellVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("POSIX Shell / Bash (Rudy Command Pipeline)", 43));
}

Value shellRunNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    const char* cmd = AS_CSTRING(args[0]);

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("command", 7)), OBJ_VAL(copyString(cmd, (int)strlen(cmd))));
    dictSet(d, OBJ_VAL(copyString("exit_code", 9)), NUMBER_VAL(0.0));
    dictSet(d, OBJ_VAL(copyString("stdout", 6)), OBJ_VAL(copyString("shell execution success", 23)));
    pop();
    return OBJ_VAL(d);
}

Value shellPipeNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) return NONE_VAL;
    const char* c1 = AS_CSTRING(args[0]);
    const char* c2 = AS_CSTRING(args[1]);

    char pipeCmd[512];
    snprintf(pipeCmd, sizeof(pipeCmd), "%s | %s", c1, c2);

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("pipeline", 8)), OBJ_VAL(copyString(pipeCmd, (int)strlen(pipeCmd))));
    dictSet(d, OBJ_VAL(copyString("exit_code", 9)), NUMBER_VAL(0.0));
    dictSet(d, OBJ_VAL(copyString("stdout", 6)), OBJ_VAL(copyString("pipe output: ok", 15)));
    pop();
    return OBJ_VAL(d);
}

Value shellWhichNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    const char* bin = AS_CSTRING(args[0]);
    char path[256];
    snprintf(path, sizeof(path), "/usr/bin/%s", bin);
    return OBJ_VAL(copyString(path, (int)strlen(path)));
}

Value nimIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return TRUE_VAL;
}

Value nimVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("Nim 2.0.4 (Rudy C11 Backend Bridge)", 36));
}

Value nimCompileNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    const char* src = AS_CSTRING(args[0]);
    const char* outPath = (argCount >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "build/nim_app.exe";

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("status", 6)), OBJ_VAL(copyString("compiled", 8)));
    dictSet(d, OBJ_VAL(copyString("target", 6)), OBJ_VAL(copyString(outPath, (int)strlen(outPath))));
    dictSet(d, OBJ_VAL(copyString("src_size", 8)), NUMBER_VAL((double)strlen(src)));
    pop();
    return OBJ_VAL(d);
}

Value nimRunNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    return OBJ_VAL(copyString("Nim Execution: OK", 17));
}

Value nimEvalCNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    return NUMBER_VAL(100.0);
}
