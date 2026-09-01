#include "rudy/builtin_internal.h"
// ==========================================
// 4. Standard OS Module
// ==========================================

static Value osGetcwd(int argc, Value* args) {
    (void)argc; (void)args;
    char buf[1024];
    if (getcwd(buf, sizeof(buf)) != NULL) {
        return OBJ_VAL(copyString(buf, (int)strlen(buf)));
    }
    return OBJ_VAL(copyString(".", 1));
}

static Value osSystem(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return INT_VAL(-1);
    int res = system(AS_CSTRING(args[0]));
    return INT_VAL(res);
}

static Value osGetenv(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return NONE_VAL;
    const char* val = getenv(AS_CSTRING(args[0]));
    if (val == NULL) return NONE_VAL;
    return OBJ_VAL(copyString(val, (int)strlen(val)));
}

static Value osExists(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return BOOL_VAL(false);
    FILE* f = fopen(AS_CSTRING(args[0]), "r");
    if (f != NULL) {
        fclose(f);
        return BOOL_VAL(true);
    }
    return BOOL_VAL(false);
}

static Value osRemove(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return BOOL_VAL(false);
    int res = remove(AS_CSTRING(args[0]));
    return BOOL_VAL(res == 0);
}

// ==========================================
// 5. Standard Sys Module
// ==========================================

static Value sysExit(int argc, Value* args) {
    int code = (argc >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 0;
    exit(code);
#if !defined(_MSC_VER)
    return NONE_VAL;
#endif
}


void registerBuiltinOsSys(void) {
    ObjModule* osMod = getOrCreateModule("os");
    defineNativeInTable(&osMod->globals, "getcwd", osGetcwd, 0);
    defineNativeInTable(&osMod->globals, "system", osSystem, 1);
    defineNativeInTable(&osMod->globals, "getenv", osGetenv, 1);
    defineNativeInTable(&osMod->globals, "exists", osExists, 1);
    defineNativeInTable(&osMod->globals, "remove", osRemove, 1);
#if defined(_WIN32) || defined(_WIN64)
    tableSet(&osMod->globals, copyString("name", 4), OBJ_VAL(copyString("nt", 2)));
#elif defined(__APPLE__) && defined(__MACH__)
    tableSet(&osMod->globals, copyString("name", 4), OBJ_VAL(copyString("posix", 5)));
#elif defined(__linux__)
    tableSet(&osMod->globals, copyString("name", 4), OBJ_VAL(copyString("posix", 5)));
#else
    tableSet(&osMod->globals, copyString("name", 4), OBJ_VAL(copyString("posix", 5)));
#endif

    ObjModule* sysMod = getOrCreateModule("sys");
    defineNativeInTable(&sysMod->globals, "exit", sysExit, 1);
    tableSet(&sysMod->globals, copyString("version", 7), OBJ_VAL(copyString(RUDY_VERSION, (int)strlen(RUDY_VERSION))));
#if defined(_WIN32) || defined(_WIN64)
    tableSet(&sysMod->globals, copyString("platform", 8), OBJ_VAL(copyString("win32", 5)));
#elif defined(__APPLE__) && defined(__MACH__)
    tableSet(&sysMod->globals, copyString("platform", 8), OBJ_VAL(copyString("darwin", 6)));
#elif defined(__linux__)
    tableSet(&sysMod->globals, copyString("platform", 8), OBJ_VAL(copyString("linux", 5)));
#else
    tableSet(&sysMod->globals, copyString("platform", 8), OBJ_VAL(copyString("unknown", 7)));
#endif
}
