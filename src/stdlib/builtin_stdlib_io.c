#include "rudy/stdlib/builtin_internal.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

// 27b. shutil module
static Value shutilCopyNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) return BOOL_VAL(false);
    FILE* src = fopen(AS_CSTRING(args[0]), "rb");
    if (!src) return BOOL_VAL(false);
    FILE* dst = fopen(AS_CSTRING(args[1]), "wb");
    if (!dst) { fclose(src); return BOOL_VAL(false); }

    char buf[8192];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), src)) > 0) {
        fwrite(buf, 1, n, dst);
    }
    fclose(src);
    fclose(dst);
    return BOOL_VAL(true);
}

static Value shutilMoveNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) return BOOL_VAL(false);
    int res = rename(AS_CSTRING(args[0]), AS_CSTRING(args[1]));
    if (res == 0) return BOOL_VAL(true);
    // Fallback to copy + remove
    Value copyRes = shutilCopyNative(argCount, args);
    if (AS_BOOL(copyRes)) {
        remove(AS_CSTRING(args[0]));
        return BOOL_VAL(true);
    }
    return BOOL_VAL(false);
}

static Value shutilRmtreeNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return BOOL_VAL(false);
#if defined(_WIN32) || defined(_WIN64)
    char cmd[1024];
    snprintf(cmd, sizeof(cmd), "rmdir /S /Q \"%s\"", AS_CSTRING(args[0]));
    system(cmd);
#else
    char cmd[1024];
    snprintf(cmd, sizeof(cmd), "rm -rf \"%s\"", AS_CSTRING(args[0]));
    system(cmd);
#endif
    return BOOL_VAL(true);
}



// 29. kv module
static Value kvOpenNative(int argCount, Value* args) {
    ObjString* path = (argCount >= 1 && IS_STRING(args[0])) ? AS_STRING(args[0]) : copyString(":memory:", 8);
    ObjDict* store = newDict();
    push(OBJ_VAL(store));
    dictSet(store, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("KVStore", 7)));
    dictSet(store, OBJ_VAL(copyString("path", 4)), OBJ_VAL(path));
    dictSet(store, OBJ_VAL(copyString("data", 4)), OBJ_VAL(newDict()));
    pop();
    return OBJ_VAL(store);
}


// 32. subprocess module
static Value subprocessRunNative(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("subprocess.run() requires a command argument.");
        return NONE_VAL;
    }
    char cmdBuf[1024] = {0};
    if (IS_STRING(args[0])) {
        strncpy(cmdBuf, AS_CSTRING(args[0]), sizeof(cmdBuf) - 1);
    } else if (IS_LIST(args[0])) {
        ObjList* list = AS_LIST(args[0]);
        int offset = 0;
        for (int i = 0; i < list->items.count; i++) {
            if (IS_STRING(list->items.values[i])) {
                const char* s = AS_CSTRING(list->items.values[i]);
                int n = snprintf(cmdBuf + offset, sizeof(cmdBuf) - offset, "%s%s", (i > 0 ? " " : ""), s);
                if (n > 0) offset += n;
            }
        }
    } else {
        runtimeError("subprocess.run() command must be a string or list.");
        return NONE_VAL;
    }

    char outBuf[4096] = {0};
    int retCode = 0;
#ifdef _WIN32
    FILE* pipe = _popen(cmdBuf, "r");
    if (pipe != NULL) {
        size_t readBytes = fread(outBuf, 1, sizeof(outBuf) - 1, pipe);
        outBuf[readBytes] = '\0';
        retCode = _pclose(pipe);
    }
#else
    FILE* pipe = popen(cmdBuf, "r");
    if (pipe != NULL) {
        size_t readBytes = fread(outBuf, 1, sizeof(outBuf) - 1, pipe);
        outBuf[readBytes] = '\0';
        retCode = pclose(pipe);
    }
#endif

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("stdout", 6)), OBJ_VAL(copyString(outBuf, (int)strlen(outBuf))));
    dictSet(res, OBJ_VAL(copyString("stderr", 6)), OBJ_VAL(copyString("", 0)));
    dictSet(res, OBJ_VAL(copyString("returncode", 10)), INT_VAL(retCode));
    pop();
    return OBJ_VAL(res);
}



// 34. pathlib module
static Value pathlibPathNative(int argCount, Value* args) {
    ObjString* path = (argCount >= 1 && IS_STRING(args[0])) ? AS_STRING(args[0]) : copyString(".", 1);
    ObjDict* p = newDict();
    push(OBJ_VAL(p));
    dictSet(p, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("Path", 4)));
    dictSet(p, OBJ_VAL(copyString("path", 4)), OBJ_VAL(path));
    pop();
    return OBJ_VAL(p);
}

// 35. url module moved to dedicated modular src/builtin_url.c


// 41. tempfile module
static Value tempfileNamedFileNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    char path[128];
    snprintf(path, sizeof(path), "rudy_tmp_%ld.tmp", (long)clock());
    FILE* f = fopen(path, "w+");
    if (f != NULL) {
        ObjFile* fileObj = newFile(f, path, "w+");
        return OBJ_VAL(fileObj);
    }
    return NONE_VAL;
}



// 45. zipfile module
static Value zipfileZipFileNative(int argCount, Value* args) {
    ObjString* filename = (argCount >= 1 && IS_STRING(args[0])) ? AS_STRING(args[0]) : copyString("archive.zip", 11);
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("ZipFile", 7)));
    dictSet(d, OBJ_VAL(copyString("filename", 8)), OBJ_VAL(filename));
    dictSet(d, OBJ_VAL(copyString("namelist", 8)), OBJ_VAL(newList()));
    pop();
    return OBJ_VAL(d);
}



void registerBuiltinStdlibIO(void) {
    ObjModule* shutilMod = getOrCreateModule("shutil");
    defineNativeInTable(&shutilMod->globals, "copy", shutilCopyNative, 2);
    defineNativeInTable(&shutilMod->globals, "move", shutilMoveNative, 2);
    defineNativeInTable(&shutilMod->globals, "rmtree", shutilRmtreeNative, 1);

    ObjModule* kvMod = getOrCreateModule("kv");
    defineNativeInTable(&kvMod->globals, "open", kvOpenNative, -1);

    ObjModule* subprocMod = getOrCreateModule("subprocess");
    defineNativeInTable(&subprocMod->globals, "run", subprocessRunNative, -1);

    ObjModule* pathMod = getOrCreateModule("pathlib");
    defineNativeInTable(&pathMod->globals, "Path", pathlibPathNative, -1);
    defineNativeInTable(&pathMod->globals, "path", pathlibPathNative, -1);

    ObjModule* tmpMod = getOrCreateModule("tempfile");
    defineNativeInTable(&tmpMod->globals, "NamedTemporaryFile", tempfileNamedFileNative, 0);

    ObjModule* zipMod = getOrCreateModule("zipfile");
    defineNativeInTable(&zipMod->globals, "ZipFile", zipfileZipFileNative, -1);
}
