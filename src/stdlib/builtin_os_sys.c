#include "rudy/stdlib/builtin_internal.h"
#include "rudy/core/exceptions.h"
#include "rudy/core/diagnostic.h"
#include <sys/stat.h>

#if defined(_WIN32) || defined(_WIN64)
#include <direct.h>
#include <io.h>
#include <windows.h>
#define MKDIR_ONE(p) _mkdir(p)
#define RMDIR_ONE(p) _rmdir(p)
#else
#include <sys/types.h>
#include <dirent.h>
#include <unistd.h>
#define MKDIR_ONE(p) mkdir(p, 0755)
#define RMDIR_ONE(p) rmdir(p)
#endif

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
    if (val == NULL) {
        if (argc >= 2) return args[1];
        return NONE_VAL;
    }
    return OBJ_VAL(copyString(val, (int)strlen(val)));
}

static Value osExists(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return BOOL_VAL(false);
    const char* path = AS_CSTRING(args[0]);
#if defined(_WIN32)
    struct _stat64 st;
    if (_stat64(path, &st) == 0) {
        return BOOL_VAL(true);
    }
#else
    struct stat st;
    if (stat(path, &st) == 0) {
        return BOOL_VAL(true);
    }
#endif
    return BOOL_VAL(false);
}

static Value osRemove(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return BOOL_VAL(false);
    int res = remove(AS_CSTRING(args[0]));
    return BOOL_VAL(res == 0);
}

static Value osRmdir(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return BOOL_VAL(false);
    int res = RMDIR_ONE(AS_CSTRING(args[0]));
    return BOOL_VAL(res == 0);
}

static Value osRename(int argc, Value* args) {
    if (argc < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) return BOOL_VAL(false);
    int res = rename(AS_CSTRING(args[0]), AS_CSTRING(args[1]));
    return BOOL_VAL(res == 0);
}

static Value osMkdir(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return BOOL_VAL(false);
    const char* path = AS_CSTRING(args[0]);
    int res = MKDIR_ONE(path);
    return BOOL_VAL(res == 0);
}

static int makePathRecursive(char* path) {
    char* p = path;
    if (*p == '/' || *p == '\\') p++;
    if (*(p+1) == ':' && (*(p+2) == '/' || *(p+2) == '\\')) p += 3;

    while (*p != '\0') {
        if (*p == '/' || *p == '\\') {
            char orig = *p;
            *p = '\0';
            MKDIR_ONE(path);
            *p = orig;
        }
        p++;
    }
    return MKDIR_ONE(path);
}

static Value osMakedirs(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("TypeError: os.makedirs() missing required argument 'name'");
        return NONE_VAL;
    }
    const char* path = AS_CSTRING(args[0]);
    bool existOk = false;
    if (argc >= 3 && IS_BOOL(args[2])) {
        existOk = AS_BOOL(args[2]);
    } else if (argc >= 2 && IS_BOOL(args[1])) {
        existOk = AS_BOOL(args[1]);
    }

    struct stat st;
    if (stat(path, &st) == 0) {
        if ((st.st_mode & S_IFDIR) != 0) {
            if (existOk) return BOOL_VAL(true);
            runtimeError("FileExistsError: [Errno 17] File exists: '%s'", path);
            return NONE_VAL;
        } else {
            runtimeError("FileExistsError: [Errno 17] File exists: '%s'", path);
            return NONE_VAL;
        }
    }

    char buf[1024];
    strncpy(buf, path, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\0';
    makePathRecursive(buf);

    if (stat(path, &st) != 0) {
        if (!existOk) {
            runtimeError("OSError: [Errno 2] No such file or directory: '%s'", path);
            return NONE_VAL;
        }
    }
    return BOOL_VAL(true);
}

static Value osListdir(int argc, Value* args) {
    const char* rawPath = (argc >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : ".";
    char dirPath[1024];
    strncpy(dirPath, rawPath, sizeof(dirPath) - 1);
    dirPath[sizeof(dirPath) - 1] = '\0';
    int len = (int)strlen(dirPath);
    while (len > 1 && (dirPath[len - 1] == '/' || dirPath[len - 1] == '\\')) {
        dirPath[--len] = '\0';
    }

    ObjList* list = newList();
    push(OBJ_VAL(list));

#if defined(_WIN32) || defined(_WIN64)
    char searchPath[1024];
    snprintf(searchPath, sizeof(searchPath), "%s\\*.*", dirPath);
    WIN32_FIND_DATAA fd;
    HANDLE hFind = FindFirstFileA(searchPath, &fd);
    if (hFind != INVALID_HANDLE_VALUE) {
        do {
            if (strcmp(fd.cFileName, ".") != 0 && strcmp(fd.cFileName, "..") != 0) {
                listAppend(list, OBJ_VAL(copyString(fd.cFileName, (int)strlen(fd.cFileName))));
            }
        } while (FindNextFileA(hFind, &fd));
        FindClose(hFind);
    }
#else
    DIR* d = opendir(dirPath);
    if (d != NULL) {
        struct dirent* dir;
        while ((dir = readdir(d)) != NULL) {
            if (strcmp(dir->d_name, ".") != 0 && strcmp(dir->d_name, "..") != 0) {
                listAppend(list, OBJ_VAL(copyString(dir->d_name, (int)strlen(dir->d_name))));
            }
        }
        closedir(d);
    }
#endif

    pop();
    return OBJ_VAL(list);
}

static Value osStat(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return NONE_VAL;
    const char* path = AS_CSTRING(args[0]);
#if defined(_WIN32) || defined(_WIN64)
    struct _stat64 st;
    if (_stat64(path, &st) != 0) {
        return NONE_VAL;
    }
#else
    struct stat st;
    if (stat(path, &st) != 0) {
        return NONE_VAL;
    }
#endif
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("size", 4)), INT_VAL((int64_t)st.st_size));
    dictSet(dict, OBJ_VAL(copyString("mtime", 5)), FLOAT_VAL((double)st.st_mtime));
    dictSet(dict, OBJ_VAL(copyString("is_dir", 6)), BOOL_VAL((st.st_mode & S_IFDIR) != 0));
    dictSet(dict, OBJ_VAL(copyString("is_file", 7)), BOOL_VAL((st.st_mode & S_IFREG) != 0));
    pop();
    return OBJ_VAL(dict);
}

// ------------------------------------------
// os.path sub-functions
// ------------------------------------------

static Value osPathJoin(int argc, Value* args) {
    if (argc == 0) return OBJ_VAL(copyString("", 0));
    char buf[2048] = {0};
    int offset = 0;
    for (int i = 0; i < argc; i++) {
        if (IS_STRING(args[i])) {
            const char* s = AS_CSTRING(args[i]);
            int len = (int)strlen(s);
            if (offset > 0 && buf[offset - 1] != '/' && buf[offset - 1] != '\\' && len > 0 && s[0] != '/' && s[0] != '\\') {
#if defined(_WIN32) || defined(_WIN64)
                buf[offset++] = '\\';
#else
                buf[offset++] = '/';
#endif
            }
            if (offset + len < (int)sizeof(buf) - 1) {
                memcpy(buf + offset, s, len);
                offset += len;
                buf[offset] = '\0';
            }
        }
    }
    return OBJ_VAL(copyString(buf, offset));
}

static Value osPathDirname(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return OBJ_VAL(copyString("", 0));
    const char* path = AS_CSTRING(args[0]);
    const char* lastSlash = strrchr(path, '/');
    const char* lastBackslash = strrchr(path, '\\');
    const char* sep = lastSlash > lastBackslash ? lastSlash : lastBackslash;
    if (sep == NULL) return OBJ_VAL(copyString(".", 1));
    if (sep == path) return OBJ_VAL(copyString("/", 1));
    int len = (int)(sep - path);
    return OBJ_VAL(copyString(path, len));
}

static Value osPathBasename(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return OBJ_VAL(copyString("", 0));
    const char* path = AS_CSTRING(args[0]);
    const char* lastSlash = strrchr(path, '/');
    const char* lastBackslash = strrchr(path, '\\');
    const char* sep = lastSlash > lastBackslash ? lastSlash : lastBackslash;
    if (sep == NULL) return args[0];
    return OBJ_VAL(copyString(sep + 1, (int)strlen(sep + 1)));
}

static Value osPathSplitext(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return NONE_VAL;
    const char* path = AS_CSTRING(args[0]);
    const char* dot = strrchr(path, '.');
    const char* lastSlash = strrchr(path, '/');
    const char* lastBackslash = strrchr(path, '\\');
    const char* sep = lastSlash > lastBackslash ? lastSlash : lastBackslash;

    ObjList* list = newList();
    push(OBJ_VAL(list));

    if (dot == NULL || (sep != NULL && dot < sep)) {
        listAppend(list, args[0]);
        listAppend(list, OBJ_VAL(copyString("", 0)));
    } else {
        int rootLen = (int)(dot - path);
        listAppend(list, OBJ_VAL(copyString(path, rootLen)));
        listAppend(list, OBJ_VAL(copyString(dot, (int)strlen(dot))));
    }
    pop();
    return OBJ_VAL(list);
}

static Value osPathIsdir(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return BOOL_VAL(false);
#if defined(_WIN32) || defined(_WIN64)
    struct _stat64 st;
    if (_stat64(AS_CSTRING(args[0]), &st) == 0) {
        return BOOL_VAL((st.st_mode & S_IFDIR) != 0);
    }
#else
    struct stat st;
    if (stat(AS_CSTRING(args[0]), &st) == 0) {
        return BOOL_VAL((st.st_mode & S_IFDIR) != 0);
    }
#endif
    return BOOL_VAL(false);
}

static Value osPathIsfile(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return BOOL_VAL(false);
#if defined(_WIN32) || defined(_WIN64)
    struct _stat64 st;
    if (_stat64(AS_CSTRING(args[0]), &st) == 0) {
        return BOOL_VAL((st.st_mode & S_IFREG) != 0);
    }
#else
    struct stat st;
    if (stat(AS_CSTRING(args[0]), &st) == 0) {
        return BOOL_VAL((st.st_mode & S_IFREG) != 0);
    }
#endif
    return BOOL_VAL(false);
}

static Value osPathGetsize(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("getsize() requires a string path argument.");
        return NONE_VAL;
    }
    const char* path = AS_CSTRING(args[0]);
#if defined(_WIN32) || defined(_WIN64)
    struct _stat64 st;
    if (_stat64(path, &st) != 0) {
        runtimeError("FileNotFoundError: [Errno 2] No such file or directory: '%s'", path);
        return NONE_VAL;
    }
#else
    struct stat st;
    if (stat(path, &st) != 0) {
        runtimeError("FileNotFoundError: [Errno 2] No such file or directory: '%s'", path);
        return NONE_VAL;
    }
#endif
    return INT_VAL((int64_t)st.st_size);
}

static Value osPathGetmtime(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return NONE_VAL;
    const char* path = AS_CSTRING(args[0]);
#if defined(_WIN32) || defined(_WIN64)
    struct _stat64 st;
    if (_stat64(path, &st) != 0) return NONE_VAL;
#else
    struct stat st;
    if (stat(path, &st) != 0) return NONE_VAL;
#endif
    return FLOAT_VAL((double)st.st_mtime);
}

/* Darwin does not always expose PATH_MAX without sys/syslimits.h. */
#ifndef PATH_MAX
#define PATH_MAX 4096
#endif
static Value osPathAbspath(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return (argc > 0) ? args[0] : NONE_VAL;
    const char* path = AS_CSTRING(args[0]);
#if defined(_WIN32) || defined(_WIN64)
    char full[MAX_PATH];
    if (_fullpath(full, path, MAX_PATH) != NULL) {
        for (char* p = full; *p; p++) { if (*p == '\\') *p = '/'; }
        return OBJ_VAL(copyString(full, (int)strlen(full)));
    }
#else
    char full[PATH_MAX];
    if (realpath(path, full) != NULL) {
        return OBJ_VAL(copyString(full, (int)strlen(full)));
    }
#endif
    return args[0];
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

static Value sysExcInfo(int argc, Value* args) {
    (void)argc; (void)args;
    Value exVal = vmGetActiveException();
    ObjList* result = newList();
    push(OBJ_VAL(result));
    if (IS_NONE(exVal)) {
        listAppend(result, NONE_VAL);
        listAppend(result, NONE_VAL);
        listAppend(result, NONE_VAL);
    } else {
        Value typeVal = NONE_VAL;
        if (IS_INSTANCE(exVal)) {
            typeVal = OBJ_VAL(AS_INSTANCE(exVal)->klass);
        } else {
            char* s = valueToStringAlloc(exVal);
            DiagnosticCategory cat = diagnosticClassify(s ? s : "");
            if (s) free(s);
            ObjClass* k = getExceptionClass(diagnosticCategoryName(cat));
            typeVal = k ? OBJ_VAL(k) : OBJ_VAL(copyString("Exception", 9));
        }
        listAppend(result, typeVal);
        listAppend(result, exVal);
        listAppend(result, vmGetLastTraceback());
    }
    pop();
    return OBJ_VAL(result);
}

static Value sysGetRecursionLimit(int argc, Value* args) {
    (void)argc;
    (void)args;
    return INT_VAL(vm.recursionLimit);
}

static Value sysSetRecursionLimit(int argc, Value* args) {
    if (argc < 1 || !IS_INT(args[0])) {
        runtimeError("TypeError: sys.setrecursionlimit() argument must be an int");
        return NONE_VAL;
    }
    long long limit = (long long)AS_INT(args[0]);
    if (limit < 1) {
        runtimeError("ValueError: recursion limit must be greater or equal than 1");
        return NONE_VAL;
    }
    if (limit > FRAMES_MAX) {
        runtimeError("ValueError: recursion limit cannot exceed %d on this runtime", FRAMES_MAX);
        return NONE_VAL;
    }
    if (limit <= vm.frameCount) {
        runtimeError("cannot set the recursion limit to %lld at the recursion depth %d: the limit is too low",
                     limit, vm.frameCount);
        return NONE_VAL;
    }
    vm.recursionLimit = (int)limit;
    return NONE_VAL;
}

void registerBuiltinOsSys(void) {
    ObjModule* osMod = getOrCreateModule("os");
    defineNativeInTable(&osMod->globals, "getcwd", osGetcwd, 0);
    defineNativeInTable(&osMod->globals, "system", osSystem, 1);
    defineNativeInTable(&osMod->globals, "getenv", osGetenv, -1);
    defineNativeInTable(&osMod->globals, "exists", osExists, 1);
    defineNativeInTable(&osMod->globals, "remove", osRemove, 1);
    defineNativeInTable(&osMod->globals, "unlink", osRemove, 1);
    defineNativeInTable(&osMod->globals, "rmdir", osRmdir, 1);
    defineNativeInTable(&osMod->globals, "rename", osRename, 2);
    defineNativeInTable(&osMod->globals, "mkdir", osMkdir, -1);
    defineNativeInTable(&osMod->globals, "makedirs", osMakedirs, -1);
    defineNativeInTable(&osMod->globals, "listdir", osListdir, -1);
    defineNativeInTable(&osMod->globals, "stat", osStat, 1);

#if defined(_WIN32) || defined(_WIN64)
    tableSet(&osMod->globals, copyString("name", 4), OBJ_VAL(copyString("nt", 2)));
    tableSet(&osMod->globals, copyString("sep", 3), OBJ_VAL(copyString("\\", 1)));
#elif defined(__APPLE__) && defined(__MACH__)
    tableSet(&osMod->globals, copyString("name", 4), OBJ_VAL(copyString("posix", 5)));
    tableSet(&osMod->globals, copyString("sep", 3), OBJ_VAL(copyString("/", 1)));
#elif defined(__linux__)
    tableSet(&osMod->globals, copyString("name", 4), OBJ_VAL(copyString("posix", 5)));
    tableSet(&osMod->globals, copyString("sep", 3), OBJ_VAL(copyString("/", 1)));
#else
    tableSet(&osMod->globals, copyString("name", 4), OBJ_VAL(copyString("posix", 5)));
    tableSet(&osMod->globals, copyString("sep", 3), OBJ_VAL(copyString("/", 1)));
#endif

    // os.path sub-module
    ObjModule* osPathMod = getOrCreateModule("os.path");
    defineNativeInTable(&osPathMod->globals, "exists", osExists, 1);
    defineNativeInTable(&osPathMod->globals, "join", osPathJoin, -1);
    defineNativeInTable(&osPathMod->globals, "dirname", osPathDirname, 1);
    defineNativeInTable(&osPathMod->globals, "basename", osPathBasename, 1);
    defineNativeInTable(&osPathMod->globals, "splitext", osPathSplitext, 1);
    defineNativeInTable(&osPathMod->globals, "isdir", osPathIsdir, 1);
    defineNativeInTable(&osPathMod->globals, "isfile", osPathIsfile, 1);
    defineNativeInTable(&osPathMod->globals, "getsize", osPathGetsize, 1);
    defineNativeInTable(&osPathMod->globals, "getmtime", osPathGetmtime, 1);
    defineNativeInTable(&osPathMod->globals, "abspath", osPathAbspath, 1);

    // Also attach getsize into os module directly (os.getsize)
    defineNativeInTable(&osMod->globals, "getsize", osPathGetsize, 1);

    // Also attach os.path object into os module globals
    tableSet(&osMod->globals, copyString("path", 4), OBJ_VAL(osPathMod));

    ObjModule* sysMod = getOrCreateModule("sys");
    defineNativeInTable(&sysMod->globals, "exit", sysExit, -1);
    defineNativeInTable(&sysMod->globals, "exc_info", sysExcInfo, 0);
    defineNativeInTable(&sysMod->globals, "getrecursionlimit", sysGetRecursionLimit, 0);
    defineNativeInTable(&sysMod->globals, "setrecursionlimit", sysSetRecursionLimit, 1);
    tableSet(&sysMod->globals, copyString("version", 7), OBJ_VAL(copyString(RUDY_VERSION, (int)strlen(RUDY_VERSION))));
    tableSet(&sysMod->globals, copyString("author", 6), OBJ_VAL(copyString(RUDY_AUTHOR, (int)strlen(RUDY_AUTHOR))));
    tableSet(&sysMod->globals, copyString("email", 5), OBJ_VAL(copyString(RUDY_EMAIL, (int)strlen(RUDY_EMAIL))));
    ObjList* sysPath = newList();
    push(OBJ_VAL(sysPath));
    listAppend(sysPath, OBJ_VAL(copyString("", 0)));
    listAppend(sysPath, OBJ_VAL(copyString(".", 1)));
    listAppend(sysPath, OBJ_VAL(copyString("rudy_packages", 13)));
    listAppend(sysPath, OBJ_VAL(copyString("stdlib", 6)));
    tableSet(&sysMod->globals, copyString("path", 4), OBJ_VAL(sysPath));
    pop();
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
