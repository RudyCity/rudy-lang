#include "rudy/stdlib/builtin_internal.h"
#include <time.h>
#include <sys/stat.h>

#ifdef _WIN32
#include <windows.h>
#include <direct.h>
#include <io.h>
#else
#include <dirent.h>
#include <unistd.h>
#endif

// =============================================================================
// 1. UUID Module (RFC 4122 v4 & v1)
// =============================================================================

static Value uuid4Native(int argCount, Value* args) {
    (void)argCount; (void)args;
    static bool seeded = false;
    if (!seeded) {
        srand((unsigned int)time(NULL) ^ (unsigned int)(uintptr_t)&seeded);
        seeded = true;
    }

    uint8_t bytes[16];
    for (int i = 0; i < 16; i++) {
        bytes[i] = (uint8_t)(rand() & 0xFF);
    }
    bytes[6] = (uint8_t)((bytes[6] & 0x0F) | 0x40); // Version 4
    bytes[8] = (uint8_t)((bytes[8] & 0x3F) | 0x80); // Variant RFC 4122

    char buf[37];
    snprintf(buf, sizeof(buf),
        "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
        bytes[0], bytes[1], bytes[2], bytes[3],
        bytes[4], bytes[5],
        bytes[6], bytes[7],
        bytes[8], bytes[9],
        bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15]);

    return OBJ_VAL(copyString(buf, 36));
}

static Value uuid1Native(int argCount, Value* args) {
    (void)argCount; (void)args;
    static uint16_t clockSeq = 0x2468;
    uint64_t now = (uint64_t)time(NULL) * 10000000ULL + 0x01B21DD213814000ULL;
    uint32_t timeLow = (uint32_t)(now & 0xFFFFFFFF);
    uint16_t timeMid = (uint16_t)((now >> 32) & 0xFFFF);
    uint16_t timeHi = (uint16_t)(((now >> 48) & 0x0FFF) | 0x1000); // Version 1
    uint16_t cs = (uint16_t)((clockSeq++ & 0x3FFF) | 0x8000);

    char buf[37];
    snprintf(buf, sizeof(buf),
        "%08x-%04x-%04x-%04x-%02x%02x%02x%02x%02x%02x",
        timeLow, timeMid, timeHi, cs,
        0x02, 0x42, 0xac, 0x11, 0x00, 0x02);

    return OBJ_VAL(copyString(buf, 36));
}

// =============================================================================
// 2. SHUTIL Module (File & Directory Utilities)
// =============================================================================

static Value shutilCopy(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("shutil.copy(src, dst) requires two string arguments.");
        return NONE_VAL;
    }
    const char* src = AS_CSTRING(args[0]);
    const char* dst = AS_CSTRING(args[1]);

    FILE* fsrc = fopen(src, "rb");
    if (!fsrc) {
        runtimeError("shutil.copy: cannot open source '%s'.", src);
        return NONE_VAL;
    }
    FILE* fdst = fopen(dst, "wb");
    if (!fdst) {
        fclose(fsrc);
        runtimeError("shutil.copy: cannot create destination '%s'.", dst);
        return NONE_VAL;
    }

    char buf[8192];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), fsrc)) > 0) {
        if (fwrite(buf, 1, n, fdst) != n) {
            fclose(fsrc);
            fclose(fdst);
            runtimeError("shutil.copy: write error on destination '%s'.", dst);
            return NONE_VAL;
        }
    }

    fclose(fsrc);
    fclose(fdst);
    return args[1];
}

static Value shutilMove(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("shutil.move(src, dst) requires two string arguments.");
        return NONE_VAL;
    }
    const char* src = AS_CSTRING(args[0]);
    const char* dst = AS_CSTRING(args[1]);

    if (rename(src, dst) == 0) {
        return args[1];
    }

    Value copyRes = shutilCopy(argCount, args);
    if (!IS_NONE(copyRes)) {
        remove(src);
    }
    return copyRes;
}

static bool removeTreeInternal(const char* path) {
#ifdef _WIN32
    char searchPath[MAX_PATH];
    snprintf(searchPath, sizeof(searchPath), "%s\\*", path);

    WIN32_FIND_DATAA fd;
    HANDLE hFind = FindFirstFileA(searchPath, &fd);
    if (hFind == INVALID_HANDLE_VALUE) {
        return _rmdir(path) == 0;
    }

    do {
        if (strcmp(fd.cFileName, ".") == 0 || strcmp(fd.cFileName, "..") == 0) {
            continue;
        }
        char itemPath[MAX_PATH];
        snprintf(itemPath, sizeof(itemPath), "%s\\%s", path, fd.cFileName);
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            removeTreeInternal(itemPath);
        } else {
            DeleteFileA(itemPath);
        }
    } while (FindNextFileA(hFind, &fd));

    FindClose(hFind);
    return _rmdir(path) == 0;
#else
    DIR* d = opendir(path);
    if (!d) return rmdir(path) == 0;

    struct dirent* entry;
    while ((entry = readdir(d)) != NULL) {
        if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0) {
            continue;
        }
        char itemPath[1024];
        snprintf(itemPath, sizeof(itemPath), "%s/%s", path, entry->d_name);
        struct stat st;
        if (stat(itemPath, &st) == 0) {
            if (S_ISDIR(st.st_mode)) {
                removeTreeInternal(itemPath);
            } else {
                unlink(itemPath);
            }
        }
    }
    closedir(d);
    return rmdir(path) == 0;
#endif
}

static Value shutilRmtree(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("shutil.rmtree(path) requires a string path.");
        return NONE_VAL;
    }
    const char* path = AS_CSTRING(args[0]);
    bool ok = removeTreeInternal(path);
    return BOOL_VAL(ok);
}

// =============================================================================
// 3. DATETIME Module
// =============================================================================

bool datetimeDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (!IS_DICT(receiver)) return false;
    ObjDict* d = AS_DICT(receiver);

    if (strcmp(methodName, "isoformat") == 0) {
        Value y, m, day, hr, min, sec;
        int iy = dictGetByCString(d, "year", &y) && IS_INT(y) ? (int)AS_INT(y) : 1970;
        int im = dictGetByCString(d, "month", &m) && IS_INT(m) ? (int)AS_INT(m) : 1;
        int id = dictGetByCString(d, "day", &day) && IS_INT(day) ? (int)AS_INT(day) : 1;
        Value tVal;
        bool isDateOnly = dictGetByCString(d, "_type", &tVal) && IS_STRING(tVal) && strcmp(AS_CSTRING(tVal), "date") == 0;
        char buf[64];
        if (isDateOnly) {
            snprintf(buf, sizeof(buf), "%04d-%02d-%02d", iy, im, id);
        } else {
            int ih = dictGetByCString(d, "hour", &hr) && IS_INT(hr) ? (int)AS_INT(hr) : 0;
            int mi = dictGetByCString(d, "minute", &min) && IS_INT(min) ? (int)AS_INT(min) : 0;
            int is = dictGetByCString(d, "second", &sec) && IS_INT(sec) ? (int)AS_INT(sec) : 0;
            snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02d", iy, im, id, ih, mi, is);
        }
        *outResult = OBJ_VAL(copyString(buf, (int)strlen(buf)));
        return true;
    }

    if (strcmp(methodName, "strftime") == 0) {
        if (argCount < 1 || !IS_STRING(args[0])) {
            *outResult = OBJ_VAL(copyString("", 0));
            return true;
        }
        const char* fmt = AS_CSTRING(args[0]);
        Value y, m, day, hr, min, sec;
        struct tm tmVal = {0};
        if (dictGetByCString(d, "year", &y) && IS_INT(y)) tmVal.tm_year = (int)AS_INT(y) - 1900;
        if (dictGetByCString(d, "month", &m) && IS_INT(m)) tmVal.tm_mon = (int)AS_INT(m) - 1;
        if (dictGetByCString(d, "day", &day) && IS_INT(day)) tmVal.tm_mday = (int)AS_INT(day);
        if (dictGetByCString(d, "hour", &hr) && IS_INT(hr)) tmVal.tm_hour = (int)AS_INT(hr);
        if (dictGetByCString(d, "minute", &min) && IS_INT(min)) tmVal.tm_min = (int)AS_INT(min);
        if (dictGetByCString(d, "second", &sec) && IS_INT(sec)) tmVal.tm_sec = (int)AS_INT(sec);

        char buf[256];
        size_t len = strftime(buf, sizeof(buf), fmt, &tmVal);
        *outResult = OBJ_VAL(copyString(buf, (int)len));
        return true;
    }

    return false;
}

static Value datetimeNow(int argCount, Value* args) {
    (void)argCount; (void)args;
    time_t t = time(NULL);
    struct tm tmVal;
#ifdef _WIN32
    localtime_s(&tmVal, &t);
#else
    localtime_r(&t, &tmVal);
#endif

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("datetime", 8)));
    dictSet(d, OBJ_VAL(copyString("year", 4)), INT_VAL(tmVal.tm_year + 1900));
    dictSet(d, OBJ_VAL(copyString("month", 5)), INT_VAL(tmVal.tm_mon + 1));
    dictSet(d, OBJ_VAL(copyString("day", 3)), INT_VAL(tmVal.tm_mday));
    dictSet(d, OBJ_VAL(copyString("hour", 4)), INT_VAL(tmVal.tm_hour));
    dictSet(d, OBJ_VAL(copyString("minute", 6)), INT_VAL(tmVal.tm_min));
    dictSet(d, OBJ_VAL(copyString("second", 6)), INT_VAL(tmVal.tm_sec));
    dictSet(d, OBJ_VAL(copyString("microsecond", 11)), INT_VAL(0));
    pop();
    return OBJ_VAL(d);
}

static Value datetimeDate(int argCount, Value* args) {
    int y = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 1970;
    int m = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 1;
    int d = (argCount >= 3 && IS_INT(args[2])) ? (int)AS_INT(args[2]) : 1;

    ObjDict* dateObj = newDict();
    push(OBJ_VAL(dateObj));
    dictSet(dateObj, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("date", 4)));
    dictSet(dateObj, OBJ_VAL(copyString("year", 4)), INT_VAL(y));
    dictSet(dateObj, OBJ_VAL(copyString("month", 5)), INT_VAL(m));
    dictSet(dateObj, OBJ_VAL(copyString("day", 3)), INT_VAL(d));

    char buf[32];
    snprintf(buf, sizeof(buf), "%04d-%02d-%02d", y, m, d);
    dictSet(dateObj, OBJ_VAL(copyString("iso", 3)), OBJ_VAL(copyString(buf, (int)strlen(buf))));
    pop();
    return OBJ_VAL(dateObj);
}

static Value datetimeTimedelta(int argCount, Value* args) {
    double totalSecs = 0.0;
    if (argCount >= 1 && IS_NUMBER(args[0])) totalSecs += AS_NUMBER(args[0]) * 86400.0; // days
    if (argCount >= 2 && IS_NUMBER(args[1])) totalSecs += AS_NUMBER(args[1]) * 3600.0;  // hours
    if (argCount >= 3 && IS_NUMBER(args[2])) totalSecs += AS_NUMBER(args[2]) * 60.0;    // minutes
    if (argCount >= 4 && IS_NUMBER(args[3])) totalSecs += AS_NUMBER(args[3]);           // seconds

    ObjDict* td = newDict();
    push(OBJ_VAL(td));
    dictSet(td, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("timedelta", 9)));
    dictSet(td, OBJ_VAL(copyString("total_seconds", 13)), FLOAT_VAL(totalSecs));
    pop();
    return OBJ_VAL(td);
}

// =============================================================================
// Registration Entrypoint
// =============================================================================

void registerBuiltinStdlibExt(void) {
    // 1. uuid module
    ObjModule* uuidMod = getOrCreateModule("uuid");
    defineNativeInTable(&uuidMod->globals, "uuid4", uuid4Native, 0);
    defineNativeInTable(&uuidMod->globals, "uuid1", uuid1Native, 0);

    // 2. shutil module
    ObjModule* shutilMod = getOrCreateModule("shutil");
    defineNativeInTable(&shutilMod->globals, "copy", shutilCopy, 2);
    defineNativeInTable(&shutilMod->globals, "move", shutilMove, 2);
    defineNativeInTable(&shutilMod->globals, "rmtree", shutilRmtree, 1);

    // 3. datetime module
    ObjModule* dtMod = getOrCreateModule("datetime");
    defineNativeInTable(&dtMod->globals, "now", datetimeNow, 0);
    defineNativeInTable(&dtMod->globals, "date", datetimeDate, 3);
    defineNativeInTable(&dtMod->globals, "timedelta", datetimeTimedelta, -1);

    // datetime.datetime inner class/namespace
    ObjDict* dtClass = newDict();
    push(OBJ_VAL(dtClass));
    dictSet(dtClass, OBJ_VAL(copyString("now", 3)), OBJ_VAL(newNative(datetimeNow, "now", 0)));
    tableSet(&dtMod->globals, copyString("datetime", 8), OBJ_VAL(dtClass));
    pop();
}
