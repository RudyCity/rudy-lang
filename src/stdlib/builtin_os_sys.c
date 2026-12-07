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

/* === sys.stdin / sys.stdout / sys.stderr ================================
 * Python exposes these as text streams with a `.buffer` raw byte stream. Rudy
 * models them as plain dicts whose method entries are native functions, so
 * `sys.stdout.write("x")` and `sys.stdout.buffer.write(b"x")` both work and no
 * extra object type or handle-ownership rule is needed. */

static bool stdioBufferDataOf(Value v, const uint8_t** data, int* len) {
    if (IS_BYTES(v)) {
        ObjBytes* b = AS_BYTES(v);
        *data = b->bytes;
        *len = b->length;
        return true;
    }
    if (IS_BYTEARRAY(v)) {
        ObjByteArray* b = AS_BYTEARRAY(v);
        *data = b->bytes;
        *len = b->count;
        return true;
    }
    return false;
}

/* Text stream write: Python requires str here (bytes go to .buffer). A Rudy
 * str is already UTF-8, so the stored bytes are written unchanged. */
static Value stdioTextWriteTo(FILE* stream, int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("write() argument must be str, not bytes (use .buffer for bytes).");
        return NONE_VAL;
    }
    ObjString* s = AS_STRING(args[0]);
    size_t written = s->length > 0
        ? fwrite(objStringChars(s), 1, (size_t)s->length, stream)
        : 0;
    fflush(stream);
    return INT_VAL((int64_t)written);
}

/* Raw byte stream write: bytes/bytearray only, like CPython's BufferedWriter. */
static Value stdioBufferWriteTo(FILE* stream, int argCount, Value* args) {
    if (argCount < 1) return INT_VAL(0);
    const uint8_t* data = NULL;
    int len = 0;
    if (!stdioBufferDataOf(args[0], &data, &len)) {
        runtimeError("buffer.write() argument must be bytes-like.");
        return NONE_VAL;
    }
    size_t written = len > 0 ? fwrite(data, 1, (size_t)len, stream) : 0;
    fflush(stream);
    return INT_VAL((int64_t)written);
}

static Value stdioStdoutWriteText(int argCount, Value* args) { return stdioTextWriteTo(stdout, argCount, args); }
static Value stdioStderrWriteText(int argCount, Value* args) { return stdioTextWriteTo(stderr, argCount, args); }
static Value stdioStdoutWriteBytes(int argCount, Value* args) { return stdioBufferWriteTo(stdout, argCount, args); }
static Value stdioStderrWriteBytes(int argCount, Value* args) { return stdioBufferWriteTo(stderr, argCount, args); }

static Value stdioStdoutFlush(int argCount, Value* args) {
    (void)argCount; (void)args;
    fflush(stdout);
    return NONE_VAL;
}
static Value stdioStderrFlush(int argCount, Value* args) {
    (void)argCount; (void)args;
    fflush(stderr);
    return NONE_VAL;
}

static Value stdioStdinRead(int argCount, Value* args) {
    int64_t requested = -1;
    if (argCount >= 1 && (IS_INT(args[0]) || IS_FLOAT(args[0]))) {
        requested = IS_INT(args[0]) ? AS_INT(args[0]) : (int64_t)AS_FLOAT(args[0]);
    }
    if (requested == 0) return OBJ_VAL(allocateBytes(NULL, 0));
    size_t capacity = requested > 0 ? (size_t)requested : 4096;
    uint8_t* buffer = (uint8_t*)malloc(capacity);
    if (buffer == NULL) {
        runtimeError("Out of memory reading stdin.");
        return NONE_VAL;
    }
    size_t total = 0;
    for (;;) {
        if (total == capacity) {
            if (requested > 0) break; /* exact-size read is done */
            if (capacity > ((size_t)-1) / 2) break;
            capacity *= 2;
            uint8_t* grown = (uint8_t*)realloc(buffer, capacity);
            if (grown == NULL) { free(buffer); runtimeError("Out of memory reading stdin."); return NONE_VAL; }
            buffer = grown;
        }
        size_t got = fread(buffer + total, 1, capacity - total, stdin);
        total += got;
        if (got == 0) break;
        if (requested > 0 && (int64_t)total >= requested) break;
    }
    ObjBytes* result = allocateBytes(buffer, (int)total);
    free(buffer);
    return OBJ_VAL(result);
}

static Value stdioStdinReadline(int argCount, Value* args) {
    (void)argCount; (void)args;
    size_t capacity = 256;
    size_t total = 0;
    uint8_t* buffer = (uint8_t*)malloc(capacity);
    if (buffer == NULL) {
        runtimeError("Out of memory reading stdin.");
        return NONE_VAL;
    }
    for (;;) {
        int c = fgetc(stdin);
        if (c == EOF) break;
        if (total + 1 >= capacity) {
            capacity *= 2;
            uint8_t* grown = (uint8_t*)realloc(buffer, capacity);
            if (grown == NULL) { free(buffer); runtimeError("Out of memory reading stdin."); return NONE_VAL; }
            buffer = grown;
        }
        buffer[total++] = (uint8_t)c;
        if (c == '\n') break;
    }
    ObjBytes* result = allocateBytes(buffer, (int)total);
    free(buffer);
    return OBJ_VAL(result);
}

/* Decode bytes as UTF-8 for the text stream, substituting U+FFFD for malformed
 * sequences (an interactive/text stream must not abort on one bad byte). */
static Value stdioDecodeUtf8(const uint8_t* data, int len) {
    size_t capacity = (size_t)len * 3 + 1;
    char* buffer = (char*)malloc(capacity);
    if (buffer == NULL) {
        runtimeError("Out of memory decoding stdin.");
        return NONE_VAL;
    }
    size_t used = 0;
    int i = 0;
    while (i < len) {
        int c = data[i];
        int seqLen = 0;
        if (c < 0x80) {
            seqLen = 1;
        } else if ((c & 0xE0) == 0xC0 && c >= 0xC2 && i + 1 < len &&
                   (data[i + 1] & 0xC0) == 0x80) {
            seqLen = 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < len &&
                   (data[i + 1] & 0xC0) == 0x80 && (data[i + 2] & 0xC0) == 0x80 &&
                   !(c == 0xE0 && data[i + 1] < 0xA0) && !(c == 0xED && data[i + 1] > 0x9F)) {
            seqLen = 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < len &&
                   (data[i + 1] & 0xC0) == 0x80 && (data[i + 2] & 0xC0) == 0x80 &&
                   (data[i + 3] & 0xC0) == 0x80 && c <= 0xF4 &&
                   !(c == 0xF0 && data[i + 1] < 0x90) && !(c == 0xF4 && data[i + 1] > 0x8F)) {
            seqLen = 4;
        }
        if (seqLen > 0) {
            memcpy(buffer + used, data + i, (size_t)seqLen);
            used += (size_t)seqLen;
            i += seqLen;
        } else {
            memcpy(buffer + used, "\xEF\xBF\xBD", 3);
            used += 3;
            i++;
        }
    }
    buffer[used] = '\0';
    Value result = OBJ_VAL(copyString(buffer, (int)used));
    free(buffer);
    return result;
}

static Value stdioStdinReadText(int argCount, Value* args) {
    Value raw = stdioStdinRead(argCount, args);
    if (!IS_BYTES(raw)) return raw;
    push(raw);
    ObjBytes* b = AS_BYTES(raw);
    Value text = stdioDecodeUtf8(b->bytes, b->length);
    pop();
    return text;
}

static Value stdioStdinReadlineText(int argCount, Value* args) {
    Value raw = stdioStdinReadline(argCount, args);
    if (!IS_BYTES(raw)) return raw;
    push(raw);
    ObjBytes* b = AS_BYTES(raw);
    Value text = stdioDecodeUtf8(b->bytes, b->length);
    pop();
    return text;
}

/* Build one stream dict and bind it in the sys module. kind: 0 stdout,
 * 1 stderr, 2 stdin. */
static void defineStdioStream(ObjModule* sysMod, const char* name, int kind) {
    ObjDict* stream = newDict();
    push(OBJ_VAL(stream));
    dictSetByCString(stream, "_type", OBJ_VAL(copyString("stdio", 5)));
    dictSetByCString(stream, "name", OBJ_VAL(copyString(name, (int)strlen(name))));

    ObjDict* buffer = newDict();
    push(OBJ_VAL(buffer));
    dictSetByCString(buffer, "_type", OBJ_VAL(copyString("buffer", 6)));
    dictSetByCString(buffer, "name", OBJ_VAL(copyString(name, (int)strlen(name))));

    NativeFn textWriteFn = (kind == 0) ? stdioStdoutWriteText
                          : (kind == 1) ? stdioStderrWriteText : NULL;
    NativeFn byteWriteFn = (kind == 0) ? stdioStdoutWriteBytes
                          : (kind == 1) ? stdioStderrWriteBytes : NULL;
    NativeFn flushFn = (kind == 0) ? stdioStdoutFlush : (kind == 1) ? stdioStderrFlush : NULL;
    if (textWriteFn != NULL) {
        dictSetByCString(stream, "write", OBJ_VAL(newNative(textWriteFn, "write", -1)));
    }
    if (byteWriteFn != NULL) {
        dictSetByCString(buffer, "write", OBJ_VAL(newNative(byteWriteFn, "write", -1)));
    }
    if (flushFn != NULL) {
        dictSetByCString(stream, "flush", OBJ_VAL(newNative(flushFn, "flush", 0)));
        dictSetByCString(buffer, "flush", OBJ_VAL(newNative(flushFn, "flush", 0)));
    }
    if (kind != 2) {
        dictSetByCString(stream, "encoding", OBJ_VAL(copyString("utf-8", 5)));
    }
    if (kind == 2) {
        dictSetByCString(buffer, "read", OBJ_VAL(newNative(stdioStdinRead, "read", -1)));
        dictSetByCString(buffer, "readline", OBJ_VAL(newNative(stdioStdinReadline, "readline", 0)));
        dictSetByCString(stream, "read", OBJ_VAL(newNative(stdioStdinReadText, "read", -1)));
        dictSetByCString(stream, "readline", OBJ_VAL(newNative(stdioStdinReadlineText, "readline", 0)));
        dictSetByCString(stream, "encoding", OBJ_VAL(copyString("utf-8", 5)));
        dictSetByCString(stream, "errors", OBJ_VAL(copyString("replace", 7)));
    }
    dictSetByCString(stream, "buffer", OBJ_VAL(buffer));
    pop(); /* buffer */
    tableSet(&sysMod->globals, copyString(name, (int)strlen(name)), OBJ_VAL(stream));
    pop(); /* stream */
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
    defineStdioStream(sysMod, "stdout", 0);
    defineStdioStream(sysMod, "stderr", 1);
    defineStdioStream(sysMod, "stdin", 2);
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
