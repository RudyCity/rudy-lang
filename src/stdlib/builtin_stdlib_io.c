#include "rudy/stdlib/builtin_internal.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>
#include <sys/stat.h>

#ifdef _WIN32
#include <windows.h>
#include <direct.h>
#include <io.h>
#include <process.h>
#else
#include <unistd.h>
#include <dirent.h>
#include <sys/types.h>
#include <sys/wait.h>
#endif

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
#else
    char cmd[1024];
    snprintf(cmd, sizeof(cmd), "rm -rf \"%s\"", AS_CSTRING(args[0]));
#endif
    return BOOL_VAL(system(cmd) == 0);
}



// 29. kv module
static Value kvOpenNative(int argCount, Value* args) {
    ObjString* path = (argCount >= 1 && IS_STRING(args[0])) ? AS_STRING(args[0]) : copyString(":memory:", 8);
    ObjDict* store = newDict();
    push(OBJ_VAL(store));
    dictSetByCString(store, "_type", OBJ_VAL(copyString("KVStore", 7)));
    dictSet(store, OBJ_VAL(copyString("path", 4)), OBJ_VAL(path));
    dictSetByCString(store, "data", OBJ_VAL(newDict()));
    pop();
    return OBJ_VAL(store);
}


// 32. subprocess module
static Value subprocessRunNative(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("subprocess.run() requires a command argument.");
        return NONE_VAL;
    }
    char cmdBuf[32768] = {0};
    if (IS_STRING(args[0])) {
        strncpy(cmdBuf, AS_CSTRING(args[0]), sizeof(cmdBuf) - 1);
    } else if (IS_LIST(args[0])) {
        ObjList* list = AS_LIST(args[0]);
        int offset = 0;
        for (int i = 0; i < list->items.count; i++) {
            if (IS_STRING(list->items.values[i])) {
                const char* s = AS_CSTRING(list->items.values[i]);
                if (i > 0 && offset < (int)sizeof(cmdBuf) - 1) {
                    cmdBuf[offset++] = ' ';
                    cmdBuf[offset] = '\0';
                }
                bool needQuote = false;
                for (const char* cp = s; *cp; cp++) {
                    if (*cp == ' ' || *cp == '\t' || *cp == '\"' || *cp == ';' || *cp == '&' ||
                        *cp == '|' || *cp == '<' || *cp == '>' || *cp == '$' || *cp == '`' || *cp == '^') {
                        needQuote = true;
                        break;
                    }
                }
                if (needQuote && offset < (int)sizeof(cmdBuf) - 1) {
                    cmdBuf[offset++] = '\"';
                }
                for (const char* cp = s; *cp && offset < (int)sizeof(cmdBuf) - 2; cp++) {
                    if (*cp == '\"') {
                        cmdBuf[offset++] = '\\';
                        cmdBuf[offset++] = '\"';
                    } else {
                        cmdBuf[offset++] = *cp;
                    }
                }
                if (needQuote && offset < (int)sizeof(cmdBuf) - 1) {
                    cmdBuf[offset++] = '\"';
                }
                cmdBuf[offset] = '\0';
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
    dictSetByCString(res, "_type", OBJ_VAL(copyString("CompletedProcess", 16)));
    dictSet(res, OBJ_VAL(copyString("args", 4)), args[0]);
    dictSetByCString(res, "stdout", OBJ_VAL(copyString(outBuf, (int)strlen(outBuf))));
    dictSetByCString(res, "stderr", OBJ_VAL(copyString("", 0)));
    dictSet(res, OBJ_VAL(copyString("returncode", 10)), INT_VAL(retCode));
    pop();
    return OBJ_VAL(res);
}

bool completedProcessDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    (void)argCount; (void)args;
    if (!IS_DICT(receiver)) return false;
    ObjDict* d = AS_DICT(receiver);
    if (strcmp(methodName, "check_returncode") == 0) {
        Value codeVal;
        if (dictGetByCString(d, "returncode", &codeVal) && IS_INT(codeVal) && AS_INT(codeVal) != 0) {
            runtimeError("CalledProcessError: Command failed with exit status %lld", (long long)AS_INT(codeVal));
            return false;
        }
        *outResult = NONE_VAL;
        return true;
    }
    return false;
}

static Value subprocessCheckOutputNative(int argCount, Value* args) {
    Value res = subprocessRunNative(argCount, args);
    if (!IS_DICT(res)) return res;
    ObjDict* d = AS_DICT(res);
    Value codeVal;
    if (dictGetByCString(d, "returncode", &codeVal) && IS_INT(codeVal) && AS_INT(codeVal) != 0) {
        runtimeError("CalledProcessError: Command returned non-zero exit status %lld", (long long)AS_INT(codeVal));
        return NONE_VAL;
    }
    Value outVal;
    if (dictGetByCString(d, "stdout", &outVal)) return outVal;
    return OBJ_VAL(copyString("", 0));
}

static Value subprocessCheckCallNative(int argCount, Value* args) {
    Value res = subprocessRunNative(argCount, args);
    if (!IS_DICT(res)) return res;
    ObjDict* d = AS_DICT(res);
    Value codeVal;
    if (dictGetByCString(d, "returncode", &codeVal) && IS_INT(codeVal) && AS_INT(codeVal) != 0) {
        runtimeError("CalledProcessError: Command returned non-zero exit status %lld", (long long)AS_INT(codeVal));
        return NONE_VAL;
    }
    return codeVal;
}

// 34. pathlib module
static void parsePathComponents(const char* pStr, ObjString** outName, ObjString** outStem, ObjString** outSuffix, ObjString** outParent) {
    int len = (int)strlen(pStr);
    int lastSlash = -1;
    for (int i = len - 1; i >= 0; i--) {
        if (pStr[i] == '/' || pStr[i] == '\\') {
            lastSlash = i;
            break;
        }
    }
    const char* namePart = (lastSlash >= 0) ? (pStr + lastSlash + 1) : pStr;
    int nameLen = (int)strlen(namePart);
    *outName = copyString(namePart, nameLen);
    push(OBJ_VAL(*outName)); /* KI-27 (T33): root across sibling allocations
                              * (stem/suffix/parent copyStrings sweep it) */

    int lastDot = -1;
    for (int i = nameLen - 1; i > 0; i--) {
        if (namePart[i] == '.') {
            lastDot = i;
            break;
        }
    }
    if (lastDot > 0) {
        *outStem = copyString(namePart, lastDot);
        push(OBJ_VAL(*outStem)); /* T32 */
        *outSuffix = copyString(namePart + lastDot, nameLen - lastDot);
        push(OBJ_VAL(*outSuffix)); /* T32 */
    } else {
        *outStem = copyString(namePart, nameLen);
        push(OBJ_VAL(*outStem)); /* T32 */
        *outSuffix = copyString("", 0);
        push(OBJ_VAL(*outSuffix)); /* T32 */
    }

    if (lastSlash > 0) {
        *outParent = copyString(pStr, lastSlash);
    } else if (lastSlash == 0) {
        *outParent = copyString(pStr, 1);
    } else {
        *outParent = copyString(".", 1);
    }
    push(OBJ_VAL(*outParent)); /* T32 */
    pop(); pop(); pop(); pop(); /* T32+T33: parent, suffix, stem, name */
}

Value makePathObj(ObjString* pathStr) {
    push(OBJ_VAL(pathStr));
    ObjString *nameStr = NULL, *stemStr = NULL, *suffixStr = NULL, *parentStr = NULL;
    parsePathComponents(objStringChars(pathStr), &nameStr, &stemStr, &suffixStr, &parentStr);
    push(OBJ_VAL(nameStr));
    push(OBJ_VAL(stemStr));
    push(OBJ_VAL(suffixStr));
    push(OBJ_VAL(parentStr));

    ObjDict* p = newDict();
    push(OBJ_VAL(p));
    dictSetByCString(p, "_type", OBJ_VAL(copyString("Path", 4)));
    dictSet(p, OBJ_VAL(copyString("path", 4)), OBJ_VAL(pathStr));
    dictSet(p, OBJ_VAL(copyString("name", 4)), OBJ_VAL(nameStr));
    dictSet(p, OBJ_VAL(copyString("stem", 4)), OBJ_VAL(stemStr));
    dictSet(p, OBJ_VAL(copyString("suffix", 6)), OBJ_VAL(suffixStr));
    dictSet(p, OBJ_VAL(copyString("parent", 6)), OBJ_VAL(parentStr));

    pop(); // p
    pop(); // parentStr
    pop(); // suffixStr
    pop(); // stemStr
    pop(); // nameStr
    pop(); // pathStr
    return OBJ_VAL(p);
}

static Value pathlibPathNative(int argCount, Value* args) {
    if (argCount == 0) {
        return makePathObj(copyString(".", 1));
    }
    char buf[2048] = {0};
    int offset = 0;
    for (int i = 0; i < argCount; i++) {
        const char* s = NULL;
        if (IS_STRING(args[i])) {
            s = AS_CSTRING(args[i]);
        } else if (IS_DICT(args[i])) {
            Value pVal;
            if (dictGetByCString(AS_DICT(args[i]), "path", &pVal) && IS_STRING(pVal)) {
                s = AS_CSTRING(pVal);
            }
        }
        if (s != NULL) {
            if (offset > 0 && buf[offset - 1] != '/' && buf[offset - 1] != '\\') {
                buf[offset++] = '/';
            }
            int slen = (int)strlen(s);
            if (offset + slen < (int)sizeof(buf) - 1) {
                memcpy(buf + offset, s, slen);
                offset += slen;
                buf[offset] = '\0';
            }
        }
    }
    return makePathObj(copyString(buf, offset));
}

bool pathlibDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (!IS_DICT(receiver)) return false;
    ObjDict* d = AS_DICT(receiver);
    Value pVal;
    if (!dictGetByCString(d, "path", &pVal) || !IS_STRING(pVal)) return false;
    const char* pStr = AS_CSTRING(pVal);

    if (strcmp(methodName, "exists") == 0) {
#ifdef _WIN32
        *outResult = BOOL_VAL(_access(pStr, 0) == 0);
#else
        *outResult = BOOL_VAL(access(pStr, F_OK) == 0);
#endif
        return true;
    }
    if (strcmp(methodName, "is_file") == 0) {
        struct stat st;
        if (stat(pStr, &st) == 0) {
            *outResult = BOOL_VAL((st.st_mode & S_IFMT) == S_IFREG);
        } else {
            *outResult = BOOL_VAL(false);
        }
        return true;
    }
    if (strcmp(methodName, "is_dir") == 0) {
        struct stat st;
        if (stat(pStr, &st) == 0) {
            *outResult = BOOL_VAL((st.st_mode & S_IFMT) == S_IFDIR);
        } else {
            *outResult = BOOL_VAL(false);
        }
        return true;
    }
    if (strcmp(methodName, "read_text") == 0 || strcmp(methodName, "read_bytes") == 0) {
        FILE* f = fopen(pStr, "rb");
        if (!f) {
            runtimeError("FileNotFoundError: [Errno 2] No such file: '%s'", pStr);
            return false;
        }
        fseek(f, 0, SEEK_END);
        long size = ftell(f);
        fseek(f, 0, SEEK_SET);
        char* buf = (char*)malloc(size + 1);
        if (!buf) { fclose(f); runtimeError("Out of memory reading '%s'", pStr); return false; }
        size_t readLen = fread(buf, 1, size, f);
        buf[readLen] = '\0';
        fclose(f);
        *outResult = OBJ_VAL(takeString(buf, (int)readLen));
        return true;
    }
    if (strcmp(methodName, "write_text") == 0 || strcmp(methodName, "write_bytes") == 0) {
        if (argCount < 1 || !IS_STRING(args[0])) {
            runtimeError("write_text() requires a string argument.");
            return false;
        }
        FILE* f = fopen(pStr, "wb");
        if (!f) {
            runtimeError("PermissionError/IOError: cannot write to '%s'", pStr);
            return false;
        }
        ObjString* str = AS_STRING(args[0]);
        size_t written = fwrite(objStringChars(str), 1, str->length, f);
        fclose(f);
        *outResult = INT_VAL((int64_t)written);
        return true;
    }
    if (strcmp(methodName, "unlink") == 0) {
        bool missingOk = (argCount >= 1 && isTruthy(args[0]));
        int r = remove(pStr);
        if (r != 0 && !missingOk) {
            runtimeError("FileNotFoundError: cannot unlink '%s'", pStr);
            return false;
        }
        *outResult = NONE_VAL;
        return true;
    }
    if (strcmp(methodName, "mkdir") == 0) {
        bool parents = (argCount >= 1 && isTruthy(args[0]));
        (void)args;
        if (parents) {
            char tmp[2048];
            snprintf(tmp, sizeof(tmp), "%s", pStr);
            for (char* p = tmp + 1; *p; p++) {
                if (*p == '/' || *p == '\\') {
                    char sep = *p;
                    *p = '\0';
#ifdef _WIN32
                    _mkdir(tmp);
#else
                    mkdir(tmp, 0777);
#endif
                    *p = sep;
                }
            }
        }
#ifdef _WIN32
        _mkdir(pStr);
#else
        mkdir(pStr, 0777);
#endif
        *outResult = NONE_VAL;
        return true;
    }
    if (strcmp(methodName, "rmdir") == 0) {
#ifdef _WIN32
        _rmdir(pStr);
#else
        rmdir(pStr);
#endif
        *outResult = NONE_VAL;
        return true;
    }
    if (strcmp(methodName, "resolve") == 0 || strcmp(methodName, "absolute") == 0) {
        char full[2048] = {0};
#ifdef _WIN32
        _fullpath(full, pStr, sizeof(full));
#else
        { char* rp = realpath(pStr, NULL); if (rp != NULL) { snprintf(full, sizeof(full), "%s", rp); free(rp); } } /* realpath(NULL): glibc fortify aborts on sub-PATH_MAX buffers */
#endif
        *outResult = makePathObj(copyString(full[0] ? full : pStr, (int)strlen(full[0] ? full : pStr)));
        return true;
    }
    if (strcmp(methodName, "joinpath") == 0) {
        char buf[2048];
        snprintf(buf, sizeof(buf), "%s", pStr);
        int offset = (int)strlen(buf);
        for (int i = 0; i < argCount; i++) {
            const char* s = NULL;
            if (IS_STRING(args[i])) s = AS_CSTRING(args[i]);
            else if (IS_DICT(args[i])) {
                Value p2;
                if (dictGetByCString(AS_DICT(args[i]), "path", &p2) && IS_STRING(p2)) s = AS_CSTRING(p2);
            }
            if (s != NULL) {
                if (offset > 0 && buf[offset - 1] != '/' && buf[offset - 1] != '\\') buf[offset++] = '/';
                int slen = (int)strlen(s);
                if (offset + slen < (int)sizeof(buf) - 1) {
                    memcpy(buf + offset, s, slen);
                    offset += slen;
                    buf[offset] = '\0';
                }
            }
        }
        *outResult = makePathObj(copyString(buf, offset));
        return true;
    }
    if (strcmp(methodName, "with_name") == 0) {
        if (argCount < 1 || !IS_STRING(args[0])) return false;
        Value parentVal;
        const char* parentPart = dictGetByCString(d, "parent", &parentVal) && IS_STRING(parentVal) ? AS_CSTRING(parentVal) : ".";
        char buf[2048];
        snprintf(buf, sizeof(buf), "%s/%s", parentPart, AS_CSTRING(args[0]));
        *outResult = makePathObj(copyString(buf, (int)strlen(buf)));
        return true;
    }
    if (strcmp(methodName, "with_suffix") == 0) {
        if (argCount < 1 || !IS_STRING(args[0])) return false;
        Value stemVal, parentVal;
        const char* stemPart = dictGetByCString(d, "stem", &stemVal) && IS_STRING(stemVal) ? AS_CSTRING(stemVal) : "";
        const char* parentPart = dictGetByCString(d, "parent", &parentVal) && IS_STRING(parentVal) ? AS_CSTRING(parentVal) : ".";
        char buf[2048];
        if (strcmp(parentPart, ".") == 0) {
            snprintf(buf, sizeof(buf), "%s%s", stemPart, AS_CSTRING(args[0]));
        } else {
            snprintf(buf, sizeof(buf), "%s/%s%s", parentPart, stemPart, AS_CSTRING(args[0]));
        }
        *outResult = makePathObj(copyString(buf, (int)strlen(buf)));
        return true;
    }
    if (strcmp(methodName, "as_posix") == 0) {
        char* copyP = strdup(pStr);
        for (char* cp = copyP; *cp; cp++) if (*cp == '\\') *cp = '/';
        *outResult = OBJ_VAL(takeString(copyP, (int)strlen(copyP)));
        return true;
    }
    if (strcmp(methodName, "__str__") == 0) {
        *outResult = OBJ_VAL(copyString(pStr, (int)strlen(pStr)));
        return true;
    }
    return false;
}

// 40. io module (StringIO & BytesIO)
static Value ioStringIO(int argCount, Value* args) {
    ObjString* initData = (argCount >= 1 && IS_STRING(args[0])) ? AS_STRING(args[0]) : copyString("", 0);
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "_type", OBJ_VAL(copyString("StringIO", 8)));
    dictSet(d, OBJ_VAL(copyString("_data", 5)), OBJ_VAL(initData));
    dictSet(d, OBJ_VAL(copyString("_pos", 4)), INT_VAL(0));
    dictSet(d, OBJ_VAL(copyString("closed", 6)), BOOL_VAL(false));
    pop();
    return OBJ_VAL(d);
}

static Value ioBytesIO(int argCount, Value* args) {
    ObjString* initData = (argCount >= 1 && IS_STRING(args[0])) ? AS_STRING(args[0]) : copyString("", 0);
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "_type", OBJ_VAL(copyString("BytesIO", 7)));
    dictSet(d, OBJ_VAL(copyString("_data", 5)), OBJ_VAL(initData));
    dictSet(d, OBJ_VAL(copyString("_pos", 4)), INT_VAL(0));
    dictSet(d, OBJ_VAL(copyString("closed", 6)), BOOL_VAL(false));
    pop();
    return OBJ_VAL(d);
}

bool ioDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (!IS_DICT(receiver)) return false;
    ObjDict* d = AS_DICT(receiver);
    Value dataVal, posVal;
    if (!dictGetByCString(d, "_data", &dataVal) || !IS_STRING(dataVal)) return false;
    ObjString* dataStr = AS_STRING(dataVal);
    int64_t pos = (dictGetByCString(d, "_pos", &posVal) && IS_INT(posVal)) ? AS_INT(posVal) : 0;

    if (strcmp(methodName, "getvalue") == 0) {
        *outResult = OBJ_VAL(dataStr);
        return true;
    }
    if (strcmp(methodName, "tell") == 0) {
        *outResult = INT_VAL(pos);
        return true;
    }
    if (strcmp(methodName, "write") == 0) {
        if (argCount < 1 || !IS_STRING(args[0])) {
            runtimeError("write() requires a string argument.");
            return false;
        }
        ObjString* appendStr = AS_STRING(args[0]);
        if (pos >= dataStr->length) {
            int newLen = (int)pos + appendStr->length;
            char* buf = (char*)malloc(newLen + 1);
            memcpy(buf, objStringChars(dataStr), dataStr->length);
            if (pos > dataStr->length) {
                memset(buf + dataStr->length, ' ', (size_t)(pos - dataStr->length));
            }
            memcpy(buf + pos, objStringChars(appendStr), appendStr->length);
            buf[newLen] = '\0';
            ObjString* newObj = takeString(buf, newLen);
            dictSet(d, OBJ_VAL(copyString("_data", 5)), OBJ_VAL(newObj));
            pos += appendStr->length;
            dictSet(d, OBJ_VAL(copyString("_pos", 4)), INT_VAL(pos));
        } else {
            int newLen = ((int)pos + appendStr->length > dataStr->length) ? ((int)pos + appendStr->length) : dataStr->length;
            char* buf = (char*)malloc(newLen + 1);
            memcpy(buf, objStringChars(dataStr), dataStr->length);
            memcpy(buf + pos, objStringChars(appendStr), appendStr->length);
            buf[newLen] = '\0';
            ObjString* newObj = takeString(buf, newLen);
            dictSet(d, OBJ_VAL(copyString("_data", 5)), OBJ_VAL(newObj));
            pos += appendStr->length;
            dictSet(d, OBJ_VAL(copyString("_pos", 4)), INT_VAL(pos));
        }
        *outResult = INT_VAL((int64_t)appendStr->length);
        return true;
    }
    if (strcmp(methodName, "read") == 0) {
        int64_t n = (argCount >= 1 && IS_INT(args[0])) ? AS_INT(args[0]) : -1;
        if (pos >= dataStr->length) {
            *outResult = OBJ_VAL(copyString("", 0));
            return true;
        }
        int64_t available = dataStr->length - pos;
        int64_t toRead = (n < 0 || n > available) ? available : n;
        ObjString* sub = copyString(objStringChars(dataStr) + pos, (int)toRead);
        pos += toRead;
        dictSet(d, OBJ_VAL(copyString("_pos", 4)), INT_VAL(pos));
        *outResult = OBJ_VAL(sub);
        return true;
    }
    if (strcmp(methodName, "readline") == 0) {
        if (pos >= dataStr->length) {
            *outResult = OBJ_VAL(copyString("", 0));
            return true;
        }
        int64_t end = pos;
        while (end < dataStr->length && objStringChars(dataStr)[end] != '\n') end++;
        if (end < dataStr->length && objStringChars(dataStr)[end] == '\n') end++;
        int64_t len = end - pos;
        ObjString* sub = copyString(objStringChars(dataStr) + pos, (int)len);
        pos = end;
        dictSet(d, OBJ_VAL(copyString("_pos", 4)), INT_VAL(pos));
        *outResult = OBJ_VAL(sub);
        return true;
    }
    if (strcmp(methodName, "seek") == 0) {
        int64_t offset = (argCount >= 1 && IS_INT(args[0])) ? AS_INT(args[0]) : 0;
        int whence = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 0;
        if (whence == 0) pos = offset;
        else if (whence == 1) pos += offset;
        else if (whence == 2) pos = dataStr->length + offset;
        if (pos < 0) pos = 0;
        dictSet(d, OBJ_VAL(copyString("_pos", 4)), INT_VAL(pos));
        *outResult = INT_VAL(pos);
        return true;
    }
    if (strcmp(methodName, "truncate") == 0) {
        int64_t newSize = (argCount >= 1 && IS_INT(args[0])) ? AS_INT(args[0]) : pos;
        if (newSize < 0) newSize = 0;
        if (newSize < dataStr->length) {
            ObjString* truncated = copyString(objStringChars(dataStr), (int)newSize);
            dictSet(d, OBJ_VAL(copyString("_data", 5)), OBJ_VAL(truncated));
        }
        *outResult = INT_VAL(newSize);
        return true;
    }
    if (strcmp(methodName, "close") == 0) {
        dictSet(d, OBJ_VAL(copyString("closed", 6)), BOOL_VAL(true));
        *outResult = NONE_VAL;
        return true;
    }
    if (strcmp(methodName, "flush") == 0) {
        *outResult = NONE_VAL;
        return true;
    }
    if (strcmp(methodName, "__enter__") == 0) {
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "__exit__") == 0) {
        dictSet(d, OBJ_VAL(copyString("closed", 6)), BOOL_VAL(true));
        *outResult = NONE_VAL;
        return true;
    }
    return false;
}

// 41. tempfile module
static Value tempfileGetTempDirNative(int argCount, Value* args); /* KI-5 fwd */

static Value tempfileNamedFileNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    /* KI-5 (P2-11): Python's NamedTemporaryFile(delete=True, dir=gettempdir())
       must not leak rudy_tmp_*.tmp into the current working directory. The
       file now lives in the system temp dir and is removed on close (the
       ObjFile carries deleteOnClose; honored by close(), __exit__() and the
       GC free path in memory.c). */
    static unsigned seq = 0;
#ifdef _WIN32
    const char* sep = "\\";
#define T29_KI5_GETPID _getpid
#else
    const char* sep = "/";
#define T29_KI5_GETPID getpid
#endif
    Value dirVal = tempfileGetTempDirNative(0, NULL);
    if (!IS_STRING(dirVal)) return NONE_VAL;
    const char* dir = AS_CSTRING(dirVal);
    char path[1024];
    FILE* f = NULL;
    for (int attempt = 0; attempt < 64 && f == NULL; attempt++) {
        snprintf(path, sizeof(path), "%s%srudy_tmp_%ld_%u_%u.tmp",
                 dir, sep, (long)clock(), (unsigned)T29_KI5_GETPID(), seq++);
        f = fopen(path, "w+");
    }
    if (f == NULL) return NONE_VAL;
    ObjFile* fileObj = newFile(f, path, "w+");
    fileObj->deleteOnClose = true;
    return OBJ_VAL(fileObj);
}

static Value tempfileGetTempDirNative(int argCount, Value* args) {
    (void)argCount; (void)args;
#ifdef _WIN32
    char path[1024] = {0};
    DWORD len = GetTempPathA(sizeof(path), path);
    if (len > 0) {
        if (path[len - 1] == '\\' || path[len - 1] == '/') path[len - 1] = '\0';
        return OBJ_VAL(copyString(path, (int)strlen(path)));
    }
    const char* envT = getenv("TEMP");
    if (!envT) envT = getenv("TMP");
    if (!envT) envT = "C:\\Windows\\Temp";
    return OBJ_VAL(copyString(envT, (int)strlen(envT)));
#else
    const char* envT = getenv("TMPDIR");
    if (!envT) envT = "/tmp";
    return OBJ_VAL(copyString(envT, (int)strlen(envT)));
#endif
}

static Value tempfileMkdTempNative(int argCount, Value* args) {
    const char* suffix = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "";
    const char* prefix = (argCount >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "tmp_";
    Value tmpDirVal = tempfileGetTempDirNative(0, NULL);
    const char* dir = (argCount >= 3 && IS_STRING(args[2])) ? AS_CSTRING(args[2]) : (IS_STRING(tmpDirVal) ? AS_CSTRING(tmpDirVal) : ".");

    static unsigned long counter = 0;
    char path[2048];
    snprintf(path, sizeof(path), "%s/%s%lu_%ld%s", dir, prefix, ++counter, (long)clock(), suffix);

#ifdef _WIN32
    _mkdir(path);
#else
    mkdir(path, 0700);
#endif

    return OBJ_VAL(copyString(path, (int)strlen(path)));
}

static Value tempfileMkStempNative(int argCount, Value* args) {
    const char* suffix = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "";
    const char* prefix = (argCount >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "tmp_";
    Value tmpDirVal = tempfileGetTempDirNative(0, NULL);
    const char* dir = (argCount >= 3 && IS_STRING(args[2])) ? AS_CSTRING(args[2]) : (IS_STRING(tmpDirVal) ? AS_CSTRING(tmpDirVal) : ".");

    static unsigned long counter = 0;
    char path[2048];
    snprintf(path, sizeof(path), "%s/%s%lu_%ld%s", dir, prefix, ++counter, (long)clock(), suffix);

    FILE* f = fopen(path, "w+b");
    int fd = -1;
    if (f) {
#ifdef _WIN32
        fd = _fileno(f);
#else
        fd = fileno(f);
#endif
        fclose(f);
    }
    ObjList* res = newList();
    push(OBJ_VAL(res));
    listAppend(res, INT_VAL(fd));
    listAppend(res, OBJ_VAL(copyString(path, (int)strlen(path))));
    pop();
    return OBJ_VAL(res);
}

bool tempDirDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    (void)argCount; (void)args;
    if (!IS_DICT(receiver)) return false;
    ObjDict* d = AS_DICT(receiver);
    Value nameVal;
    if (!dictGetByCString(d, "name", &nameVal) || !IS_STRING(nameVal)) return false;

    if (strcmp(methodName, "cleanup") == 0) {
        Value rmtreeArgs[1] = { nameVal };
        shutilRmtreeNative(1, rmtreeArgs);
        *outResult = NONE_VAL;
        return true;
    }
    if (strcmp(methodName, "__enter__") == 0) {
        *outResult = nameVal;
        return true;
    }
    if (strcmp(methodName, "__exit__") == 0) {
        Value rmtreeArgs[1] = { nameVal };
        shutilRmtreeNative(1, rmtreeArgs);
        *outResult = NONE_VAL;
        return true;
    }
    return false;
}

static Value tempfileTemporaryDirectoryNative(int argCount, Value* args) {
    Value dirPath = tempfileMkdTempNative(argCount, args);
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "_type", OBJ_VAL(copyString("TemporaryDirectory", 18)));
    dictSet(d, OBJ_VAL(copyString("name", 4)), dirPath);
    pop();
    return OBJ_VAL(d);
}

// 45. zipfile module
static Value zipfileZipFileNative(int argCount, Value* args) {
    ObjString* filename = (argCount >= 1 && IS_STRING(args[0])) ? AS_STRING(args[0]) : copyString("archive.zip", 11);
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "_type", OBJ_VAL(copyString("ZipFile", 7)));
    dictSet(d, OBJ_VAL(copyString("filename", 8)), OBJ_VAL(filename));
    dictSetByCString(d, "namelist", OBJ_VAL(newList()));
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
    defineNativeInTable(&subprocMod->globals, "check_output", subprocessCheckOutputNative, -1);
    defineNativeInTable(&subprocMod->globals, "check_call", subprocessCheckCallNative, -1);
    tableSet(&subprocMod->globals, copyString("PIPE", 4), INT_VAL(-1));
    tableSet(&subprocMod->globals, copyString("DEVNULL", 7), INT_VAL(-3));
    tableSet(&subprocMod->globals, copyString("STDOUT", 6), INT_VAL(-2));

    ObjModule* pathMod = getOrCreateModule("pathlib");
    defineNativeInTable(&pathMod->globals, "Path", pathlibPathNative, -1);
    defineNativeInTable(&pathMod->globals, "path", pathlibPathNative, -1);

    ObjModule* tmpMod = getOrCreateModule("tempfile");
    defineNativeInTable(&tmpMod->globals, "NamedTemporaryFile", tempfileNamedFileNative, 0);
    defineNativeInTable(&tmpMod->globals, "gettempdir", tempfileGetTempDirNative, 0);
    defineNativeInTable(&tmpMod->globals, "mkdtemp", tempfileMkdTempNative, -1);
    defineNativeInTable(&tmpMod->globals, "mkstemp", tempfileMkStempNative, -1);
    defineNativeInTable(&tmpMod->globals, "TemporaryDirectory", tempfileTemporaryDirectoryNative, -1);

    ObjModule* zipMod = getOrCreateModule("zipfile");
    defineNativeInTable(&zipMod->globals, "ZipFile", zipfileZipFileNative, -1);

    ObjModule* ioMod = getOrCreateModule("io");
    defineNativeInTable(&ioMod->globals, "StringIO", ioStringIO, -1);
    defineNativeInTable(&ioMod->globals, "BytesIO", ioBytesIO, -1);
    tableSet(&ioMod->globals, copyString("DEFAULT_BUFFER_SIZE", 19), INT_VAL(8192));
    tableSet(&ioMod->globals, copyString("SEEK_SET", 8), INT_VAL(0));
    tableSet(&ioMod->globals, copyString("SEEK_CUR", 8), INT_VAL(1));
    tableSet(&ioMod->globals, copyString("SEEK_END", 8), INT_VAL(2));
}
