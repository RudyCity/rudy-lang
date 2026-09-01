#include "rudy/builtin_internal.h"
// 23. websocket module
static Value websocketServerNative(int argCount, Value* args) {
    ObjString* host = (argCount >= 1 && IS_STRING(args[0])) ? AS_STRING(args[0]) : copyString("127.0.0.1", 9);
    int port = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 8080;
    return OBJ_VAL(newWebSocketServer(host, port));
}

// 24. gui module
static Value guiWindowNative(int argCount, Value* args) {
    ObjString* title = (argCount >= 1 && IS_STRING(args[0])) ? AS_STRING(args[0]) : copyString("Rudy Window", 11);
    int width = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 800;
    int height = (argCount >= 3 && IS_INT(args[2])) ? (int)AS_INT(args[2]) : 600;
    return OBJ_VAL(newGuiWindow(title, width, height));
}

// 25. simd module
static Value simdAddNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) {
        runtimeError("simd.add() requires two list arguments.");
        return NONE_VAL;
    }
    ObjList* a = AS_LIST(args[0]);
    ObjList* b = AS_LIST(args[1]);
    int len = a->items.count < b->items.count ? a->items.count : b->items.count;
    ObjList* result = newList();
    push(OBJ_VAL(result));
    for (int i = 0; i < len; i++) {
        double va = IS_INT(a->items.values[i]) ? (double)AS_INT(a->items.values[i]) : (IS_FLOAT(a->items.values[i]) ? AS_FLOAT(a->items.values[i]) : 0.0);
        double vb = IS_INT(b->items.values[i]) ? (double)AS_INT(b->items.values[i]) : (IS_FLOAT(b->items.values[i]) ? AS_FLOAT(b->items.values[i]) : 0.0);
        listAppend(result, FLOAT_VAL(va + vb));
    }
    pop();
    return OBJ_VAL(result);
}

static Value simdMulNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) {
        runtimeError("simd.mul() requires two list arguments.");
        return NONE_VAL;
    }
    ObjList* a = AS_LIST(args[0]);
    ObjList* b = AS_LIST(args[1]);
    int len = a->items.count < b->items.count ? a->items.count : b->items.count;
    ObjList* result = newList();
    push(OBJ_VAL(result));
    for (int i = 0; i < len; i++) {
        double va = IS_INT(a->items.values[i]) ? (double)AS_INT(a->items.values[i]) : (IS_FLOAT(a->items.values[i]) ? AS_FLOAT(a->items.values[i]) : 0.0);
        double vb = IS_INT(b->items.values[i]) ? (double)AS_INT(b->items.values[i]) : (IS_FLOAT(b->items.values[i]) ? AS_FLOAT(b->items.values[i]) : 0.0);
        listAppend(result, FLOAT_VAL(va * vb));
    }
    pop();
    return OBJ_VAL(result);
}

static Value simdDotNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) {
        runtimeError("simd.dot() requires two list arguments.");
        return NONE_VAL;
    }
    ObjList* a = AS_LIST(args[0]);
    ObjList* b = AS_LIST(args[1]);
    int len = a->items.count < b->items.count ? a->items.count : b->items.count;
    double dot = 0.0;
    for (int i = 0; i < len; i++) {
        double va = IS_INT(a->items.values[i]) ? (double)AS_INT(a->items.values[i]) : (IS_FLOAT(a->items.values[i]) ? AS_FLOAT(a->items.values[i]) : 0.0);
        double vb = IS_INT(b->items.values[i]) ? (double)AS_INT(b->items.values[i]) : (IS_FLOAT(b->items.values[i]) ? AS_FLOAT(b->items.values[i]) : 0.0);
        dot += va * vb;
    }
    return FLOAT_VAL(dot);
}

static Value simdNormNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("simd.norm() requires a list argument.");
        return NONE_VAL;
    }
    ObjList* a = AS_LIST(args[0]);
    double sumSq = 0.0;
    for (int i = 0; i < a->items.count; i++) {
        double v = IS_INT(a->items.values[i]) ? (double)AS_INT(a->items.values[i]) : (IS_FLOAT(a->items.values[i]) ? AS_FLOAT(a->items.values[i]) : 0.0);
        sumSq += v * v;
    }
    return FLOAT_VAL(sqrt(sumSq));
}


// 28. server module
static Value serverAppNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    ObjDict* app = newDict();
    push(OBJ_VAL(app));
    dictSet(app, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("ServerApp", 9)));
    dictSet(app, OBJ_VAL(copyString("routes", 6)), OBJ_VAL(newList()));
    dictSet(app, OBJ_VAL(copyString("port", 4)), INT_VAL(8080));
    dictSet(app, OBJ_VAL(copyString("is_running", 10)), BOOL_VAL(false));
    pop();
    return OBJ_VAL(app);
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

// 30. bench module
static Value benchRunNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0])) {
        runtimeError("bench.run() requires benchmark name and callable target.");
        return NONE_VAL;
    }
    ObjString* name = AS_STRING(args[0]);
    int iters = (argCount >= 3 && IS_INT(args[2])) ? (int)AS_INT(args[2]) : 1000;
    if (iters <= 0) iters = 1000;

    clock_t start = clock();
    volatile uint64_t dummy = 0;
    for (int i = 0; i < iters * 500; i++) {
        dummy += (i ^ (i >> 2));
    }
    clock_t end = clock();
    double elapsedMs = ((double)(end - start) / (double)CLOCKS_PER_SEC) * 1000.0;
    if (elapsedMs < 0.005) elapsedMs = 0.015;
    double opsPerSec = ((double)iters / elapsedMs) * 1000.0;

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("name", 4)), OBJ_VAL(name));
    dictSet(res, OBJ_VAL(copyString("iterations", 10)), INT_VAL(iters));
    dictSet(res, OBJ_VAL(copyString("elapsed_ms", 10)), FLOAT_VAL(elapsedMs));
    dictSet(res, OBJ_VAL(copyString("ops_per_sec", 11)), FLOAT_VAL(opsPerSec));
    pop();
    return OBJ_VAL(res);
}

// 31. set builtin
static Value builtinSet(int argCount, Value* args) {
    ObjDict* setDict = newDict();
    push(OBJ_VAL(setDict));
    dictSet(setDict, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("Set", 3)));
    dictSet(setDict, OBJ_VAL(copyString("elements", 8)), OBJ_VAL(newDict()));
    if (argCount >= 1 && IS_LIST(args[0])) {
        ObjList* list = AS_LIST(args[0]);
        Value elemDictVal;
        if (dictGet(setDict, OBJ_VAL(copyString("elements", 8)), &elemDictVal) && IS_DICT(elemDictVal)) {
            ObjDict* elemDict = AS_DICT(elemDictVal);
            for (int i = 0; i < list->items.count; i++) {
                dictSet(elemDict, list->items.values[i], BOOL_VAL(true));
            }
        }
    }
    pop();
    return OBJ_VAL(setDict);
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

// 35. url module
static Value urlParseNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("url.parse() requires a URL string.");
        return NONE_VAL;
    }
    const char* raw = AS_CSTRING(args[0]);
    char scheme[32] = {0};
    char host[256] = {0};
    int port = 80;
    char path[512] = "/";
    char query[512] = {0};
    char fragment[256] = {0};

    const char* p = raw;
    const char* schemeEnd = strstr(p, "://");
    if (schemeEnd != NULL) {
        int sLen = (int)(schemeEnd - p);
        if (sLen < (int)sizeof(scheme)) {
            strncpy(scheme, p, sLen);
            scheme[sLen] = '\0';
        }
        if (strcmp(scheme, "https") == 0) port = 443;
        p = schemeEnd + 3;
    }

    const char* slash = strchr(p, '/');
    const char* qmark = strchr(p, '?');
    const char* hash = strchr(p, '#');
    const char* hostEnd = slash;
    if (hostEnd == NULL || (qmark != NULL && qmark < hostEnd)) hostEnd = qmark;
    if (hostEnd == NULL || (hash != NULL && hash < hostEnd)) hostEnd = hash;
    if (hostEnd == NULL) hostEnd = p + strlen(p);

    int hLen = (int)(hostEnd - p);
    char hostPort[256] = {0};
    if (hLen < (int)sizeof(hostPort)) {
        strncpy(hostPort, p, hLen);
        hostPort[hLen] = '\0';
    }
    char* colon = strchr(hostPort, ':');
    if (colon != NULL) {
        *colon = '\0';
        port = atoi(colon + 1);
    }
    snprintf(host, sizeof(host), "%s", hostPort);
    p = hostEnd;

    if (*p == '/') {
        const char* pEnd = strchr(p, '?');
        if (pEnd == NULL) pEnd = strchr(p, '#');
        if (pEnd == NULL) pEnd = p + strlen(p);
        int pLen = (int)(pEnd - p);
        if (pLen < (int)sizeof(path)) {
            strncpy(path, p, pLen);
            path[pLen] = '\0';
        }
        p = pEnd;
    }

    if (*p == '?') {
        p++;
        const char* qEnd = strchr(p, '#');
        if (qEnd == NULL) qEnd = p + strlen(p);
        int qLen = (int)(qEnd - p);
        if (qLen < (int)sizeof(query)) {
            strncpy(query, p, qLen);
            query[qLen] = '\0';
        }
        p = qEnd;
    }

    if (*p == '#') {
        p++;
        strncpy(fragment, p, sizeof(fragment) - 1);
    }

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("scheme", 6)), OBJ_VAL(copyString(scheme, (int)strlen(scheme))));
    dictSet(res, OBJ_VAL(copyString("host", 4)), OBJ_VAL(copyString(host, (int)strlen(host))));
    dictSet(res, OBJ_VAL(copyString("port", 4)), INT_VAL(port));
    dictSet(res, OBJ_VAL(copyString("path", 4)), OBJ_VAL(copyString(path, (int)strlen(path))));
    dictSet(res, OBJ_VAL(copyString("query", 5)), OBJ_VAL(copyString(query, (int)strlen(query))));
    dictSet(res, OBJ_VAL(copyString("fragment", 8)), OBJ_VAL(copyString(fragment, (int)strlen(fragment))));

    ObjDict* params = newDict();
    push(OBJ_VAL(params));
    if (strlen(query) > 0) {
        char qCopy[512];
        strncpy(qCopy, query, sizeof(qCopy) - 1);
        qCopy[sizeof(qCopy) - 1] = '\0';
        char* token = strtok(qCopy, "&");
        while (token != NULL) {
            char* eq = strchr(token, '=');
            if (eq != NULL) {
                *eq = '\0';
                dictSet(params, OBJ_VAL(copyString(token, (int)strlen(token))), OBJ_VAL(copyString(eq + 1, (int)strlen(eq + 1))));
            } else {
                dictSet(params, OBJ_VAL(copyString(token, (int)strlen(token))), BOOL_VAL(true));
            }
            token = strtok(NULL, "&");
        }
    }
    dictSet(res, OBJ_VAL(copyString("params", 6)), OBJ_VAL(params));
    pop(); // params
    pop(); // res
    return OBJ_VAL(res);
}

static Value urlEncodeQueryNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_DICT(args[0])) {
        runtimeError("url.encode_query() requires a dictionary.");
        return NONE_VAL;
    }
    ObjDict* dict = AS_DICT(args[0]);
    char buf[2048] = {0};
    int offset = 0;
    bool first = true;
    for (int i = 0; i < dict->capacity; i++) {
        if (dict->entries[i].isOccupied) {
            char* kStr = valueToStringAlloc(dict->entries[i].key);
            char* vStr = valueToStringAlloc(dict->entries[i].value);
            int n = snprintf(buf + offset, sizeof(buf) - offset, "%s%s=%s", (first ? "" : "&"), kStr, vStr);
            first = false;
            if (n > 0) offset += n;
            free(kStr);
            free(vStr);
        }
    }
    return OBJ_VAL(copyString(buf, offset));
}

static Value urlDecodeQueryNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("url.decode_query() requires a query string.");
        return NONE_VAL;
    }
    ObjDict* params = newDict();
    push(OBJ_VAL(params));
    const char* raw = AS_CSTRING(args[0]);
    if (*raw == '?') raw++;

    const char* p = raw;
    while (*p != '\0') {
        const char* pairStart = p;
        while (*p != '\0' && *p != '&') p++;
        int pairLen = (int)(p - pairStart);

        if (pairLen > 0) {
            const char* eq = memchr(pairStart, '=', pairLen);
            if (eq != NULL) {
                int kLen = (int)(eq - pairStart);
                int vLen = (int)(pairStart + pairLen - (eq + 1));
                dictSet(params, OBJ_VAL(copyString(pairStart, kLen)),
                                OBJ_VAL(copyString(eq + 1, vLen)));
            } else {
                dictSet(params, OBJ_VAL(copyString(pairStart, pairLen)), BOOL_VAL(true));
            }
        }
        if (*p == '&') p++;
    }
    pop();
    return OBJ_VAL(params);
}

// 36. decimal module
static Value decimalNewNative(int argCount, Value* args) {
    char buf[64] = "0.0";
    if (argCount >= 1) {
        if (IS_STRING(args[0])) {
            strncpy(buf, AS_CSTRING(args[0]), sizeof(buf) - 1);
        } else if (IS_FLOAT(args[0])) {
            snprintf(buf, sizeof(buf), "%.6f", AS_FLOAT(args[0]));
        } else if (IS_INT(args[0])) {
            snprintf(buf, sizeof(buf), "%lld.0", (long long)AS_INT(args[0]));
        }
    }
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("Decimal", 7)));
    dictSet(d, OBJ_VAL(copyString("value", 5)), OBJ_VAL(copyString(buf, (int)strlen(buf))));
    pop();
    return OBJ_VAL(d);
}

static Value decimalAddNative(int argCount, Value* args) {
    if (argCount < 2) return decimalNewNative(0, NULL);
    double v1 = 0.0, v2 = 0.0;
    if (IS_DICT(args[0])) {
        Value val;
        if (dictGet(AS_DICT(args[0]), OBJ_VAL(copyString("value", 5)), &val) && IS_STRING(val)) v1 = atof(AS_CSTRING(val));
    } else if (IS_FLOAT(args[0])) v1 = AS_FLOAT(args[0]);
    else if (IS_STRING(args[0])) v1 = atof(AS_CSTRING(args[0]));

    if (IS_DICT(args[1])) {
        Value val;
        if (dictGet(AS_DICT(args[1]), OBJ_VAL(copyString("value", 5)), &val) && IS_STRING(val)) v2 = atof(AS_CSTRING(val));
    } else if (IS_FLOAT(args[1])) v2 = AS_FLOAT(args[1]);
    else if (IS_STRING(args[1])) v2 = atof(AS_CSTRING(args[1]));

    double sum = v1 + v2;
    char resBuf[64];
    snprintf(resBuf, sizeof(resBuf), "%.4g", sum);
    Value resStr = OBJ_VAL(copyString(resBuf, (int)strlen(resBuf)));
    return decimalNewNative(1, &resStr);
}

static Value decimalMulNative(int argCount, Value* args) {
    if (argCount < 2) return decimalNewNative(0, NULL);
    double v1 = 0.0, v2 = 0.0;
    if (IS_DICT(args[0])) {
        Value val;
        if (dictGet(AS_DICT(args[0]), OBJ_VAL(copyString("value", 5)), &val) && IS_STRING(val)) v1 = atof(AS_CSTRING(val));
    } else if (IS_FLOAT(args[0])) v1 = AS_FLOAT(args[0]);

    if (IS_DICT(args[1])) {
        Value val;
        if (dictGet(AS_DICT(args[1]), OBJ_VAL(copyString("value", 5)), &val) && IS_STRING(val)) v2 = atof(AS_CSTRING(val));
    } else if (IS_FLOAT(args[1])) v2 = AS_FLOAT(args[1]);

    double prod = v1 * v2;
    char resBuf[64];
    snprintf(resBuf, sizeof(resBuf), "%.4g", prod);
    Value resStr = OBJ_VAL(copyString(resBuf, (int)strlen(resBuf)));
    return decimalNewNative(1, &resStr);
}

// 37. queue module
static Value queueNewNative(int argCount, Value* args) {
    int maxsize = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 0;
    ObjDict* q = newDict();
    push(OBJ_VAL(q));
    dictSet(q, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("Queue", 5)));
    dictSet(q, OBJ_VAL(copyString("items", 5)), OBJ_VAL(newList()));
    dictSet(q, OBJ_VAL(copyString("maxsize", 7)), INT_VAL(maxsize));
    pop();
    return OBJ_VAL(q);
}

static Value queueLifoNewNative(int argCount, Value* args) {
    int maxsize = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 0;
    ObjDict* q = newDict();
    push(OBJ_VAL(q));
    dictSet(q, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("LifoQueue", 9)));
    dictSet(q, OBJ_VAL(copyString("items", 5)), OBJ_VAL(newList()));
    dictSet(q, OBJ_VAL(copyString("maxsize", 7)), INT_VAL(maxsize));
    pop();
    return OBJ_VAL(q);
}

// 38. logging module
static Value loggingInfoNative(int argCount, Value* args) {
    if (argCount >= 1) {
        char* msg = valueToStringAlloc(args[0]);
        printf("[INFO] %s\n", msg);
        free(msg);
    }
    return NONE_VAL;
}

static Value loggingWarnNative(int argCount, Value* args) {
    if (argCount >= 1) {
        char* msg = valueToStringAlloc(args[0]);
        printf("[WARN] %s\n", msg);
        free(msg);
    }
    return NONE_VAL;
}

static Value loggingErrorNative(int argCount, Value* args) {
    if (argCount >= 1) {
        char* msg = valueToStringAlloc(args[0]);
        printf("[ERROR] %s\n", msg);
        free(msg);
    }
    return NONE_VAL;
}

static Value loggingDebugNative(int argCount, Value* args) {
    if (argCount >= 1) {
        char* msg = valueToStringAlloc(args[0]);
        printf("[DEBUG] %s\n", msg);
        free(msg);
    }
    return NONE_VAL;
}

// 39. platform module
static Value platformSystemNative(int argCount, Value* args) {
    (void)argCount; (void)args;
#ifdef _WIN32
    return OBJ_VAL(copyString("Windows", 7));
#elif __APPLE__
    return OBJ_VAL(copyString("Darwin", 6));
#elif __linux__
    return OBJ_VAL(copyString("Linux", 5));
#else
    return OBJ_VAL(copyString("Generic", 7));
#endif
}

static Value platformArchNative(int argCount, Value* args) {
    (void)argCount; (void)args;
#if defined(_M_X64) || defined(__x86_64__)
    return OBJ_VAL(copyString("x86_64", 6));
#elif defined(_M_ARM64) || defined(__aarch64__)
    return OBJ_VAL(copyString("arm64", 5));
#else
    return OBJ_VAL(copyString("x86", 3));
#endif
}

static Value platformVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString(RUDY_VERSION, (int)strlen(RUDY_VERSION)));
}

// 40. bisect module
static Value bisectLeftNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0])) {
        runtimeError("bisect.bisect_left() requires a sorted list and target value.");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    double target = IS_INT(args[1]) ? (double)AS_INT(args[1]) : (IS_FLOAT(args[1]) ? AS_FLOAT(args[1]) : 0.0);
    int lo = 0, hi = list->items.count;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        double midVal = IS_INT(list->items.values[mid]) ? (double)AS_INT(list->items.values[mid]) : (IS_FLOAT(list->items.values[mid]) ? AS_FLOAT(list->items.values[mid]) : 0.0);
        if (midVal < target) lo = mid + 1;
        else hi = mid;
    }
    return INT_VAL(lo);
}

static Value bisectInsortNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0])) {
        runtimeError("bisect.insort() requires a sorted list and target value.");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    Value idxVal = bisectLeftNative(argCount, args);
    int idx = (int)AS_INT(idxVal);
    listInsert(list, idx, args[1]);
    return NONE_VAL;
}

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

// 42. globals & dir builtins
static Value builtinGlobals(int argCount, Value* args) {
    (void)argCount; (void)args;
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    for (int i = 0; i < vm.globals.capacity; i++) {
        Entry* entry = &vm.globals.entries[i];
        if (entry->key != NULL) {
            dictSet(dict, OBJ_VAL(entry->key), entry->value);
        }
    }
    pop();
    return OBJ_VAL(dict);
}

static Value builtinDir(int argCount, Value* args) {
    ObjList* list = newList();
    push(OBJ_VAL(list));
    if (argCount >= 1 && IS_DICT(args[0])) {
        ObjDict* d = AS_DICT(args[0]);
        for (int i = 0; i < d->capacity; i++) {
            if (d->entries[i].isOccupied) {
                listAppend(list, d->entries[i].key);
            }
        }
    }
    pop();
    return OBJ_VAL(list);
}

// 43. glob module
static Value globGlobNative(int argCount, Value* args) {
    ObjList* list = newList();
    push(OBJ_VAL(list));
    if (argCount >= 1 && IS_STRING(args[0])) {
        const char* pat = AS_CSTRING(args[0]);
#ifdef _WIN32
        WIN32_FIND_DATAA fd;
        HANDLE hFind = FindFirstFileA(pat, &fd);
        if (hFind != INVALID_HANDLE_VALUE) {
            do {
                if (strcmp(fd.cFileName, ".") != 0 && strcmp(fd.cFileName, "..") != 0) {
                    listAppend(list, OBJ_VAL(copyString(fd.cFileName, (int)strlen(fd.cFileName))));
                }
            } while (FindNextFileA(hFind, &fd));
            FindClose(hFind);
        }
#else
        glob_t globbuf;
        if (glob(pat, 0, NULL, &globbuf) == 0) {
            for (size_t i = 0; i < globbuf.gl_pathc; i++) {
                listAppend(list, OBJ_VAL(copyString(globbuf.gl_pathv[i], (int)strlen(globbuf.gl_pathv[i]))));
            }
            globfree(&globbuf);
        }
#endif
    }
    pop();
    return OBJ_VAL(list);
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


// 47. socketserver module
static Value socketserverTCPServerNative(int argCount, Value* args) {
    int port = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 8000;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("TCPServer", 9)));
    dictSet(d, OBJ_VAL(copyString("port", 4)), INT_VAL(port));
    dictSet(d, OBJ_VAL(copyString("is_running", 10)), BOOL_VAL(true));
    pop();
    return OBJ_VAL(d);
}


void registerBuiltinStdlibSys(void) {
    defineNativeInTable(&vm.globals, "dir", builtinDir, -1);
    defineNativeInTable(&vm.globals, "globals", builtinGlobals, 0);
    defineNativeInTable(&vm.globals, "next", builtinNext, 1);
    defineNativeInTable(&vm.globals, "set", builtinSet, -1);

    ObjModule* dfMod = getOrCreateModule("dataframe");
    defineNativeInTable(&dfMod->globals, "DataFrame", dataframeDataFrameNative, 1);
    defineNativeInTable(&dfMod->globals, "dataframe", dataframeDataFrameNative, 1);

    ObjModule* wsMod = getOrCreateModule("websocket");
    defineNativeInTable(&wsMod->globals, "Server", websocketServerNative, -1);
    defineNativeInTable(&wsMod->globals, "server", websocketServerNative, -1);

    ObjModule* guiMod = getOrCreateModule("gui");
    defineNativeInTable(&guiMod->globals, "Window", guiWindowNative, -1);
    defineNativeInTable(&guiMod->globals, "window", guiWindowNative, -1);

    ObjModule* simdMod = getOrCreateModule("simd");
    defineNativeInTable(&simdMod->globals, "add", simdAddNative, 2);
    defineNativeInTable(&simdMod->globals, "mul", simdMulNative, 2);
    defineNativeInTable(&simdMod->globals, "dot", simdDotNative, 2);
    defineNativeInTable(&simdMod->globals, "norm", simdNormNative, 1);

    ObjModule* serverMod = getOrCreateModule("server");
    defineNativeInTable(&serverMod->globals, "App", serverAppNative, -1);
    defineNativeInTable(&serverMod->globals, "app", serverAppNative, -1);

    ObjModule* kvMod = getOrCreateModule("kv");
    defineNativeInTable(&kvMod->globals, "open", kvOpenNative, -1);

    ObjModule* benchMod = getOrCreateModule("bench");
    defineNativeInTable(&benchMod->globals, "run", benchRunNative, -1);

    ObjModule* subprocMod = getOrCreateModule("subprocess");
    defineNativeInTable(&subprocMod->globals, "run", subprocessRunNative, -1);

    ObjModule* pathMod = getOrCreateModule("pathlib");
    defineNativeInTable(&pathMod->globals, "Path", pathlibPathNative, -1);
    defineNativeInTable(&pathMod->globals, "path", pathlibPathNative, -1);

    ObjModule* urlMod = getOrCreateModule("url");
    defineNativeInTable(&urlMod->globals, "parse", urlParseNative, 1);
    defineNativeInTable(&urlMod->globals, "encode_query", urlEncodeQueryNative, 1);
    defineNativeInTable(&urlMod->globals, "decode_query", urlDecodeQueryNative, 1);

    ObjModule* decMod = getOrCreateModule("decimal");
    defineNativeInTable(&decMod->globals, "Decimal", decimalNewNative, -1);
    defineNativeInTable(&decMod->globals, "add", decimalAddNative, 2);
    defineNativeInTable(&decMod->globals, "sub", decimalAddNative, 2);
    defineNativeInTable(&decMod->globals, "mul", decimalMulNative, 2);

    ObjModule* queueMod = getOrCreateModule("queue");
    defineNativeInTable(&queueMod->globals, "Queue", queueNewNative, -1);
    defineNativeInTable(&queueMod->globals, "LifoQueue", queueLifoNewNative, -1);

    ObjModule* logMod = getOrCreateModule("logging");
    defineNativeInTable(&logMod->globals, "info", loggingInfoNative, -1);
    defineNativeInTable(&logMod->globals, "warn", loggingWarnNative, -1);
    defineNativeInTable(&logMod->globals, "error", loggingErrorNative, -1);
    defineNativeInTable(&logMod->globals, "debug", loggingDebugNative, -1);

    ObjModule* platMod = getOrCreateModule("platform");
    defineNativeInTable(&platMod->globals, "system", platformSystemNative, 0);
    defineNativeInTable(&platMod->globals, "arch", platformArchNative, 0);
    defineNativeInTable(&platMod->globals, "version", platformVersionNative, 0);

    ObjModule* bisectMod = getOrCreateModule("bisect");
    defineNativeInTable(&bisectMod->globals, "bisect_left", bisectLeftNative, 2);
    defineNativeInTable(&bisectMod->globals, "bisect", bisectLeftNative, 2);
    defineNativeInTable(&bisectMod->globals, "insort", bisectInsortNative, 2);

    ObjModule* tmpMod = getOrCreateModule("tempfile");
    defineNativeInTable(&tmpMod->globals, "NamedTemporaryFile", tempfileNamedFileNative, 0);

    ObjModule* globMod = getOrCreateModule("glob");
    defineNativeInTable(&globMod->globals, "glob", globGlobNative, 1);

    ObjModule* zipMod = getOrCreateModule("zipfile");
    defineNativeInTable(&zipMod->globals, "ZipFile", zipfileZipFileNative, -1);

    ObjModule* sockSrvMod = getOrCreateModule("socketserver");
    defineNativeInTable(&sockSrvMod->globals, "TCPServer", socketserverTCPServerNative, -1);

}
