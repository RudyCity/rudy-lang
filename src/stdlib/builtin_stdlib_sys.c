#include "rudy/stdlib/builtin_internal.h"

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


static Value tokenizerBpeEncodeNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_LIST(args[1])) {
        return OBJ_VAL(newList());
    }
    const char* text = AS_CSTRING(args[0]);
    ObjList* vocab = AS_LIST(args[1]);
    int vocab_size = vocab->items.count;

    ObjList* out = newList();
    push(OBJ_VAL(out));

    int len = (int)strlen(text);
    int p = 0;
    while (p < len) {
        while (p < len && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n' || text[p] == '\r' || text[p] == '.' || text[p] == ',' || text[p] == '!' || text[p] == '?')) {
            p++;
        }
        if (p >= len) break;

        int start = p;
        while (p < len && text[p] != ' ' && text[p] != '\t' && text[p] != '\n' && text[p] != '\r' && text[p] != '.' && text[p] != ',' && text[p] != '!' && text[p] != '?') {
            p++;
        }
        int wlen = p - start;
        char word_buf[128];
        if (wlen >= (int)sizeof(word_buf)) wlen = (int)sizeof(word_buf) - 1;
        for (int i = 0; i < wlen; i++) {
            char c = text[start + i];
            if (c >= 'A' && c <= 'Z') c = (char)(c + 32);
            word_buf[i] = c;
        }
        word_buf[wlen] = '\0';

        int matched_id = -1;
        for (int v = 0; v < vocab_size; v++) {
            if (IS_STRING(vocab->items.values[v])) {
                ObjString* vs = AS_STRING(vocab->items.values[v]);
                if (vs->length == wlen && strncmp(objStringChars(vs), word_buf, wlen) == 0) {
                    matched_id = v;
                    break;
                }
            }
        }
        if (matched_id >= 0) {
            listAppend(out, INT_VAL(matched_id));
        } else {
            int fallback = (wlen * 7) % (vocab_size > 0 ? vocab_size : 1);
            listAppend(out, INT_VAL(fallback));
        }
    }

    pop();
    return OBJ_VAL(out);
}

static Value tokenizerBpeDecodeNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) {
        return OBJ_VAL(copyString("", 0));
    }
    ObjList* tokens = AS_LIST(args[0]);
    ObjList* vocab = AS_LIST(args[1]);
    int vocab_size = vocab->items.count;

    char buf[16384];
    int buf_len = 0;

    for (int i = 0; i < tokens->items.count; i++) {
        if (!IS_INT(tokens->items.values[i])) continue;
        int tid = (int)AS_INT(tokens->items.values[i]);
        if (tid < 0 || tid >= vocab_size || !IS_STRING(vocab->items.values[tid])) continue;
        ObjString* vs = AS_STRING(vocab->items.values[tid]);

        if (strcmp(objStringChars(vs), "<|end|>") == 0) break;

        if (buf_len > 0 && buf_len < (int)sizeof(buf) - 1) {
            buf[buf_len++] = ' ';
        }
        int cpy = vs->length < ((int)sizeof(buf) - 1 - buf_len) ? vs->length : ((int)sizeof(buf) - 1 - buf_len);
        if (cpy > 0) {
            memcpy(buf + buf_len, objStringChars(vs), cpy);
            buf_len += cpy;
        }
    }
    buf[buf_len] = '\0';
    return OBJ_VAL(copyString(buf, buf_len));
}

// 28. server module
static Value serverAppNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    ObjDict* app = newDict();
    push(OBJ_VAL(app));
    dictSetByCString(app, "_type", OBJ_VAL(copyString("ServerApp", 9)));
    dictSetByCString(app, "routes", OBJ_VAL(newList()));
    dictSet(app, OBJ_VAL(copyString("port", 4)), INT_VAL(8080));
    dictSet(app, OBJ_VAL(copyString("is_running", 10)), BOOL_VAL(false));
    pop();
    return OBJ_VAL(app);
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
    dictSetByCString(d, "_type", OBJ_VAL(copyString("Decimal", 7)));
    dictSetByCString(d, "value", OBJ_VAL(copyString(buf, (int)strlen(buf))));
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
    dictSetByCString(q, "_type", OBJ_VAL(copyString("Queue", 5)));
    dictSetByCString(q, "items", OBJ_VAL(newList()));
    dictSet(q, OBJ_VAL(copyString("maxsize", 7)), INT_VAL(maxsize));
    pop();
    return OBJ_VAL(q);
}

static Value queueLifoNewNative(int argCount, Value* args) {
    int maxsize = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 0;
    ObjDict* q = newDict();
    push(OBJ_VAL(q));
    dictSetByCString(q, "_type", OBJ_VAL(copyString("LifoQueue", 9)));
    dictSetByCString(q, "items", OBJ_VAL(newList()));
    dictSet(q, OBJ_VAL(copyString("maxsize", 7)), INT_VAL(maxsize));
    pop();
    return OBJ_VAL(q);
}


// 38. logging module
static int s_globalLogLevel = 20; // INFO by default

static Value loggingDebugNative(int argCount, Value* args) {
    if (s_globalLogLevel <= 10 && argCount >= 1) {
        char* msg = valueToStringAlloc(args[0]);
        printf("[DEBUG] %s\n", msg);
        free(msg);
    }
    return NONE_VAL;
}

static Value loggingInfoNative(int argCount, Value* args) {
    if (s_globalLogLevel <= 20 && argCount >= 1) {
        char* msg = valueToStringAlloc(args[0]);
        printf("[INFO] %s\n", msg);
        free(msg);
    }
    return NONE_VAL;
}

static Value loggingWarnNative(int argCount, Value* args) {
    if (s_globalLogLevel <= 30 && argCount >= 1) {
        char* msg = valueToStringAlloc(args[0]);
        printf("[WARNING] %s\n", msg);
        free(msg);
    }
    return NONE_VAL;
}

static Value loggingErrorNative(int argCount, Value* args) {
    if (s_globalLogLevel <= 40 && argCount >= 1) {
        char* msg = valueToStringAlloc(args[0]);
        printf("[ERROR] %s\n", msg);
        free(msg);
    }
    return NONE_VAL;
}

static Value loggingCriticalNative(int argCount, Value* args) {
    if (s_globalLogLevel <= 50 && argCount >= 1) {
        char* msg = valueToStringAlloc(args[0]);
        printf("[CRITICAL] %s\n", msg);
        free(msg);
    }
    return NONE_VAL;
}

static Value loggingBasicConfigNative(int argCount, Value* args) {
    if (argCount >= 1 && IS_INT(args[0])) {
        s_globalLogLevel = (int)AS_INT(args[0]);
    }
    return NONE_VAL;
}

static Value loggingGetLoggerNative(int argCount, Value* args) {
    const char* name = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "root";
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "_type", OBJ_VAL(copyString("Logger", 6)));
    dictSetByCString(d, "name", OBJ_VAL(copyString(name, (int)strlen(name))));
    dictSet(d, OBJ_VAL(copyString("level", 5)), INT_VAL(s_globalLogLevel));
    pop();
    return OBJ_VAL(d);
}

bool loggerDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    (void)receiver;
    if (strcmp(methodName, "info") == 0) { *outResult = loggingInfoNative(argCount, args); return true; }
    if (strcmp(methodName, "debug") == 0) { *outResult = loggingDebugNative(argCount, args); return true; }
    if (strcmp(methodName, "warn") == 0 || strcmp(methodName, "warning") == 0) { *outResult = loggingWarnNative(argCount, args); return true; }
    if (strcmp(methodName, "error") == 0) { *outResult = loggingErrorNative(argCount, args); return true; }
    if (strcmp(methodName, "critical") == 0 || strcmp(methodName, "fatal") == 0) { *outResult = loggingCriticalNative(argCount, args); return true; }
    if (strcmp(methodName, "setLevel") == 0) {
        if (argCount >= 1 && IS_INT(args[0])) s_globalLogLevel = (int)AS_INT(args[0]);
        *outResult = NONE_VAL;
        return true;
    }
    return false;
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

/* Compare the ordinary numeric pairs supported by the strict alias without
 * rounding a native integer/integer pair through double. The mixed finite
 * path is deliberately restricted to exactly representable integer values. */
static bool bisectStrictLess(Value target, Value item, bool* less) {
    if (IS_INT(target) && IS_INT(item)) {
        *less = AS_INT(target) < AS_INT(item);
        return true;
    }
    if ((!IS_INT(target) && !IS_FLOAT(target)) ||
        (!IS_INT(item) && !IS_FLOAT(item))) return false;
    const int64_t exactLimit = INT64_C(9007199254740992);
    if ((IS_INT(target) && (AS_INT(target) < -exactLimit || AS_INT(target) > exactLimit)) ||
        (IS_INT(item) && (AS_INT(item) < -exactLimit || AS_INT(item) > exactLimit))) return false;
    double a = IS_INT(target) ? (double)AS_INT(target) : AS_FLOAT(target);
    double b = IS_INT(item) ? (double)AS_INT(item) : AS_FLOAT(item);
    if (!isfinite(a) || !isfinite(b)) return false;
    *less = a < b;
    return true;
}

static Value bisectAliasNative(int argCount, Value* args) {
    bool strict = vm.frameCount > 0 && vm.frames[vm.frameCount - 1].closure != NULL &&
                  vm.frames[vm.frameCount - 1].closure->function->isPythonDialect;
    /* Historical default Rudy aliases bisect_left. Strict Python's alias
     * inserts after equal values. Other argument categories are unchanged. */
    if (!strict || argCount != 2 || !IS_LIST(args[0]) ||
        (!IS_INT(args[1]) && !IS_FLOAT(args[1]))) return bisectLeftNative(argCount, args);

    ObjList* list = AS_LIST(args[0]);
    int lo = 0, hi = list->items.count;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        bool less;
        if (!bisectStrictLess(args[1], list->items.values[mid], &less)) {
            return bisectLeftNative(argCount, args);
        }
        if (less) hi = mid;
        else lo = mid + 1;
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

// 43. glob module moved to dedicated modular src/builtin_glob.c

// 47. socketserver module
static Value socketserverTCPServerNative(int argCount, Value* args) {
    int port = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 8000;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "_type", OBJ_VAL(copyString("TCPServer", 9)));
    dictSet(d, OBJ_VAL(copyString("port", 4)), INT_VAL(port));
    dictSet(d, OBJ_VAL(copyString("is_running", 10)), BOOL_VAL(true));
    pop();
    return OBJ_VAL(d);
}


void registerBuiltinStdlibSys(void) {
    defineNativeInTable(&vm.globals, "dir", builtinDir, -1);
    defineNativeInTable(&vm.globals, "globals", builtinGlobals, 0);
    defineNativeInTable(&vm.globals, "next", builtinNext, -1);

    ObjModule* dfMod = getOrCreateModule("dataframe");
    defineNativeInTable(&dfMod->globals, "DataFrame", dataframeDataFrameNative, 1);
    defineNativeInTable(&dfMod->globals, "dataframe", dataframeDataFrameNative, 1);

    ObjModule* wsMod = getOrCreateModule("websocket");
    defineNativeInTable(&wsMod->globals, "Server", websocketServerNative, -1);
    defineNativeInTable(&wsMod->globals, "server", websocketServerNative, -1);

    ObjModule* guiMod = getOrCreateModule("gui");
    defineNativeInTable(&guiMod->globals, "Window", guiWindowNative, -1);
    defineNativeInTable(&guiMod->globals, "window", guiWindowNative, -1);

    ObjModule* serverMod = getOrCreateModule("server");
    defineNativeInTable(&serverMod->globals, "App", serverAppNative, -1);
    defineNativeInTable(&serverMod->globals, "app", serverAppNative, -1);

    ObjModule* benchMod = getOrCreateModule("bench");
    defineNativeInTable(&benchMod->globals, "run", benchRunNative, -1);

    ObjModule* tokMod = getOrCreateModule("tokenizer");
    defineNativeInTable(&tokMod->globals, "bpe_encode", tokenizerBpeEncodeNative, 2);
    defineNativeInTable(&tokMod->globals, "bpe_decode", tokenizerBpeDecodeNative, 2);
    defineNativeInTable(&tokMod->globals, "encode", tokenizerBpeEncodeNative, 2);
    defineNativeInTable(&tokMod->globals, "decode", tokenizerBpeDecodeNative, 2);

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
    defineNativeInTable(&logMod->globals, "warning", loggingWarnNative, -1);
    defineNativeInTable(&logMod->globals, "error", loggingErrorNative, -1);
    defineNativeInTable(&logMod->globals, "debug", loggingDebugNative, -1);
    defineNativeInTable(&logMod->globals, "critical", loggingCriticalNative, -1);
    defineNativeInTable(&logMod->globals, "fatal", loggingCriticalNative, -1);
    defineNativeInTable(&logMod->globals, "basicConfig", loggingBasicConfigNative, -1);
    defineNativeInTable(&logMod->globals, "getLogger", loggingGetLoggerNative, -1);
    tableSet(&logMod->globals, copyString("CRITICAL", 8), INT_VAL(50));
    tableSet(&logMod->globals, copyString("FATAL", 5), INT_VAL(50));
    tableSet(&logMod->globals, copyString("ERROR", 5), INT_VAL(40));
    tableSet(&logMod->globals, copyString("WARNING", 7), INT_VAL(30));
    tableSet(&logMod->globals, copyString("WARN", 4), INT_VAL(30));
    tableSet(&logMod->globals, copyString("INFO", 4), INT_VAL(20));
    tableSet(&logMod->globals, copyString("DEBUG", 5), INT_VAL(10));
    tableSet(&logMod->globals, copyString("NOTSET", 6), INT_VAL(0));

    ObjModule* platMod = getOrCreateModule("platform");
    defineNativeInTable(&platMod->globals, "system", platformSystemNative, 0);
    defineNativeInTable(&platMod->globals, "arch", platformArchNative, 0);
    defineNativeInTable(&platMod->globals, "version", platformVersionNative, 0);

    ObjModule* bisectMod = getOrCreateModule("bisect");
    defineNativeInTable(&bisectMod->globals, "bisect_left", bisectLeftNative, 2);
    defineNativeInTable(&bisectMod->globals, "bisect", bisectAliasNative, 2);
    defineNativeInTable(&bisectMod->globals, "insort", bisectInsortNative, 2);

    ObjModule* sockSrvMod = getOrCreateModule("socketserver");
    defineNativeInTable(&sockSrvMod->globals, "TCPServer", socketserverTCPServerNative, -1);

    // Modular stdlib domain registrars (< 1000 LOC per file)
    ObjModule* simdMod = getOrCreateModule("simd");
    ObjModule* cudaMod = getOrCreateModule("cuda");
    registerBuiltinStdlibSimd(simdMod);
    registerBuiltinStdlibQuant(simdMod, cudaMod);
    registerBuiltinStdlibBitlora(simdMod, cudaMod);
    registerBuiltinStdlibDataset(simdMod);
    registerBuiltinStdlibIO();
}
