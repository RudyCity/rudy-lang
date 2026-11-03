#include "rudy/polyglot/quickjs_internal.h"
#include "quickjs-libc.h"

// Process-wide default runtime instance.
static QuickJSRuntime* g_defaultRuntime = NULL;
void initContextIntrinsics(JSContext* ctx);

// -----------------------------------------------------------------------------
// Lifecycle
// -----------------------------------------------------------------------------

void initContextIntrinsics(JSContext* ctx) {
    if (!ctx) return;
    // JS_NewContext() already initializes all core ECMAScript intrinsics.
    // Here we register QuickJS libc helpers and standard modules.
    js_std_add_helpers(ctx, -1, NULL);
    js_init_module_std(ctx, "std");
    js_init_module_os(ctx, "os");
}

QuickJSRuntime* qjsRuntimeNew(void) {
    QuickJSRuntime* qrt = (QuickJSRuntime*)calloc(1, sizeof(QuickJSRuntime));
    if (!qrt) return NULL;

    qrt->rt = JS_NewRuntime();
    if (!qrt->rt) {
        free(qrt);
        return NULL;
    }

    JS_SetMemoryLimit(qrt->rt, 64 * 1024 * 1024);
    JS_SetMaxStackSize(qrt->rt, 2 * 1024 * 1024);

    js_std_init_handlers(qrt->rt);

    qrt->ctx = JS_NewContext(qrt->rt);
    if (!qrt->ctx) {
        JS_FreeRuntime(qrt->rt);
        free(qrt);
        return NULL;
    }

    initContextIntrinsics(qrt->ctx);

    JS_SetModuleLoaderFunc2(qrt->rt, NULL, js_module_loader, NULL, NULL);

    qrt->initialized = true;
    qrt->lastError[0] = '\0';

    qjsBootstrapNodeEnv(qrt);

    return qrt;
}

void qjsRuntimeFree(QuickJSRuntime* qrt) {
    if (!qrt) return;
    if (qrt == g_defaultRuntime) {
        g_defaultRuntime = NULL;
    }
    if (qrt->ctx) JS_FreeContext(qrt->ctx);
    if (qrt->rt) {
        js_std_free_handlers(qrt->rt);
        JS_FreeRuntime(qrt->rt);
    }
    free(qrt);
}

/* Process-exit teardown for the lazily-created default runtime. LSan's
 * own atexit hook is registered before main, so this user handler runs
 * first: the JS heap (runtime + context + std handlers, ~220KB in the
 * ASan suite probe) is freed before the leak check fires. */
static void qjsDefaultRuntimeAtExit(void) {
    if (g_defaultRuntime != NULL) {
        qjsRuntimeFree(g_defaultRuntime);
    }
}

QuickJSRuntime* qjsGetDefaultRuntime(void) {
    if (!g_defaultRuntime) {
        g_defaultRuntime = qjsRuntimeNew();
        atexit(qjsDefaultRuntimeAtExit);
    }
    return g_defaultRuntime;
}

void qjsReset(QuickJSRuntime* qrt) {
    if (!qrt) qrt = qjsGetDefaultRuntime();
    if (!qrt || !qrt->rt) return;

    if (qrt->ctx) {
        JS_FreeContext(qrt->ctx);
    }
    qrt->ctx = JS_NewContext(qrt->rt);
    if (qrt->ctx) {
        initContextIntrinsics(qrt->ctx);
        qrt->nodeEnvBootstrapped = false;
        qjsBootstrapNodeEnv(qrt);
    }
    qrt->lastError[0] = '\0';
}

void qjsSetMemoryLimit(QuickJSRuntime* qrt, size_t limit) {
    if (!qrt || !qrt->rt) return;
    JS_SetMemoryLimit(qrt->rt, limit);
}

const char* qjsGetLastError(QuickJSRuntime* qrt) {
    if (!qrt) qrt = qjsGetDefaultRuntime();
    return qrt ? qrt->lastError : "QuickJS runtime not initialized";
}

bool qjsIsAvailable(void) {
    return true;
}

const char* qjsGetVersion(void) {
    return "QuickJS-NG-0.8.0 (ES2023+)";
}

struct JSContext* qjsGetContext(QuickJSRuntime* qrt) {
    if (!qrt) qrt = qjsGetDefaultRuntime();
    return qrt ? qrt->ctx : NULL;
}

// -----------------------------------------------------------------------------
// Error Formatting
// -----------------------------------------------------------------------------

void qjsFormatError(JSContext* ctx, JSValue exception, char* buf, size_t buflen) {
    if (!ctx || !buf || buflen == 0) return;

    JSValue msg = JS_GetPropertyStr(ctx, exception, "message");
    const char* msgStr = JS_ToCString(ctx, msg);
    JSValue name = JS_GetPropertyStr(ctx, exception, "name");
    const char* nameStr = JS_ToCString(ctx, name);
    JSValue stack = JS_GetPropertyStr(ctx, exception, "stack");
    const char* stackStr = JS_ToCString(ctx, stack);

    if (nameStr && msgStr) {
        if (stackStr && strlen(stackStr) > 0) {
            snprintf(buf, buflen, "%s: %s\n%s", nameStr, msgStr, stackStr);
        } else {
            snprintf(buf, buflen, "%s: %s", nameStr, msgStr);
        }
    } else {
        const char* raw = JS_ToCString(ctx, exception);
        snprintf(buf, buflen, "%s", raw ? raw : "<unknown JS error>");
        if (raw) JS_FreeCString(ctx, raw);
    }

    if (msgStr) JS_FreeCString(ctx, msgStr);
    if (nameStr) JS_FreeCString(ctx, nameStr);
    if (stackStr) JS_FreeCString(ctx, stackStr);
    JS_FreeValue(ctx, msg);
    JS_FreeValue(ctx, name);
    JS_FreeValue(ctx, stack);
}

// -----------------------------------------------------------------------------
// Two-Way Value Conversion: JSValue ↔ Rudy Value
// -----------------------------------------------------------------------------

Value qjsValueToRudy(JSContext* ctx, JSValue val) {
    if (JS_IsNull(val) || JS_IsUndefined(val)) {
        return NONE_VAL;
    }
    if (JS_IsBool(val)) {
        return BOOL_VAL(JS_VALUE_GET_BOOL(val));
    }
    if (JS_IsNumber(val)) {
        double d = 0.0;
        JS_ToFloat64(ctx, &d, val);
        if (d == (double)(int64_t)d && d >= -9007199254740992.0 && d <= 9007199254740992.0) {
            return INT_VAL((int64_t)d);
        }
        return FLOAT_VAL(d);
    }
    if (JS_IsString(val)) {
        const char* str = JS_ToCString(ctx, val);
        if (!str) return NONE_VAL;
        Value result = OBJ_VAL(copyString(str, (int)strlen(str)));
        JS_FreeCString(ctx, str);
        return result;
    }
    if (JS_IsArray(val)) {
        JSValue lenVal = JS_GetPropertyStr(ctx, val, "length");
        int64_t len = 0;
        JS_ToInt64(ctx, &len, lenVal);
        JS_FreeValue(ctx, lenVal);

        ObjList* list = newList();
        push(OBJ_VAL(list));
        for (int64_t i = 0; i < len; i++) {
            JSValue elem = JS_GetPropertyUint32(ctx, val, (uint32_t)i);
            Value rudyElem = qjsValueToRudy(ctx, elem);
            JS_FreeValue(ctx, elem);
            listAppend(list, rudyElem);
        }
        pop();
        return OBJ_VAL(list);
    }
    if (JS_IsFunction(ctx, val)) {
        JSValue nameVal = JS_GetPropertyStr(ctx, val, "name");
        const char* fnName = JS_ToCString(ctx, nameVal);
        char buf[256];
        snprintf(buf, sizeof(buf), "[Function: %s]", (fnName && fnName[0]) ? fnName : "anonymous");
        if (fnName) JS_FreeCString(ctx, fnName);
        JS_FreeValue(ctx, nameVal);
        return OBJ_VAL(copyString(buf, (int)strlen(buf)));
    }
    if (JS_IsObject(val)) {
        ObjDict* dict = newDict();
        push(OBJ_VAL(dict));
        JSPropertyEnum* props = NULL;
        uint32_t propCount = 0;
        JS_GetOwnPropertyNames(ctx, &props, &propCount, val, JS_GPN_STRING_MASK | JS_GPN_ENUM_ONLY);
        for (uint32_t i = 0; i < propCount; i++) {
            JSValue propName = JS_AtomToString(ctx, props[i].atom);
            JSValue propVal = JS_GetProperty(ctx, val, props[i].atom);
            const char* name = JS_ToCString(ctx, propName);
            if (name) {
                Value rudyVal = qjsValueToRudy(ctx, propVal);
                dictSetByCString(dict, name, rudyVal);
            }
            if (name) JS_FreeCString(ctx, name);
            JS_FreeValue(ctx, propName);
            JS_FreeValue(ctx, propVal);
            JS_FreeAtom(ctx, props[i].atom);
        }
        if (props) js_free(ctx, props);
        pop();
        return OBJ_VAL(dict);
    }
    return NONE_VAL;
}

typedef struct {
    Value rudyVal;
} RudyCallbackOpaque;

static void jsRudyCallbackFinalize(void* opaque) {
    if (opaque) free(opaque);
}

static JSValue jsRudyCallback(JSContext* ctx, JSValueConst this_val, int argc, JSValueConst* argv, int magic, void* opaque) {
    (void)this_val;
    (void)magic;
    if (!opaque) return JS_UNDEFINED;
    RudyCallbackOpaque* box = (RudyCallbackOpaque*)opaque;
    Value callee = box->rudyVal;

    Value* rudyArgs = NULL;
    if (argc > 0) {
        rudyArgs = (Value*)malloc(sizeof(Value) * argc);
        for (int i = 0; i < argc; i++) {
            rudyArgs[i] = qjsValueToRudy(ctx, argv[i]);
        }
    }

    Value result = vmInvokeCallable(callee, argc, rudyArgs);

    if (rudyArgs) free(rudyArgs);

    return rudyValueToQjs(ctx, result);
}

JSValue rudyValueToQjs(JSContext* ctx, Value val) {
    if (IS_NONE(val)) return JS_NULL;
    if (IS_BOOL(val)) return JS_NewBool(ctx, AS_BOOL(val));
    if (IS_INT(val)) return JS_NewInt64(ctx, AS_INT(val));
    if (IS_FLOAT(val)) return JS_NewFloat64(ctx, AS_FLOAT(val));
    if (IS_OBJ(val)) {
        switch (AS_OBJ(val)->type) {
            case OBJ_STRING: {
                ObjString* s = AS_STRING(val);
                return JS_NewStringLen(ctx, objStringChars(s), s->length);
            }
            case OBJ_LIST: {
                ObjList* list = AS_LIST(val);
                JSValue arr = JS_NewArray(ctx);
                for (int i = 0; i < list->items.count; i++) {
                    JSValue elem = rudyValueToQjs(ctx, list->items.values[i]);
                    JS_SetPropertyUint32(ctx, arr, (uint32_t)i, elem);
                }
                return arr;
            }
            case OBJ_DICT: {
                ObjDict* dict = AS_DICT(val);
                JSValue obj = JS_NewObject(ctx);
                for (int i = 0; i < dict->capacity; i++) {
                    if (dict->entries[i].isOccupied && !dict->entries[i].isTombstone) {
                        Value key = dict->entries[i].key;
                        Value v = dict->entries[i].value;
                        if (IS_STRING(key)) {
                            ObjString* ks = AS_STRING(key);
                            JSValue jsVal = rudyValueToQjs(ctx, v);
                            JS_SetPropertyStr(ctx, obj, objStringChars(ks), jsVal);
                        }
                    }
                }
                return obj;
            }
            case OBJ_CLOSURE:
            case OBJ_FUNCTION:
            case OBJ_NATIVE:
            case OBJ_BOUND_METHOD: {
                RudyCallbackOpaque* box = (RudyCallbackOpaque*)malloc(sizeof(RudyCallbackOpaque));
                if (!box) return JS_NULL;
                box->rudyVal = val;
                const char* fnName = "rudyCallback";
                if (IS_CLOSURE(val) && AS_CLOSURE(val)->function->name) {
                    fnName = objStringChars(AS_CLOSURE(val)->function->name);
                } else if (IS_FUNCTION(val) && AS_FUNCTION(val)->name) {
                    fnName = objStringChars(AS_FUNCTION(val)->name);
                }
                return JS_NewCClosure(ctx, jsRudyCallback, fnName, jsRudyCallbackFinalize, 0, 0, box);
            }
            default:
                return JS_NULL;
        }
    }
    return JS_NULL;
}

// -----------------------------------------------------------------------------
// Node.js CommonJS require() & Environment
// -----------------------------------------------------------------------------

JSValue jsNodeRequire(JSContext* ctx, JSValueConst this_val, int argc, JSValueConst* argv) {
    (void)this_val;
    if (argc < 1) {
        return JS_ThrowTypeError(ctx, "require() takes at least 1 argument");
    }
    const char* moduleName = JS_ToCString(ctx, argv[0]);
    if (!moduleName) {
        return JS_ThrowTypeError(ctx, "require() argument must be a string");
    }

    // 1. Built-in module or node:* module
    const char* rawName = moduleName;
    if (strncmp(rawName, "node:", 5) == 0) rawName += 5;

    JSValue globalObj = JS_GetGlobalObject(ctx);
    JSValue builtinsObj = JS_GetPropertyStr(ctx, globalObj, "__node_builtins__");
    if (JS_IsObject(builtinsObj)) {
        JSValue match = JS_GetPropertyStr(ctx, builtinsObj, rawName);
        if (!JS_IsUndefined(match) && !JS_IsNull(match)) {
            JS_FreeValue(ctx, builtinsObj);
            JS_FreeValue(ctx, globalObj);
            JS_FreeCString(ctx, moduleName);
            return match;
        }
        JS_FreeValue(ctx, match);
    }
    JS_FreeValue(ctx, builtinsObj);
    JS_FreeValue(ctx, globalObj);

    if (nodeIsBuiltinModule(moduleName) || strncmp(moduleName, "node:", 5) == 0 ||
        strcmp(moduleName, "react") == 0 || strcmp(moduleName, "react-native") == 0 ||
        strcmp(moduleName, "reactnative") == 0 || strcmp(moduleName, "express") == 0) {
        Value modVal = nodeRequire(moduleName);
        JS_FreeCString(ctx, moduleName);
        return rudyValueToQjs(ctx, modVal);
    }

    // 2. Relative or absolute file path module
    const char* path = moduleName;
    FILE* f = fopen(path, "rb");
    if (!f) {
        // Try appending .js
        char pathBuf[1024];
        snprintf(pathBuf, sizeof(pathBuf), "%s.js", path);
        f = fopen(pathBuf, "rb");
        if (!f) {
            // Try path/index.js
            snprintf(pathBuf, sizeof(pathBuf), "%s/index.js", path);
            f = fopen(pathBuf, "rb");
        }
        if (f) path = pathBuf;
    }

    if (!f) {
        JSValue err = JS_ThrowReferenceError(ctx, "Cannot find module '%s'", moduleName);
        JS_FreeCString(ctx, moduleName);
        return err;
    }

    fseek(f, 0L, SEEK_END);
    long sizeSigned = ftell(f);
    rewind(f);
    if (sizeSigned < 0 || sizeSigned > 64 * 1024 * 1024) {
        fclose(f);
        JS_FreeCString(ctx, moduleName);
        return JS_ThrowRangeError(ctx, "Module file too large");
    }
    size_t size = (size_t)sizeSigned;
    char* src = (char*)malloc(size + 1);
    if (!src) {
        fclose(f);
        JS_FreeCString(ctx, moduleName);
        return JS_ThrowOutOfMemory(ctx);
    }
    size_t got = fread(src, 1, size, f);
    src[got] = '\0';
    fclose(f);

    // Wrap in CommonJS module function wrapper:
    // (function(exports, require, module, __filename, __dirname) { <src>\n})
    const char* wrapperPrefix = "(function(exports, require, module, __filename, __dirname) {\n";
    const char* wrapperSuffix = "\n})";
    size_t wrappedLen = strlen(wrapperPrefix) + got + strlen(wrapperSuffix) + 1;
    char* wrappedSrc = (char*)malloc(wrappedLen);
    if (!wrappedSrc) {
        free(src);
        JS_FreeCString(ctx, moduleName);
        return JS_ThrowOutOfMemory(ctx);
    }
    snprintf(wrappedSrc, wrappedLen, "%s%s%s", wrapperPrefix, src, wrapperSuffix);
    free(src);

    JSValue modFunc = JS_Eval(ctx, wrappedSrc, strlen(wrappedSrc), path, JS_EVAL_TYPE_GLOBAL);
    free(wrappedSrc);

    if (JS_IsException(modFunc)) {
        JS_FreeCString(ctx, moduleName);
        return modFunc;
    }

    JSValue moduleObj = JS_NewObject(ctx);
    JSValue exportsObj = JS_NewObject(ctx);
    JS_SetPropertyStr(ctx, moduleObj, "exports", JS_DupValue(ctx, exportsObj));
    JS_SetPropertyStr(ctx, moduleObj, "id", JS_NewString(ctx, path));

    JSValue args[5];
    args[0] = exportsObj;
    args[1] = JS_NewCFunction(ctx, jsNodeRequire, "require", 1);
    args[2] = moduleObj;
    args[3] = JS_NewString(ctx, path);
    args[4] = JS_NewString(ctx, ".");

    JSValue res = JS_Call(ctx, modFunc, JS_UNDEFINED, 5, args);
    JS_FreeValue(ctx, modFunc);
    JS_FreeValue(ctx, args[1]);
    JS_FreeValue(ctx, args[3]);
    JS_FreeValue(ctx, args[4]);

    if (JS_IsException(res)) {
        JS_FreeValue(ctx, moduleObj);
        JS_FreeValue(ctx, exportsObj);
        JS_FreeCString(ctx, moduleName);
        return res;
    }
    JS_FreeValue(ctx, res);

    JSValue finalExports = JS_GetPropertyStr(ctx, moduleObj, "exports");
    JS_FreeValue(ctx, moduleObj);
    JS_FreeValue(ctx, exportsObj);
    JS_FreeCString(ctx, moduleName);
    return finalExports;
}

