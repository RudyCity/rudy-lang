// =============================================================================
// quickjs_bridge.c — QuickJS-NG ↔ Rudy value bridge & runtime implementation
// =============================================================================
// Embeds QuickJS-NG (modern ECMAScript engine) into RudyLang. Features:
//
//   * Lifecycle & default runtime management with automatic ES intrinsics.
//   * Deep two-way value bridge: Primitives, Strings, Lists/Arrays, Dicts/Objects.
//   * Function invocation: Call JS functions by dot-path (e.g. Math.max) or expr.
//   * Rudy functions & native functions callable from JavaScript.
//   * Node.js compatibility globals: process, console, Buffer, require().
//   * CommonJS module loading for built-in and user modules.
//   * Comprehensive exception handling with JavaScript stack traces.
// =============================================================================

#include "rudy/quickjs_bridge.h"
#include "rudy/node_compat.h"
#include "rudy/compiler.h"
#include "rudy/memory.h"
#include "rudy/object.h"
#include "rudy/value.h"
#include "rudy/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <stdbool.h>
#include <stdint.h>
#include <math.h>

#include "quickjs.h"
#include "quickjs-libc.h"

struct QuickJSRuntime {
    JSRuntime* rt;
    JSContext* ctx;
    char lastError[2048];
    bool initialized;
    bool nodeEnvBootstrapped;
};

// Process-wide default runtime instance.
static QuickJSRuntime* g_defaultRuntime = NULL;

// Forward declarations
static Value qjsValueToRudy(JSContext* ctx, JSValue val);
static JSValue rudyValueToQjs(JSContext* ctx, Value val);
static void qjsFormatError(JSContext* ctx, JSValue exception, char* buf, size_t buflen);
static void initContextIntrinsics(JSContext* ctx);

// -----------------------------------------------------------------------------
// Lifecycle
// -----------------------------------------------------------------------------

static void initContextIntrinsics(JSContext* ctx) {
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

QuickJSRuntime* qjsGetDefaultRuntime(void) {
    if (!g_defaultRuntime) {
        g_defaultRuntime = qjsRuntimeNew();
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

static void qjsFormatError(JSContext* ctx, JSValue exception, char* buf, size_t buflen) {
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

static Value qjsValueToRudy(JSContext* ctx, JSValue val) {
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
                dictSet(dict, OBJ_VAL(copyString(name, (int)strlen(name))), rudyVal);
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

static JSValue rudyValueToQjs(JSContext* ctx, Value val) {
    if (IS_NONE(val)) return JS_NULL;
    if (IS_BOOL(val)) return JS_NewBool(ctx, AS_BOOL(val));
    if (IS_INT(val)) return JS_NewInt64(ctx, AS_INT(val));
    if (IS_FLOAT(val)) return JS_NewFloat64(ctx, AS_FLOAT(val));
    if (IS_OBJ(val)) {
        switch (AS_OBJ(val)->type) {
            case OBJ_STRING: {
                ObjString* s = AS_STRING(val);
                return JS_NewStringLen(ctx, s->chars, s->length);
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
                            JS_SetPropertyStr(ctx, obj, ks->chars, jsVal);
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
                    fnName = AS_CLOSURE(val)->function->name->chars;
                } else if (IS_FUNCTION(val) && AS_FUNCTION(val)->name) {
                    fnName = AS_FUNCTION(val)->name->chars;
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

static JSValue jsNodeRequire(JSContext* ctx, JSValueConst this_val, int argc, JSValueConst* argv) {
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

void qjsBootstrapNodeEnv(QuickJSRuntime* qrt) {
    if (!qrt || !qrt->ctx || qrt->nodeEnvBootstrapped) return;

    JSContext* ctx = qrt->ctx;
    JSValue globalObj = JS_GetGlobalObject(ctx);

    // 1. require() function
    JSValue requireFn = JS_NewCFunction(ctx, jsNodeRequire, "require", 1);
    JS_SetPropertyStr(ctx, globalObj, "require", requireFn);

    // 2. process object
    Value processMod = nodeCreateProcessModule();
    JSValue processObj = rudyValueToQjs(ctx, processMod);
    JS_SetPropertyStr(ctx, globalObj, "process", processObj);

    // 3. Buffer object & methods
    Value bufferMod = nodeCreateBufferModule();
    JSValue bufferObj = rudyValueToQjs(ctx, bufferMod);
    JS_SetPropertyStr(ctx, globalObj, "Buffer", bufferObj);

    // 4. Enhanced console and Node.js built-in polyfills
    const char* nodePolyfill =
        "(function() {\n"
        "    if (typeof globalThis.console === 'undefined') { globalThis.console = {}; }\n"
        "    if (!globalThis.console.dir) { globalThis.console.dir = function(x) { console.log(JSON.stringify(x, null, 2)); }; }\n"
        "    if (!globalThis.console.time) { globalThis._times = {}; globalThis.console.time = function(l) { globalThis._times[l] = Date.now(); }; }\n"
        "    if (!globalThis.console.timeEnd) { globalThis.console.timeEnd = function(l) { var d = Date.now() - (globalThis._times[l] || Date.now()); console.log(l + ': ' + d + 'ms'); }; }\n"
        "    const isWin = typeof process !== 'undefined' && process.platform === 'win32';\n"
        "    const sep = isWin ? '\\\\' : '/';\n"
        "    const path = {\n"
        "        sep: sep,\n"
        "        delimiter: isWin ? ';' : ':',\n"
        "        join: function(...parts) {\n"
        "            return parts.filter(Boolean).join(sep).replace(/[\\\\\\/]+/g, sep);\n"
        "        },\n"
        "        resolve: function(...parts) { return path.join(...parts); },\n"
        "        dirname: function(p) {\n"
        "            if (!p) return '.';\n"
        "            const idx = Math.max(p.lastIndexOf('/'), p.lastIndexOf('\\\\'));\n"
        "            return idx > 0 ? p.slice(0, idx) : (idx === 0 ? p[0] : '.');\n"
        "        },\n"
        "        basename: function(p, ext) {\n"
        "            if (!p) return '';\n"
        "            const idx = Math.max(p.lastIndexOf('/'), p.lastIndexOf('\\\\'));\n"
        "            let b = idx >= 0 ? p.slice(idx + 1) : p;\n"
        "            if (ext && b.endsWith(ext)) b = b.slice(0, -ext.length);\n"
        "            return b;\n"
        "        },\n"
        "        extname: function(p) {\n"
        "            if (!p) return '';\n"
        "            const b = path.basename(p);\n"
        "            const idx = b.lastIndexOf('.');\n"
        "            return idx > 0 ? b.slice(idx) : '';\n"
        "        },\n"
        "        isAbsolute: function(p) {\n"
        "            if (!p) return false;\n"
        "            if (isWin) return /^[a-zA-Z]:[\\\\\\/]/.test(p) || p.startsWith('\\\\\\\\');\n"
        "            return p.startsWith('/');\n"
        "        }\n"
        "    };\n"
        "    class EventEmitter {\n"
        "        constructor() { this._events = {}; }\n"
        "        on(event, listener) {\n"
        "            if (!this._events[event]) this._events[event] = [];\n"
        "            this._events[event].push(listener);\n"
        "            return this;\n"
        "        }\n"
        "        once(event, listener) {\n"
        "            const g = (...args) => { this.removeListener(event, g); listener.apply(this, args); };\n"
        "            return this.on(event, g);\n"
        "        }\n"
        "        emit(event, ...args) {\n"
        "            if (!this._events[event]) return false;\n"
        "            for (const fn of [...this._events[event]]) { fn.apply(this, args); }\n"
        "            return true;\n"
        "        }\n"
        "        removeListener(event, listener) {\n"
        "            if (!this._events[event]) return this;\n"
        "            this._events[event] = this._events[event].filter(l => l !== listener);\n"
        "            return this;\n"
        "        }\n"
        "        removeAllListeners(event) {\n"
        "            if (event) delete this._events[event]; else this._events = {};\n"
        "            return this;\n"
        "        }\n"
        "        listenerCount(event) { return (this._events[event] || []).length; }\n"
        "    }\n"
        "    const crypto = {\n"
        "        randomUUID: function() {\n"
        "            return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, function(c) {\n"
        "                const r = Math.random() * 16 | 0;\n"
        "                const v = c === 'x' ? r : (r & 0x3 | 0x8);\n"
        "                return v.toString(16);\n"
        "            });\n"
        "        },\n"
        "        randomBytes: function(size) {\n"
        "            const buf = new Uint8Array(size);\n"
        "            for (let i = 0; i < size; i++) buf[i] = Math.floor(Math.random() * 256);\n"
        "            return buf;\n"
        "        },\n"
        "        randomInt: function(min, max) {\n"
        "            if (max === undefined) { max = min; min = 0; }\n"
        "            return Math.floor(Math.random() * (max - min)) + min;\n"
        "        }\n"
        "    };\n"
        "    const querystring = {\n"
        "        parse: function(qs) {\n"
        "            const out = {};\n"
        "            if (!qs) return out;\n"
        "            qs = qs.replace(/^\\?/, '');\n"
        "            for (const pair of qs.split('&')) {\n"
        "                if (!pair) continue;\n"
        "                const [k, v] = pair.split('=');\n"
        "                out[decodeURIComponent(k)] = v !== undefined ? decodeURIComponent(v) : '';\n"
        "            }\n"
        "            return out;\n"
        "        },\n"
        "        stringify: function(obj) {\n"
        "            if (!obj) return '';\n"
        "            return Object.entries(obj)\n"
        "                .map(([k, v]) => encodeURIComponent(k) + '=' + encodeURIComponent(v))\n"
        "                .join('&');\n"
        "        },\n"
        "        escape: encodeURIComponent,\n"
        "        unescape: decodeURIComponent\n"
        "    };\n"
        "    const assert = function(val, msg) { if (!val) throw new Error(msg || 'Assertion failed'); };\n"
        "    assert.ok = assert;\n"
        "    assert.strictEqual = function(a, b, msg) { if (a !== b) throw new Error(msg || `Expected ${a} === ${b}`); };\n"
        "    assert.deepStrictEqual = function(a, b, msg) { if (JSON.stringify(a) !== JSON.stringify(b)) throw new Error(msg || 'Deep equality failed'); };\n"
        "    assert.throws = function(fn) { let th = false; try { fn(); } catch(e) { th = true; } if (!th) throw new Error('Expected throw'); };\n"
        "    globalThis.__node_builtins__ = {\n"
        "        path: path,\n"
        "        events: { EventEmitter: EventEmitter },\n"
        "        crypto: crypto,\n"
        "        querystring: querystring,\n"
        "        assert: assert\n"
        "    };\n"
        "})();\n";
    JSValue polyRes = JS_Eval(ctx, nodePolyfill, strlen(nodePolyfill), "<bootstrap>", JS_EVAL_TYPE_GLOBAL);
    JS_FreeValue(ctx, polyRes);

    // 5. globalThis.rudy object for symmetric JS -> Rudy execution
    JSValue rudyObj = JS_NewObject(ctx);
    JS_SetPropertyStr(ctx, rudyObj, "version", JS_NewString(ctx, RUDY_VERSION));
    JS_SetPropertyStr(ctx, globalObj, "rudy", rudyObj);

    JS_FreeValue(ctx, globalObj);
    qrt->nodeEnvBootstrapped = true;
}

void qjsInstallCommonJSLoader(QuickJSRuntime* qrt) {
    qjsBootstrapNodeEnv(qrt);
}

// -----------------------------------------------------------------------------
// Evaluation & Syntax Validation
// -----------------------------------------------------------------------------

Value qjsEval(QuickJSRuntime* qrt, const char* source, const char* filename) {
    if (!qrt) qrt = qjsGetDefaultRuntime();
    if (!qrt || !qrt->ctx) {
        runtimeError("QuickJS runtime not initialized");
        return NONE_VAL;
    }
    if (!source) return NONE_VAL;

    qrt->lastError[0] = '\0';
    JSValue val = JS_Eval(qrt->ctx, source, strlen(source),
                          filename ? filename : "<eval>",
                          JS_EVAL_TYPE_GLOBAL);

    // If evaluation failed and source is an object literal '{...}', retry wrapped in '({...})'
    if (JS_IsException(val)) {
        const char* p = source;
        while (*p && isspace((unsigned char)*p)) p++;
        if (*p == '{') {
            JSValue ignoredEx = JS_GetException(qrt->ctx);
            JS_FreeValue(qrt->ctx, ignoredEx);
            size_t len = strlen(source);
            char* wrapped = (char*)malloc(len + 3);
            if (wrapped) {
                snprintf(wrapped, len + 3, "(%s)", source);
                val = JS_Eval(qrt->ctx, wrapped, strlen(wrapped),
                              filename ? filename : "<eval>",
                              JS_EVAL_TYPE_GLOBAL);
                free(wrapped);
            }
        }
    }

    if (JS_IsException(val)) {
        JSValue exception = JS_GetException(qrt->ctx);
        qjsFormatError(qrt->ctx, exception, qrt->lastError, sizeof(qrt->lastError));
        JS_FreeValue(qrt->ctx, exception);
        runtimeError("JavaScript error: %s", qrt->lastError);
        return NONE_VAL;
    }

    Value result = qjsValueToRudy(qrt->ctx, val);
    JS_FreeValue(qrt->ctx, val);
    return result;
}

bool qjsValidateSyntax(QuickJSRuntime* qrt, const char* source) {
    if (!qrt) qrt = qjsGetDefaultRuntime();
    if (!qrt || !qrt->ctx || !source) return false;

    JSValue val = JS_Eval(qrt->ctx, source, strlen(source),
                          "<validate>",
                          JS_EVAL_TYPE_GLOBAL | JS_EVAL_FLAG_COMPILE_ONLY);
    if (JS_IsException(val)) {
        const char* p = source;
        while (*p && isspace((unsigned char)*p)) p++;
        if (*p == '{') {
            JSValue ignoredEx = JS_GetException(qrt->ctx);
            JS_FreeValue(qrt->ctx, ignoredEx);
            size_t len = strlen(source);
            char* wrapped = (char*)malloc(len + 3);
            if (wrapped) {
                snprintf(wrapped, len + 3, "(%s)", source);
                JSValue val2 = JS_Eval(qrt->ctx, wrapped, strlen(wrapped),
                                       "<validate>",
                                       JS_EVAL_TYPE_GLOBAL | JS_EVAL_FLAG_COMPILE_ONLY);
                free(wrapped);
                if (!JS_IsException(val2)) {
                    JS_FreeValue(qrt->ctx, val2);
                    JS_FreeValue(qrt->ctx, val);
                    return true;
                }
                JS_FreeValue(qrt->ctx, val2);
            }
        }
        JSValue exception = JS_GetException(qrt->ctx);
        qjsFormatError(qrt->ctx, exception, qrt->lastError, sizeof(qrt->lastError));
        JS_FreeValue(qrt->ctx, exception);
        JS_FreeValue(qrt->ctx, val);
        return false;
    }
    JS_FreeValue(qrt->ctx, val);
    return true;
}

// -----------------------------------------------------------------------------
// Function Invocation
// -----------------------------------------------------------------------------

Value qjsCallFunction(QuickJSRuntime* qrt, const char* name, int argc, Value* args) {
    if (!qrt) qrt = qjsGetDefaultRuntime();
    if (!qrt || !qrt->ctx || !name) return NONE_VAL;

    JSContext* ctx = qrt->ctx;
    JSValue globalObj = JS_GetGlobalObject(ctx);
    JSValue funcObj = JS_UNDEFINED;
    JSValue thisObj = JS_UNDEFINED;

    // Support dot notation like "Math.max", "console.log"
    if (strchr(name, '.')) {
        char nameCopy[512];
        strncpy(nameCopy, name, sizeof(nameCopy) - 1);
        nameCopy[sizeof(nameCopy) - 1] = '\0';

        char* token = strtok(nameCopy, ".");
        JSValue curr = JS_DupValue(ctx, globalObj);
        JSValue parent = JS_UNDEFINED;

        while (token && !JS_IsUndefined(curr) && !JS_IsNull(curr)) {
            if (!JS_IsUndefined(parent)) JS_FreeValue(ctx, parent);
            parent = curr;
            curr = JS_GetPropertyStr(ctx, parent, token);
            token = strtok(NULL, ".");
        }

        funcObj = curr;
        thisObj = parent;
    } else {
        funcObj = JS_GetPropertyStr(ctx, globalObj, name);
        thisObj = JS_UNDEFINED;
    }

    JS_FreeValue(ctx, globalObj);

    // If not found in global table, try evaluating as an expression that returns a function
    if (!JS_IsFunction(ctx, funcObj)) {
        JS_FreeValue(ctx, funcObj);
        if (!JS_IsUndefined(thisObj)) JS_FreeValue(ctx, thisObj);
        funcObj = JS_Eval(ctx, name, strlen(name), "<call>", JS_EVAL_TYPE_GLOBAL);
        thisObj = JS_UNDEFINED;
    }

    if (!JS_IsFunction(ctx, funcObj)) {
        JS_FreeValue(ctx, funcObj);
        if (!JS_IsUndefined(thisObj)) JS_FreeValue(ctx, thisObj);
        runtimeError("JavaScript symbol '%s' is not a callable function", name);
        return NONE_VAL;
    }

    // Convert arguments
    JSValue* jsArgs = NULL;
    if (argc > 0) {
        jsArgs = (JSValue*)malloc(sizeof(JSValue) * argc);
        for (int i = 0; i < argc; i++) {
            jsArgs[i] = rudyValueToQjs(ctx, args[i]);
        }
    }

    JSValue res = JS_Call(ctx, funcObj, thisObj, argc, jsArgs);

    if (jsArgs) {
        for (int i = 0; i < argc; i++) {
            JS_FreeValue(ctx, jsArgs[i]);
        }
        free(jsArgs);
    }
    JS_FreeValue(ctx, funcObj);
    if (!JS_IsUndefined(thisObj)) JS_FreeValue(ctx, thisObj);

    if (JS_IsException(res)) {
        JSValue exception = JS_GetException(ctx);
        qjsFormatError(ctx, exception, qrt->lastError, sizeof(qrt->lastError));
        JS_FreeValue(ctx, exception);
        runtimeError("JavaScript error: %s", qrt->lastError);
        return NONE_VAL;
    }

    Value result = qjsValueToRudy(ctx, res);
    JS_FreeValue(ctx, res);
    return result;
}

Value qjsCallValue(QuickJSRuntime* qrt, Value funcVal, int argc, Value* args) {
    if (IS_STRING(funcVal)) {
        return qjsCallFunction(qrt, AS_STRING(funcVal)->chars, argc, args);
    }
    return NONE_VAL;
}

Value qjsRequireModule(QuickJSRuntime* qrt, const char* module_path) {
    if (!qrt) qrt = qjsGetDefaultRuntime();
    if (!qrt || !qrt->ctx || !module_path) return NONE_VAL;

    JSValue pathVal = JS_NewString(qrt->ctx, module_path);
    JSValue res = jsNodeRequire(qrt->ctx, JS_UNDEFINED, 1, &pathVal);
    JS_FreeValue(qrt->ctx, pathVal);

    if (JS_IsException(res)) {
        JSValue ex = JS_GetException(qrt->ctx);
        qjsFormatError(qrt->ctx, ex, qrt->lastError, sizeof(qrt->lastError));
        JS_FreeValue(qrt->ctx, ex);
        runtimeError("JavaScript require error: %s", qrt->lastError);
        return NONE_VAL;
    }

    Value result = qjsValueToRudy(qrt->ctx, res);
    JS_FreeValue(qrt->ctx, res);
    return result;
}

// -----------------------------------------------------------------------------
// Global Variable Access
// -----------------------------------------------------------------------------

void qjsSetGlobal(QuickJSRuntime* qrt, const char* name, Value value) {
    if (!qrt) qrt = qjsGetDefaultRuntime();
    if (!qrt || !qrt->ctx || !name) return;
    JSValue jsVal = rudyValueToQjs(qrt->ctx, value);
    JSValue globalObj = JS_GetGlobalObject(qrt->ctx);
    JS_SetPropertyStr(qrt->ctx, globalObj, name, jsVal);
    JS_FreeValue(qrt->ctx, globalObj);
}

Value qjsGetGlobal(QuickJSRuntime* qrt, const char* name) {
    if (!qrt) qrt = qjsGetDefaultRuntime();
    if (!qrt || !qrt->ctx || !name) return NONE_VAL;
    JSValue globalObj = JS_GetGlobalObject(qrt->ctx);
    JSValue val = JS_GetPropertyStr(qrt->ctx, globalObj, name);
    JS_FreeValue(qrt->ctx, globalObj);
    Value result = qjsValueToRudy(qrt->ctx, val);
    JS_FreeValue(qrt->ctx, val);
    return result;
}

// -----------------------------------------------------------------------------
// File Execution
// -----------------------------------------------------------------------------

Value qjsEvalFile(QuickJSRuntime* qrt, const char* filePath) {
    if (!qrt) qrt = qjsGetDefaultRuntime();
    if (!qrt || !filePath) return NONE_VAL;

    FILE* f = fopen(filePath, "rb");
    if (!f) {
        snprintf(qrt->lastError, sizeof(qrt->lastError), "Cannot open file: %s", filePath);
        runtimeError("%s", qrt->lastError);
        return NONE_VAL;
    }
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    rewind(f);
    if (size < 0 || size > 64 * 1024 * 1024) {
        fclose(f);
        runtimeError("File too large or unreadable: %s", filePath);
        return NONE_VAL;
    }
    char* src = (char*)malloc((size_t)size + 1);
    if (!src) {
        fclose(f);
        runtimeError("Out of memory reading %s", filePath);
        return NONE_VAL;
    }
    size_t got = fread(src, 1, (size_t)size, f);
    src[got] = '\0';
    fclose(f);

    Value result = qjsEval(qrt, src, filePath);
    free(src);
    return result;
}

// -----------------------------------------------------------------------------
// Native JSON Operations
// -----------------------------------------------------------------------------

Value qjsStringify(QuickJSRuntime* qrt, Value value, int indent) {
    if (!qrt) qrt = qjsGetDefaultRuntime();
    if (!qrt || !qrt->ctx) return NONE_VAL;

    JSValue jsVal = rudyValueToQjs(qrt->ctx, value);
    JSValue replacer = JS_UNDEFINED;
    JSValue space = indent > 0 ? JS_NewInt32(qrt->ctx, indent) : JS_UNDEFINED;

    JSValue jsonStrVal = JS_JSONStringify(qrt->ctx, jsVal, replacer, space);
    JS_FreeValue(qrt->ctx, jsVal);
    if (indent > 0) JS_FreeValue(qrt->ctx, space);

    if (JS_IsException(jsonStrVal)) {
        JS_FreeValue(qrt->ctx, JS_GetException(qrt->ctx));
        return NONE_VAL;
    }

    const char* cstr = JS_ToCString(qrt->ctx, jsonStrVal);
    if (!cstr) {
        JS_FreeValue(qrt->ctx, jsonStrVal);
        return NONE_VAL;
    }
    Value result = OBJ_VAL(copyString(cstr, (int)strlen(cstr)));
    JS_FreeCString(qrt->ctx, cstr);
    JS_FreeValue(qrt->ctx, jsonStrVal);
    return result;
}

Value qjsParse(QuickJSRuntime* qrt, const char* jsonStr) {
    if (!qrt) qrt = qjsGetDefaultRuntime();
    if (!qrt || !qrt->ctx || !jsonStr) return NONE_VAL;

    JSValue parsed = JS_ParseJSON(qrt->ctx, jsonStr, strlen(jsonStr), "<json>");
    if (JS_IsException(parsed)) {
        JSValue ex = JS_GetException(qrt->ctx);
        qjsFormatError(qrt->ctx, ex, qrt->lastError, sizeof(qrt->lastError));
        JS_FreeValue(qrt->ctx, ex);
        runtimeError("JSON parse error: %s", qrt->lastError);
        return NONE_VAL;
    }

    Value result = qjsValueToRudy(qrt->ctx, parsed);
    JS_FreeValue(qrt->ctx, parsed);
    return result;
}

// -----------------------------------------------------------------------------
// Event Loop Job Execution
// -----------------------------------------------------------------------------

int qjsRunEventLoop(QuickJSRuntime* qrt) {
    if (!qrt) qrt = qjsGetDefaultRuntime();
    if (!qrt || !qrt->ctx) return 0;
    return js_std_loop_once(qrt->ctx);
}

// -----------------------------------------------------------------------------
// Promise & Async Coroutine Bridge
// -----------------------------------------------------------------------------

bool qjsIsPromise(QuickJSRuntime* qrt, Value value) {
    if (!qrt) qrt = qjsGetDefaultRuntime();
    if (!qrt || !qrt->ctx) return false;
    if (IS_DICT(value)) {
        ObjDict* dict = AS_DICT(value);
        Value thenVal;
        if (dictGet(dict, OBJ_VAL(copyString("then", 4)), &thenVal)) {
            return true;
        }
    }
    return false;
}

Value qjsAwaitPromise(QuickJSRuntime* qrt, Value value) {
    if (!qrt) qrt = qjsGetDefaultRuntime();
    if (!qrt || !qrt->ctx) return value;

    JSValue jsVal = rudyValueToQjs(qrt->ctx, value);
    if (!JS_IsObject(jsVal)) {
        JS_FreeValue(qrt->ctx, jsVal);
        return value;
    }

    JSValue globalObj = JS_GetGlobalObject(qrt->ctx);
    JS_SetPropertyStr(qrt->ctx, globalObj, "__promise_target", jsVal);

    const char* awaitCode =
        "(function() {\n"
        "    globalThis.__promise_resolved = false;\n"
        "    globalThis.__promise_rejected = false;\n"
        "    globalThis.__promise_val = undefined;\n"
        "    if (globalThis.__promise_target && typeof globalThis.__promise_target.then === 'function') {\n"
        "        globalThis.__promise_target.then(\n"
        "            function(res) { globalThis.__promise_val = res; globalThis.__promise_resolved = true; },\n"
        "            function(err) { globalThis.__promise_val = err; globalThis.__promise_rejected = true; }\n"
        "        );\n"
        "    } else {\n"
        "        globalThis.__promise_val = globalThis.__promise_target;\n"
        "        globalThis.__promise_resolved = true;\n"
        "    }\n"
        "})();\n";

    JSValue hookRes = JS_Eval(qrt->ctx, awaitCode, strlen(awaitCode), "<await>", JS_EVAL_TYPE_GLOBAL);
    JS_FreeValue(qrt->ctx, hookRes);

    for (int it = 0; it < 10000; it++) {
        JSValue resolvedVal = JS_GetPropertyStr(qrt->ctx, globalObj, "__promise_resolved");
        JSValue rejectedVal = JS_GetPropertyStr(qrt->ctx, globalObj, "__promise_rejected");
        bool resolved = JS_ToBool(qrt->ctx, resolvedVal);
        bool rejected = JS_ToBool(qrt->ctx, rejectedVal);
        JS_FreeValue(qrt->ctx, resolvedVal);
        JS_FreeValue(qrt->ctx, rejectedVal);

        if (resolved || rejected) {
            JSValue finalVal = JS_GetPropertyStr(qrt->ctx, globalObj, "__promise_val");
            Value result = qjsValueToRudy(qrt->ctx, finalVal);
            JS_FreeValue(qrt->ctx, finalVal);
            JS_FreeValue(qrt->ctx, globalObj);
            return result;
        }

        int pending = js_std_loop_once(qrt->ctx);
        if (pending <= 0) break;
    }

    JSValue fallbackVal = JS_GetPropertyStr(qrt->ctx, globalObj, "__promise_val");
    Value result = qjsValueToRudy(qrt->ctx, fallbackVal);
    JS_FreeValue(qrt->ctx, fallbackVal);
    JS_FreeValue(qrt->ctx, globalObj);
    return result;
}

Value qjsEvalAsync(QuickJSRuntime* qrt, const char* source, const char* filename) {
    if (!qrt) qrt = qjsGetDefaultRuntime();
    if (!qrt || !qrt->ctx || !source) return NONE_VAL;

    char asyncWrapper[8192];
    snprintf(asyncWrapper, sizeof(asyncWrapper),
        "globalThis.__async_resolved = false;\n"
        "globalThis.__async_rejected = false;\n"
        "globalThis.__async_result = undefined;\n"
        "(async () => {\n"
        "    try {\n"
        "        const res = await (%s);\n"
        "        globalThis.__async_result = res;\n"
        "        globalThis.__async_resolved = true;\n"
        "    } catch (err) {\n"
        "        globalThis.__async_result = err;\n"
        "        globalThis.__async_rejected = true;\n"
        "    }\n"
        "})();\n", source);

    JSValue evalRes = JS_Eval(qrt->ctx, asyncWrapper, strlen(asyncWrapper), filename ? filename : "<async>", JS_EVAL_TYPE_GLOBAL);
    JS_FreeValue(qrt->ctx, evalRes);

    JSValue globalObj = JS_GetGlobalObject(qrt->ctx);
    for (int it = 0; it < 10000; it++) {
        JSValue resolvedVal = JS_GetPropertyStr(qrt->ctx, globalObj, "__async_resolved");
        JSValue rejectedVal = JS_GetPropertyStr(qrt->ctx, globalObj, "__async_rejected");
        bool resolved = JS_ToBool(qrt->ctx, resolvedVal);
        bool rejected = JS_ToBool(qrt->ctx, rejectedVal);
        JS_FreeValue(qrt->ctx, resolvedVal);
        JS_FreeValue(qrt->ctx, rejectedVal);

        if (resolved || rejected) {
            JSValue finalVal = JS_GetPropertyStr(qrt->ctx, globalObj, "__async_result");
            Value result = qjsValueToRudy(qrt->ctx, finalVal);
            JS_FreeValue(qrt->ctx, finalVal);
            JS_FreeValue(qrt->ctx, globalObj);
            return result;
        }

        int pending = js_std_loop_once(qrt->ctx);
        if (pending <= 0) break;
    }

    JSValue fallbackVal = JS_GetPropertyStr(qrt->ctx, globalObj, "__async_result");
    Value result = qjsValueToRudy(qrt->ctx, fallbackVal);
    JS_FreeValue(qrt->ctx, fallbackVal);
    JS_FreeValue(qrt->ctx, globalObj);
    return result;
}


