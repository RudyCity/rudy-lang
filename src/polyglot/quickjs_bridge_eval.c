#include "rudy/polyglot/quickjs_internal.h"
#include "quickjs-libc.h"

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
        return qjsCallFunction(qrt, objStringChars(AS_STRING(funcVal)), argc, args);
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


