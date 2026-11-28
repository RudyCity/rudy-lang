// =============================================================================
// v8_engine.c — Backwards-compatible shim around QuickJS
// =============================================================================
// The v8.* Rudy module now delegates to QuickJS (vendored in
// third_party/quickjs/). Function signatures in v8_engine.h are preserved
// so existing Rudy code (js.*, v8.*, examples/*.js) keeps working.
// =============================================================================

#include "rudy/polyglot/v8_engine.h"
#include "rudy/polyglot/quickjs_bridge.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Process-wide default runtime. One QuickJSRuntime per Rudy VM.
// Lazy-initialized on first call to v8GetDefaultEngine() / v8Eval().
static QuickJSRuntime* g_qjs = NULL;

/* T3 fix: this shim used to create its own runtime while the quickjs module's
 * set_global/get_global/run_event_loop helpers operated on
 * qjsGetDefaultRuntime(). Two live runtimes meant set_global() silently wrote
 * into a context that eval() never consults (ReferenceError on read) and the
 * process paid for two QuickJS heaps. Share the one default runtime. */
static QuickJSRuntime* getOrCreateQjs(void) {
    if (!g_qjs) g_qjs = qjsGetDefaultRuntime();
    return g_qjs;
}

// V8Engine — opaque wrapper around QuickJSRuntime so the public API stays
// the same. Most callers use v8GetDefaultEngine() and don't touch this directly.
struct V8Engine {
    QuickJSRuntime* qrt;
    bool ownsRuntime;
};

V8Engine* v8EngineNew(void) {
    V8Engine* eng = (V8Engine*)calloc(1, sizeof(V8Engine));
    if (!eng) return NULL;
    eng->qrt = qjsRuntimeNew();
    eng->ownsRuntime = true;
    return eng;
}

void v8EngineFree(V8Engine* eng) {
    if (!eng) return;
    if (eng->ownsRuntime && eng->qrt) qjsRuntimeFree(eng->qrt);
    free(eng);
}

V8Engine* v8GetDefaultEngine(void) {
    static V8Engine defaultEng = {0};
    if (!defaultEng.qrt) {
        defaultEng.qrt = getOrCreateQjs();
        defaultEng.ownsRuntime = false;
    }
    return &defaultEng;
}

void v8EngineReset(void) {
    if (g_qjs) qjsReset(g_qjs);
}

const char* v8GetVersion(void) {
    return qjsGetVersion();
}

Value v8Eval(V8Engine* eng, const char* source, const char* filename) {
    if (!eng) eng = v8GetDefaultEngine();
    if (!eng || !eng->qrt) return NONE_VAL;
    return qjsEval(eng->qrt, source, filename);
}

bool v8ValidateSyntax(V8Engine* eng, const char* source) {
    if (!eng) eng = v8GetDefaultEngine();
    if (!eng || !eng->qrt || !source) return false;
    return qjsValidateSyntax(eng->qrt, source);
}

const char* v8GetLastError(V8Engine* eng) {
    if (!eng) eng = v8GetDefaultEngine();
    if (!eng || !eng->qrt) return "engine not initialized";
    return qjsGetLastError(eng->qrt);
}

// File-based execution
int v8RunFile(V8Engine* eng, const char* filePath) {
    if (!eng) eng = v8GetDefaultEngine();
    if (!eng || !eng->qrt || !filePath) return 1;
    Value result = qjsEvalFile(eng->qrt, filePath);
    return IS_NONE(result) ? 1 : 0;
}

int v8RunSource(V8Engine* eng, const char* source) {
    if (!eng) eng = v8GetDefaultEngine();
    if (!eng || !eng->qrt || !source) return 1;
    Value result = qjsEval(eng->qrt, source, "<source>");
    return IS_NONE(result) ? 1 : 0;
}

int v8RunFileAndExit(V8Engine* eng, const char* filePath) {
    return v8RunFile(eng, filePath);
}

int v8RunInspect(V8Engine* eng, const char* filePath) {
    (void)eng; (void)filePath;
    fprintf(stderr, "Inspector not yet implemented for QuickJS backend.\n");
    return 1;
}

int v8RunEval(V8Engine* eng, const char* code) {
    return v8RunSource(eng, code);
}

// Function call dispatch via QuickJS
Value v8CallFunction(V8Engine* eng, const char* funcName, int argc, Value* args) {
    if (!eng) eng = v8GetDefaultEngine();
    if (!eng || !eng->qrt) return NONE_VAL;
    return qjsCallFunction(eng->qrt, funcName, argc, args);
}

Value v8CallValue(V8Engine* eng, Value func, int argc, Value* args) {
    if (!eng) eng = v8GetDefaultEngine();
    if (!eng || !eng->qrt) return NONE_VAL;
    return qjsCallValue(eng->qrt, func, argc, args);
}

void v8RegisterGlobal(V8Engine* eng, const char* name, Value value) {
    if (!eng) eng = v8GetDefaultEngine();
    if (!eng || !eng->qrt) return;
    qjsSetGlobal(eng->qrt, name, value);
}

Value v8RequireModule(V8Engine* eng, const char* module_path) {
    if (!eng) eng = v8GetDefaultEngine();
    if (!eng || !eng->qrt) return NONE_VAL;
    return qjsRequireModule(eng->qrt, module_path);
}

int v8SaveSnapshot(V8Engine* eng, const char* path) {
    (void)eng; (void)path;
    return -1;
}

V8Engine* v8EngineNewWithSnapshot(V8Engine* eng, const char* snapshot_path) {
    (void)eng; (void)snapshot_path;
    return NULL;
}
