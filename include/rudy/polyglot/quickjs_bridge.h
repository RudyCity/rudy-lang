#ifndef RUDY_QUICKJS_BRIDGE_H
#define RUDY_QUICKJS_BRIDGE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// QuickJS bridge — wraps QuickJS C API to fit Rudy's C11 object/value model.
// QuickJS source is vendored in third_party/quickjs/ and statically linked.
// =============================================================================

typedef struct QuickJSRuntime QuickJSRuntime;

// Per-instance method dispatch for the dict returned by quickjs.Runtime():
// eval, eval_file, set_global, get_global, call, stringify, close.
bool qjsRuntimeDispatchMethod(Value receiver, const char* methodName, int argCount,
                              Value* args, Value* outResult);

// Lifecycle
QuickJSRuntime* qjsRuntimeNew(void);
void qjsRuntimeFree(QuickJSRuntime* rt);
QuickJSRuntime* qjsGetDefaultRuntime(void);
void qjsReset(QuickJSRuntime* rt);
void qjsSetMemoryLimit(QuickJSRuntime* rt, size_t limit);

// Eval: parse + execute JS source, return result as Rudy Value.
// Throws runtime error (via vm.c) on syntax/runtime error.
Value qjsEval(QuickJSRuntime* rt, const char* source, const char* filename);

// Validate syntax without executing.
bool qjsValidateSyntax(QuickJSRuntime* rt, const char* source);

// Function calling: call JS function by name (or dot path like Math.max)
Value qjsCallFunction(QuickJSRuntime* rt, const char* name, int argc, Value* args);

// Function calling on a Rudy/JS Value
Value qjsCallValue(QuickJSRuntime* rt, Value func, int argc, Value* args);

// Get last error message (set when eval fails). Thread-unsafe per runtime.
const char* qjsGetLastError(QuickJSRuntime* rt);

// Engine availability/version. Availability is false in RUDY_QUICKJS=OFF builds.
bool qjsIsAvailable(void);
const char* qjsGetVersion(void);

// Get the raw JSContext pointer (for advanced use, e.g. module loader callbacks).
struct JSContext* qjsGetContext(QuickJSRuntime* rt);

// =============================================================================
// CommonJS module loader — registers a custom loader that handles require().
// File extension resolution: .js, .json, .cjs, .mjs, /index.js, node:*
// =============================================================================

void qjsInstallCommonJSLoader(QuickJSRuntime* rt);
Value qjsRequireModule(QuickJSRuntime* rt, const char* module_path);
Value qjsEvalFile(QuickJSRuntime* rt, const char* filePath);

// =============================================================================
// Global registration & Node.js environment bootstrap
// =============================================================================

void qjsSetGlobal(QuickJSRuntime* rt, const char* name, Value value);
Value qjsGetGlobal(QuickJSRuntime* rt, const char* name);
void qjsBootstrapNodeEnv(QuickJSRuntime* rt);

// JSON Operations via native QuickJS engine
Value qjsStringify(QuickJSRuntime* rt, Value value, int indent);
Value qjsParse(QuickJSRuntime* rt, const char* jsonStr);

// Run pending microtasks / event loop jobs until completion
int qjsRunEventLoop(QuickJSRuntime* rt);

// Promise & Async Coroutine Bridge
bool qjsIsPromise(QuickJSRuntime* rt, Value value);
Value qjsAwaitPromise(QuickJSRuntime* rt, Value value);
Value qjsEvalAsync(QuickJSRuntime* rt, const char* source, const char* filename);

#ifdef __cplusplus
}
#endif

#endif // RUDY_QUICKJS_BRIDGE_H
