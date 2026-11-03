/* QuickJS-free link stubs for RUDY_QUICKJS=OFF.
 * The compiler still builds without JavaScript support; JS execution paths fail
 * explicitly rather than returning a fake success value. */
#include "rudy/polyglot/quickjs_bridge.h"
#include "rudy/runtime/vm.h"

#define QJS_DISABLED "QuickJS support disabled at build time (RUDY_QUICKJS=OFF)"

static int g_disabled_runtime_sentinel;

static QuickJSRuntime* disabledRuntime(void) {
    return (QuickJSRuntime*)&g_disabled_runtime_sentinel;
}

static Value disabledValue(const char* operation) {
    runtimeError("%s requires QuickJS support; rebuild Rudy with RUDY_QUICKJS=ON.", operation);
    return NONE_VAL;
}

bool qjsIsAvailable(void) { return false; }
QuickJSRuntime* qjsRuntimeNew(void) { return disabledRuntime(); }
void qjsRuntimeFree(QuickJSRuntime* rt) { (void)rt; }
QuickJSRuntime* qjsGetDefaultRuntime(void) { return disabledRuntime(); }
void qjsReset(QuickJSRuntime* rt) { (void)rt; }
void qjsSetMemoryLimit(QuickJSRuntime* rt, size_t limit) { (void)rt; (void)limit; }
const char* qjsGetLastError(QuickJSRuntime* rt) { (void)rt; return QJS_DISABLED; }
const char* qjsGetVersion(void) { return QJS_DISABLED; }
struct JSContext* qjsGetContext(QuickJSRuntime* rt) { (void)rt; return NULL; }

Value qjsEval(QuickJSRuntime* rt, const char* source, const char* filename) {
    (void)rt; (void)source; (void)filename; return disabledValue("JavaScript eval");
}
bool qjsValidateSyntax(QuickJSRuntime* rt, const char* source) {
    (void)rt; (void)source;
    runtimeError("JavaScript syntax validation requires QuickJS support; rebuild Rudy with RUDY_QUICKJS=ON.");
    return false;
}
Value qjsCallFunction(QuickJSRuntime* rt, const char* name, int argc, Value* args) {
    (void)rt; (void)name; (void)argc; (void)args; return disabledValue("JavaScript function call");
}
Value qjsCallValue(QuickJSRuntime* rt, Value func, int argc, Value* args) {
    (void)rt; (void)func; (void)argc; (void)args; return disabledValue("JavaScript function call");
}
void qjsInstallCommonJSLoader(QuickJSRuntime* rt) { (void)rt; }
Value qjsRequireModule(QuickJSRuntime* rt, const char* path) {
    (void)rt; (void)path; return disabledValue("JavaScript require");
}
Value qjsEvalFile(QuickJSRuntime* rt, const char* path) {
    (void)rt; (void)path; return disabledValue("JavaScript file evaluation");
}
void qjsSetGlobal(QuickJSRuntime* rt, const char* name, Value value) {
    (void)rt; (void)name; (void)value;
    runtimeError("JavaScript global mutation requires QuickJS support; rebuild Rudy with RUDY_QUICKJS=ON.");
}
Value qjsGetGlobal(QuickJSRuntime* rt, const char* name) {
    (void)rt; (void)name; return disabledValue("JavaScript global access");
}
void qjsBootstrapNodeEnv(QuickJSRuntime* rt) { (void)rt; }
Value qjsStringify(QuickJSRuntime* rt, Value value, int indent) {
    (void)rt; (void)value; (void)indent; return disabledValue("JavaScript stringify");
}
Value qjsParse(QuickJSRuntime* rt, const char* json) {
    (void)rt; (void)json; return disabledValue("JavaScript parse");
}
int qjsRunEventLoop(QuickJSRuntime* rt) {
    (void)rt;
    runtimeError("JavaScript event loop requires QuickJS support; rebuild Rudy with RUDY_QUICKJS=ON.");
    return -1;
}
bool qjsIsPromise(QuickJSRuntime* rt, Value value) { (void)rt; (void)value; return false; }
Value qjsAwaitPromise(QuickJSRuntime* rt, Value value) {
    (void)rt; (void)value; return disabledValue("JavaScript promise await");
}
Value qjsEvalAsync(QuickJSRuntime* rt, const char* source, const char* filename) {
    (void)rt; (void)source; (void)filename; return disabledValue("JavaScript async eval");
}
