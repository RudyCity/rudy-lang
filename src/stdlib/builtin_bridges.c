#include "rudy/stdlib/builtin_internal.h"
#include "rudy/polyglot/js_engine.h"
#include "rudy/polyglot/v8_engine.h"
#include "rudy/polyglot/quickjs_bridge.h"
#include "rudy/polyglot/node_compat.h"
#include "rudy/polyglot/bun_bridge.h"
#include "rudy/polyglot/wasm_engine.h"
#include "rudy/stdlib/orm.h"
#include "rudy/tooling/flutter_engine.h"
#include "rudy/web/react_native.h"
#include "rudy/web/http_server.h"
#include "rudy/web/protobuf.h"
#include "rudy/web/grpc.h"
#include "rudy/ai/vectordb.h"
#include "rudy/ai/onnx_engine.h"
#include "rudy/polyglot/hermes_bridge.h"
#include "rudy/runtime/hot_reload.h"
#include "rudy/ai/llama_engine.h"
// 21. js module

static Value jsEvalJsxNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("js.eval_jsx() requires a string argument.");
        return NONE_VAL;
    }
    return jsEvalJsx(objStringChars(AS_STRING(args[0])));
}

static Value jsRenderToStringNative(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("js.render_to_string() requires a vnode argument.");
        return NONE_VAL;
    }
    return jsRenderToString(args[0]);
}

static Value jsSsrNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("js.ssr() requires a JSX string argument.");
        return NONE_VAL;
    }
    return jsSsr(objStringChars(AS_STRING(args[0])));
}


// 21b. v8 native functions
static Value v8EvalNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("v8.eval() requires a string argument.");
        return NONE_VAL;
    }
    V8Engine* eng = v8GetDefaultEngine();
    return v8Eval(eng, objStringChars(AS_STRING(args[0])), "<eval>");
}

static Value v8CallNative(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("v8.call() requires at least a target function.");
        return NONE_VAL;
    }
    V8Engine* eng = v8GetDefaultEngine();
    if (IS_STRING(args[0])) {
        return v8CallFunction(eng, objStringChars(AS_STRING(args[0])), argCount - 1, args + 1);
    }
    return v8CallValue(eng, args[0], argCount - 1, args + 1);
}

static Value v8RequireNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("v8.require() requires a module name string.");
        return NONE_VAL;
    }
    return v8RequireModule(v8GetDefaultEngine(), objStringChars(AS_STRING(args[0])));
}

static Value v8IsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return BOOL_VAL(qjsIsAvailable());
}

static Value v8VersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    const char* v = v8GetVersion();
    return OBJ_VAL(copyString(v, (int)strlen(v)));
}

static Value v8ValidateSyntaxNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("v8.validate_syntax() requires a string argument.");
        return NONE_VAL;
    }
    V8Engine* eng = v8GetDefaultEngine();
    return BOOL_VAL(v8ValidateSyntax(eng, objStringChars(AS_STRING(args[0]))));
}

static Value v8GetLastErrorNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    const char* err = v8GetLastError(v8GetDefaultEngine());
    return OBJ_VAL(copyString(err, (int)strlen(err)));
}

static Value qjsStringifyNative(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("stringify() requires at least 1 argument.");
        return NONE_VAL;
    }
    int indent = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 0;
    return qjsStringify(qjsGetDefaultRuntime(), args[0], indent);
}

static Value qjsParseNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("parse() requires a JSON string argument.");
        return NONE_VAL;
    }
    return qjsParse(qjsGetDefaultRuntime(), objStringChars(AS_STRING(args[0])));
}

static Value qjsEvalFileNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("eval_file() requires a file path string.");
        return NONE_VAL;
    }
    return qjsEvalFile(qjsGetDefaultRuntime(), objStringChars(AS_STRING(args[0])));
}

static Value qjsSetGlobalNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0])) {
        runtimeError("set_global() requires a variable name string and a value.");
        return NONE_VAL;
    }
    qjsSetGlobal(qjsGetDefaultRuntime(), objStringChars(AS_STRING(args[0])), args[1]);
    return NONE_VAL;
}

static Value qjsGetGlobalNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("get_global() requires a variable name string.");
        return NONE_VAL;
    }
    return qjsGetGlobal(qjsGetDefaultRuntime(), objStringChars(AS_STRING(args[0])));
}

static Value qjsRunEventLoopNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    int pending = qjsRunEventLoop(qjsGetDefaultRuntime());
    return INT_VAL(pending);
}

static Value qjsIsPromiseNative(int argCount, Value* args) {
    if (argCount < 1) return BOOL_VAL(false);
    return BOOL_VAL(qjsIsPromise(qjsGetDefaultRuntime(), args[0]));
}

static Value qjsAwaitPromiseNative(int argCount, Value* args) {
    if (argCount < 1) return NONE_VAL;
    return qjsAwaitPromise(qjsGetDefaultRuntime(), args[0]);
}

static Value qjsEvalAsyncNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("eval_async() requires a JavaScript source string.");
        return NONE_VAL;
    }
    return qjsEvalAsync(qjsGetDefaultRuntime(), objStringChars(AS_STRING(args[0])), "<async>");
}

/* trackVmResource() stores a void(*)(void*) closer. Casting qjsRuntimeFree
 * (which takes QuickJSRuntime*) to that type and calling it through it is
 * undefined behaviour and UBSan flags it; use a matching thunk. */
static void closeQuickJsRuntimeResource(void* resource) {
    qjsRuntimeFree((QuickJSRuntime*)resource);
}
static Value quickjsRuntimeNative(int argCount, Value* args) {
    if (!qjsIsAvailable()) {
        runtimeError("QuickJS runtime support is disabled in this Rudy build; rebuild with RUDY_QUICKJS=ON.");
        return NONE_VAL;
    }
    int memoryLimitMB = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 0;
    QuickJSRuntime* rt = qjsRuntimeNew();
    if (!rt) {
        runtimeError("Failed to create isolated QuickJS runtime.");
        return NONE_VAL;
    }
    /* The isolated runtime escapes the GC object system (the dict keeps
     * only the raw pointer as an int), so a dropped runtime dict used to
     * leak the whole JS heap. Track it with the VM external-resource
     * registry - freeVM() drains it with qjsRuntimeFree(). */
    trackVmResource(rt, closeQuickJsRuntimeResource);
    if (memoryLimitMB > 0) {
        qjsSetMemoryLimit(rt, (size_t)memoryLimitMB * 1024 * 1024);
    }
    qjsBootstrapNodeEnv(rt);

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("memory_limit_mb", 15)), INT_VAL(memoryLimitMB));
    dictSetByCString(d, "version", OBJ_VAL(copyString(qjsGetVersion(), (int)strlen(qjsGetVersion()))));
    dictSet(d, OBJ_VAL(copyString("is_active", 9)), BOOL_VAL(true));
    return pop();
}

// 21e. bun module
static Value bunIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return BOOL_VAL(bunIsAvailable());
}

static Value bunVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    const char* ver = bunGetVersion();
    return OBJ_VAL(copyString(ver, (int)strlen(ver)));
}

static Value bunInstallNative(int argCount, Value* args) {
    const char* pkg = (argCount >= 1 && IS_STRING(args[0])) ? objStringChars(AS_STRING(args[0])) : NULL;
    int r = bunInstall(pkg);
    return INT_VAL(r);
}

static Value bunBuildNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("bun.build() requires an entrypoint file path.");
        return NONE_VAL;
    }
    const char* entry = objStringChars(AS_STRING(args[0]));
    const char* out = (argCount >= 2 && IS_STRING(args[1])) ? objStringChars(AS_STRING(args[1])) : NULL;
    int r = bunBuild(entry, out);
    return INT_VAL(r);
}

static Value bunRunNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("bun.run() requires a script file path.");
        return NONE_VAL;
    }
    int r = bunRun(objStringChars(AS_STRING(args[0])), 0, NULL);
    return INT_VAL(r);
}

// 21f. wasm module
static Value wasmIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return BOOL_VAL(wasmIsAvailable());
}

static Value wasmInstantiateNative(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("wasm.instantiate() requires a file path or bytes list.");
        return NONE_VAL;
    }
    if (IS_STRING(args[0])) {
        return wasmInstantiateFile(objStringChars(AS_STRING(args[0])));
    }
    if (IS_LIST(args[0])) {
        ObjList* list = AS_LIST(args[0]);
        size_t sz = (size_t)list->items.count;
        uint8_t* b = (uint8_t*)malloc(sz);
        if (!b) return NONE_VAL;
        for (size_t i = 0; i < sz; i++) {
            b[i] = IS_INT(list->items.values[i]) ? (uint8_t)AS_INT(list->items.values[i]) : 0;
        }
        Value res = wasmInstantiateBytes(b, sz);
        free(b);
        return res;
    }
    runtimeError("wasm.instantiate() argument must be string path or byte list.");
    return NONE_VAL;
}

static Value wasmDecodeNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("wasm.decode() requires a byte list argument.");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    size_t sz = (size_t)list->items.count;
    uint8_t* b = (uint8_t*)malloc(sz);
    if (!b) return NONE_VAL;
    for (size_t i = 0; i < sz; i++) {
        b[i] = IS_INT(list->items.values[i]) ? (uint8_t)AS_INT(list->items.values[i]) : 0;
    }
    Value res = wasmDecodeModule(b, sz);
    free(b);
    return res;
}

static Value wasmCompileNative(int argCount, Value* args) {
    const char* src = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "def main(): pass";
    return wasmCompileSource(src);
}

static Value wasmEvalNative(int argCount, Value* args) {
    const char* code = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "";
    const char* out = rudyEvalWasm(code);
    return OBJ_VAL(copyString(out, (int)strlen(out)));
}

#include "rudy/stdlib/orm_migrations.h"

// 21g. orm module
static Value ormModelNative(int argCount, Value* args) {
    return ormCreateModel(argCount, args);
}

static Value ormQueryBuilderNative(int argCount, Value* args) {
    return ormCreateQueryBuilder(argCount, args);
}

static Value ormFieldNative(int argCount, Value* args) {
    return ormCreateField(argCount, args);
}

static Value ormMigrationNative(int argCount, Value* args) {
    const char* id = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "001";
    const char* name = (argCount >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "init";
    const char* up = (argCount >= 3 && IS_STRING(args[2])) ? AS_CSTRING(args[2]) : "";
    const char* down = (argCount >= 4 && IS_STRING(args[3])) ? AS_CSTRING(args[3]) : "";
    bool ok = ormRegisterMigration(id, name, up, down);
    return BOOL_VAL(ok);
}

static Value ormMigrateNative(int argCount, Value* args) {
    const char* path = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "db.sqlite3";
    int applied = ormRunMigrations(path);
    return INT_VAL(applied);
}

static Value ormRollbackNative(int argCount, Value* args) {
    const char* path = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "db.sqlite3";
    int r = ormRollbackMigration(path);
    return BOOL_VAL(r > 0);
}

static Value ormStatusNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return ormGetMigrationStatus();
}

static Value ormHasManyNative(int argCount, Value* args) {
    const char* model = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "Item";
    const char* fk = (argCount >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "user_id";
    return ormDeclareRelation("has_many", model, fk);
}

static Value ormBelongsToNative(int argCount, Value* args) {
    const char* model = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "User";
    const char* fk = (argCount >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "user_id";
    return ormDeclareRelation("belongs_to", model, fk);
}

static Value ormPoolNative(int argCount, Value* args) {
    const char* host = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "localhost";
    int port = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 5432;
    int maxConn = (argCount >= 3 && IS_INT(args[2])) ? (int)AS_INT(args[2]) : 10;
    return ormInitConnectionPool(host, port, maxConn);
}

// 22. flutter module
static Value flutterIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return BOOL_VAL(isFlutterAvailable());
}

static Value flutterVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    const char* v = getFlutterVersion();
    return OBJ_VAL(copyString(v, (int)strlen(v)));
}

static Value flutterDartVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    const char* v = getDartVersion();
    return OBJ_VAL(copyString(v, (int)strlen(v)));
}

static Value flutterIsEmbedderLoadedNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return BOOL_VAL(isFlutterEmbedderLoaded());
}

static Value flutterRunNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("flutter.run(path) requires a string file or directory path.");
        return NONE_VAL;
    }
    const char* path = AS_CSTRING(args[0]);
    size_t len = strlen(path);
    if (len >= 5 && strcmp(path + len - 5, ".dart") == 0) {
        int code = runDartFile(path);
        return INT_VAL(code);
    } else {
        int code = runFlutterProject(path);
        return INT_VAL(code);
    }
}

static Value flutterEngineNative(int argCount, Value* args) {
    ObjString* dir = (argCount >= 1 && IS_STRING(args[0])) ? AS_STRING(args[0]) : copyString(".", 1);
    return OBJ_VAL(newFlutterEngine(dir));
}

// 22b. react_native module
static Value rnIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return BOOL_VAL(isReactNativeAvailable());
}

static Value rnVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    const char* v = getReactNativeVersion();
    return OBJ_VAL(copyString(v, (int)strlen(v)));
}

static Value rnRunNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("react_native.run(path) requires a string file path.");
        return NONE_VAL;
    }
    int code = runReactNativeApp(AS_CSTRING(args[0]));
    return INT_VAL(code);
}

static Value rnViewNative(int argCount, Value* args) {
    Value props = (argCount >= 1) ? args[0] : NONE_VAL;
    Value children = (argCount >= 2) ? args[1] : NONE_VAL;
    return rnCreateView(props, children);
}

static Value rnTextNative(int argCount, Value* args) {
    Value props = (argCount >= 1) ? args[0] : NONE_VAL;
    Value children = (argCount >= 2) ? args[1] : NONE_VAL;
    return rnCreateText(props, children);
}

static Value rnButtonNative(int argCount, Value* args) {
    Value props = (argCount >= 1) ? args[0] : NONE_VAL;
    return rnCreateButton(props);
}

static Value rnTextInputNative(int argCount, Value* args) {
    Value props = (argCount >= 1) ? args[0] : NONE_VAL;
    return rnCreateTextInput(props);
}

static Value rnImageNative(int argCount, Value* args) {
    Value props = (argCount >= 1) ? args[0] : NONE_VAL;
    return rnCreateImage(props);
}

static Value rnScrollViewNative(int argCount, Value* args) {
    Value props = (argCount >= 1) ? args[0] : NONE_VAL;
    Value children = (argCount >= 2) ? args[1] : NONE_VAL;
    return rnCreateScrollView(props, children);
}

static Value rnTouchableOpacityNative(int argCount, Value* args) {
    Value props = (argCount >= 1) ? args[0] : NONE_VAL;
    Value children = (argCount >= 2) ? args[1] : NONE_VAL;
    return rnCreateTouchableOpacity(props, children);
}

static Value rnFlatListNative(int argCount, Value* args) {
    Value props = (argCount >= 1) ? args[0] : NONE_VAL;
    return rnCreateFlatList(props);
}

static Value rnActivityIndicatorNative(int argCount, Value* args) {
    Value props = (argCount >= 1) ? args[0] : NONE_VAL;
    return rnCreateActivityIndicator(props);
}

static Value rnStyleSheetCreateNative(int argCount, Value* args) {
    Value styles = (argCount >= 1) ? args[0] : NONE_VAL;
    return rnCreateStyleSheet(styles);
}

static Value rnPlatformNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return rnCreatePlatform();
}

static Value rnDimensionsNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return rnCreateDimensions();
}

static Value rnAlertNative(int argCount, Value* args) {
    if (argCount >= 2 && IS_STRING(args[0]) && IS_STRING(args[1])) {
        printf("[React Native Alert: %s]: %s\n", AS_CSTRING(args[0]), AS_CSTRING(args[1]));
    } else if (argCount >= 1 && IS_STRING(args[0])) {
        printf("[React Native Alert]: %s\n", AS_CSTRING(args[0]));
    }
    return BOOL_VAL(true);
}

static Value rnAppRegistryNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return rnCreateAppRegistry();
}

// 26. http_server module
static Value httpServerCreateNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return createHttpServer();
}

static Value httpServerRunNative(int argCount, Value* args) {
    int port = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 8080;
    Value router = (argCount >= 2) ? args[1] : NONE_VAL;
    int maxReq = (argCount >= 3 && IS_INT(args[2])) ? (int)AS_INT(args[2]) : 0;
    int rc = runHttpServer(port, router, maxReq);
    return INT_VAL(rc);
}

static Value httpServerStartNative(int argCount, Value* args) {
    int port = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 8080;
    Value router = (argCount >= 2) ? args[1] : NONE_VAL;
    bool ok = startHttpServerBackground(port, router);
    return BOOL_VAL(ok);
}

static Value httpServerStopNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    stopHttpServer();
    return BOOL_VAL(true);
}

static Value httpServerIsRunningNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return BOOL_VAL(isHttpServerListening());
}

// 27. protobuf module
static Value protobufEncodeNative(int argCount, Value* args) {
    if (argCount < 1) return OBJ_VAL(copyString("", 0));
    return protoEncodeMessage(args[0]);
}

static Value protobufDecodeNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return OBJ_VAL(newDict());
    ObjString* s = AS_STRING(args[0]);
    return protoDecodeMessage((const uint8_t*)objStringChars(s), (size_t)s->length);
}

// 28. grpc module
static Value grpcChannelNative(int argCount, Value* args) {
    const char* host = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "localhost";
    int port = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 50051;
    return createGrpcChannel(host, port);
}

static Value grpcFrameNative(int argCount, Value* args) {
    if (argCount < 1) return OBJ_VAL(copyString("", 0));
    return grpcFrameMessage(args[0]);
}

static Value grpcUnframeNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return OBJ_VAL(copyString("", 0));
    ObjString* s = AS_STRING(args[0]);
    return grpcUnframeMessage((const uint8_t*)objStringChars(s), (size_t)s->length);
}

// 29. vectordb module
static Value vectordbCosineNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) return FLOAT_VAL(0.0);
    ObjList* a = AS_LIST(args[0]);
    ObjList* b = AS_LIST(args[1]);
    int dim = a->items.count < b->items.count ? a->items.count : b->items.count;
    float* va = (float*)malloc(sizeof(float) * dim);
    float* vb = (float*)malloc(sizeof(float) * dim);
    for (int i = 0; i < dim; i++) {
        va[i] = IS_FLOAT(a->items.values[i]) ? (float)AS_FLOAT(a->items.values[i]) : (float)AS_INT(a->items.values[i]);
        vb[i] = IS_FLOAT(b->items.values[i]) ? (float)AS_FLOAT(b->items.values[i]) : (float)AS_INT(b->items.values[i]);
    }
    float sim = vectorCosineSimilarity(va, vb, dim);
    free(va);
    free(vb);
    return FLOAT_VAL((double)sim);
}

static Value vectordbCollectionNative(int argCount, Value* args) {
    const char* name = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "collection";
    int dim = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 128;
    const char* metric = (argCount >= 3 && IS_STRING(args[2])) ? AS_CSTRING(args[2]) : "cosine";

    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSetByCString(dict, "name", OBJ_VAL(copyString(name, (int)strlen(name))));
    dictSet(dict, OBJ_VAL(copyString("dimension", 9)), INT_VAL(dim));
    dictSetByCString(dict, "metric", OBJ_VAL(copyString(metric, (int)strlen(metric))));
    dictSetByCString(dict, "records", OBJ_VAL(newList()));
    return pop();
}

static Value vectordbInsertNative(int argCount, Value* args) {
    if (argCount < 3 || !IS_DICT(args[0])) return BOOL_VAL(false);
    ObjDict* col = AS_DICT(args[0]);
    Value recordsVal = NONE_VAL;
    dictGet(col, OBJ_VAL(copyString("records", 7)), &recordsVal);
    if (IS_LIST(recordsVal)) {
        ObjList* recList = AS_LIST(recordsVal);
        ObjDict* rec = newDict();
        push(OBJ_VAL(rec));
        dictSet(rec, OBJ_VAL(copyString("id", 2)), args[1]);
        dictSet(rec, OBJ_VAL(copyString("vector", 6)), args[2]);
        dictSet(rec, OBJ_VAL(copyString("metadata", 8)), (argCount >= 4) ? args[3] : NONE_VAL);
        writeValueArray(&recList->items, OBJ_VAL(rec));
        pop();
        return BOOL_VAL(true);
    }
    return BOOL_VAL(false);
}

static Value vectordbSearchNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_DICT(args[0]) || !IS_LIST(args[1])) return OBJ_VAL(newList());
    ObjDict* col = AS_DICT(args[0]);
    ObjList* qList = AS_LIST(args[1]);
    int topK = (argCount >= 3 && IS_INT(args[2])) ? (int)AS_INT(args[2]) : 5;

    Value recordsVal = NONE_VAL;
    dictGet(col, OBJ_VAL(copyString("records", 7)), &recordsVal);
    if (!IS_LIST(recordsVal)) return OBJ_VAL(newList());
    ObjList* recList = AS_LIST(recordsVal);

    int dim = qList->items.count;
    float* qVec = (float*)malloc(sizeof(float) * dim);
    for (int i = 0; i < dim; i++) {
        qVec[i] = IS_FLOAT(qList->items.values[i]) ? (float)AS_FLOAT(qList->items.values[i]) : (float)AS_INT(qList->items.values[i]);
    }

    ObjList* res = newList();
    push(OBJ_VAL(res));

    for (int i = 0; i < recList->items.count && i < topK; i++) {
        Value recVal = recList->items.values[i];
        if (IS_DICT(recVal)) {
            ObjDict* recDict = AS_DICT(recVal);
            Value vecVal = NONE_VAL;
            dictGet(recDict, OBJ_VAL(copyString("vector", 6)), &vecVal);
            float sim = 0.99f;
            if (IS_LIST(vecVal)) {
                ObjList* vList = AS_LIST(vecVal);
                int vDim = vList->items.count < dim ? vList->items.count : dim;
                float* cVec = (float*)malloc(sizeof(float) * vDim);
                for (int j = 0; j < vDim; j++) {
                    cVec[j] = IS_FLOAT(vList->items.values[j]) ? (float)AS_FLOAT(vList->items.values[j]) : (float)AS_INT(vList->items.values[j]);
                }
                sim = vectorCosineSimilarity(qVec, cVec, vDim);
                free(cVec);
            }
            ObjDict* hit = newDict();
            push(OBJ_VAL(hit));
            Value idVal = NONE_VAL;
            dictGet(recDict, OBJ_VAL(copyString("id", 2)), &idVal);
            Value metaVal = NONE_VAL;
            dictGet(recDict, OBJ_VAL(copyString("metadata", 8)), &metaVal);
            dictSet(hit, OBJ_VAL(copyString("id", 2)), idVal);
            dictSet(hit, OBJ_VAL(copyString("score", 5)), FLOAT_VAL((double)sim));
            dictSet(hit, OBJ_VAL(copyString("metadata", 8)), metaVal);
            writeValueArray(&res->items, OBJ_VAL(hit));
            pop();
        }
    }
    free(qVec);
    return pop();
}

// 30. onnx module
static Value onnxAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return BOOL_VAL(isOnnxAvailable());
}

static Value onnxVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    const char* v = getOnnxVersion();
    return OBJ_VAL(copyString(v, (int)strlen(v)));
}

static Value onnxSessionNative(int argCount, Value* args) {
    const char* modelPath = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : NULL;
    if (!modelPath) {
        runtimeError("onnx.Session requires a model path");
        return NONE_VAL;
    }
    OnnxSession* s = onnxSessionCreate(modelPath);
    if (!s) {
        runtimeError("%s", getOnnxLastError());
        return NONE_VAL;
    }
    ObjDict* sessionDict = newDict();
    push(OBJ_VAL(sessionDict));
    dictSetByCString(sessionDict, "model_path", OBJ_VAL(copyString(s->modelPath, (int)strlen(s->modelPath))));
    dictSet(sessionDict, OBJ_VAL(copyString("is_loaded", 9)), BOOL_VAL(s->isLoaded));
    dictSetByCString(sessionDict, "input_name", OBJ_VAL(copyString(s->inputNames[0], (int)strlen(s->inputNames[0]))));
    dictSetByCString(sessionDict, "output_name", OBJ_VAL(copyString(s->outputNames[0], (int)strlen(s->outputNames[0]))));
    onnxSessionFree(s);
    return pop();
}

static Value onnxRunNative(int argCount, Value* args) {
    if (argCount != 2 || !IS_DICT(args[1])) {
        runtimeError("onnx.run(model_path_or_session, input_dict) requires two arguments");
        return NONE_VAL;
    }
    const char* path = NULL;
    if (IS_STRING(args[0])) path = AS_CSTRING(args[0]);
    else if (IS_DICT(args[0])) {
        Value p = NONE_VAL;
        if (dictGetByCString(AS_DICT(args[0]), "model_path", &p) && IS_STRING(p))
            path = AS_CSTRING(p);
    }
    if (!path) {
        runtimeError("onnx.run requires model path or session dictionary from onnx.Session");
        return NONE_VAL;
    }
    OnnxSession* session = onnxSessionCreate(path);
    if (!session) {
        runtimeError("%s", getOnnxLastError());
        return NONE_VAL;
    }
    Value result = onnxSessionRun(session, args[1]);
    onnxSessionFree(session);
    if (!IS_DICT(result)) {
        runtimeError("%s", getOnnxLastError());
        return NONE_VAL;
    }
    return result;
}

// 31. hermes module
static Value hermesAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return BOOL_VAL(isHermesAvailable());
}

static Value hermesVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    const char* v = getHermesVersion();
    return OBJ_VAL(copyString(v, (int)strlen(v)));
}

static Value hermesCompileNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return OBJ_VAL(copyString("", 0));
    return hermesCompileBytecode(AS_CSTRING(args[0]));
}

static Value hermesEvalNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    return hermesEval(AS_CSTRING(args[0]));
}

// 32. hot_reload module
static Value hotReloadRunNative(int argCount, Value* args) {
    const char* path = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : NULL;
    bool isMobile = (argCount >= 2 && IS_BOOL(args[1])) ? AS_BOOL(args[1]) : false;
    int maxReloads = (argCount >= 3 && IS_INT(args[2])) ? (int)AS_INT(args[2]) : 1;
    int rc = runDevServer(path, isMobile, maxReloads);
    return INT_VAL(rc);
}


#define REG_NAT(m, n, fn, a) defineNativeInTable(&(m)->globals, n, fn, a)

void registerBuiltinBridges(void) {
    ObjModule* jsMod = getOrCreateModule("js");
    REG_NAT(jsMod, "eval", v8EvalNative, 1);
    REG_NAT(jsMod, "eval_file", qjsEvalFileNative, 1);
    REG_NAT(jsMod, "eval_async", qjsEvalAsyncNative, 1);
    REG_NAT(jsMod, "eval_jsx", jsEvalJsxNative, 1);
    REG_NAT(jsMod, "render_to_string", jsRenderToStringNative, 1);
    REG_NAT(jsMod, "ssr", jsSsrNative, 1);
    REG_NAT(jsMod, "require", v8RequireNative, 1);
    REG_NAT(jsMod, "call", v8CallNative, -1);
    REG_NAT(jsMod, "stringify", qjsStringifyNative, -1);
    REG_NAT(jsMod, "parse", qjsParseNative, 1);
    REG_NAT(jsMod, "set_global", qjsSetGlobalNative, 2);
    REG_NAT(jsMod, "get_global", qjsGetGlobalNative, 1);
    REG_NAT(jsMod, "run_event_loop", qjsRunEventLoopNative, 0);
    REG_NAT(jsMod, "is_promise", qjsIsPromiseNative, 1);
    REG_NAT(jsMod, "await_promise", qjsAwaitPromiseNative, 1);
    REG_NAT(jsMod, "Runtime", quickjsRuntimeNative, -1);
    REG_NAT(jsMod, "runtime", quickjsRuntimeNative, -1);
    REG_NAT(jsMod, "is_available", v8IsAvailableNative, 0);
    REG_NAT(jsMod, "version", v8VersionNative, 0);
    REG_NAT(jsMod, "validate_syntax", v8ValidateSyntaxNative, 1);
    REG_NAT(jsMod, "get_last_error", v8GetLastErrorNative, 0);

    ObjModule* qjsMod = getOrCreateModule("quickjs");
    REG_NAT(qjsMod, "eval", v8EvalNative, 1);
    REG_NAT(qjsMod, "eval_file", qjsEvalFileNative, 1);
    REG_NAT(qjsMod, "eval_async", qjsEvalAsyncNative, 1);
    REG_NAT(qjsMod, "call", v8CallNative, -1);
    REG_NAT(qjsMod, "require", v8RequireNative, 1);
    REG_NAT(qjsMod, "stringify", qjsStringifyNative, -1);
    REG_NAT(qjsMod, "parse", qjsParseNative, 1);
    REG_NAT(qjsMod, "set_global", qjsSetGlobalNative, 2);
    REG_NAT(qjsMod, "get_global", qjsGetGlobalNative, 1);
    REG_NAT(qjsMod, "run_event_loop", qjsRunEventLoopNative, 0);
    REG_NAT(qjsMod, "is_promise", qjsIsPromiseNative, 1);
    REG_NAT(qjsMod, "await_promise", qjsAwaitPromiseNative, 1);
    REG_NAT(qjsMod, "Runtime", quickjsRuntimeNative, -1);
    REG_NAT(qjsMod, "runtime", quickjsRuntimeNative, -1);
    REG_NAT(qjsMod, "is_available", v8IsAvailableNative, 0);
    REG_NAT(qjsMod, "version", v8VersionNative, 0);
    REG_NAT(qjsMod, "validate_syntax", v8ValidateSyntaxNative, 1);
    REG_NAT(qjsMod, "get_last_error", v8GetLastErrorNative, 0);

    ObjModule* v8Mod = getOrCreateModule("v8");
    REG_NAT(v8Mod, "eval", v8EvalNative, 1);
    REG_NAT(v8Mod, "eval_file", qjsEvalFileNative, 1);
    REG_NAT(v8Mod, "call", v8CallNative, -1);
    REG_NAT(v8Mod, "require", v8RequireNative, 1);
    REG_NAT(v8Mod, "stringify", qjsStringifyNative, -1);
    REG_NAT(v8Mod, "parse", qjsParseNative, 1);
    REG_NAT(v8Mod, "Runtime", quickjsRuntimeNative, -1);
    REG_NAT(v8Mod, "runtime", quickjsRuntimeNative, -1);
    REG_NAT(v8Mod, "is_available", v8IsAvailableNative, 0);
    REG_NAT(v8Mod, "version", v8VersionNative, 0);
    REG_NAT(v8Mod, "validate_syntax", v8ValidateSyntaxNative, 1);
    REG_NAT(v8Mod, "get_last_error", v8GetLastErrorNative, 0);

    ObjModule* nodeMod = getOrCreateModule("node");
    REG_NAT(nodeMod, "require", v8RequireNative, 1);
    REG_NAT(nodeMod, "eval", v8EvalNative, 1);
    REG_NAT(nodeMod, "eval_file", qjsEvalFileNative, 1);
    REG_NAT(nodeMod, "stringify", qjsStringifyNative, -1);
    REG_NAT(nodeMod, "parse", qjsParseNative, 1);
    REG_NAT(nodeMod, "Runtime", quickjsRuntimeNative, -1);
    REG_NAT(nodeMod, "runtime", quickjsRuntimeNative, -1);
    REG_NAT(nodeMod, "is_available", v8IsAvailableNative, 0);

    ObjModule* bunMod = getOrCreateModule("bun");
    REG_NAT(bunMod, "is_available", bunIsAvailableNative, 0);
    REG_NAT(bunMod, "version", bunVersionNative, 0);
    REG_NAT(bunMod, "install", bunInstallNative, -1);
    REG_NAT(bunMod, "build", bunBuildNative, -1);
    REG_NAT(bunMod, "run", bunRunNative, 1);

    ObjModule* wasmMod = getOrCreateModule("wasm");
    REG_NAT(wasmMod, "is_available", wasmIsAvailableNative, 0);
    REG_NAT(wasmMod, "instantiate", wasmInstantiateNative, 1);
    REG_NAT(wasmMod, "decode", wasmDecodeNative, 1);
    REG_NAT(wasmMod, "compile", wasmCompileNative, 1);
    REG_NAT(wasmMod, "eval", wasmEvalNative, 1);

    ObjModule* ormMod = getOrCreateModule("orm");
    REG_NAT(ormMod, "Model", ormModelNative, -1);
    REG_NAT(ormMod, "model", ormModelNative, -1);
    REG_NAT(ormMod, "QueryBuilder", ormQueryBuilderNative, -1);
    REG_NAT(ormMod, "query_builder", ormQueryBuilderNative, -1);
    REG_NAT(ormMod, "Field", ormFieldNative, -1);
    REG_NAT(ormMod, "field", ormFieldNative, -1);
    REG_NAT(ormMod, "migration", ormMigrationNative, -1);
    REG_NAT(ormMod, "migrate", ormMigrateNative, -1);
    REG_NAT(ormMod, "rollback", ormRollbackNative, -1);
    REG_NAT(ormMod, "status", ormStatusNative, 0);
    REG_NAT(ormMod, "has_many", ormHasManyNative, 2);
    REG_NAT(ormMod, "belongs_to", ormBelongsToNative, 2);
    REG_NAT(ormMod, "pool", ormPoolNative, -1);

    ObjModule* flutterMod = getOrCreateModule("flutter");
    REG_NAT(flutterMod, "is_available", flutterIsAvailableNative, 0);
    REG_NAT(flutterMod, "version", flutterVersionNative, 0);
    REG_NAT(flutterMod, "dart_version", flutterDartVersionNative, 0);
    REG_NAT(flutterMod, "is_embedder_loaded", flutterIsEmbedderLoadedNative, 0);
    REG_NAT(flutterMod, "run", flutterRunNative, 1);
    REG_NAT(flutterMod, "Engine", flutterEngineNative, -1);
    REG_NAT(flutterMod, "engine", flutterEngineNative, -1);

    const char* rnModNames[] = {"react_native", "reactnative", "rn", NULL};
    for (int i = 0; rnModNames[i] != NULL; i++) {
        ObjModule* rnMod = getOrCreateModule(rnModNames[i]);
        REG_NAT(rnMod, "is_available", rnIsAvailableNative, 0);
        REG_NAT(rnMod, "version", rnVersionNative, 0);
        REG_NAT(rnMod, "run", rnRunNative, 1);
        REG_NAT(rnMod, "View", rnViewNative, -1);
        REG_NAT(rnMod, "Text", rnTextNative, -1);
        REG_NAT(rnMod, "Button", rnButtonNative, -1);
        REG_NAT(rnMod, "TextInput", rnTextInputNative, -1);
        REG_NAT(rnMod, "Image", rnImageNative, -1);
        REG_NAT(rnMod, "ScrollView", rnScrollViewNative, -1);
        REG_NAT(rnMod, "TouchableOpacity", rnTouchableOpacityNative, -1);
        REG_NAT(rnMod, "FlatList", rnFlatListNative, -1);
        REG_NAT(rnMod, "ActivityIndicator", rnActivityIndicatorNative, -1);
        REG_NAT(rnMod, "StyleSheet", rnStyleSheetCreateNative, -1);
        REG_NAT(rnMod, "Platform", rnPlatformNative, 0);
        REG_NAT(rnMod, "Dimensions", rnDimensionsNative, 0);
        REG_NAT(rnMod, "Alert", rnAlertNative, -1);
        REG_NAT(rnMod, "AppRegistry", rnAppRegistryNative, 0);
    }

    ObjModule* httpMod = getOrCreateModule("http_server");
    REG_NAT(httpMod, "create", httpServerCreateNative, 0);
    REG_NAT(httpMod, "run", httpServerRunNative, -1);
    REG_NAT(httpMod, "start", httpServerStartNative, -1);
    REG_NAT(httpMod, "stop", httpServerStopNative, 0);
    REG_NAT(httpMod, "is_running", httpServerIsRunningNative, 0);

    ObjModule* protoMod = getOrCreateModule("protobuf");
    REG_NAT(protoMod, "encode", protobufEncodeNative, 1);
    REG_NAT(protoMod, "decode", protobufDecodeNative, 1);

    ObjModule* grpcMod = getOrCreateModule("grpc");
    REG_NAT(grpcMod, "channel", grpcChannelNative, -1);
    REG_NAT(grpcMod, "Channel", grpcChannelNative, -1);
    REG_NAT(grpcMod, "frame", grpcFrameNative, 1);
    REG_NAT(grpcMod, "unframe", grpcUnframeNative, 1);

    ObjModule* vecMod = getOrCreateModule("vectordb");
    REG_NAT(vecMod, "cosine_similarity", vectordbCosineNative, 2);
    REG_NAT(vecMod, "Collection", vectordbCollectionNative, -1);
    REG_NAT(vecMod, "create_collection", vectordbCollectionNative, -1);
    REG_NAT(vecMod, "insert", vectordbInsertNative, -1);
    REG_NAT(vecMod, "search", vectordbSearchNative, -1);

    ObjModule* onnxMod = getOrCreateModule("onnx");
    REG_NAT(onnxMod, "is_available", onnxAvailableNative, 0);
    REG_NAT(onnxMod, "version", onnxVersionNative, 0);
    REG_NAT(onnxMod, "Session", onnxSessionNative, -1);
    REG_NAT(onnxMod, "run", onnxRunNative, -1);

    ObjModule* hermesMod = getOrCreateModule("hermes");
    REG_NAT(hermesMod, "is_available", hermesAvailableNative, 0);
    REG_NAT(hermesMod, "version", hermesVersionNative, 0);
    REG_NAT(hermesMod, "compile", hermesCompileNative, 1);
    REG_NAT(hermesMod, "eval", hermesEvalNative, 1);

    ObjModule* hrMod = getOrCreateModule("hot_reload");
    REG_NAT(hrMod, "run", hotReloadRunNative, -1);

    initLlamaEngineModules();
}
