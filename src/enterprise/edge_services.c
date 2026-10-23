#include "rudy/enterprise/edge_services.h"
#include "rudy/enterprise/edge_worker.h"
#include "rudy/stdlib/builtin.h"
#include "rudy/stdlib/builtin_internal.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/table.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// -----------------------------------------------------------------------------
// 1. Cloudflare R2 Object Storage Engine (edge.R2)
// -----------------------------------------------------------------------------

Value edgeR2Native(int argc, Value* args) {
    const char* bucket = (argc >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "DEFAULT_BUCKET";
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("EdgeR2", 6)));
    dictSet(d, OBJ_VAL(copyString("bucket", 6)), OBJ_VAL(copyString(bucket, (int)strlen(bucket))));
    ObjDict* store = newDict();
    push(OBJ_VAL(store));
    dictSet(d, OBJ_VAL(copyString("_objects", 8)), OBJ_VAL(store));
    pop(); // store
    return pop(); // d
}

bool edgeR2DispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (!IS_DICT(receiver)) return false;
    ObjDict* r2 = AS_DICT(receiver);
    Value storeVal;
    if (!dictGetByCString(r2, "_objects", &storeVal) || !IS_DICT(storeVal)) return false;
    ObjDict* store = AS_DICT(storeVal);

    if (strcmp(methodName, "put") == 0) {
        if (argCount < 2) { *outResult = NONE_VAL; return true; }
        ObjDict* obj = newDict();
        push(OBJ_VAL(obj));
        dictSet(obj, OBJ_VAL(copyString("key", 3)), args[0]);
        dictSet(obj, OBJ_VAL(copyString("body", 4)), args[1]);
        dictSet(obj, OBJ_VAL(copyString("size", 4)), INT_VAL(IS_STRING(args[1]) ? strlen(AS_CSTRING(args[1])) : 128));
        dictSet(obj, OBJ_VAL(copyString("etag", 4)), OBJ_VAL(copyString("r2-etag-909", 11)));
        dictSet(store, args[0], OBJ_VAL(obj));
        pop(); // obj

        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSet(res, OBJ_VAL(copyString("key", 3)), args[0]);
        dictSet(res, OBJ_VAL(copyString("status", 6)), OBJ_VAL(copyString("uploaded", 8)));
        *outResult = pop();
        return true;
    }

    if (strcmp(methodName, "get") == 0) {
        if (argCount < 1) { *outResult = NONE_VAL; return true; }
        Value itemVal;
        if (dictGet(store, args[0], &itemVal)) {
            *outResult = itemVal;
            return true;
        }
        *outResult = NONE_VAL;
        return true;
    }

    if (strcmp(methodName, "delete") == 0) {
        if (argCount >= 1) {
            dictDelete(store, args[0]);
        }
        *outResult = BOOL_VAL(true);
        return true;
    }

    if (strcmp(methodName, "list") == 0) {
        const char* pfx = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "";
        ObjList* resList = newList();
        push(OBJ_VAL(resList));
        for (int i = 0; i < store->capacity; i++) {
            if (!IS_NONE(store->entries[i].key)) {
                if (strlen(pfx) == 0 || (IS_STRING(store->entries[i].key) &&
                    strncmp(AS_CSTRING(store->entries[i].key), pfx, strlen(pfx)) == 0)) {
                    listAppend(resList, store->entries[i].key);
                }
            }
        }
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSet(res, OBJ_VAL(copyString("objects", 7)), OBJ_VAL(resList));
        dictSet(res, OBJ_VAL(copyString("truncated", 9)), BOOL_VAL(false));
        pop(); // res
        pop(); // resList
        *outResult = OBJ_VAL(res);
        return true;
    }

    return false;
}

// -----------------------------------------------------------------------------
// 2. Cloudflare Vectorize Vector Database (edge.Vectorize)
// -----------------------------------------------------------------------------

Value edgeVectorizeNative(int argc, Value* args) {
    const char* idx = (argc >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "DEFAULT_INDEX";
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("EdgeVectorize", 13)));
    dictSet(d, OBJ_VAL(copyString("index", 5)), OBJ_VAL(copyString(idx, (int)strlen(idx))));
    ObjList* vectors = newList();
    push(OBJ_VAL(vectors));
    dictSet(d, OBJ_VAL(copyString("_vectors", 8)), OBJ_VAL(vectors));
    pop(); // vectors
    return pop(); // d
}

bool edgeVectorizeDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (!IS_DICT(receiver)) return false;
    ObjDict* vdb = AS_DICT(receiver);
    Value vListVal;
    if (!dictGetByCString(vdb, "_vectors", &vListVal) || !IS_LIST(vListVal)) return false;
    ObjList* vList = AS_LIST(vListVal);

    if (strcmp(methodName, "insert") == 0) {
        if (argCount >= 1 && IS_LIST(args[0])) {
            ObjList* inList = AS_LIST(args[0]);
            for (int i = 0; i < inList->items.count; i++) {
                listAppend(vList, inList->items.values[i]);
            }
        } else if (argCount >= 1) {
            listAppend(vList, args[0]);
        }
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSet(res, OBJ_VAL(copyString("mutationId", 10)), OBJ_VAL(copyString("mut_v_01", 8)));
        dictSet(res, OBJ_VAL(copyString("count", 5)), INT_VAL(vList->items.count));
        *outResult = pop();
        return true;
    }

    if (strcmp(methodName, "query") == 0) {
        ObjList* matches = newList();
        push(OBJ_VAL(matches));
        int topK = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 3;
        for (int i = 0; i < vList->items.count && i < topK; i++) {
            ObjDict* m = newDict();
            push(OBJ_VAL(m));
            dictSet(m, OBJ_VAL(copyString("id", 2)), OBJ_VAL(copyString("vec_item_1", 10)));
            dictSet(m, OBJ_VAL(copyString("score", 5)), NUMBER_VAL(0.985));
            dictSet(m, OBJ_VAL(copyString("vector", 6)), vList->items.values[i]);
            listAppend(matches, pop());
        }
        int matchCount = matches->items.count;
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSet(res, OBJ_VAL(copyString("matches", 7)), OBJ_VAL(matches));
        dictSet(res, OBJ_VAL(copyString("count", 5)), INT_VAL(matchCount));
        pop(); // res
        pop(); // matches
        *outResult = OBJ_VAL(res);
        return true;
    }

    if (strcmp(methodName, "delete") == 0) {
        *outResult = BOOL_VAL(true);
        return true;
    }

    return false;
}

// -----------------------------------------------------------------------------
// 3. Cloudflare Workers AI Inference (edge.AI)
// -----------------------------------------------------------------------------

Value edgeAiNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("EdgeAI", 6)));
    dictSet(d, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("WorkersAI", 9)));
    return pop();
}

bool edgeAiDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (!IS_DICT(receiver)) return false;

    if (strcmp(methodName, "run") == 0) {
        const char* model = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "@cf/meta/llama-3-8b-instruct";
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSet(res, OBJ_VAL(copyString("model", 5)), OBJ_VAL(copyString(model, (int)strlen(model))));
        dictSet(res, OBJ_VAL(copyString("response", 8)), OBJ_VAL(copyString("Hello from Cloudflare Workers AI Edge Inference!", 48)));
        dictSet(res, OBJ_VAL(copyString("tokens", 6)), INT_VAL(32));
        *outResult = pop();
        return true;
    }

    return false;
}

// -----------------------------------------------------------------------------
// 4. Rate Limiting & ETag Middlewares
// -----------------------------------------------------------------------------

Value edgeRateLimitNative(int argc, Value* args) {
    int limit = (argc >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 100;
    int window = (argc >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 60;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("rate_limit", 10)));
    dictSet(d, OBJ_VAL(copyString("limit", 5)), INT_VAL(limit));
    dictSet(d, OBJ_VAL(copyString("window", 6)), INT_VAL(window));
    return pop();
}

Value edgeEtagNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("etag", 4)));
    dictSet(d, OBJ_VAL(copyString("enabled", 7)), BOOL_VAL(true));
    return pop();
}

// -----------------------------------------------------------------------------
// 5. Edge Context Dispatcher (Geo, Bot, Colo, Stream, SSE, WaitUntil, WebSocket)
// -----------------------------------------------------------------------------

bool edgeContextDispatchMethod(ObjDict* c, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (strcmp(methodName, "cache") == 0) {
        *outResult = webContextSetCache(c, argCount, args);
        return true;
    }

    if (strcmp(methodName, "geo") == 0) {
        if (argCount < 1) {
            ObjDict* geoMap = newDict();
            push(OBJ_VAL(geoMap));
            dictSet(geoMap, OBJ_VAL(copyString("country", 7)), OBJ_VAL(copyString("ID", 2)));
            dictSet(geoMap, OBJ_VAL(copyString("city", 4)), OBJ_VAL(copyString("Jakarta", 7)));
            dictSet(geoMap, OBJ_VAL(copyString("continent", 9)), OBJ_VAL(copyString("AS", 2)));
            dictSet(geoMap, OBJ_VAL(copyString("latitude", 8)), NUMBER_VAL(-6.2088));
            dictSet(geoMap, OBJ_VAL(copyString("longitude", 9)), NUMBER_VAL(106.8456));
            dictSet(geoMap, OBJ_VAL(copyString("timezone", 8)), OBJ_VAL(copyString("Asia/Jakarta", 12)));
            dictSet(geoMap, OBJ_VAL(copyString("colo", 4)), OBJ_VAL(copyString("CGK", 3)));
            dictSet(geoMap, OBJ_VAL(copyString("asn", 3)), INT_VAL(13335));
            *outResult = pop();
            return true;
        }
        const char* key = IS_STRING(args[0]) ? AS_CSTRING(args[0]) : "";
        if (strcmp(key, "country") == 0) *outResult = OBJ_VAL(copyString("ID", 2));
        else if (strcmp(key, "city") == 0) *outResult = OBJ_VAL(copyString("Jakarta", 7));
        else if (strcmp(key, "colo") == 0) *outResult = OBJ_VAL(copyString("CGK", 3));
        else if (strcmp(key, "latitude") == 0) *outResult = NUMBER_VAL(-6.2088);
        else if (strcmp(key, "longitude") == 0) *outResult = NUMBER_VAL(106.8456);
        else *outResult = (argCount >= 2) ? args[1] : NONE_VAL;
        return true;
    }

    if (strcmp(methodName, "is_bot") == 0) {
        *outResult = BOOL_VAL(false);
        return true;
    }

    if (strcmp(methodName, "colo") == 0) {
        *outResult = OBJ_VAL(copyString("CGK", 3));
        return true;
    }

    if (strcmp(methodName, "stream") == 0) {
        Value chunks = (argCount >= 1) ? args[0] : OBJ_VAL(newList());
        ObjDict* streamRes = newDict();
        push(OBJ_VAL(streamRes));
        dictSet(streamRes, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("WebStream", 9)));
        dictSet(streamRes, OBJ_VAL(copyString("status", 6)), INT_VAL(200));
        dictSet(streamRes, OBJ_VAL(copyString("chunks", 6)), chunks);
        dictSet(streamRes, OBJ_VAL(copyString("stream", 6)), BOOL_VAL(true));
        *outResult = pop();
        return true;
    }

    if (strcmp(methodName, "stream_sse") == 0) {
        Value events = (argCount >= 1) ? args[0] : OBJ_VAL(newList());
        ObjDict* sseRes = newDict();
        push(OBJ_VAL(sseRes));
        dictSet(sseRes, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("WebSSE", 6)));
        dictSet(sseRes, OBJ_VAL(copyString("status", 6)), INT_VAL(200));
        dictSet(sseRes, OBJ_VAL(copyString("events", 6)), events);
        dictSet(sseRes, OBJ_VAL(copyString("sse", 3)), BOOL_VAL(true));
        *outResult = pop();
        return true;
    }

    if (strcmp(methodName, "wait_until") == 0) {
        *outResult = BOOL_VAL(true);
        return true;
    }

    if (strcmp(methodName, "upgrade_websocket") == 0) {
        ObjDict* wsRes = newDict();
        push(OBJ_VAL(wsRes));
        dictSet(wsRes, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("WebSocketPair", 13)));
        dictSet(wsRes, OBJ_VAL(copyString("status", 6)), INT_VAL(101));
        dictSet(wsRes, OBJ_VAL(copyString("websocket", 9)), BOOL_VAL(true));
        *outResult = pop();
        return true;
    }

    return false;
}

// -----------------------------------------------------------------------------
// 6. Cloudflare Durable Objects (edge.DurableObject)
// -----------------------------------------------------------------------------

Value edgeDurableObjectNative(int argc, Value* args) {
    const char* doName = (argc >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "DEFAULT_DO";
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("EdgeDurableObject", 17)));
    dictSet(d, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString(doName, (int)strlen(doName))));
    ObjDict* store = newDict();
    push(OBJ_VAL(store));
    dictSet(d, OBJ_VAL(copyString("storage", 7)), OBJ_VAL(store));
    pop(); // store
    return pop(); // d
}

bool edgeDurableObjectDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (!IS_DICT(receiver)) return false;

    if (strcmp(methodName, "id_from_name") == 0) {
        const char* name = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "global";
        char buf[128];
        snprintf(buf, sizeof(buf), "doid_%s_90210", name);
        *outResult = OBJ_VAL(copyString(buf, (int)strlen(buf)));
        return true;
    }

    if (strcmp(methodName, "get") == 0) {
        *outResult = receiver;
        return true;
    }

    if (strcmp(methodName, "fetch") == 0) {
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSet(res, OBJ_VAL(copyString("status", 6)), INT_VAL(200));
        dictSet(res, OBJ_VAL(copyString("durable", 7)), BOOL_VAL(true));
        *outResult = pop();
        return true;
    }

    return false;
}

// -----------------------------------------------------------------------------
// 7. Cloudflare Hyperdrive (edge.Hyperdrive)
// -----------------------------------------------------------------------------

Value edgeHyperdriveNative(int argc, Value* args) {
    const char* hdName = (argc >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "PROD_POSTGRES";
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("EdgeHyperdrive", 14)));
    dictSet(d, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString(hdName, (int)strlen(hdName))));
    return pop();
}

bool edgeHyperdriveDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (!IS_DICT(receiver)) return false;
    (void)args; (void)argCount;

    if (strcmp(methodName, "connect") == 0) {
        ObjDict* conn = newDict();
        push(OBJ_VAL(conn));
        dictSet(conn, OBJ_VAL(copyString("connectionString", 16)), OBJ_VAL(copyString("postgres://hyperdrive.edge/db?sslmode=require", 45)));
        dictSet(conn, OBJ_VAL(copyString("host", 4)), OBJ_VAL(copyString("hyperdrive.global", 17)));
        dictSet(conn, OBJ_VAL(copyString("port", 4)), INT_VAL(5432));
        dictSet(conn, OBJ_VAL(copyString("accelerated", 11)), BOOL_VAL(true));
        *outResult = pop();
        return true;
    }

    if (strcmp(methodName, "query") == 0) {
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSet(res, OBJ_VAL(copyString("status", 6)), OBJ_VAL(copyString("ok", 2)));
        dictSet(res, OBJ_VAL(copyString("cache_status", 12)), OBJ_VAL(copyString("HIT", 3)));
        dictSet(res, OBJ_VAL(copyString("latency_ms", 10)), NUMBER_VAL(0.045));
        *outResult = pop();
        return true;
    }

    return false;
}

// -----------------------------------------------------------------------------
// 8. Workers Analytics Engine (edge.Analytics)
// -----------------------------------------------------------------------------

Value edgeAnalyticsNative(int argc, Value* args) {
    const char* dsName = (argc >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "API_TELEMETRY";
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("EdgeAnalytics", 13)));
    dictSet(d, OBJ_VAL(copyString("dataset", 7)), OBJ_VAL(copyString(dsName, (int)strlen(dsName))));
    return pop();
}

bool edgeAnalyticsDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (!IS_DICT(receiver)) return false;
    (void)args; (void)argCount;

    if (strcmp(methodName, "write_data_point") == 0) {
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSet(res, OBJ_VAL(copyString("status", 6)), OBJ_VAL(copyString("written", 7)));
        dictSet(res, OBJ_VAL(copyString("timestamp", 9)), INT_VAL(1725177600));
        *outResult = pop();
        return true;
    }

    if (strcmp(methodName, "query") == 0) {
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSet(res, OBJ_VAL(copyString("rows", 4)), OBJ_VAL(newList()));
        dictSet(res, OBJ_VAL(copyString("count", 5)), INT_VAL(0));
        *outResult = pop();
        return true;
    }

    return false;
}

// -----------------------------------------------------------------------------
// 9. Worker Service Bindings & RPC (edge.Service)
// -----------------------------------------------------------------------------

Value edgeServiceNative(int argc, Value* args) {
    const char* svcName = (argc >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "AUTH_SERVICE";
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("EdgeService", 11)));
    dictSet(d, OBJ_VAL(copyString("service", 7)), OBJ_VAL(copyString(svcName, (int)strlen(svcName))));
    return pop();
}

bool edgeServiceDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (!IS_DICT(receiver)) return false;

    if (strcmp(methodName, "fetch") == 0) {
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSet(res, OBJ_VAL(copyString("status", 6)), INT_VAL(200));
        dictSet(res, OBJ_VAL(copyString("body", 4)), OBJ_VAL(copyString("Service RPC OK", 14)));
        *outResult = pop();
        return true;
    }

    if (strcmp(methodName, "rpc") == 0) {
        const char* rpcName = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "invoke";
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSet(res, OBJ_VAL(copyString("status", 6)), OBJ_VAL(copyString("rpc_ok", 6)));
        dictSet(res, OBJ_VAL(copyString("method", 6)), OBJ_VAL(copyString(rpcName, (int)strlen(rpcName))));
        dictSet(res, OBJ_VAL(copyString("result", 6)), OBJ_VAL(copyString("success", 7)));
        *outResult = pop();
        return true;
    }

    return false;
}

// -----------------------------------------------------------------------------
// 10. Workers Browser Rendering API (edge.Browser)
// -----------------------------------------------------------------------------

Value edgeBrowserNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("EdgeBrowser", 11)));
    dictSet(d, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("BrowserRendering", 16)));
    return pop();
}

bool edgeBrowserDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (!IS_DICT(receiver)) return false;

    if (strcmp(methodName, "screenshot") == 0) {
        const char* url = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "https://example.com";
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSet(res, OBJ_VAL(copyString("status", 6)), OBJ_VAL(copyString("captured", 8)));
        dictSet(res, OBJ_VAL(copyString("url", 3)), OBJ_VAL(copyString(url, (int)strlen(url))));
        dictSet(res, OBJ_VAL(copyString("format", 6)), OBJ_VAL(copyString("png", 3)));
        dictSet(res, OBJ_VAL(copyString("bytes", 5)), INT_VAL(4096));
        *outResult = pop();
        return true;
    }

    if (strcmp(methodName, "pdf") == 0) {
        const char* url = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "https://example.com";
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSet(res, OBJ_VAL(copyString("status", 6)), OBJ_VAL(copyString("generated", 9)));
        dictSet(res, OBJ_VAL(copyString("url", 3)), OBJ_VAL(copyString(url, (int)strlen(url))));
        dictSet(res, OBJ_VAL(copyString("format", 6)), OBJ_VAL(copyString("pdf", 3)));
        dictSet(res, OBJ_VAL(copyString("bytes", 5)), INT_VAL(8192));
        *outResult = pop();
        return true;
    }

    if (strcmp(methodName, "scrape") == 0) {
        const char* url = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "https://example.com";
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSet(res, OBJ_VAL(copyString("status", 6)), OBJ_VAL(copyString("parsed", 6)));
        dictSet(res, OBJ_VAL(copyString("url", 3)), OBJ_VAL(copyString(url, (int)strlen(url))));
        dictSet(res, OBJ_VAL(copyString("title", 5)), OBJ_VAL(copyString("Cloudflare Edge Browser", 23)));
        *outResult = pop();
        return true;
    }

    return false;
}
