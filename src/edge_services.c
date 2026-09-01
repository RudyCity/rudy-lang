#include "rudy/edge_services.h"
#include "rudy/builtin.h"
#include "rudy/builtin_internal.h"
#include "rudy/memory.h"
#include "rudy/object.h"
#include "rudy/table.h"
#include "rudy/vm.h"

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
