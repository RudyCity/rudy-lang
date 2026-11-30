#include "rudy/web/web_framework.h"
#include "rudy/web/web_features.h"
#include "rudy/web/web_handlers.h"
#include "rudy/stdlib/builtin.h"
#include "rudy/stdlib/builtin_internal.h"
#include "rudy/web/http_server.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"
#include "rudy/web/web_async.h"
#include "rudy/web/web_backend.h"
#include "rudy/enterprise/edge_worker.h"
#include "rudy/enterprise/edge_services.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

void initWebFramework(void) {
    // Initialization hook
}

void freeWebFramework(void) {
    // Cleanup hook
}

// -----------------------------------------------------------------------------
// WebApp Route Registration Helper
// -----------------------------------------------------------------------------

static void appAddRouteWithMiddlewares(ObjDict* app, const char* method, const char* pattern, int mwCount, Value* mws, Value handler) {
    Value routesVal;
    if (!dictGetByCString(app, "routes", &routesVal) || !IS_LIST(routesVal)) {
        routesVal = OBJ_VAL(newList());
        dictSet(app, OBJ_VAL(copyString("routes", 6)), routesVal);
    }
    ObjList* rList = AS_LIST(routesVal);
    ObjDict* entry = newDict();
    push(OBJ_VAL(entry));
    dictSetByCString(entry, "method", OBJ_VAL(copyString(method, (int)strlen(method))));
    dictSetByCString(entry, "pattern", OBJ_VAL(copyString(pattern, (int)strlen(pattern))));
    dictSet(entry, OBJ_VAL(copyString("handler", 7)), handler);

    if (mwCount > 0 && mws) {
        ObjList* mwList = newList();
        push(OBJ_VAL(mwList));
        for (int i = 0; i < mwCount; i++) {
            listAppend(mwList, mws[i]);
        }
        dictSet(entry, OBJ_VAL(copyString("middlewares", 11)), OBJ_VAL(mwList));
        pop(); // mwList
    }

    listAppend(rList, OBJ_VAL(entry));
    pop(); // entry

    if (mwCount == 0 && pattern && !strchr(pattern, ':') && !strchr(pattern, '*') && !strchr(pattern, '?')) {
        Value staticRoutesVal;
        if (!dictGetByCString(app, "_static_routes", &staticRoutesVal) || !IS_DICT(staticRoutesVal)) {
            staticRoutesVal = OBJ_VAL(newDict());
            gcProtectTemp(staticRoutesVal); /* KI-27 (T33): root across key interning
                                             * + growth (swept mid-build) */
            dictSet(app, OBJ_VAL(copyString("_static_routes", 14)), staticRoutesVal);
            gcPopTemps(1); /* KI-27 (T33) */
        }
        ObjDict* staticDict = AS_DICT(staticRoutesVal);
        char fastKey[300];
        snprintf(fastKey, sizeof(fastKey), "%s %s", method ? method : "GET", pattern);
        dictSet(staticDict, OBJ_VAL(copyString(fastKey, (int)strlen(fastKey))), handler);
    }
}

static void appAddRoute(ObjDict* app, const char* method, const char* pattern, Value handler) {
    appAddRouteWithMiddlewares(app, method, pattern, 0, NULL, handler);
}

// -----------------------------------------------------------------------------
// WebSocket Routes (app.ws)
// -----------------------------------------------------------------------------
//
// WS routes live in their own "ws_routes" list; they never enter the HTTP
// route table, so a ws path can coexist with a GET handler on the same pattern
// and app.fetch() keeps its old HTTP semantics.

static void appAddWsRoute(ObjDict* app, const char* pattern, Value handler) {
    Value routesVal;
    if (!dictGetByCString(app, "ws_routes", &routesVal) || !IS_LIST(routesVal)) {
        ObjList* fresh = newList();
        push(OBJ_VAL(fresh)); /* root across the map insert */
        routesVal = OBJ_VAL(fresh);
        dictSetByCString(app, "ws_routes", routesVal);
        pop();
    }
    ObjList* list = AS_LIST(routesVal);
    ObjDict* entry = newDict();
    push(OBJ_VAL(entry));
    dictSetByCString(entry, "pattern", OBJ_VAL(copyString(pattern, (int)strlen(pattern))));
    dictSet(entry, OBJ_VAL(copyString("handler", 7)), handler);
    listAppend(list, OBJ_VAL(entry));
    pop();
}

// -----------------------------------------------------------------------------
// WebSocket Context Methods (c.send / c.close / c.message / ...)
// -----------------------------------------------------------------------------
//
// Only active on a WebContext built by the WS dispatcher (it carries the
// "_ws_sock" integer). Returning false leaves the name to the regular context
// methods, so "text" still builds an HTTP response outside a WS session.

static bool webWsContextDispatch(ObjDict* c, const char* methodName, int argCount, Value* args, Value* outResult) {
    Value sockVal;
    if (!dictGetByCString(c, "_ws_sock", &sockVal) || !IS_INT(sockVal)) return false;
    int64_t sock = (int64_t)AS_INT(sockVal);

    if (strcmp(methodName, "send") == 0 || strcmp(methodName, "send_text") == 0 ||
        strcmp(methodName, "send_binary") == 0) {
        int opcode = (strcmp(methodName, "send_binary") == 0) ? 0x2 : 0x1;
        const char* data = "";
        size_t len = 0;
        char* dyn = NULL;
        if (argCount >= 1) {
            if (IS_STRING(args[0])) {
                data = AS_CSTRING(args[0]);
                len = (size_t)AS_STRING(args[0])->length;
            } else if (!IS_NONE(args[0])) {
                dyn = valueToStringAlloc(args[0]);
                if (dyn != NULL) {
                    data = dyn;
                    len = strlen(dyn);
                }
            }
        }
        bool ok = httpWsSend(sock, opcode, data, len);
        if (dyn != NULL) free(dyn);
        *outResult = BOOL_VAL(ok);
        return true;
    }

    if (strcmp(methodName, "close") == 0) {
        int code = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 1000;
        const char* reason = (argCount >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "";
        bool ok = httpWsClose(sock, code, reason);
        dictSetByCString(c, "_ws_open", BOOL_VAL(false));
        *outResult = BOOL_VAL(ok);
        return true;
    }

    if (strcmp(methodName, "message") == 0 || strcmp(methodName, "payload") == 0) {
        Value msg;
        if (dictGetByCString(c, "_ws_message", &msg)) {
            *outResult = msg;
        } else {
            *outResult = OBJ_VAL(copyString("", 0));
        }
        return true;
    }

    if (strcmp(methodName, "opcode") == 0) {
        Value op;
        *outResult = (dictGetByCString(c, "_ws_opcode", &op) && IS_INT(op)) ? op : INT_VAL(0);
        return true;
    }

    if (strcmp(methodName, "is_open") == 0) {
        Value openVal;
        bool open = (dictGetByCString(c, "_ws_open", &openVal) && IS_BOOL(openVal)) ? AS_BOOL(openVal) : true;
        *outResult = BOOL_VAL(open);
        return true;
    }

    if (strcmp(methodName, "binary") == 0) {
        Value op;
        bool isBinary = (dictGetByCString(c, "_ws_opcode", &op) && IS_INT(op) && AS_INT(op) == 0x2);
        if (!isBinary) {
            *outResult = NONE_VAL;
            return true;
        }
        Value msg;
        *outResult = dictGetByCString(c, "_ws_message", &msg) ? msg : OBJ_VAL(copyString("", 0));
        return true;
    }

    /* c.text() with no arguments reads the inbound payload inside a WS handler;
     * c.text(value) keeps the HTTP response-builder meaning. */
    if (strcmp(methodName, "text") == 0 && argCount == 0) {
        Value msg;
        *outResult = dictGetByCString(c, "_ws_message", &msg) ? msg : OBJ_VAL(copyString("", 0));
        return true;
    }

    if (strcmp(methodName, "path") == 0) {
        Value reqVal;
        if (dictGetByCString(c, "req", &reqVal) && IS_DICT(reqVal)) {
            Value p;
            if (dictGetByCString(AS_DICT(reqVal), "path", &p)) {
                *outResult = p;
                return true;
            }
        }
        *outResult = OBJ_VAL(copyString("", 0));
        return true;
    }

    return false;
}

// -----------------------------------------------------------------------------
// Cloudflare Workers / Fetch Request Dispatcher (app.fetch / app.handle)
// -----------------------------------------------------------------------------

/* B-5: the cors middleware decides the allowed origin (allowlist match, or "*"
 * when no allowlist is configured, or "" when the origin was rejected). The
 * framework must use that decision instead of always writing "*". */
static void applyCorsOrigin(ObjDict* cDict, ObjDict* response) {
    if (!response) return;
    const char* origin = "*";
    Value originVal;
    if (cDict && dictGetByCString(cDict, "cors_allow_origin", &originVal) && IS_STRING(originVal)) {
        origin = AS_CSTRING(originVal);
    }
    if (origin[0] == '\0') return; /* rejected origin: emit no CORS header */
    dictSetByCString(response, "Access-Control-Allow-Origin",
                     OBJ_VAL(copyString(origin, (int)strlen(origin))));
}

Value webAppFetch(ObjDict* app, int argCount, Value* args) {
    if (argCount < 1) {
        return webJsonNative(0, NULL);
    }

    const char* method = "GET";
    const char* fullUrl = "/";
    ObjDict* inHeaders = NULL;
    Value bodyVal = NONE_VAL;
    /* B-5: the caller may supply the peer address (the live server does); it is
     * kept separate from headers so ip_filter never has to trust one. */
    const char* clientIp = NULL;
    Value clientIpVal;

    if (IS_STRING(args[0])) {
        fullUrl = AS_CSTRING(args[0]);
        if (argCount >= 2 && IS_DICT(args[1])) {
            ObjDict* opts = AS_DICT(args[1]);
            Value mVal, hVal, bVal;
            if (dictGetByCString(opts, "method", &mVal) && IS_STRING(mVal)) {
                method = AS_CSTRING(mVal);
            }
            if (dictGetByCString(opts, "headers", &hVal) && IS_DICT(hVal)) {
                inHeaders = AS_DICT(hVal);
            }
            if (dictGetByCString(opts, "body", &bVal)) {
                bodyVal = bVal;
            }
            if (dictGetByCString(opts, "client_ip", &clientIpVal) && IS_STRING(clientIpVal)) {
                clientIp = AS_CSTRING(clientIpVal);
            }
        }
    } else if (IS_DICT(args[0])) {
        ObjDict* reqObj = AS_DICT(args[0]);
        Value mVal, uVal, hVal, bVal;
        if (dictGetByCString(reqObj, "method", &mVal) && IS_STRING(mVal)) {
            method = AS_CSTRING(mVal);
        }
        if (dictGetByCString(reqObj, "url", &uVal) && IS_STRING(uVal)) {
            fullUrl = AS_CSTRING(uVal);
        }
        if (dictGetByCString(reqObj, "headers", &hVal) && IS_DICT(hVal)) {
            inHeaders = AS_DICT(hVal);
        }
        if (dictGetByCString(reqObj, "body", &bVal)) {
            bodyVal = bVal;
        }
        if (dictGetByCString(reqObj, "remote_addr", &clientIpVal) && IS_STRING(clientIpVal)) {
            clientIp = AS_CSTRING(clientIpVal);
        } else if (dictGetByCString(reqObj, "client_ip", &clientIpVal) && IS_STRING(clientIpVal)) {
            clientIp = AS_CSTRING(clientIpVal);
        }
    }

    char pathBuf[256];
    char queryBuf[512];
    pathBuf[0] = '\0';
    queryBuf[0] = '\0';

    const char* qMark = strchr(fullUrl, '?');
    if (qMark) {
        size_t pLen = (size_t)(qMark - fullUrl);
        if (pLen > 255) pLen = 255;
        strncpy(pathBuf, fullUrl, pLen);
        pathBuf[pLen] = '\0';
        strncpy(queryBuf, qMark + 1, sizeof(queryBuf) - 1);
        queryBuf[sizeof(queryBuf) - 1] = '\0';
    } else {
        strncpy(pathBuf, fullUrl, sizeof(pathBuf) - 1);
        pathBuf[sizeof(pathBuf) - 1] = '\0';
    }

    // Root container: cDict protects all nested structures from GC
    ObjDict* cDict = newDict();
    push(OBJ_VAL(cDict));
    dictSetByCString(cDict, "_type", OBJ_VAL(copyString("WebContext", 10)));
    dictSetByCString(cDict, "type", OBJ_VAL(copyString("WebContext", 10)));
    dictSet(cDict, OBJ_VAL(copyString("res_status", 10)), INT_VAL(200));

    ObjDict* resHeaders = newDict();
    push(OBJ_VAL(resHeaders));
    dictSet(cDict, OBJ_VAL(copyString("res_headers", 11)), OBJ_VAL(resHeaders));

    ObjDict* queryDict = newDict();
    push(OBJ_VAL(queryDict));
    parseQueryString(queryBuf, queryDict);

    ObjDict* paramsDict = newDict();
    push(OBJ_VAL(paramsDict));
    ObjDict* headersDict = (inHeaders != NULL) ? inHeaders : newDict();
    push(OBJ_VAL(headersDict));

    ObjDict* reqDict = newDict();
    push(OBJ_VAL(reqDict));
    dictSetByCString(reqDict, "_type", OBJ_VAL(copyString("WebRequest", 10)));
    dictSetByCString(reqDict, "type", OBJ_VAL(copyString("WebRequest", 10)));
    dictSetByCString(reqDict, "method", OBJ_VAL(copyString(method, (int)strlen(method))));
    dictSetByCString(reqDict, "url", OBJ_VAL(copyString(fullUrl, (int)strlen(fullUrl))));
    dictSetByCString(reqDict, "path", OBJ_VAL(copyString(pathBuf, (int)strlen(pathBuf))));
    dictSet(reqDict, OBJ_VAL(copyString("query", 5)), OBJ_VAL(queryDict));
    dictSet(reqDict, OBJ_VAL(copyString("params", 6)), OBJ_VAL(paramsDict));
    dictSet(reqDict, OBJ_VAL(copyString("headers", 7)), OBJ_VAL(headersDict));
    dictSet(reqDict, OBJ_VAL(copyString("body", 4)), bodyVal);
    if (clientIp != NULL && clientIp[0] != '\0') {
        dictSetByCString(reqDict, "remote_addr",
                         OBJ_VAL(copyString(clientIp, (int)strlen(clientIp))));
    }

    dictSet(cDict, OBJ_VAL(copyString("req", 3)), OBJ_VAL(reqDict));
    pop(); // reqDict
    pop(); // headersDict
    pop(); // paramsDict
    pop(); // queryDict
    pop(); // resHeaders

    if (strcmp(method, "OPTIONS") == 0) {
        /* B-5: run the cors middleware's decision first so a preflight honours
         * the origin allowlist instead of always answering "*". */
        Value optMwVal;
        if (dictGetByCString(app, "middlewares", &optMwVal) && IS_LIST(optMwVal)) {
            ObjList* optMwList = AS_LIST(optMwVal);
            for (int mi = 0; mi < optMwList->items.count; mi++) {
                Value item = optMwList->items.values[mi];
                if (!IS_DICT(item)) continue;
                Value nameVal;
                if (dictGetByCString(AS_DICT(item), "name", &nameVal) && IS_STRING(nameVal) &&
                    strcmp(AS_CSTRING(nameVal), "cors") == 0) {
                    Value ignored = NONE_VAL;
                    (void)webEvaluateBuiltinMiddleware(AS_DICT(item), method, pathBuf, headersDict,
                                                       resHeaders, cDict, true, &ignored);
                }
            }
        }
        ObjDict* optRes = newDict();
        push(OBJ_VAL(optRes));
        dictSet(optRes, OBJ_VAL(copyString("status", 6)), INT_VAL(204));
        applyCorsOrigin(cDict, optRes);
        dictSetByCString(optRes, "Access-Control-Allow-Methods", OBJ_VAL(copyString("GET, POST, PUT, DELETE, PATCH, OPTIONS, HEAD", 44)));
        dictSetByCString(optRes, "Access-Control-Allow-Headers", OBJ_VAL(copyString("*", 1)));
        dictSetByCString(optRes, "body", OBJ_VAL(copyString("", 0)));
        pop(); // optRes
        pop(); // cDict
        return OBJ_VAL(optRes);
    }

    bool corsEnabled = false;
    Value mwVal;
    if (dictGetByCString(app, "middlewares", &mwVal) && IS_LIST(mwVal)) {
        ObjList* mwList = AS_LIST(mwVal);
        for (int i = 0; i < mwList->items.count; i++) {
            Value item = mwList->items.values[i];
            if (IS_DICT(item)) {
                ObjDict* d = AS_DICT(item);
                Value nameVal;
                if (dictGetByCString(d, "name", &nameVal) && IS_STRING(nameVal)) {
                    if (strcmp(AS_CSTRING(nameVal), "cors") == 0) corsEnabled = true;
                    Value earlyMwResp = NONE_VAL;
                    if (webEvaluateBuiltinMiddleware(d, method, pathBuf, headersDict, resHeaders, cDict, corsEnabled, &earlyMwResp)) {
                        if (!IS_NONE(earlyMwResp)) {
                            pop(); // cDict
                            return earlyMwResp;
                        }
                    }
                }
                Value pfxVal, hVal;
                if (dictGetByCString(d, "prefix", &pfxVal) && IS_STRING(pfxVal) &&
                    dictGetByCString(d, "handler", &hVal)) {
                    if (strncmp(pathBuf, AS_CSTRING(pfxVal), strlen(AS_CSTRING(pfxVal))) == 0) {
                        Value cVal = OBJ_VAL(cDict);
                        Value mwRes = callRudyFunction(hVal, 1, &cVal);
                        if (IS_DICT(mwRes)) {
                            Value stVal;
                            if (dictGetByCString(AS_DICT(mwRes), "status", &stVal)) {
                                if (corsEnabled) applyCorsOrigin(cDict, AS_DICT(mwRes));
                                pop(); // cDict
                                return mwRes;
                            }
                        }
                    }
                }
            } else if (IS_FUNCTION(item) || IS_CLOSURE(item) || IS_NATIVE(item)) {
                Value cVal = OBJ_VAL(cDict);
                Value mwRes = callRudyFunction(item, 1, &cVal);
                if (IS_DICT(mwRes)) {
                    Value stVal;
                    if (dictGetByCString(AS_DICT(mwRes), "status", &stVal)) {
                        if (corsEnabled) applyCorsOrigin(cDict, AS_DICT(mwRes));
                        pop(); // cDict
                        return mwRes;
                    }
                }
            }
        }
    }

    Value routesVal;
    Value finalResponse = NONE_VAL;
    bool routeMatched = false;

    // Fast-path O(1) static route resolution
    Value staticRoutesVal;
    if (dictGetByCString(app, "_static_routes", &staticRoutesVal) && IS_DICT(staticRoutesVal)) {
        ObjDict* srd = AS_DICT(staticRoutesVal);
        char fastKey[300];
        snprintf(fastKey, sizeof(fastKey), "%s %s", method, pathBuf);
        Value fastHandler;
        if (dictGetByCString(srd, fastKey, &fastHandler)) {
            routeMatched = true;
            Value cVal = OBJ_VAL(cDict);
            finalResponse = callRudyFunction(fastHandler, 1, &cVal);
        } else {
            snprintf(fastKey, sizeof(fastKey), "ALL %s", pathBuf);
            if (dictGetByCString(srd, fastKey, &fastHandler)) {
                routeMatched = true;
                Value cVal = OBJ_VAL(cDict);
                finalResponse = callRudyFunction(fastHandler, 1, &cVal);
            } else if (strcmp(method, "HEAD") == 0) {
                snprintf(fastKey, sizeof(fastKey), "GET %s", pathBuf);
                if (dictGetByCString(srd, fastKey, &fastHandler)) {
                    routeMatched = true;
                    Value cVal = OBJ_VAL(cDict);
                    finalResponse = callRudyFunction(fastHandler, 1, &cVal);
                }
            }
        }
    }

    if (!routeMatched && dictGetByCString(app, "routes", &routesVal) && IS_LIST(routesVal)) {
        ObjList* rList = AS_LIST(routesVal);
        for (int i = 0; i < rList->items.count; i++) {
            Value rItem = rList->items.values[i];
            if (!IS_DICT(rItem)) continue;
            ObjDict* rd = AS_DICT(rItem);

            Value rmVal, rpVal, rhVal;
            if (!dictGetByCString(rd, "method", &rmVal) || !IS_STRING(rmVal)) continue;
            if (!dictGetByCString(rd, "pattern", &rpVal) || !IS_STRING(rpVal)) continue;
            if (!dictGetByCString(rd, "handler", &rhVal)) continue;

            const char* rMethod = AS_CSTRING(rmVal);
            const char* rPattern = AS_CSTRING(rpVal);

            bool isHead = (strcmp(method, "HEAD") == 0);
            if (strcmp(rMethod, "ALL") != 0 && !equalIgnoreCase(rMethod, method) && !(isHead && equalIgnoreCase(rMethod, "GET"))) {
                continue;
            }

            if (matchRoute(rPattern, pathBuf, paramsDict)) {
                routeMatched = true;
                Value routeMwsVal;
                bool routeGuardsPassed = true;
                if (dictGetByCString(rd, "middlewares", &routeMwsVal) && IS_LIST(routeMwsVal)) {
                    ObjList* rmList = AS_LIST(routeMwsVal);
                    for (int m = 0; m < rmList->items.count; m++) {
                        Value guardFn = rmList->items.values[m];
                        if (IS_FUNCTION(guardFn) || IS_CLOSURE(guardFn) || IS_NATIVE(guardFn)) {
                            Value cVal = OBJ_VAL(cDict);
                            Value gRes = callRudyFunction(guardFn, 1, &cVal);
                            if (IS_DICT(gRes)) {
                                Value stVal;
                                if (dictGetByCString(AS_DICT(gRes), "status", &stVal)) {
                                    if (corsEnabled) applyCorsOrigin(cDict, AS_DICT(gRes));
                                    finalResponse = gRes;
                                    routeGuardsPassed = false;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (routeGuardsPassed) {
                    Value cVal = OBJ_VAL(cDict);
                    finalResponse = callRudyFunction(rhVal, 1, &cVal);
                }
                break;
            }
        }
    }

    if (!routeMatched) {
        Value customNotFound;
        if (dictGetByCString(app, "_not_found", &customNotFound) &&
            (IS_FUNCTION(customNotFound) || IS_CLOSURE(customNotFound) || IS_NATIVE(customNotFound))) {
            Value cVal = OBJ_VAL(cDict);
            finalResponse = callRudyFunction(customNotFound, 1, &cVal);
        } else {
            ObjDict* nf = newDict();
            push(OBJ_VAL(nf));
            dictSet(nf, OBJ_VAL(copyString("status", 6)), INT_VAL(404));
            dictSetByCString(nf, "type", OBJ_VAL(copyString("application/json", 16)));

            ObjDict* errData = newDict();
            push(OBJ_VAL(errData));
            dictSetByCString(errData, "error", OBJ_VAL(copyString("Not Found", 9)));
            dictSet(errData, OBJ_VAL(copyString("status", 6)), INT_VAL(404));
            dictSetByCString(errData, "path", OBJ_VAL(copyString(pathBuf, (int)strlen(pathBuf))));

            dictSet(nf, OBJ_VAL(copyString("data", 4)), OBJ_VAL(errData));
            pop(); // errData
            dictSetByCString(nf, "body", OBJ_VAL(copyString("{\"error\":\"Not Found\"}", 21)));
            finalResponse = pop(); // nf
        }
    } else {
        if (IS_NONE(finalResponse)) {
            Value customOnError;
            if (dictGetByCString(app, "_on_error", &customOnError) &&
                (IS_FUNCTION(customOnError) || IS_CLOSURE(customOnError) || IS_NATIVE(customOnError))) {
                Value errArgs[2];
                errArgs[0] = OBJ_VAL(copyString("Internal Server Error", 21));
                errArgs[1] = OBJ_VAL(cDict);
                finalResponse = callRudyFunction(customOnError, 2, errArgs);
            }
        }

        if (IS_DICT(finalResponse)) {
            ObjDict* resD = AS_DICT(finalResponse);
            Value stCheck;
            if (!dictGetByCString(resD, "status", &stCheck)) {
                dictSet(resD, OBJ_VAL(copyString("status", 6)), INT_VAL(200));
            }
        } else if (IS_STRING(finalResponse)) {
            ObjDict* txtRes = newDict();
            push(OBJ_VAL(txtRes));
            dictSet(txtRes, OBJ_VAL(copyString("status", 6)), INT_VAL(200));
            dictSetByCString(txtRes, "type", OBJ_VAL(copyString("text/plain", 10)));
            dictSet(txtRes, OBJ_VAL(copyString("body", 4)), finalResponse);
            finalResponse = pop();
        } else if (IS_NONE(finalResponse)) {
            Value customStatus;
            int stCode = 200;
            if (dictGetByCString(cDict, "res_status", &customStatus) && IS_INT(customStatus)) {
                stCode = (int)AS_INT(customStatus);
            }
            ObjDict* emptyRes = newDict();
            push(OBJ_VAL(emptyRes));
            dictSet(emptyRes, OBJ_VAL(copyString("status", 6)), INT_VAL(stCode));
            dictSetByCString(emptyRes, "type", OBJ_VAL(copyString("text/plain", 10)));
            dictSetByCString(emptyRes, "body", OBJ_VAL(copyString("", 0)));
            finalResponse = pop();
        } else {
            ObjDict* jsonRes = newDict();
            push(OBJ_VAL(jsonRes));
            dictSet(jsonRes, OBJ_VAL(copyString("status", 6)), INT_VAL(200));
            dictSetByCString(jsonRes, "type", OBJ_VAL(copyString("application/json", 16)));
            dictSet(jsonRes, OBJ_VAL(copyString("data", 4)), finalResponse);
            finalResponse = pop();
        }
    }

    bool t32RootRes = IS_DICT(finalResponse);
    if (t32RootRes) push(finalResponse); /* T32: root across body/CORS/header-copy growth */

    if (strcmp(method, "HEAD") == 0 && IS_DICT(finalResponse)) {
        dictSetByCString(AS_DICT(finalResponse), "body", OBJ_VAL(copyString("", 0)));
    }

    if (corsEnabled && IS_DICT(finalResponse)) applyCorsOrigin(cDict, AS_DICT(finalResponse));

    if (IS_DICT(finalResponse)) {
        for (int i = 0; i < resHeaders->capacity; i++) {
            if (resHeaders->entries[i].isOccupied && !resHeaders->entries[i].isTombstone) {
                dictSet(AS_DICT(finalResponse), resHeaders->entries[i].key, resHeaders->entries[i].value);
            }
        }
    }

    if (t32RootRes) pop(); /* T32: finalResponse */
    pop(); // cDict
    return finalResponse;
}

// -----------------------------------------------------------------------------
// Method Dispatchers: WebApp, WebContext, WebRequest
// -----------------------------------------------------------------------------

static bool registerRouteWithMiddlewares(ObjDict* app, const char* method, int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0])) return false;
    const char* pattern = AS_CSTRING(args[0]);
    Value handler = args[argCount - 1];
    int mwCount = argCount - 2;
    Value* mws = (mwCount > 0) ? &args[1] : NULL;
    appAddRouteWithMiddlewares(app, method, pattern, mwCount, mws, handler);
    return true;
}

bool webAppDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (!IS_DICT(receiver)) return false;
    ObjDict* app = AS_DICT(receiver);

    if (strcmp(methodName, "get") == 0) {
        registerRouteWithMiddlewares(app, "GET", argCount, args);
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "post") == 0) {
        registerRouteWithMiddlewares(app, "POST", argCount, args);
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "put") == 0) {
        registerRouteWithMiddlewares(app, "PUT", argCount, args);
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "delete") == 0) {
        registerRouteWithMiddlewares(app, "DELETE", argCount, args);
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "patch") == 0) {
        registerRouteWithMiddlewares(app, "PATCH", argCount, args);
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "all") == 0) {
        registerRouteWithMiddlewares(app, "ALL", argCount, args);
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "group") == 0) {
        const char* pfx = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "";
        *outResult = OBJ_VAL(createWebGroup(app, pfx));
        return true;
    }
    if (strcmp(methodName, "static") == 0) {
        if (argCount >= 2 && IS_STRING(args[0]) && IS_STRING(args[1])) {
            const char* pfx = AS_CSTRING(args[0]);
            char patternBuf[256];
            snprintf(patternBuf, sizeof(patternBuf), "%s/*", pfx);
            appAddRoute(app, "GET", patternBuf, args[1]);
        }
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "serve_spa") == 0) {
        if (argCount >= 1 && IS_STRING(args[0])) {
            appAddRoute(app, "GET", "/*", args[0]);
        }
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "enable_swagger") == 0) {
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "test_client") == 0) {
        *outResult = webTestClientNative(1, &receiver);
        return true;
    }
    if (strcmp(methodName, "route") == 0) {
        if (argCount >= 3 && IS_STRING(args[0]) && IS_STRING(args[1])) {
            appAddRoute(app, AS_CSTRING(args[0]), AS_CSTRING(args[1]), args[2]);
        }
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "ws") == 0) {
        /* app.ws(pattern, handler) - a single handler argument defaults to
         * the catch-all route pattern so app.ws(my_handler) is valid. */
        if (argCount >= 2 && IS_STRING(args[0])) {
            appAddWsRoute(app, AS_CSTRING(args[0]), args[1]);
        } else if (argCount >= 1 &&
                   (IS_FUNCTION(args[0]) || IS_CLOSURE(args[0]) || IS_NATIVE(args[0]))) {
            appAddWsRoute(app, "/*", args[0]);
        }
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "use") == 0) {
        Value mwVal;
        if (!dictGetByCString(app, "middlewares", &mwVal) || !IS_LIST(mwVal)) {
            mwVal = OBJ_VAL(newList());
            dictSet(app, OBJ_VAL(copyString("middlewares", 11)), mwVal);
        }
        ObjList* mwList = AS_LIST(mwVal);
        if (argCount == 1) {
            listAppend(mwList, args[0]);
        } else if (argCount >= 2) {
            ObjDict* entry = newDict();
            push(OBJ_VAL(entry));
            dictSet(entry, OBJ_VAL(copyString("prefix", 6)), args[0]);
            dictSet(entry, OBJ_VAL(copyString("handler", 7)), args[1]);
            listAppend(mwList, OBJ_VAL(entry));
            pop();
        }
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "fetch") == 0 || strcmp(methodName, "handle") == 0) {
        *outResult = webAppFetch(app, argCount, args);
        return true;
    }
    Value typeVal;
    bool isWebApp = (dictGetByCString(app, "_type", &typeVal) && IS_STRING(typeVal) && strcmp(AS_CSTRING(typeVal), "WebApp") == 0);

    if (strcmp(methodName, "listen") == 0 || strcmp(methodName, "serve") == 0 || strcmp(methodName, "start") == 0) {
        if (!isWebApp) {
            return false;
        }
        int port = 8080;
        if (argCount >= 1 && IS_INT(args[0])) {
            port = (int)AS_INT(args[0]);
            dictSet(app, OBJ_VAL(copyString("port", 4)), args[0]);
        } else {
            Value pVal;
            if (dictGetByCString(app, "port", &pVal) && IS_INT(pVal)) {
                port = (int)AS_INT(pVal);
            }
        }
        bool ok = startHttpServerBackground(port, receiver);
        dictSet(app, OBJ_VAL(copyString("is_running", 10)), BOOL_VAL(ok));
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "stop") == 0 || strcmp(methodName, "close") == 0) {
        if (!isWebApp) {
            return false;
        }
        stopHttpServer();
        dictSet(app, OBJ_VAL(copyString("is_running", 10)), BOOL_VAL(false));
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "is_listening") == 0 || strcmp(methodName, "is_running") == 0) {
        if (!isWebApp) {
            return false;
        }
        *outResult = BOOL_VAL(isHttpServerListening());
        return true;
    }
    if (strcmp(methodName, "scheduled") == 0) {
        if (argCount >= 1) dictSet(app, OBJ_VAL(copyString("_scheduled", 10)), args[0]);
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "queue") == 0) {
        if (argCount >= 1) dictSet(app, OBJ_VAL(copyString("_queue", 6)), args[0]);
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "on_error") == 0 || strcmp(methodName, "onError") == 0) {
        if (argCount >= 1) dictSet(app, OBJ_VAL(copyString("_on_error", 9)), args[0]);
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "not_found") == 0 || strcmp(methodName, "notFound") == 0) {
        if (argCount >= 1) dictSet(app, OBJ_VAL(copyString("_not_found", 10)), args[0]);
        *outResult = receiver;
        return true;
    }

    return false;
}

bool webContextDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (!IS_DICT(receiver)) return false;
    ObjDict* c = AS_DICT(receiver);

    if (webWsContextDispatch(c, methodName, argCount, args, outResult)) {
        return true;
    }

    if (strcmp(methodName, "param") == 0) {
        if (argCount < 1) { *outResult = NONE_VAL; return true; }
        Value reqVal;
        if (dictGetByCString(c, "req", &reqVal) && IS_DICT(reqVal)) {
            Value paramsVal;
            if (dictGetByCString(AS_DICT(reqVal), "params", &paramsVal) && IS_DICT(paramsVal)) {
                Value v;
                if (dictGet(AS_DICT(paramsVal), args[0], &v)) {
                    *outResult = v;
                    return true;
                }
            }
        }
        *outResult = NONE_VAL;
        return true;
    }

    if (strcmp(methodName, "query") == 0) {
        Value reqVal;
        if (!dictGetByCString(c, "req", &reqVal) || !IS_DICT(reqVal)) {
            *outResult = NONE_VAL;
            return true;
        }
        Value qVal;
        if (!dictGetByCString(AS_DICT(reqVal), "query", &qVal) || !IS_DICT(qVal)) {
            *outResult = NONE_VAL;
            return true;
        }
        if (argCount == 0) {
            *outResult = qVal;
            return true;
        }
        Value v;
        if (dictGet(AS_DICT(qVal), args[0], &v)) {
            *outResult = v;
            return true;
        }
        *outResult = NONE_VAL;
        return true;
    }

    if (strcmp(methodName, "header") == 0) {
        Value reqVal;
        if (!dictGetByCString(c, "req", &reqVal) || !IS_DICT(reqVal)) {
            *outResult = NONE_VAL;
            return true;
        }
        Value hVal;
        if (!dictGetByCString(AS_DICT(reqVal), "headers", &hVal) || !IS_DICT(hVal)) {
            *outResult = NONE_VAL;
            return true;
        }
        if (argCount == 0) {
            *outResult = hVal;
            return true;
        }
        Value v;
        if (dictGet(AS_DICT(hVal), args[0], &v)) {
            *outResult = v;
            return true;
        }
        *outResult = NONE_VAL;
        return true;
    }

    if (strcmp(methodName, "json") == 0) {
        Value res = webJsonNative(argCount, args);
        push(res); /* T32: root across header-copy growth */
        if (IS_DICT(res)) {
            Value rhVal;
            if (dictGetByCString(c, "res_headers", &rhVal) && IS_DICT(rhVal)) {
                ObjDict* rh = AS_DICT(rhVal);
                for (int i = 0; i < rh->capacity; i++) {
                    if (rh->entries[i].isOccupied && !rh->entries[i].isTombstone) {
                        dictSet(AS_DICT(res), rh->entries[i].key, rh->entries[i].value);
                    }
                }
            }
        }
        pop(); /* T32: res */
        *outResult = res;
        return true;
    }

    if (strcmp(methodName, "text") == 0) {
        Value res = webTextNative(argCount, args);
        push(res); /* T32: root across header-copy growth */
        if (IS_DICT(res)) {
            Value rhVal;
            if (dictGetByCString(c, "res_headers", &rhVal) && IS_DICT(rhVal)) {
                ObjDict* rh = AS_DICT(rhVal);
                for (int i = 0; i < rh->capacity; i++) {
                    if (rh->entries[i].isOccupied && !rh->entries[i].isTombstone) {
                        dictSet(AS_DICT(res), rh->entries[i].key, rh->entries[i].value);
                    }
                }
            }
        }
        pop(); /* T32: res */
        *outResult = res;
        return true;
    }

    if (strcmp(methodName, "html") == 0) {
        Value res = webHtmlNative(argCount, args);
        push(res); /* T32: root across header-copy growth */
        if (IS_DICT(res)) {
            Value rhVal;
            if (dictGetByCString(c, "res_headers", &rhVal) && IS_DICT(rhVal)) {
                ObjDict* rh = AS_DICT(rhVal);
                for (int i = 0; i < rh->capacity; i++) {
                    if (rh->entries[i].isOccupied && !rh->entries[i].isTombstone) {
                        dictSet(AS_DICT(res), rh->entries[i].key, rh->entries[i].value);
                    }
                }
            }
        }
        pop(); /* T32: res */
        *outResult = res;
        return true;
    }

    if (strcmp(methodName, "redirect") == 0) {
        *outResult = webRedirectNative(argCount, args);
        return true;
    }

    if (strcmp(methodName, "set") == 0) {
        if (argCount >= 2) {
            Value rhVal;
            if (dictGetByCString(c, "res_headers", &rhVal) && IS_DICT(rhVal)) {
                dictSet(AS_DICT(rhVal), args[0], args[1]);
            }
        }
        *outResult = receiver;
        return true;
    }

    if (strcmp(methodName, "status") == 0) {
        if (argCount >= 1 && IS_INT(args[0])) {
            dictSetByCString(c, "res_status", args[0]); /* T32 */
        }
        *outResult = receiver;
        return true;
    }

    if (strcmp(methodName, "body") == 0) {
        Value reqVal;
        if (dictGetByCString(c, "req", &reqVal) && IS_DICT(reqVal)) {
            Value bVal;
            if (dictGetByCString(AS_DICT(reqVal), "body", &bVal)) {
                *outResult = bVal;
                return true;
            }
        }
        *outResult = NONE_VAL;
        return true;
    }

    if (strcmp(methodName, "env") == 0) {
        if (argCount < 1 || !IS_STRING(args[0])) {
            *outResult = (argCount >= 2) ? args[1] : NONE_VAL;
            return true;
        }
        Value reqVal;
        if (dictGetByCString(c, "req", &reqVal) && IS_DICT(reqVal)) {
            Value envDict;
            if (dictGetByCString(AS_DICT(reqVal), "env", &envDict) && IS_DICT(envDict)) {
                Value val;
                if (dictGet(AS_DICT(envDict), args[0], &val)) {
                    *outResult = val;
                    return true;
                }
            }
        }
        const char* envK = AS_CSTRING(args[0]);
        char* sysVal = getenv(envK);
        if (sysVal != NULL) {
            *outResult = OBJ_VAL(copyString(sysVal, (int)strlen(sysVal)));
            return true;
        }
        *outResult = (argCount >= 2) ? args[1] : NONE_VAL;
        return true;
    }

    if (strcmp(methodName, "var") == 0) {
        if (argCount < 1) { *outResult = NONE_VAL; return true; }
        Value varsVal;
        ObjDict* vars = NULL;
        if (dictGetByCString(c, "_vars", &varsVal) && IS_DICT(varsVal)) {
            vars = AS_DICT(varsVal);
        } else {
            vars = newDict();
            push(OBJ_VAL(vars));
            dictSet(c, OBJ_VAL(copyString("_vars", 5)), OBJ_VAL(vars));
            pop();
        }
        if (argCount >= 2) {
            dictSet(vars, args[0], args[1]);
            *outResult = receiver;
            return true;
        }
        Value v;
        if (dictGet(vars, args[0], &v)) {
            *outResult = v;
            return true;
        }
        *outResult = NONE_VAL;
        return true;
    }

    if (webContextFeatureDispatch(c, methodName, argCount, args, outResult)) {
        return true;
    }

    return edgeContextDispatchMethod(c, methodName, argCount, args, outResult);
}

// -----------------------------------------------------------------------------
// web.App() Factory
// -----------------------------------------------------------------------------

static Value webAppNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjDict* app = newDict();
    push(OBJ_VAL(app));

    dictSetByCString(app, "_type", OBJ_VAL(copyString("WebApp", 6)));
    dictSetByCString(app, "type", OBJ_VAL(copyString("WebApp", 6)));
    dictSetByCString(app, "routes", OBJ_VAL(newList()));
    dictSetByCString(app, "middlewares", OBJ_VAL(newList()));
    dictSet(app, OBJ_VAL(copyString("port", 4)), INT_VAL(8080));
    dictSetByCString(app, "name", OBJ_VAL(copyString("RudyWebApp", 10)));

    return pop();
}

// -----------------------------------------------------------------------------
// Module Initialization
// -----------------------------------------------------------------------------

Value createWebModule(void) {
    ObjDict* mod = newDict();
    push(OBJ_VAL(mod));

    dictSetByCString(mod, "name", OBJ_VAL(copyString("web", 3)));
    dictSetByCString(mod, "version", OBJ_VAL(copyString(RUDY_VERSION, (int)strlen(RUDY_VERSION))));

    ObjModule* m = getOrCreateModule("web");
    tableSet(&m->globals, copyString("name", 4), OBJ_VAL(copyString("web", 3)));
    tableSet(&m->globals, copyString("version", 7), OBJ_VAL(copyString(RUDY_VERSION, (int)strlen(RUDY_VERSION))));
    defineNativeInTable(&m->globals, "App", webAppNative, 0);
    defineNativeInTable(&m->globals, "json", webJsonNative, -1);
    defineNativeInTable(&m->globals, "html", webHtmlNative, -1);
    defineNativeInTable(&m->globals, "text", webTextNative, -1);
    defineNativeInTable(&m->globals, "redirect", webRedirectNative, -1);
    defineNativeInTable(&m->globals, "cors", webCorsNative, -1);
    defineNativeInTable(&m->globals, "logger", webLoggerNative, 0);
    defineNativeInTable(&m->globals, "helmet", webHelmetNative, 0);
    defineNativeInTable(&m->globals, "secure_headers", webSecureHeadersNative, 0);
    defineNativeInTable(&m->globals, "csrf", webCsrfNative, 0);
    defineNativeInTable(&m->globals, "csrf_token", webCsrfTokenNative, 0);
    defineNativeInTable(&m->globals, "basic_auth", webBasicAuthNative, -1);
    defineNativeInTable(&m->globals, "session", webSessionNative, -1);
    defineNativeInTable(&m->globals, "rate_limit", webRateLimitNative, -1);
    defineNativeInTable(&m->globals, "body_limit", webBodyLimitNative, -1);
    defineNativeInTable(&m->globals, "timeout", webTimeoutNative, -1);
    defineNativeInTable(&m->globals, "compress", webCompressNative, -1);
    defineNativeInTable(&m->globals, "validate", webValidateNative, 2);
    defineNativeInTable(&m->globals, "render", webRenderNative, -1);
    defineNativeInTable(&m->globals, "swagger_ui", webSwaggerUiNative, -1);
    defineNativeInTable(&m->globals, "test_client", webTestClientNative, 1);
    defineNativeInTable(&m->globals, "mime_type", webMimeTypeNative, 1);
    defineNativeInTable(&m->globals, "static_file", webStaticFileNative, 1);
    defineNativeInTable(&m->globals, "timing", webTimingNative, 0);
    defineNativeInTable(&m->globals, "bearer_auth", webBearerAuthNative, -1);
    defineNativeInTable(&m->globals, "jwt_auth", webJwtAuthNative, -1);
    defineNativeInTable(&m->globals, "request_id", webRequestIdNative, -1);
    defineNativeInTable(&m->globals, "ip_filter", webIpFilterNative, 1);
    defineNativeInTable(&m->globals, "openapi_spec", webOpenApiSpecNative, 0);
    defineNativeInTable(&m->globals, "match_route", webMatchRouteNative, 2);
    defineNativeInTable(&m->globals, "sse_event", webSseEventNative, -1);

    return pop();
}


