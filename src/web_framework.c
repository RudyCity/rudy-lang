#include "rudy/web_framework.h"
#include "rudy/web_features.h"
#include "rudy/web_handlers.h"
#include "rudy/builtin.h"
#include "rudy/builtin_internal.h"
#include "rudy/http_server.h"
#include "rudy/memory.h"
#include "rudy/object.h"
#include "rudy/value.h"
#include "rudy/vm.h"
#include "rudy/web_async.h"
#include "rudy/edge_worker.h"
#include "rudy/edge_services.h"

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
// Routing & String Utilities
// -----------------------------------------------------------------------------

static bool equalIgnoreCase(const char* a, const char* b) {
    if (!a || !b) return false;
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return false;
        a++;
        b++;
    }
    return *a == *b;
}

static bool matchRoute(const char* pattern, const char* path, ObjDict* paramsDict) {
    if (!pattern || !path) return false;
    if (strcmp(pattern, "*") == 0 || strcmp(pattern, "/*") == 0) return true;
    if (strcmp(pattern, path) == 0) return true;

    const char* p = pattern;
    const char* u = path;

    while (*p && *u) {
        if (*p == '/' && *u == '/') {
            p++;
            u++;
            continue;
        }

        if (*p == '*') {
            if (paramsDict) {
                dictSet(paramsDict, OBJ_VAL(copyString("wildcard", 8)),
                        OBJ_VAL(copyString(u, (int)strlen(u))));
            }
            return true;
        }

        if (*p == ':') {
            p++;
            char keyBuf[64];
            int kLen = 0;
            bool isNumericOnly = false;

            while (*p && *p != '/' && kLen < 63) {
                if (*p == '?') {
                    p++;
                    break;
                }
                if (*p == '{' || *p == ':') {
                    while (*p && *p != '/' && *p != '}') {
                        if (*p == 'd' || *p == 'i') isNumericOnly = true;
                        p++;
                    }
                    if (*p == '}') p++;
                    break;
                }
                keyBuf[kLen++] = *p++;
            }
            keyBuf[kLen] = '\0';

            char valBuf[256];
            int vLen = 0;
            while (*u && *u != '/' && vLen < 255) {
                valBuf[vLen++] = *u++;
            }
            valBuf[vLen] = '\0';

            if (isNumericOnly && vLen > 0) {
                for (int n = 0; n < vLen; n++) {
                    if (!isdigit((unsigned char)valBuf[n])) return false;
                }
            }

            if (paramsDict && vLen > 0) {
                dictSet(paramsDict, OBJ_VAL(copyString(keyBuf, kLen)),
                        OBJ_VAL(copyString(valBuf, vLen)));
            }
        } else {
            if (*p != *u) return false;
            p++;
            u++;
        }
    }

    while (*p == '/') p++;
    while (*u == '/') u++;

    if (*p == ':') {
        const char* checkOpt = strchr(p, '?');
        if (checkOpt) return true;
    }

    if (*p == '*' && *(p + 1) == '\0') return true;

    return (*p == '\0' && *u == '\0');
}

// -----------------------------------------------------------------------------
// WebApp Route Registration Helper
// -----------------------------------------------------------------------------

static void appAddRoute(ObjDict* app, const char* method, const char* pattern, Value handler) {
    Value routesVal;
    if (!dictGetByCString(app, "routes", &routesVal) || !IS_LIST(routesVal)) {
        routesVal = OBJ_VAL(newList());
        dictSet(app, OBJ_VAL(copyString("routes", 6)), routesVal);
    }
    ObjList* rList = AS_LIST(routesVal);
    ObjDict* entry = newDict();
    push(OBJ_VAL(entry));
    dictSet(entry, OBJ_VAL(copyString("method", 6)), OBJ_VAL(copyString(method, (int)strlen(method))));
    dictSet(entry, OBJ_VAL(copyString("pattern", 7)), OBJ_VAL(copyString(pattern, (int)strlen(pattern))));
    dictSet(entry, OBJ_VAL(copyString("handler", 7)), handler);
    listAppend(rList, OBJ_VAL(entry));
    pop();
}

// -----------------------------------------------------------------------------
// Cloudflare Workers / Fetch Request Dispatcher (app.fetch / app.handle)
// -----------------------------------------------------------------------------

static Value webAppFetch(ObjDict* app, int argCount, Value* args) {
    if (argCount < 1) {
        return webJsonNative(0, NULL);
    }

    const char* method = "GET";
    const char* fullUrl = "/";
    ObjDict* inHeaders = NULL;
    Value bodyVal = NONE_VAL;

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
    dictSet(cDict, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("WebContext", 10)));
    dictSet(cDict, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("WebContext", 10)));
    dictSet(cDict, OBJ_VAL(copyString("res_status", 10)), INT_VAL(200));

    ObjDict* resHeaders = newDict();
    dictSet(cDict, OBJ_VAL(copyString("res_headers", 11)), OBJ_VAL(resHeaders));

    ObjDict* queryDict = newDict();
    parseQueryString(queryBuf, queryDict);

    ObjDict* paramsDict = newDict();
    ObjDict* headersDict = (inHeaders != NULL) ? inHeaders : newDict();

    ObjDict* reqDict = newDict();
    dictSet(reqDict, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("WebRequest", 10)));
    dictSet(reqDict, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("WebRequest", 10)));
    dictSet(reqDict, OBJ_VAL(copyString("method", 6)), OBJ_VAL(copyString(method, (int)strlen(method))));
    dictSet(reqDict, OBJ_VAL(copyString("url", 3)), OBJ_VAL(copyString(fullUrl, (int)strlen(fullUrl))));
    dictSet(reqDict, OBJ_VAL(copyString("path", 4)), OBJ_VAL(copyString(pathBuf, (int)strlen(pathBuf))));
    dictSet(reqDict, OBJ_VAL(copyString("query", 5)), OBJ_VAL(queryDict));
    dictSet(reqDict, OBJ_VAL(copyString("params", 6)), OBJ_VAL(paramsDict));
    dictSet(reqDict, OBJ_VAL(copyString("headers", 7)), OBJ_VAL(headersDict));
    dictSet(reqDict, OBJ_VAL(copyString("body", 4)), bodyVal);

    dictSet(cDict, OBJ_VAL(copyString("req", 3)), OBJ_VAL(reqDict));

    if (strcmp(method, "OPTIONS") == 0) {
        ObjDict* optRes = newDict();
        push(OBJ_VAL(optRes));
        dictSet(optRes, OBJ_VAL(copyString("status", 6)), INT_VAL(204));
        dictSet(optRes, OBJ_VAL(copyString("Access-Control-Allow-Origin", 27)), OBJ_VAL(copyString("*", 1)));
        dictSet(optRes, OBJ_VAL(copyString("Access-Control-Allow-Methods", 28)), OBJ_VAL(copyString("GET, POST, PUT, DELETE, PATCH, OPTIONS, HEAD", 45)));
        dictSet(optRes, OBJ_VAL(copyString("Access-Control-Allow-Headers", 28)), OBJ_VAL(copyString("*", 1)));
        dictSet(optRes, OBJ_VAL(copyString("body", 4)), OBJ_VAL(copyString("", 0)));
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
                    const char* nameStr = AS_CSTRING(nameVal);
                    if (strcmp(nameStr, "cors") == 0) {
                        corsEnabled = true;
                        dictSet(resHeaders, OBJ_VAL(copyString("Access-Control-Allow-Origin", 27)),
                                OBJ_VAL(copyString("*", 1)));
                    } else if (strcmp(nameStr, "helmet") == 0 || strcmp(nameStr, "secure_headers") == 0) {
                        dictSet(resHeaders, OBJ_VAL(copyString("X-Content-Type-Options", 22)), OBJ_VAL(copyString("nosniff", 7)));
                        dictSet(resHeaders, OBJ_VAL(copyString("X-Frame-Options", 15)), OBJ_VAL(copyString("DENY", 4)));
                        dictSet(resHeaders, OBJ_VAL(copyString("X-XSS-Protection", 16)), OBJ_VAL(copyString("1; mode=block", 13)));
                        dictSet(resHeaders, OBJ_VAL(copyString("Strict-Transport-Security", 25)), OBJ_VAL(copyString("max-age=31536000; includeSubDomains", 35)));
                        dictSet(resHeaders, OBJ_VAL(copyString("Content-Security-Policy", 23)), OBJ_VAL(copyString("default-src 'self'", 18)));
                        dictSet(resHeaders, OBJ_VAL(copyString("Referrer-Policy", 15)), OBJ_VAL(copyString("no-referrer", 11)));
                        dictSet(resHeaders, OBJ_VAL(copyString("X-Permitted-Cross-Domain-Policies", 33)), OBJ_VAL(copyString("none", 4)));
                    } else if (strcmp(nameStr, "basic_auth") == 0) {
                        Value userVal, passVal;
                        if (dictGetByCString(d, "username", &userVal) && IS_STRING(userVal) &&
                            dictGetByCString(d, "password", &passVal) && IS_STRING(passVal)) {
                            Value authHdr;
                            bool ok = false;
                            if (dictGetByCString(headersDict, "Authorization", &authHdr) && IS_STRING(authHdr)) {
                                ok = verifyBasicAuthHeader(AS_CSTRING(authHdr), AS_CSTRING(userVal), AS_CSTRING(passVal));
                            }
                            if (!ok) {
                                ObjDict* unauth = newDict();
                                push(OBJ_VAL(unauth));
                                dictSet(unauth, OBJ_VAL(copyString("status", 6)), INT_VAL(401));
                                dictSet(unauth, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("application/json", 16)));
                                dictSet(unauth, OBJ_VAL(copyString("body", 4)), OBJ_VAL(copyString("{\"error\":\"Unauthorized: Invalid Basic Auth\"}", 44)));
                                dictSet(unauth, OBJ_VAL(copyString("WWW-Authenticate", 16)), OBJ_VAL(copyString("Basic realm=\"Restricted\"", 24)));
                                if (corsEnabled) {
                                    dictSet(unauth, OBJ_VAL(copyString("Access-Control-Allow-Origin", 27)), OBJ_VAL(copyString("*", 1)));
                                }
                                pop(); // unauth
                                pop(); // cDict
                                return OBJ_VAL(unauth);
                            }
                        }
                    } else if (strcmp(nameStr, "body_limit") == 0) {
                        Value maxBVal;
                        if (dictGetByCString(d, "max_bytes", &maxBVal) && IS_INT(maxBVal)) {
                            int64_t maxB = AS_INT(maxBVal);
                            int64_t actualSize = 0;
                            if (IS_STRING(bodyVal)) actualSize = (int64_t)strlen(AS_CSTRING(bodyVal));
                            if (actualSize > maxB) {
                                ObjDict* pl = newDict();
                                push(OBJ_VAL(pl));
                                dictSet(pl, OBJ_VAL(copyString("status", 6)), INT_VAL(413));
                                dictSet(pl, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("application/json", 16)));
                                dictSet(pl, OBJ_VAL(copyString("body", 4)), OBJ_VAL(copyString("{\"error\":\"Payload Too Large\"}", 28)));
                                if (corsEnabled) {
                                    dictSet(pl, OBJ_VAL(copyString("Access-Control-Allow-Origin", 27)), OBJ_VAL(copyString("*", 1)));
                                }
                                pop(); // pl
                                pop(); // cDict
                                return OBJ_VAL(pl);
                            }
                        }
                    } else if (strcmp(nameStr, "timeout") == 0) {
                        Value msVal;
                        if (dictGetByCString(d, "ms", &msVal) && IS_INT(msVal)) {
                            char tHdr[64];
                            snprintf(tHdr, sizeof(tHdr), "%lldms", (long long)AS_INT(msVal));
                            dictSet(resHeaders, OBJ_VAL(copyString("X-Response-Timeout", 18)), OBJ_VAL(copyString(tHdr, (int)strlen(tHdr))));
                        }
                    } else if (strcmp(nameStr, "compress") == 0) {
                        dictSet(resHeaders, OBJ_VAL(copyString("Content-Encoding", 16)), OBJ_VAL(copyString("gzip", 4)));
                    } else if (strcmp(nameStr, "csrf") == 0) {
                        if (strcmp(method, "POST") == 0 || strcmp(method, "PUT") == 0 ||
                            strcmp(method, "DELETE") == 0 || strcmp(method, "PATCH") == 0) {
                            Value csrfHdr;
                            bool csrfOk = false;
                            if ((dictGetByCString(headersDict, "X-CSRF-Token", &csrfHdr) ||
                                 dictGetByCString(headersDict, "x-csrf-token", &csrfHdr) ||
                                 dictGetByCString(headersDict, "X-CSRF-TOKEN", &csrfHdr)) &&
                                IS_STRING(csrfHdr) && strlen(AS_CSTRING(csrfHdr)) > 0) {
                                csrfOk = true;
                            }
                            if (!csrfOk) {
                                ObjDict* forb = newDict();
                                push(OBJ_VAL(forb));
                                dictSet(forb, OBJ_VAL(copyString("status", 6)), INT_VAL(403));
                                dictSet(forb, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("application/json", 16)));
                                dictSet(forb, OBJ_VAL(copyString("body", 4)), OBJ_VAL(copyString("{\"error\":\"Forbidden: Invalid or missing CSRF token\"}", 50)));
                                if (corsEnabled) {
                                    dictSet(forb, OBJ_VAL(copyString("Access-Control-Allow-Origin", 27)), OBJ_VAL(copyString("*", 1)));
                                }
                                pop(); // forb
                                pop(); // cDict
                                return OBJ_VAL(forb);
                            }
                        }
                    } else if (strcmp(nameStr, "timing") == 0) {
                        dictSet(resHeaders, OBJ_VAL(copyString("Server-Timing", 13)), OBJ_VAL(copyString("edge;dur=0.02", 13)));
                    } else if (strcmp(nameStr, "bearer_auth") == 0) {
                        Value tokVal;
                        if (dictGetByCString(d, "token", &tokVal) && IS_STRING(tokVal)) {
                            const char* expTok = AS_CSTRING(tokVal);
                            Value authHdr;
                            bool authOk = false;
                            if (dictGetByCString(headersDict, "Authorization", &authHdr) && IS_STRING(authHdr)) {
                                const char* authStr = AS_CSTRING(authHdr);
                                if (strncmp(authStr, "Bearer ", 7) == 0 && strcmp(authStr + 7, expTok) == 0) {
                                    authOk = true;
                                }
                            }
                            if (!authOk) {
                                ObjDict* unauth = newDict();
                                push(OBJ_VAL(unauth));
                                dictSet(unauth, OBJ_VAL(copyString("status", 6)), INT_VAL(401));
                                dictSet(unauth, OBJ_VAL(copyString("body", 4)), OBJ_VAL(copyString("{\"error\":\"Unauthorized\"}", 24)));
                                if (corsEnabled) {
                                    dictSet(unauth, OBJ_VAL(copyString("Access-Control-Allow-Origin", 27)), OBJ_VAL(copyString("*", 1)));
                                }
                                pop(); // unauth
                                pop(); // cDict
                                return OBJ_VAL(unauth);
                            }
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
                                if (corsEnabled) {
                                    dictSet(AS_DICT(mwRes), OBJ_VAL(copyString("Access-Control-Allow-Origin", 27)),
                                            OBJ_VAL(copyString("*", 1)));
                                }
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
                        if (corsEnabled) {
                            dictSet(AS_DICT(mwRes), OBJ_VAL(copyString("Access-Control-Allow-Origin", 27)),
                                    OBJ_VAL(copyString("*", 1)));
                        }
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

    if (dictGetByCString(app, "routes", &routesVal) && IS_LIST(routesVal)) {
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
                Value cVal = OBJ_VAL(cDict);
                finalResponse = callRudyFunction(rhVal, 1, &cVal);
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
            dictSet(nf, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("application/json", 16)));

            ObjDict* errData = newDict();
            push(OBJ_VAL(errData));
            dictSet(errData, OBJ_VAL(copyString("error", 5)), OBJ_VAL(copyString("Not Found", 9)));
            dictSet(errData, OBJ_VAL(copyString("status", 6)), INT_VAL(404));
            dictSet(errData, OBJ_VAL(copyString("path", 4)), OBJ_VAL(copyString(pathBuf, (int)strlen(pathBuf))));

            dictSet(nf, OBJ_VAL(copyString("data", 4)), OBJ_VAL(errData));
            pop(); // errData
            dictSet(nf, OBJ_VAL(copyString("body", 4)), OBJ_VAL(copyString("{\"error\":\"Not Found\"}", 21)));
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
            dictSet(txtRes, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("text/plain", 10)));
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
            dictSet(emptyRes, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("text/plain", 10)));
            dictSet(emptyRes, OBJ_VAL(copyString("body", 4)), OBJ_VAL(copyString("", 0)));
            finalResponse = pop();
        } else {
            ObjDict* jsonRes = newDict();
            push(OBJ_VAL(jsonRes));
            dictSet(jsonRes, OBJ_VAL(copyString("status", 6)), INT_VAL(200));
            dictSet(jsonRes, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("application/json", 16)));
            dictSet(jsonRes, OBJ_VAL(copyString("data", 4)), finalResponse);
            finalResponse = pop();
        }
    }

    if (strcmp(method, "HEAD") == 0 && IS_DICT(finalResponse)) {
        dictSet(AS_DICT(finalResponse), OBJ_VAL(copyString("body", 4)), OBJ_VAL(copyString("", 0)));
    }

    if (corsEnabled && IS_DICT(finalResponse)) {
        dictSet(AS_DICT(finalResponse), OBJ_VAL(copyString("Access-Control-Allow-Origin", 27)),
                OBJ_VAL(copyString("*", 1)));
    }

    if (IS_DICT(finalResponse)) {
        for (int i = 0; i < resHeaders->capacity; i++) {
            if (resHeaders->entries[i].isOccupied && !resHeaders->entries[i].isTombstone) {
                dictSet(AS_DICT(finalResponse), resHeaders->entries[i].key, resHeaders->entries[i].value);
            }
        }
    }

    pop(); // cDict
    return finalResponse;
}

// -----------------------------------------------------------------------------
// Method Dispatchers: WebApp, WebContext, WebRequest
// -----------------------------------------------------------------------------

bool webAppDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (!IS_DICT(receiver)) return false;
    ObjDict* app = AS_DICT(receiver);

    if (strcmp(methodName, "get") == 0) {
        if (argCount >= 2 && IS_STRING(args[0])) {
            appAddRoute(app, "GET", AS_CSTRING(args[0]), args[1]);
        }
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "post") == 0) {
        if (argCount >= 2 && IS_STRING(args[0])) {
            appAddRoute(app, "POST", AS_CSTRING(args[0]), args[1]);
        }
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "put") == 0) {
        if (argCount >= 2 && IS_STRING(args[0])) {
            appAddRoute(app, "PUT", AS_CSTRING(args[0]), args[1]);
        }
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "delete") == 0) {
        if (argCount >= 2 && IS_STRING(args[0])) {
            appAddRoute(app, "DELETE", AS_CSTRING(args[0]), args[1]);
        }
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "patch") == 0) {
        if (argCount >= 2 && IS_STRING(args[0])) {
            appAddRoute(app, "PATCH", AS_CSTRING(args[0]), args[1]);
        }
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "all") == 0) {
        if (argCount >= 2 && IS_STRING(args[0])) {
            appAddRoute(app, "ALL", AS_CSTRING(args[0]), args[1]);
        }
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
    if (strcmp(methodName, "listen") == 0 || strcmp(methodName, "serve") == 0) {
        if (argCount >= 1 && IS_INT(args[0])) {
            dictSet(app, OBJ_VAL(copyString("port", 4)), args[0]);
        }
        *outResult = receiver;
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
        *outResult = res;
        return true;
    }

    if (strcmp(methodName, "text") == 0) {
        Value res = webTextNative(argCount, args);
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
        *outResult = res;
        return true;
    }

    if (strcmp(methodName, "html") == 0) {
        Value res = webHtmlNative(argCount, args);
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
            dictSet(c, OBJ_VAL(copyString("res_status", 10)), args[0]);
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
            dictSet(c, OBJ_VAL(copyString("_vars", 5)), OBJ_VAL(vars));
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

    dictSet(app, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("WebApp", 6)));
    dictSet(app, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("WebApp", 6)));
    dictSet(app, OBJ_VAL(copyString("routes", 6)), OBJ_VAL(newList()));
    dictSet(app, OBJ_VAL(copyString("middlewares", 11)), OBJ_VAL(newList()));
    dictSet(app, OBJ_VAL(copyString("port", 4)), INT_VAL(8080));
    dictSet(app, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("RudyWebApp", 10)));

    return pop();
}

// -----------------------------------------------------------------------------
// Module Initialization
// -----------------------------------------------------------------------------

Value createWebModule(void) {
    ObjDict* mod = newDict();
    push(OBJ_VAL(mod));

    dictSet(mod, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("web", 3)));
    dictSet(mod, OBJ_VAL(copyString("version", 7)), OBJ_VAL(copyString(RUDY_VERSION, (int)strlen(RUDY_VERSION))));

    ObjModule* m = getOrCreateModule("web");
    tableSet(&m->globals, copyString("name", 4), OBJ_VAL(copyString("web", 3)));
    tableSet(&m->globals, copyString("version", 7), OBJ_VAL(copyString(RUDY_VERSION, (int)strlen(RUDY_VERSION))));
    defineNativeInTable(&m->globals, "App", webAppNative, 0);
    defineNativeInTable(&m->globals, "json", webJsonNative, -1);
    defineNativeInTable(&m->globals, "html", webHtmlNative, -1);
    defineNativeInTable(&m->globals, "text", webTextNative, -1);
    defineNativeInTable(&m->globals, "redirect", webRedirectNative, -1);
    defineNativeInTable(&m->globals, "cors", webCorsNative, 0);
    defineNativeInTable(&m->globals, "logger", webLoggerNative, 0);
    defineNativeInTable(&m->globals, "helmet", webHelmetNative, 0);
    defineNativeInTable(&m->globals, "secure_headers", webSecureHeadersNative, 0);
    defineNativeInTable(&m->globals, "csrf", webCsrfNative, 0);
    defineNativeInTable(&m->globals, "csrf_token", webCsrfTokenNative, 0);
    defineNativeInTable(&m->globals, "basic_auth", webBasicAuthNative, -1);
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
    defineNativeInTable(&m->globals, "openapi_spec", webOpenApiSpecNative, 0);
    defineNativeInTable(&m->globals, "match_route", webMatchRouteNative, 2);
    defineNativeInTable(&m->globals, "sse_event", webSseEventNative, -1);

    return pop();
}


