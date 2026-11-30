#include "rudy/web/web_features.h"
#include "rudy/web/web_handlers.h"
#include "rudy/web/web_framework.h"
#include "rudy/web/web_async.h"
#include "rudy/web/web_backend.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#pragma comment(lib, "bcrypt.lib")
#endif

// -----------------------------------------------------------------------------
// Core Response Helpers (web.json, web.html, web.text, web.redirect, web.cors, web.logger)
// -----------------------------------------------------------------------------

Value webJsonNative(int argc, Value* args) {
    if (argc < 1) return NONE_VAL;
    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("status", 6)), INT_VAL((argc >= 2 && IS_INT(args[1])) ? AS_INT(args[1]) : 200));
    dictSetByCString(res, "type", OBJ_VAL(copyString("application/json", 16)));
    dictSet(res, OBJ_VAL(copyString("data", 4)), args[0]);
    return pop();
}

Value webHtmlNative(int argc, Value* args) {
    if (argc < 1) return NONE_VAL;
    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("status", 6)), INT_VAL((argc >= 2 && IS_INT(args[1])) ? AS_INT(args[1]) : 200));
    dictSetByCString(res, "type", OBJ_VAL(copyString("text/html; charset=utf-8", 24)));
    dictSet(res, OBJ_VAL(copyString("body", 4)), args[0]);
    return pop();
}

Value webTextNative(int argc, Value* args) {
    if (argc < 1) return NONE_VAL;
    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("status", 6)), INT_VAL((argc >= 2 && IS_INT(args[1])) ? AS_INT(args[1]) : 200));
    dictSetByCString(res, "type", OBJ_VAL(copyString("text/plain", 10)));
    dictSet(res, OBJ_VAL(copyString("body", 4)), args[0]);
    return pop();
}

Value webRedirectNative(int argc, Value* args) {
    if (argc < 1) return NONE_VAL;
    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("status", 6)), INT_VAL((argc >= 2 && IS_INT(args[1])) ? AS_INT(args[1]) : 302));
    dictSetByCString(res, "type", OBJ_VAL(copyString("redirect", 8)));
    dictSet(res, OBJ_VAL(copyString("location", 8)), args[0]);
    return pop();
}

Value webCorsNative(int argc, Value* args) {
    ObjDict* middleware = newDict();
    push(OBJ_VAL(middleware));
    dictSetByCString(middleware, "name", OBJ_VAL(copyString("cors", 4)));
    dictSet(middleware, OBJ_VAL(copyString("enabled", 7)), BOOL_VAL(true));
    dictSetByCString(middleware, "headers", OBJ_VAL(copyString("Access-Control-Allow-Origin: *", 30)));

    /* B-5: web.cors({'origins': [...]}) restricts the header to an allowlist.
     * Without an allowlist the historical wildcard is kept for compatibility,
     * but an app that names origins no longer reflects arbitrary ones. */
    if (argc >= 1 && IS_DICT(args[0])) {
        Value originsVal;
        if (dictGetByCString(AS_DICT(args[0]), "origins", &originsVal) && IS_LIST(originsVal)) {
            dictSet(middleware, OBJ_VAL(copyString("origins", 7)), originsVal);
            /* The advertised default is no longer a wildcard once the app
             * restricts origins; the middleware echoes the matching Origin. */
            dictSetByCString(middleware, "headers", OBJ_VAL(copyString("", 0)));
        }
    } else if (argc >= 1 && IS_LIST(args[0])) {
        dictSet(middleware, OBJ_VAL(copyString("origins", 7)), args[0]);
        dictSetByCString(middleware, "headers", OBJ_VAL(copyString("", 0)));
    }
    return pop();
}

Value webLoggerNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjDict* middleware = newDict();
    push(OBJ_VAL(middleware));
    dictSetByCString(middleware, "name", OBJ_VAL(copyString("logger", 6)));
    dictSet(middleware, OBJ_VAL(copyString("enabled", 7)), BOOL_VAL(true));
    return pop();
}

// -----------------------------------------------------------------------------
// MIME Type Table & Path Resolution
// -----------------------------------------------------------------------------

typedef struct {
    const char* ext;
    const char* mime;
} MimeEntry;

static const MimeEntry g_mimeTable[] = {
    {".html", "text/html; charset=utf-8"},
    {".htm",  "text/html; charset=utf-8"},
    {".css",  "text/css; charset=utf-8"},
    {".js",   "application/javascript; charset=utf-8"},
    {".mjs",  "application/javascript; charset=utf-8"},
    {".json", "application/json"},
    {".png",  "image/png"},
    {".jpg",  "image/jpeg"},
    {".jpeg", "image/jpeg"},
    {".gif",  "image/gif"},
    {".svg",  "image/svg+xml"},
    {".ico",  "image/x-icon"},
    {".webp", "image/webp"},
    {".wasm", "application/wasm"},
    {".txt",  "text/plain; charset=utf-8"},
    {".xml",  "application/xml"},
    {".pdf",  "application/pdf"},
    {".zip",  "application/zip"},
    {".mp4",  "video/mp4"},
    {".mp3",  "audio/mpeg"},
    {NULL, NULL}
};

const char* getMimeTypeForPath(const char* path) {
    if (!path) return "application/octet-stream";
    const char* dot = strrchr(path, '.');
    if (!dot) return "text/plain; charset=utf-8";

    char extLower[32];
    int len = 0;
    while (dot[len] && len < 31) {
        extLower[len] = (char)tolower((unsigned char)dot[len]);
        len++;
    }
    extLower[len] = '\0';

    for (int i = 0; g_mimeTable[i].ext != NULL; i++) {
        if (strcmp(g_mimeTable[i].ext, extLower) == 0) {
            return g_mimeTable[i].mime;
        }
    }
    return "application/octet-stream";
}

Value webMimeTypeNative(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        return OBJ_VAL(copyString("application/octet-stream", 24));
    }
    const char* mime = getMimeTypeForPath(AS_CSTRING(args[0]));
    return OBJ_VAL(copyString(mime, (int)strlen(mime)));
}

// -----------------------------------------------------------------------------
// Security Middleware (web.helmet, web.csrf, web.csrf_token)
// -----------------------------------------------------------------------------

Value webHelmetNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjDict* mw = newDict();
    push(OBJ_VAL(mw));

    dictSetByCString(mw, "name", OBJ_VAL(copyString("helmet", 6)));
    dictSet(mw, OBJ_VAL(copyString("enabled", 7)), BOOL_VAL(true));

    ObjDict* headers = newDict();
    push(OBJ_VAL(headers));
    dictSetByCString(headers, "X-Content-Type-Options", OBJ_VAL(copyString("nosniff", 7)));
    dictSetByCString(headers, "X-Frame-Options", OBJ_VAL(copyString("DENY", 4)));
    dictSetByCString(headers, "X-XSS-Protection", OBJ_VAL(copyString("1; mode=block", 13)));
    dictSetByCString(headers, "Strict-Transport-Security", OBJ_VAL(copyString("max-age=31536000; includeSubDomains", 35)));
    dictSetByCString(headers, "Content-Security-Policy", OBJ_VAL(copyString("default-src 'self'", 18)));
    dictSetByCString(headers, "Referrer-Policy", OBJ_VAL(copyString("no-referrer", 11)));
    dictSetByCString(headers, "X-Permitted-Cross-Domain-Policies", OBJ_VAL(copyString("none", 4)));

    dictSet(mw, OBJ_VAL(copyString("headers", 7)), OBJ_VAL(headers));
    pop(); // headers

    return pop(); // mw
}

/* B-5: 128 bits from the OS CSPRNG, hex-encoded into 32 characters. Shared by
 * the module-level web.csrf_token() and the session-bound c.csrf_token(); false
 * means no CSPRNG is available, so callers must refuse to emit a token. */
bool webCsrfMintHex(char out[33]) {
    static const char hexChars[] = "0123456789abcdef";
    unsigned char raw[16];   /* 128 bits of entropy -> 32 hex characters */
    bool haveEntropy = false;

#ifdef _WIN32
    /* B-5: a CSRF token must not be predictable. The old LCG seeded with
     * time(NULL) produced guessable values from a small state space. */
    if (BCryptGenRandom(NULL, raw, (ULONG)sizeof(raw), BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0) {
        haveEntropy = true;
    }
#else
    {
        FILE* urandom = fopen("/dev/urandom", "rb");
        if (urandom != NULL) {
            haveEntropy = (fread(raw, 1, sizeof(raw), urandom) == sizeof(raw));
            fclose(urandom);
        }
    }
#endif
    if (!haveEntropy) return false;

    for (int i = 0; i < 16; i++) {
        out[i * 2] = hexChars[(raw[i] >> 4) & 0x0F];
        out[i * 2 + 1] = hexChars[raw[i] & 0x0F];
    }
    out[32] = '\0';
    return true;
}

Value webCsrfTokenNative(int argc, Value* args) {
    (void)argc; (void)args;
    char tokenBuf[33];
    if (!webCsrfMintHex(tokenBuf)) {
        /* No CSPRNG available: refuse rather than emit a guessable token. */
        runtimeError("web.csrf_token(): no secure random source is available on this system.");
        return NONE_VAL;
    }
    return OBJ_VAL(copyString(tokenBuf, 32));
}

/* B-5: CSRF is a double-submit check. c.csrf_token() mints the value and binds
 * it to the server-side session when the session middleware is installed, so
 * the header is compared with the server-side token; web.csrf_token() stays
 * stateless for apps without sessions, where the app puts the value in the
 * csrf_token cookie and web.csrf() compares the header with that cookie in
 * constant time. The check is still a real value comparison - presence alone is
 * never enough. */
Value webCsrfNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjDict* mw = newDict();
    push(OBJ_VAL(mw));
    dictSetByCString(mw, "name", OBJ_VAL(copyString("csrf", 4)));
    dictSet(mw, OBJ_VAL(copyString("enabled", 7)), BOOL_VAL(true));
    return pop();
}

// -----------------------------------------------------------------------------
// Cookies & Sessions (RFC 6265)
// -----------------------------------------------------------------------------

void parseCookiesHeader(const char* cookieHeader, ObjDict* targetDict) {
    if (!cookieHeader || !targetDict || !*cookieHeader) return;
    const char* cur = cookieHeader;
    while (*cur) {
        while (*cur == ' ' || *cur == '\t') cur++;
        if (!*cur) break;

        char key[64];
        char val[512];
        int kLen = 0;
        int vLen = 0;

        while (*cur && *cur != '=' && *cur != ';' && kLen < 63) {
            key[kLen++] = *cur++;
        }
        key[kLen] = '\0';

        if (*cur == '=') {
            cur++;
            while (*cur && *cur != ';' && vLen < 511) {
                val[vLen++] = *cur++;
            }
        }
        val[vLen] = '\0';

        if (*cur == ';') cur++;

        if (kLen > 0) {
            dictSet(targetDict, OBJ_VAL(copyString(key, kLen)), OBJ_VAL(copyString(val, vLen)));
        }
    }
}

bool webContextCookieDispatch(ObjDict* c, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (strcmp(methodName, "cookie") == 0) {
        if (argCount < 1 || !IS_STRING(args[0])) {
            *outResult = NONE_VAL;
            return true;
        }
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
        Value cookieHdr;
        if (!dictGetByCString(AS_DICT(hVal), "Cookie", &cookieHdr) &&
            !dictGetByCString(AS_DICT(hVal), "cookie", &cookieHdr)) {
            *outResult = NONE_VAL;
            return true;
        }
        if (!IS_STRING(cookieHdr)) {
            *outResult = NONE_VAL;
            return true;
        }

        ObjDict* cMap = newDict();
        push(OBJ_VAL(cMap));
        parseCookiesHeader(AS_CSTRING(cookieHdr), cMap);

        Value found;
        if (dictGet(cMap, args[0], &found)) {
            *outResult = found;
        } else {
            *outResult = NONE_VAL;
        }
        pop(); // cMap
        return true;
    }

    if (strcmp(methodName, "cookies") == 0) {
        ObjDict* cMap = newDict();
        push(OBJ_VAL(cMap));
        Value reqVal;
        if (dictGetByCString(c, "req", &reqVal) && IS_DICT(reqVal)) {
            Value hVal;
            if (dictGetByCString(AS_DICT(reqVal), "headers", &hVal) && IS_DICT(hVal)) {
                Value cookieHdr;
                if (dictGetByCString(AS_DICT(hVal), "Cookie", &cookieHdr) ||
                    dictGetByCString(AS_DICT(hVal), "cookie", &cookieHdr)) {
                    if (IS_STRING(cookieHdr)) {
                        parseCookiesHeader(AS_CSTRING(cookieHdr), cMap);
                    }
                }
            }
        }
        *outResult = pop();
        return true;
    }

    if (strcmp(methodName, "set_cookie") == 0) {
        if (argCount < 2 || !IS_STRING(args[0])) {
            *outResult = OBJ_VAL(c);
            return true;
        }
        const char* k = AS_CSTRING(args[0]);
        char valBuf[256];
        if (IS_STRING(args[1])) {
            strncpy(valBuf, AS_CSTRING(args[1]), sizeof(valBuf) - 1);
            valBuf[sizeof(valBuf) - 1] = '\0';
        } else if (IS_INT(args[1])) {
            snprintf(valBuf, sizeof(valBuf), "%lld", (long long)AS_INT(args[1]));
        } else {
            strncpy(valBuf, "", sizeof(valBuf));
        }

        char cookieStr[512];
        snprintf(cookieStr, sizeof(cookieStr), "%s=%s; Path=/; SameSite=Lax", k, valBuf);

        if (argCount >= 3 && IS_DICT(args[2])) {
            ObjDict* opts = AS_DICT(args[2]);
            Value maxAgeVal, pathVal, httpOnlyVal, secureVal, sameSiteVal;
            if (dictGetByCString(opts, "max_age", &maxAgeVal) && IS_INT(maxAgeVal)) {
                char extra[64];
                snprintf(extra, sizeof(extra), "; Max-Age=%lld", (long long)AS_INT(maxAgeVal));
                strncat(cookieStr, extra, sizeof(cookieStr) - strlen(cookieStr) - 1);
            }
            if (dictGetByCString(opts, "path", &pathVal) && IS_STRING(pathVal)) {
                char extra[128];
                snprintf(extra, sizeof(extra), "; Path=%s", AS_CSTRING(pathVal));
                strncat(cookieStr, extra, sizeof(cookieStr) - strlen(cookieStr) - 1);
            }
            if (dictGetByCString(opts, "http_only", &httpOnlyVal) && IS_BOOL(httpOnlyVal) && AS_BOOL(httpOnlyVal)) {
                strncat(cookieStr, "; HttpOnly", sizeof(cookieStr) - strlen(cookieStr) - 1);
            }
            if (dictGetByCString(opts, "secure", &secureVal) && IS_BOOL(secureVal) && AS_BOOL(secureVal)) {
                strncat(cookieStr, "; Secure", sizeof(cookieStr) - strlen(cookieStr) - 1);
            }
            if (dictGetByCString(opts, "same_site", &sameSiteVal) && IS_STRING(sameSiteVal)) {
                char extra[64];
                snprintf(extra, sizeof(extra), "; SameSite=%s", AS_CSTRING(sameSiteVal));
                strncat(cookieStr, extra, sizeof(cookieStr) - strlen(cookieStr) - 1);
            }
        }

        Value rhVal;
        if (dictGetByCString(c, "res_headers", &rhVal) && IS_DICT(rhVal)) {
            dictSetByCString(AS_DICT(rhVal), "Set-Cookie", OBJ_VAL(copyString(cookieStr, (int)strlen(cookieStr))));
        }
        *outResult = OBJ_VAL(c);
        return true;
    }

    return false;
}

// -----------------------------------------------------------------------------
// Declarative Schema Validator (web.validate & c.validate)
// -----------------------------------------------------------------------------

static bool validateFieldType(Value val, const char* typeName) {
    if (strcmp(typeName, "string") == 0 || strcmp(typeName, "str") == 0) return IS_STRING(val);
    if (strcmp(typeName, "int") == 0 || strcmp(typeName, "integer") == 0) return IS_INT(val);
    if (strcmp(typeName, "float") == 0 || strcmp(typeName, "number") == 0) return (IS_FLOAT(val) || IS_INT(val));
    if (strcmp(typeName, "bool") == 0 || strcmp(typeName, "boolean") == 0) return IS_BOOL(val);
    if (strcmp(typeName, "list") == 0 || strcmp(typeName, "array") == 0) return IS_LIST(val);
    if (strcmp(typeName, "dict") == 0 || strcmp(typeName, "object") == 0) return IS_DICT(val);
    if (strcmp(typeName, "email") == 0) {
        if (!IS_STRING(val)) return false;
        const char* s = AS_CSTRING(val);
        const char* at = strchr(s, '@');
        return (at != NULL && at > s && strchr(at, '.') != NULL);
    }
    return true;
}

static Value runValidation(ObjDict* schema, ObjDict* payload) {
    ObjDict* result = newDict();
    push(OBJ_VAL(result));

    ObjList* errors = newList();
    push(OBJ_VAL(errors));

    bool isValid = true;

    for (int i = 0; i < schema->capacity; i++) {
        if (IS_NONE(schema->entries[i].key)) continue;
        Value kVal = schema->entries[i].key;
        Value rVal = schema->entries[i].value;

        if (!IS_STRING(kVal)) continue;
        const char* fieldName = AS_CSTRING(kVal);

        Value pVal;
        bool exists = dictGet(payload, kVal, &pVal) && !IS_NONE(pVal);

        if (IS_STRING(rVal)) {
            const char* expectedType = AS_CSTRING(rVal);
            if (!exists) {
                isValid = false;
                char errMsg[128];
                snprintf(errMsg, sizeof(errMsg), "Field '%s' is required", fieldName);
                listAppend(errors, OBJ_VAL(copyString(errMsg, (int)strlen(errMsg))));
            } else if (!validateFieldType(pVal, expectedType)) {
                isValid = false;
                char errMsg[128];
                snprintf(errMsg, sizeof(errMsg), "Field '%s' must be of type '%s'", fieldName, expectedType);
                listAppend(errors, OBJ_VAL(copyString(errMsg, (int)strlen(errMsg))));
            }
        } else if (IS_DICT(rVal)) {
            ObjDict* ruleDict = AS_DICT(rVal);
            Value reqVal;
            bool required = true;
            if (dictGetByCString(ruleDict, "required", &reqVal) && IS_BOOL(reqVal)) {
                required = AS_BOOL(reqVal);
            }

            if (required && !exists) {
                isValid = false;
                char errMsg[128];
                snprintf(errMsg, sizeof(errMsg), "Field '%s' is required", fieldName);
                listAppend(errors, OBJ_VAL(copyString(errMsg, (int)strlen(errMsg))));
            } else if (exists) {
                Value typeRule;
                if (dictGetByCString(ruleDict, "type", &typeRule) && IS_STRING(typeRule)) {
                    if (!validateFieldType(pVal, AS_CSTRING(typeRule))) {
                        isValid = false;
                        char errMsg[128];
                        snprintf(errMsg, sizeof(errMsg), "Field '%s' must be of type '%s'", fieldName, AS_CSTRING(typeRule));
                        listAppend(errors, OBJ_VAL(copyString(errMsg, (int)strlen(errMsg))));
                    }
                }
                Value minRule;
                if (dictGetByCString(ruleDict, "min", &minRule) && IS_INT(minRule)) {
                    int64_t minV = AS_INT(minRule);
                    if (IS_STRING(pVal) && (int64_t)strlen(AS_CSTRING(pVal)) < minV) {
                        isValid = false;
                        char errMsg[128];
                        snprintf(errMsg, sizeof(errMsg), "Field '%s' length must be >= %lld", fieldName, (long long)minV);
                        listAppend(errors, OBJ_VAL(copyString(errMsg, (int)strlen(errMsg))));
                    } else if (IS_INT(pVal) && AS_INT(pVal) < minV) {
                        isValid = false;
                        char errMsg[128];
                        snprintf(errMsg, sizeof(errMsg), "Field '%s' value must be >= %lld", fieldName, (long long)minV);
                        listAppend(errors, OBJ_VAL(copyString(errMsg, (int)strlen(errMsg))));
                    }
                }
            }
        }
    }

    dictSet(result, OBJ_VAL(copyString("valid", 5)), BOOL_VAL(isValid));
    dictSet(result, OBJ_VAL(copyString("errors", 6)), OBJ_VAL(errors));
    dictSet(result, OBJ_VAL(copyString("data", 4)), OBJ_VAL(payload));

    pop(); // errors
    return pop(); // result
}

Value webValidateNative(int argc, Value* args) {
    if (argc < 2 || !IS_DICT(args[0]) || !IS_DICT(args[1])) {
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSet(res, OBJ_VAL(copyString("valid", 5)), BOOL_VAL(false));
        dictSetByCString(res, "errors", OBJ_VAL(newList()));
        return pop();
    }
    return runValidation(AS_DICT(args[0]), AS_DICT(args[1]));
}

// -----------------------------------------------------------------------------
// Sub-Routers & Route Grouping (app.group)
// -----------------------------------------------------------------------------

ObjDict* createWebGroup(ObjDict* app, const char* prefix) {
    ObjDict* grp = newDict();
    push(OBJ_VAL(grp));

    dictSetByCString(grp, "_type", OBJ_VAL(copyString("WebGroup", 8)));
    dictSetByCString(grp, "type", OBJ_VAL(copyString("WebGroup", 8)));
    dictSet(grp, OBJ_VAL(copyString("app", 3)), OBJ_VAL(app));
    dictSetByCString(grp, "prefix", OBJ_VAL(copyString(prefix ? prefix : "", (int)strlen(prefix ? prefix : ""))));
    dictSetByCString(grp, "middlewares", OBJ_VAL(newList()));

    return AS_DICT(pop());
}

static void groupAddRouteWithMiddlewares(ObjDict* grp, const char* method, const char* pattern, int mwCount, Value* mws, Value handler) {
    Value appVal, prefixVal;
    if (!dictGetByCString(grp, "app", &appVal) || !IS_DICT(appVal)) return;
    if (!dictGetByCString(grp, "prefix", &prefixVal) || !IS_STRING(prefixVal)) return;

    const char* pfx = AS_CSTRING(prefixVal);
    char fullPattern[512];
    if (pattern[0] == '/') {
        snprintf(fullPattern, sizeof(fullPattern), "%s%s", pfx, pattern);
    } else {
        snprintf(fullPattern, sizeof(fullPattern), "%s/%s", pfx, pattern);
    }

    ObjDict* app = AS_DICT(appVal);
    Value routesVal;
    if (!dictGetByCString(app, "routes", &routesVal) || !IS_LIST(routesVal)) {
        routesVal = OBJ_VAL(newList());
        dictSet(app, OBJ_VAL(copyString("routes", 6)), routesVal);
    }
    ObjList* rList = AS_LIST(routesVal);
    ObjDict* entry = newDict();
    push(OBJ_VAL(entry));
    dictSetByCString(entry, "method", OBJ_VAL(copyString(method, (int)strlen(method))));
    dictSetByCString(entry, "pattern", OBJ_VAL(copyString(fullPattern, (int)strlen(fullPattern))));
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
    pop();
}

static bool registerGroupRouteWithMiddlewares(ObjDict* grp, const char* method, int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0])) return false;
    const char* pattern = AS_CSTRING(args[0]);
    Value handler = args[argCount - 1];
    int mwCount = argCount - 2;
    Value* mws = (mwCount > 0) ? &args[1] : NULL;
    groupAddRouteWithMiddlewares(grp, method, pattern, mwCount, mws, handler);
    return true;
}

bool webGroupDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (!IS_DICT(receiver)) return false;
    ObjDict* grp = AS_DICT(receiver);

    if (strcmp(methodName, "get") == 0) {
        registerGroupRouteWithMiddlewares(grp, "GET", argCount, args);
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "post") == 0) {
        registerGroupRouteWithMiddlewares(grp, "POST", argCount, args);
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "put") == 0) {
        registerGroupRouteWithMiddlewares(grp, "PUT", argCount, args);
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "delete") == 0) {
        registerGroupRouteWithMiddlewares(grp, "DELETE", argCount, args);
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "patch") == 0) {
        registerGroupRouteWithMiddlewares(grp, "PATCH", argCount, args);
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "all") == 0) {
        registerGroupRouteWithMiddlewares(grp, "ALL", argCount, args);
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "use") == 0) {
        Value appVal, prefixVal;
        if (dictGetByCString(grp, "app", &appVal) && IS_DICT(appVal) &&
            dictGetByCString(grp, "prefix", &prefixVal) && IS_STRING(prefixVal)) {
            ObjDict* app = AS_DICT(appVal);
            Value mwVal;
            if (!dictGetByCString(app, "middlewares", &mwVal) || !IS_LIST(mwVal)) {
                mwVal = OBJ_VAL(newList());
                dictSet(app, OBJ_VAL(copyString("middlewares", 11)), mwVal);
            }
            ObjList* mwList = AS_LIST(mwVal);
            if (argCount == 1) {
                ObjDict* entry = newDict();
                push(OBJ_VAL(entry));
                dictSet(entry, OBJ_VAL(copyString("prefix", 6)), prefixVal);
                dictSet(entry, OBJ_VAL(copyString("handler", 7)), args[0]);
                listAppend(mwList, OBJ_VAL(entry));
                pop();
            }
        }
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "group") == 0) {
        if (argCount >= 1 && IS_STRING(args[0])) {
            Value appVal, prefixVal;
            if (dictGetByCString(grp, "app", &appVal) && IS_DICT(appVal) &&
                dictGetByCString(grp, "prefix", &prefixVal) && IS_STRING(prefixVal)) {
                char nestedPfx[512];
                const char* sub = AS_CSTRING(args[0]);
                if (sub[0] == '/') {
                    snprintf(nestedPfx, sizeof(nestedPfx), "%s%s", AS_CSTRING(prefixVal), sub);
                } else {
                    snprintf(nestedPfx, sizeof(nestedPfx), "%s/%s", AS_CSTRING(prefixVal), sub);
                }
                *outResult = OBJ_VAL(createWebGroup(AS_DICT(appVal), nestedPfx));
                return true;
            }
        }
        *outResult = receiver;
        return true;
    }

    return false;
}

// -----------------------------------------------------------------------------
// Micro-Template Engine (web.render)
// -----------------------------------------------------------------------------

Value webRenderNative(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        return OBJ_VAL(copyString("", 0));
    }
    const char* tmpl = AS_CSTRING(args[0]);
    ObjDict* ctx = (argc >= 2 && IS_DICT(args[1])) ? AS_DICT(args[1]) : NULL;

    char outBuf[16384];
    int outLen = 0;
    outBuf[0] = '\0';

    const char* p = tmpl;
    while (*p && outLen < 16300) {
        if (*p == '{' && *(p + 1) == '{') {
            p += 2;
            while (*p == ' ') p++;
            char keyBuf[64];
            int kLen = 0;
            while (*p && *p != ' ' && *p != '}' && kLen < 63) {
                keyBuf[kLen++] = *p++;
            }
            keyBuf[kLen] = '\0';
            while (*p && *p != '}') p++;
            if (*p == '}') p++;
            if (*p == '}') p++;

            if (ctx) {
                Value val;
                if (dictGetByCString(ctx, keyBuf, &val)) {
                    char strVal[256];
                    if (IS_STRING(val)) {
                        strncpy(strVal, AS_CSTRING(val), sizeof(strVal) - 1);
                        strVal[sizeof(strVal) - 1] = '\0';
                    } else if (IS_INT(val)) {
                        snprintf(strVal, sizeof(strVal), "%lld", (long long)AS_INT(val));
                    } else if (IS_FLOAT(val)) {
                        snprintf(strVal, sizeof(strVal), "%.2f", AS_FLOAT(val));
                    } else if (IS_BOOL(val)) {
                        strncpy(strVal, AS_BOOL(val) ? "true" : "false", sizeof(strVal));
                    } else {
                        strncpy(strVal, "", sizeof(strVal));
                    }
                    int vLen = (int)strlen(strVal);
                    if (outLen + vLen < 16300) {
                        memcpy(outBuf + outLen, strVal, (size_t)vLen);
                        outLen += vLen;
                    }
                }
            }
        } else {
            outBuf[outLen++] = *p++;
        }
    }
    outBuf[outLen] = '\0';
    return OBJ_VAL(copyString(outBuf, outLen));
}

// -----------------------------------------------------------------------------
// Interactive Swagger UI Generator (web.swagger_ui)
// -----------------------------------------------------------------------------

Value webSwaggerUiNative(int argc, Value* args) {
    const char* title = (argc >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "Rudy Interactive API Docs";
    const char* specUrl = (argc >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "/openapi.json";

    char htmlBuf[4096];
    snprintf(htmlBuf, sizeof(htmlBuf),
        "<!DOCTYPE html>\n"
        "<html lang=\"en\">\n"
        "<head>\n"
        "  <meta charset=\"UTF-8\">\n"
        "  <title>%s</title>\n"
        "  <link rel=\"stylesheet\" href=\"https://unpkg.com/swagger-ui-dist@5/swagger-ui.css\">\n"
        "</head>\n"
        "<body style=\"margin:0; background:#fafafa;\">\n"
        "  <div id=\"swagger-ui\"></div>\n"
        "  <script src=\"https://unpkg.com/swagger-ui-dist@5/swagger-ui-bundle.js\"></script>\n"
        "  <script>\n"
        "    window.onload = function() {\n"
        "      SwaggerUIBundle({\n"
        "        url: \"%s\",\n"
        "        dom_id: '#swagger-ui',\n"
        "        deepLinking: true,\n"
        "        presets: [SwaggerUIBundle.presets.apis, SwaggerUIBundle.SwaggerUIStandalonePreset]\n"
        "      });\n"
        "    };\n"
        "  </script>\n"
        "</body>\n"
        "</html>\n",
        title, specUrl);

    return OBJ_VAL(copyString(htmlBuf, (int)strlen(htmlBuf)));
}

// -----------------------------------------------------------------------------
// In-Memory Test Client (web.test_client)
// -----------------------------------------------------------------------------

static Value wrapTestResponse(Value rawRes) {
    push(rawRes); /* T32: root across tr construction + key copies */
    ObjDict* tr = newDict();
    push(OBJ_VAL(tr));
    dictSetByCString(tr, "_type", OBJ_VAL(copyString("WebTestResponse", 15)));
    dictSetByCString(tr, "type", OBJ_VAL(copyString("WebTestResponse", 15)));
    dictSet(tr, OBJ_VAL(copyString("raw", 3)), rawRes);

    int st = 200;
    if (IS_DICT(rawRes)) {
        Value sVal;
        if (dictGetByCString(AS_DICT(rawRes), "status", &sVal) && IS_INT(sVal)) {
            st = (int)AS_INT(sVal);
        }
    }
    dictSet(tr, OBJ_VAL(copyString("status", 6)), INT_VAL(st));
    Value t32out = pop(); /* tr */
    pop(); /* rawRes (T32) */
    return t32out;
}

bool webTestResponseDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (!IS_DICT(receiver)) return false;
    ObjDict* tr = AS_DICT(receiver);
    Value rawVal;
    dictGetByCString(tr, "raw", &rawVal);

    if (strcmp(methodName, "json") == 0) {
        if (IS_DICT(rawVal)) {
            Value dVal;
            if (dictGetByCString(AS_DICT(rawVal), "data", &dVal)) {
                *outResult = dVal;
                return true;
            }
        }
        *outResult = rawVal;
        return true;
    }
    if (strcmp(methodName, "text") == 0) {
        if (IS_DICT(rawVal)) {
            Value bVal;
            if (dictGetByCString(AS_DICT(rawVal), "body", &bVal)) {
                *outResult = bVal;
                return true;
            }
        }
        *outResult = NONE_VAL;
        return true;
    }
    if (strcmp(methodName, "assert_status") == 0) {
        if (argCount >= 1 && IS_INT(args[0])) {
            Value stVal;
            if (dictGetByCString(tr, "status", &stVal) && IS_INT(stVal)) {
                if (AS_INT(stVal) == AS_INT(args[0])) {
                    *outResult = BOOL_VAL(true);
                    return true;
                }
            }
        }
        *outResult = BOOL_VAL(false);
        return true;
    }
    return false;
}

Value webTestClientNative(int argc, Value* args) {
    if (argc < 1 || !IS_DICT(args[0])) {
        return NONE_VAL;
    }
    ObjDict* tc = newDict();
    push(OBJ_VAL(tc));
    dictSetByCString(tc, "_type", OBJ_VAL(copyString("WebTestClient", 13)));
    dictSetByCString(tc, "type", OBJ_VAL(copyString("WebTestClient", 13)));
    dictSet(tc, OBJ_VAL(copyString("app", 3)), args[0]);
    return pop();
}

bool webTestClientDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (!IS_DICT(receiver)) return false;
    ObjDict* tc = AS_DICT(receiver);
    Value appVal;
    if (!dictGetByCString(tc, "app", &appVal) || !IS_DICT(appVal)) return false;

    if (strcmp(methodName, "get") == 0 || strcmp(methodName, "delete") == 0) {
        if (argCount < 1 || !IS_STRING(args[0])) return false;
        ObjDict* req = newDict();
        push(OBJ_VAL(req));
        dictSetByCString(req, "method", OBJ_VAL(copyString(strcmp(methodName, "get") == 0 ? "GET" : "DELETE",
                strcmp(methodName, "get") == 0 ? 3 : 6)));
        dictSet(req, OBJ_VAL(copyString("url", 3)), args[0]);
        if (argCount >= 2 && IS_DICT(args[1])) {
            dictSet(req, OBJ_VAL(copyString("headers", 7)), args[1]);
        }
        Value reqVal = pop();
        Value fetchRes;
        if (webAppDispatchMethod(appVal, "fetch", 1, &reqVal, &fetchRes)) {
            *outResult = wrapTestResponse(fetchRes);
            return true;
        }
        return false;
    }

    if (strcmp(methodName, "post") == 0 || strcmp(methodName, "put") == 0 || strcmp(methodName, "patch") == 0) {
        if (argCount < 1 || !IS_STRING(args[0])) return false;
        const char* mStr = "POST";
        if (strcmp(methodName, "put") == 0) mStr = "PUT";
        if (strcmp(methodName, "patch") == 0) mStr = "PATCH";

        ObjDict* req = newDict();
        push(OBJ_VAL(req));
        dictSetByCString(req, "method", OBJ_VAL(copyString(mStr, (int)strlen(mStr))));
        dictSet(req, OBJ_VAL(copyString("url", 3)), args[0]);
        if (argCount >= 2) {
            dictSet(req, OBJ_VAL(copyString("body", 4)), args[1]);
        }
        if (argCount >= 3 && IS_DICT(args[2])) {
            dictSet(req, OBJ_VAL(copyString("headers", 7)), args[2]);
        }
        Value reqVal = pop();
        Value fetchRes;
        if (webAppDispatchMethod(appVal, "fetch", 1, &reqVal, &fetchRes)) {
            *outResult = wrapTestResponse(fetchRes);
            return true;
        }
        return false;
    }

    if (strcmp(methodName, "fetch") == 0 || strcmp(methodName, "request") == 0) {
        Value fetchRes;
        if (webAppDispatchMethod(appVal, "fetch", argCount, args, &fetchRes)) {
            *outResult = fetchRes;
            return true;
        }
        return false;
    }

    return false;
}

// -----------------------------------------------------------------------------
// Context Feature Dispatch Extension
// -----------------------------------------------------------------------------

bool webContextFeatureDispatch(ObjDict* c, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (webBackendContextDispatch(c, methodName, argCount, args, outResult)) {
        return true;
    }

    if (webContextCookieDispatch(c, methodName, argCount, args, outResult)) {
        return true;
    }

    if (webContextFormDispatch(c, methodName, argCount, args, outResult)) {
        return true;
    }

    if (strcmp(methodName, "download") == 0) {
        return webContextDownloadDispatch(c, argCount, args, outResult);
    }

    if (strcmp(methodName, "clear_cookie") == 0) {
        return webContextClearCookieDispatch(c, argCount, args, outResult);
    }

    if (strcmp(methodName, "validate") == 0) {
        if (argCount < 1 || !IS_DICT(args[0])) {
            *outResult = NONE_VAL;
            return true;
        }
        webBackendParseBody(c);
        Value reqVal;
        if (dictGetByCString(c, "req", &reqVal) && IS_DICT(reqVal)) {
            Value bodyVal;
            /* validate() accepts a JSON request body decoded from the wire or a
             * dict handed straight to app.fetch(). */
            if (dictGetByCString(AS_DICT(reqVal), "json", &bodyVal) && IS_DICT(bodyVal)) {
                *outResult = runValidation(AS_DICT(args[0]), AS_DICT(bodyVal));
                return true;
            }
            if (dictGetByCString(AS_DICT(reqVal), "body", &bodyVal) && IS_DICT(bodyVal)) {
                *outResult = runValidation(AS_DICT(args[0]), AS_DICT(bodyVal));
                return true;
            }
        }
        ObjDict* emptyPayload = newDict();
        push(OBJ_VAL(emptyPayload));
        *outResult = runValidation(AS_DICT(args[0]), emptyPayload);
        pop();
        return true;
    }

    return false;
}

