#include "rudy/web/web_handlers.h"
#include "rudy/web/web_features.h"
#include "rudy/web/web_framework.h"
#include "rudy/web/web_async.h"
#include "rudy/web/web_backend.h"
#include "rudy/web/http_server.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <time.h>
#include "rudy/stdlib/builtin_internal.h"

// -----------------------------------------------------------------------------
// Base64 Encoding & HTTP Basic Auth Verification
// -----------------------------------------------------------------------------

static const char g_b64Table[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

char* base64EncodeString(const char* input, int len) {
    if (!input || len <= 0) {
        char* empty = (char*)malloc(1);
        if (empty) empty[0] = '\0';
        return empty;
    }
    int outLen = 4 * ((len + 2) / 3);
    char* encoded = (char*)malloc(outLen + 1);
    if (!encoded) return NULL;

    int i = 0, j = 0;
    while (i < len) {
        uint32_t octet_a = (unsigned char)input[i++];
        uint32_t octet_b = (i < len) ? (unsigned char)input[i++] : 0;
        uint32_t octet_c = (i < len) ? (unsigned char)input[i++] : 0;

        uint32_t triple = (octet_a << 16) + (octet_b << 8) + octet_c;

        encoded[j++] = g_b64Table[(triple >> 18) & 0x3F];
        encoded[j++] = g_b64Table[(triple >> 12) & 0x3F];
        encoded[j++] = (i > len + 1) ? '=' : g_b64Table[(triple >> 6) & 0x3F];
        encoded[j++] = (i > len) ? '=' : g_b64Table[triple & 0x3F];
    }
    encoded[outLen] = '\0';
    return encoded;
}

bool verifyBasicAuthHeader(const char* authHdr, const char* expectedUser, const char* expectedPass) {
    if (!authHdr || !expectedUser || !expectedPass) return false;
    if (strncmp(authHdr, "Basic ", 6) != 0) return false;

    char expectedPair[256];
    int pairLen = snprintf(expectedPair, sizeof(expectedPair), "%s:%s", expectedUser, expectedPass);
    if (pairLen <= 0 || pairLen >= (int)sizeof(expectedPair)) return false;

    // Fast stack buffer for base64 encoding (zero-heap allocation on authenticated requests)
    int outLen = 4 * ((pairLen + 2) / 3);
    char stackB64[512];
    if (outLen < (int)sizeof(stackB64)) {
        int i = 0, j = 0;
        while (i < pairLen) {
            uint32_t octet_a = (unsigned char)expectedPair[i++];
            uint32_t octet_b = (i < pairLen) ? (unsigned char)expectedPair[i++] : 0;
            uint32_t octet_c = (i < pairLen) ? (unsigned char)expectedPair[i++] : 0;
            uint32_t triple = (octet_a << 16) + (octet_b << 8) + octet_c;
            stackB64[j++] = g_b64Table[(triple >> 18) & 0x3F];
            stackB64[j++] = g_b64Table[(triple >> 12) & 0x3F];
            stackB64[j++] = (i > pairLen + 1) ? '=' : g_b64Table[(triple >> 6) & 0x3F];
            stackB64[j++] = (i > pairLen) ? '=' : g_b64Table[triple & 0x3F];
        }
        stackB64[outLen] = '\0';
        return timing_safe_compare(authHdr + 6, strlen(authHdr + 6), stackB64, (size_t)outLen);
    }

    char* expB64 = base64EncodeString(expectedPair, pairLen);
    if (!expB64) return false;
    bool match = timing_safe_compare(authHdr + 6, strlen(authHdr + 6), expB64, strlen(expB64));
    free(expB64);
    return match;
}

// -----------------------------------------------------------------------------
// Middleware Native Factories
// -----------------------------------------------------------------------------

Value webBasicAuthNative(int argc, Value* args) {
    ObjDict* mw = newDict();
    push(OBJ_VAL(mw));

    dictSetByCString(mw, "name", OBJ_VAL(copyString("basic_auth", 10)));
    dictSet(mw, OBJ_VAL(copyString("enabled", 7)), BOOL_VAL(true));

    if (argc >= 1 && IS_STRING(args[0])) {
        dictSet(mw, OBJ_VAL(copyString("username", 8)), args[0]);
    }
    if (argc >= 2 && IS_STRING(args[1])) {
        dictSet(mw, OBJ_VAL(copyString("password", 8)), args[1]);
    }

    return pop();
}

Value webBodyLimitNative(int argc, Value* args) {
    ObjDict* mw = newDict();
    push(OBJ_VAL(mw));

    int64_t maxBytes = 1048576; // 1 MB default
    if (argc >= 1 && IS_INT(args[0])) {
        maxBytes = AS_INT(args[0]);
    }

    dictSetByCString(mw, "name", OBJ_VAL(copyString("body_limit", 10)));
    dictSet(mw, OBJ_VAL(copyString("max_bytes", 9)), INT_VAL(maxBytes));
    dictSet(mw, OBJ_VAL(copyString("enabled", 7)), BOOL_VAL(true));

    return pop();
}

Value webTimeoutNative(int argc, Value* args) {
    ObjDict* mw = newDict();
    push(OBJ_VAL(mw));

    int64_t ms = 30000; // 30s default
    if (argc >= 1 && IS_INT(args[0])) {
        ms = AS_INT(args[0]);
    }

    dictSetByCString(mw, "name", OBJ_VAL(copyString("timeout", 7)));
    dictSet(mw, OBJ_VAL(copyString("ms", 2)), INT_VAL(ms));
    dictSet(mw, OBJ_VAL(copyString("enabled", 7)), BOOL_VAL(true));

    return pop();
}

Value webCompressNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjDict* mw = newDict();
    push(OBJ_VAL(mw));

    dictSetByCString(mw, "name", OBJ_VAL(copyString("compress", 8)));
    dictSet(mw, OBJ_VAL(copyString("enabled", 7)), BOOL_VAL(true));

    return pop();
}

// -----------------------------------------------------------------------------
// Form URL-Encoded & Multipart Parser
// -----------------------------------------------------------------------------

static char decodeHexChar(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return 0;
}

void parseFormUrlencoded(const char* bodyStr, ObjDict* targetDict) {
    if (!bodyStr || !targetDict || !*bodyStr) return;
    const char* cur = bodyStr;
    while (*cur) {
        char key[128];
        char val[1024];
        int kLen = 0;
        int vLen = 0;

        while (*cur && *cur != '=' && *cur != '&' && kLen < 127) {
            if (*cur == '+') {
                key[kLen++] = ' ';
                cur++;
            } else if (*cur == '%' && *(cur + 1) && *(cur + 2)) {
                key[kLen++] = (char)((decodeHexChar(*(cur + 1)) << 4) | decodeHexChar(*(cur + 2)));
                cur += 3;
            } else {
                key[kLen++] = *cur++;
            }
        }
        key[kLen] = '\0';

        if (*cur == '=') {
            cur++;
            while (*cur && *cur != '&' && vLen < 1023) {
                if (*cur == '+') {
                    val[vLen++] = ' ';
                    cur++;
                } else if (*cur == '%' && *(cur + 1) && *(cur + 2)) {
                    val[vLen++] = (char)((decodeHexChar(*(cur + 1)) << 4) | decodeHexChar(*(cur + 2)));
                    cur += 3;
                } else {
                    val[vLen++] = *cur++;
                }
            }
        }
        val[vLen] = '\0';

        if (*cur == '&') cur++;

        if (kLen > 0) {
            dictSet(targetDict, OBJ_VAL(copyString(key, kLen)), OBJ_VAL(copyString(val, vLen)));
        }
    }
}

bool webContextFormDispatch(ObjDict* c, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (strcmp(methodName, "form") == 0) {
        Value reqVal;
        if (!dictGetByCString(c, "req", &reqVal) || !IS_DICT(reqVal)) {
            *outResult = NONE_VAL;
            return true;
        }
        ObjDict* req = AS_DICT(reqVal);
        webBackendParseBody(c);

        Value formVal;
        ObjDict* formDict = NULL;
        if (dictGetByCString(req, "form", &formVal) && IS_DICT(formVal)) {
            formDict = AS_DICT(formVal);
        } else {
            formDict = newDict();
            push(OBJ_VAL(formDict));
            Value bVal;
            if (dictGetByCString(req, "body", &bVal) && IS_STRING(bVal)) {
                parseFormUrlencoded(AS_CSTRING(bVal), formDict);
            }
            dictSet(req, OBJ_VAL(copyString("form", 4)), OBJ_VAL(formDict));
            pop();
        }

        if (argCount == 0) {
            *outResult = OBJ_VAL(formDict);
            return true;
        }

        if (argCount >= 1 && IS_STRING(args[0])) {
            Value v;
            if (dictGet(formDict, args[0], &v)) {
                *outResult = v;
            } else {
                *outResult = NONE_VAL;
            }
            return true;
        }

        *outResult = NONE_VAL;
        return true;
    }

    if (strcmp(methodName, "file") == 0) {
        if (argCount < 1 || !IS_STRING(args[0])) {
            *outResult = NONE_VAL;
            return true;
        }
        webBackendParseBody(c);
        Value reqVal;
        if (dictGetByCString(c, "req", &reqVal) && IS_DICT(reqVal)) {
            Value filesVal;
            if (dictGetByCString(AS_DICT(reqVal), "files", &filesVal) && IS_DICT(filesVal)) {
                Value f;
                if (dictGet(AS_DICT(filesVal), args[0], &f)) {
                    *outResult = f;
                    return true;
                }
            }
        }
        *outResult = NONE_VAL;
        return true;
    }

    return false;
}

// -----------------------------------------------------------------------------
// Response Helpers: Download & Clear Cookie
// -----------------------------------------------------------------------------

bool webContextDownloadDispatch(ObjDict* c, int argCount, Value* args, Value* outResult) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        *outResult = NONE_VAL;
        return true;
    }
    const char* filePath = AS_CSTRING(args[0]);
    const char* downloadName = NULL;
    if (argCount >= 2 && IS_STRING(args[1])) {
        downloadName = AS_CSTRING(args[1]);
    } else {
        const char* slash = strrchr(filePath, '/');
        if (!slash) slash = strrchr(filePath, '\\');
        downloadName = slash ? slash + 1 : filePath;
    }

    FILE* f = fopen(filePath, "rb");
    if (!f) {
        ObjDict* nf = newDict();
        push(OBJ_VAL(nf));
        dictSet(nf, OBJ_VAL(copyString("status", 6)), INT_VAL(404));
        dictSetByCString(nf, "type", OBJ_VAL(copyString("text/plain", 10)));
        dictSetByCString(nf, "body", OBJ_VAL(copyString("404 File Not Found", 18)));
        *outResult = pop();
        return true;
    }

    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char* buf = (char*)malloc(sz + 1);
    if (!buf) {
        fclose(f);
        *outResult = NONE_VAL;
        return true;
    }
    size_t rd = fread(buf, 1, sz, f);
    buf[rd] = '\0';
    fclose(f);

    const char* mime = getMimeTypeForPath(downloadName);
    char dispHdr[512];
    snprintf(dispHdr, sizeof(dispHdr), "attachment; filename=\"%s\"", downloadName);

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("status", 6)), INT_VAL(200));
    dictSetByCString(res, "type", OBJ_VAL(copyString(mime, (int)strlen(mime))));
    dictSetByCString(res, "body", OBJ_VAL(copyString(buf, (int)rd)));
    dictSetByCString(res, "Content-Disposition", OBJ_VAL(copyString(dispHdr, (int)strlen(dispHdr))));
    free(buf);

    Value rhVal;
    if (dictGetByCString(c, "res_headers", &rhVal) && IS_DICT(rhVal)) {
        ObjDict* rh = AS_DICT(rhVal);
        for (int i = 0; i < rh->capacity; i++) {
            if (!IS_NONE(rh->entries[i].key)) {
                dictSet(res, rh->entries[i].key, rh->entries[i].value);
            }
        }
    }

    *outResult = pop();
    return true;
}

bool webContextClearCookieDispatch(ObjDict* c, int argCount, Value* args, Value* outResult) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        *outResult = OBJ_VAL(c);
        return true;
    }
    const char* cookieName = AS_CSTRING(args[0]);
    const char* pathStr = "/";
    if (argCount >= 2 && IS_DICT(args[1])) {
        Value pVal;
        if (dictGetByCString(AS_DICT(args[1]), "path", &pVal) && IS_STRING(pVal)) {
            pathStr = AS_CSTRING(pVal);
        }
    }

    char clearCookieHdr[512];
    snprintf(clearCookieHdr, sizeof(clearCookieHdr),
             "%s=; Path=%s; Max-Age=0; Expires=Thu, 01 Jan 1970 00:00:00 GMT; SameSite=Lax",
             cookieName, pathStr);

    Value rhVal;
    if (dictGetByCString(c, "res_headers", &rhVal) && IS_DICT(rhVal)) {
        dictSetByCString(AS_DICT(rhVal), "Set-Cookie", OBJ_VAL(copyString(clearCookieHdr, (int)strlen(clearCookieHdr))));
    }

    *outResult = OBJ_VAL(c);
    return true;
}

Value webStaticFileNative(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        return NONE_VAL;
    }
    const char* filePath = AS_CSTRING(args[0]);
    FILE* f = fopen(filePath, "rb");
    if (!f) {
        ObjDict* nf = newDict();
        push(OBJ_VAL(nf));
        dictSet(nf, OBJ_VAL(copyString("status", 6)), INT_VAL(404));
        dictSetByCString(nf, "type", OBJ_VAL(copyString("text/plain", 10)));
        dictSetByCString(nf, "body", OBJ_VAL(copyString("404 Not Found", 13)));
        return pop();
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char* buf = (char*)malloc(sz + 1);
    if (!buf) {
        fclose(f);
        return NONE_VAL;
    }
    size_t rd = fread(buf, 1, sz, f);
    buf[rd] = '\0';
    fclose(f);

    const char* mime = getMimeTypeForPath(filePath);
    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("status", 6)), INT_VAL(200));
    dictSetByCString(res, "type", OBJ_VAL(copyString(mime, (int)strlen(mime))));
    dictSetByCString(res, "body", OBJ_VAL(copyString(buf, (int)rd)));
    free(buf);
    return pop();
}

Value webOpenApiSpecNative(int argc, Value* args) {
    AsyncWebApp* app = createAsyncApp("RudyAPI", 8080);
    ObjDict* routerDict = NULL;

    if (argc >= 1 && IS_DICT(args[0])) {
        routerDict = AS_DICT(args[0]);
    } else {
        Value currentRouter = getHttpServerRouter();
        if (IS_DICT(currentRouter)) {
            routerDict = AS_DICT(currentRouter);
        }
    }

    if (routerDict) {
        Value routesVal;
        if (dictGetByCString(routerDict, "routes", &routesVal) && IS_DICT(routesVal)) {
            routerDict = AS_DICT(routesVal);
        }
        for (int i = 0; i < routerDict->capacity; i++) {
            if (routerDict->entries[i].isOccupied && !routerDict->entries[i].isTombstone) {
                if (IS_STRING(routerDict->entries[i].key)) {
                    const char* key = AS_CSTRING(routerDict->entries[i].key);
                    const char* space = strchr(key, ' ');
                    if (space) {
                        char method[16];
                        size_t mLen = (size_t)(space - key);
                        if (mLen >= sizeof(method)) mLen = sizeof(method) - 1;
                        memcpy(method, key, mLen);
                        method[mLen] = '\0';
                        const char* path = space + 1;
                        asyncAppAddRoute(app, method, path, routerDict->entries[i].value);
                    } else if (key[0] == '/') {
                        asyncAppAddRoute(app, "GET", key, routerDict->entries[i].value);
                    }
                }
            }
        }
    }

    return generateOpenApiSpec(app);
}

Value webMatchRouteNative(int argc, Value* args) {
    if (argc < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        return BOOL_VAL(false);
    }
    char keys[8][64], vals[8][64];
    int count = 0;
    bool ok = matchRoutePattern(AS_CSTRING(args[0]), AS_CSTRING(args[1]), keys, vals, &count);
    if (!ok) return NONE_VAL;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    for (int i = 0; i < count; i++) {
        dictSet(d, OBJ_VAL(copyString(keys[i], (int)strlen(keys[i]))),
                OBJ_VAL(copyString(vals[i], (int)strlen(vals[i]))));
    }
    return pop();
}

Value webSseEventNative(int argc, Value* args) {
    const char* evt = (argc >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "message";
    const char* data = (argc >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "{}";
    int id = (argc >= 3 && IS_INT(args[2])) ? (int)AS_INT(args[2]) : 1;
    return createSseEvent(evt, data, id);
}

Value webSecureHeadersNative(int argc, Value* args) {
    return webHelmetNative(argc, args);
}

Value webTimingNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjDict* mw = newDict();
    push(OBJ_VAL(mw));
    dictSetByCString(mw, "name", OBJ_VAL(copyString("timing", 6)));
    dictSet(mw, OBJ_VAL(copyString("enabled", 7)), BOOL_VAL(true));
    return pop();
}

Value webBearerAuthNative(int argc, Value* args) {
    ObjDict* mw = newDict();
    push(OBJ_VAL(mw));
    dictSetByCString(mw, "name", OBJ_VAL(copyString("bearer_auth", 11)));
    if (argc >= 1 && IS_STRING(args[0])) dictSet(mw, OBJ_VAL(copyString("token", 5)), args[0]);
    dictSet(mw, OBJ_VAL(copyString("enabled", 7)), BOOL_VAL(true));
    return pop();
}

Value webJwtAuthNative(int argc, Value* args) {
    /* B-5: a non-string secret used to yield NONE_VAL, and app.use(None) then
     * registered no guard at all - the route stayed open. Always return a
     * middleware; a missing secret is reported as misconfiguration by the
     * evaluator (500), never silently skipped. */
    ObjDict* mw = newDict();
    push(OBJ_VAL(mw));
    dictSetByCString(mw, "name", OBJ_VAL(copyString("jwt_auth", 8)));
    if (argc >= 1 && IS_STRING(args[0])) {
        dictSet(mw, OBJ_VAL(copyString("secret", 6)), args[0]);
    }
    dictSetByCString(mw, "alg", OBJ_VAL(copyString((argc >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "HS256",
                               (int)strlen((argc >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "HS256"))));
    dictSet(mw, OBJ_VAL(copyString("enabled", 7)), BOOL_VAL(true));
    return pop();
}

Value webRequestIdNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjDict* mw = newDict();
    push(OBJ_VAL(mw));
    dictSetByCString(mw, "name", OBJ_VAL(copyString("request_id", 10)));
    dictSet(mw, OBJ_VAL(copyString("enabled", 7)), BOOL_VAL(true));
    return pop();
}

Value webIpFilterNative(int argc, Value* args) {
    ObjDict* mw = newDict();
    push(OBJ_VAL(mw));
    dictSetByCString(mw, "name", OBJ_VAL(copyString("ip_filter", 9)));
    dictSet(mw, OBJ_VAL(copyString("enabled", 7)), BOOL_VAL(true));

    if (argc >= 1 && IS_DICT(args[0])) {
        ObjDict* opts = AS_DICT(args[0]);
        Value allowVal, denyVal;
        if (dictGetByCString(opts, "allow", &allowVal)) {
            dictSet(mw, OBJ_VAL(copyString("allow", 5)), allowVal);
        }
        if (dictGetByCString(opts, "deny", &denyVal)) {
            dictSetByCString(mw, "deny", denyVal); /* T32 */
        }
        Value trustVal;
        if (dictGetByCString(opts, "trust_proxy", &trustVal)) {
            dictSet(mw, OBJ_VAL(copyString("trust_proxy", 11)), trustVal);
        }
    }
    return pop();
}

static uint64_t s_reqIdSeq = 1000;

/* B-5: read one cookie value without allocating (CSRF double-submit needs the
 * token that was handed to the client, not just any header the client invents). */
static bool webCookieValue(const char* cookieHeader, const char* name, char* out, size_t cap) {
    if (!cookieHeader || !name || !out || cap == 0) return false;
    size_t nameLen = strlen(name);
    const char* p = cookieHeader;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == ';') p++;
        const char* key = p;
        while (*p && *p != '=' && *p != ';') p++;
        size_t keyLen = (size_t)(p - key);
        while (keyLen > 0 && (key[keyLen - 1] == ' ' || key[keyLen - 1] == '\t')) keyLen--;
        while (keyLen > 0 && (*key == ' ' || *key == '\t')) { key++; keyLen--; }
        if (*p == '=') {
            p++;
            const char* value = p;
            while (*p && *p != ';') p++;
            size_t valueLen = (size_t)(p - value);
            if (keyLen == nameLen && strncmp(key, name, nameLen) == 0) {
                if (valueLen >= cap) return false;
                memcpy(out, value, valueLen);
                out[valueLen] = '\0';
                return true;
            }
        }
        if (*p == ';') p++;
    }
    return false;
}

/* B-5: guard responses must follow the cors middleware's origin decision. A
 * wildcard is only correct for an app with no origin allowlist; when the
 * middleware already ran, cDict carries the echoed origin (or "" = rejected). */
static void applyGuardCors(ObjDict* resp, ObjDict* cDict, bool corsEnabled) {
    if (!resp || !corsEnabled) return;
    const char* origin = "*";
    Value originVal;
    if (dictGetByCString(cDict, "cors_allow_origin", &originVal) && IS_STRING(originVal)) {
        origin = AS_CSTRING(originVal);
    }
    if (origin[0] == '\0') return;
    dictSetByCString(resp, "Access-Control-Allow-Origin",
                     OBJ_VAL(copyString(origin, (int)strlen(origin))));
}

/* B-5: shared early-response builder for the middleware guards. */
static Value webGuardResponse(int status, const char* body, bool corsEnabled, ObjDict* cDict) {
    ObjDict* resp = newDict();
    push(OBJ_VAL(resp));
    dictSet(resp, OBJ_VAL(copyString("status", 6)), INT_VAL(status));
    dictSetByCString(resp, "type", OBJ_VAL(copyString("application/json", 16)));
    dictSetByCString(resp, "body", OBJ_VAL(copyString(body, (int)strlen(body))));
    applyGuardCors(resp, cDict, corsEnabled);
    return pop();
}

static ObjDict* getOrCreateVarsDict(ObjDict* cDict) {
    Value varsVal;
    if (dictGetByCString(cDict, "_vars", &varsVal) && IS_DICT(varsVal)) {
        return AS_DICT(varsVal);
    }
    ObjDict* vd = newDict();
    push(OBJ_VAL(vd));
    dictSetByCString(cDict, "_vars", OBJ_VAL(vd)); /* T32 */
    pop();
    return vd;
}

bool webEvaluateBuiltinMiddleware(ObjDict* mw, const char* method, const char* path,
                                  ObjDict* reqHeaders, ObjDict* resHeaders,
                                  ObjDict* cDict, bool corsEnabled, Value* outEarlyResponse) {
    (void)path;
    if (!mw || !outEarlyResponse) return false;
    *outEarlyResponse = NONE_VAL;

    Value nameVal;
    if (!dictGetByCString(mw, "name", &nameVal) || !IS_STRING(nameVal)) {
        return false;
    }
    const char* nameStr = AS_CSTRING(nameVal);

    /* Backend middleware (sessions, rate limiting) lives in web_backend.c. */
    if (strcmp(nameStr, "session") == 0 || strcmp(nameStr, "rate_limit") == 0) {
        if (webBackendMiddleware(mw, reqHeaders, resHeaders, cDict, corsEnabled, outEarlyResponse)) {
            return true;
        }
    }

    if (strcmp(nameStr, "cors") == 0) {
        /* B-5: with an explicit origin allowlist, echo only an allowed Origin and
         * leave the header off otherwise (the browser then blocks the read). */
        const char* allowOrigin = "*";
        char originEcho[256];
        bool useAllowlist = false;
        Value originsVal;
        if (dictGetByCString(mw, "origins", &originsVal) && IS_LIST(originsVal)) {
            useAllowlist = true;
            ObjList* originList = AS_LIST(originsVal);
            Value originHdr;
            const char* requestOrigin = NULL;
            if (dictGetByCString(reqHeaders, "Origin", &originHdr) && IS_STRING(originHdr)) {
                requestOrigin = AS_CSTRING(originHdr);
            }
            bool allowed = false;
            for (int i = 0; requestOrigin != NULL && i < originList->items.count; i++) {
                if (IS_STRING(originList->items.values[i]) &&
                    strcmp(AS_CSTRING(originList->items.values[i]), requestOrigin) == 0) {
                    allowed = true;
                    break;
                }
            }
            if (!allowed) {
                /* Publish the decision: the framework must not add "*" itself. */
                dictSetByCString(cDict, "cors_allow_origin", OBJ_VAL(copyString("", 0)));
                dictSetByCString(resHeaders, "Vary", OBJ_VAL(copyString("Origin", 6)));
                return true;
            }
            strncpy(originEcho, requestOrigin, sizeof(originEcho) - 1);
            originEcho[sizeof(originEcho) - 1] = '\0';
            allowOrigin = originEcho;
        }
        dictSetByCString(cDict, "cors_allow_origin",
                         OBJ_VAL(copyString(allowOrigin, (int)strlen(allowOrigin))));
        dictSetByCString(resHeaders, "Access-Control-Allow-Origin",
                         OBJ_VAL(copyString(allowOrigin, (int)strlen(allowOrigin))));
        if (useAllowlist) {
            dictSetByCString(resHeaders, "Vary", OBJ_VAL(copyString("Origin", 6)));
        }
        dictSetByCString(resHeaders, "Access-Control-Allow-Methods", OBJ_VAL(copyString("GET, POST, PUT, DELETE, PATCH, OPTIONS, HEAD", 44)));
        dictSetByCString(resHeaders, "Access-Control-Allow-Headers", OBJ_VAL(copyString("Content-Type, Authorization, X-Requested-With, X-CSRF-Token, X-Request-Id", 73)));
        dictSetByCString(resHeaders, "Access-Control-Max-Age", OBJ_VAL(copyString("86400", 5)));
        return true;
    }

    if (strcmp(nameStr, "helmet") == 0 || strcmp(nameStr, "secure_headers") == 0) {
        dictSetByCString(resHeaders, "X-Content-Type-Options", OBJ_VAL(copyString("nosniff", 7)));
        dictSetByCString(resHeaders, "X-Frame-Options", OBJ_VAL(copyString("DENY", 4)));
        dictSetByCString(resHeaders, "X-XSS-Protection", OBJ_VAL(copyString("1; mode=block", 13)));
        dictSetByCString(resHeaders, "Strict-Transport-Security", OBJ_VAL(copyString("max-age=31536000; includeSubDomains", 35)));
        return true;
    }

    if (strcmp(nameStr, "timing") == 0) {
        dictSetByCString(resHeaders, "Server-Timing", OBJ_VAL(copyString("edge;dur=0.02", 13)));
        return true;
    }

    if (strcmp(nameStr, "compress") == 0) {
        dictSetByCString(resHeaders, "Content-Encoding", OBJ_VAL(copyString("gzip", 4)));
        return true;
    }

    if (strcmp(nameStr, "timeout") == 0) {
        Value msVal;
        if (dictGetByCString(mw, "ms", &msVal) && IS_INT(msVal)) {
            char tHdr[64];
            snprintf(tHdr, sizeof(tHdr), "%lldms", (long long)AS_INT(msVal));
            dictSetByCString(resHeaders, "X-Response-Timeout", OBJ_VAL(copyString(tHdr, (int)strlen(tHdr))));
        }
        return true;
    }

    if (strcmp(nameStr, "body_limit") == 0) {
        Value maxBVal;
        if (dictGetByCString(mw, "max_bytes", &maxBVal) && IS_INT(maxBVal)) {
            int64_t maxB = AS_INT(maxBVal);
            int64_t actualSize = 0;
            Value reqVal, bodyVal;
            if (dictGetByCString(cDict, "req", &reqVal) && IS_DICT(reqVal)) {
                if (dictGetByCString(AS_DICT(reqVal), "body", &bodyVal) && IS_STRING(bodyVal)) {
                    actualSize = (int64_t)strlen(AS_CSTRING(bodyVal));
                }
            }
            if (actualSize > maxB) {
                ObjDict* pl = newDict();
                push(OBJ_VAL(pl));
                dictSet(pl, OBJ_VAL(copyString("status", 6)), INT_VAL(413));
                dictSetByCString(pl, "type", OBJ_VAL(copyString("application/json", 16)));
                dictSetByCString(pl, "body", OBJ_VAL(copyString("{\"error\":\"Payload Too Large\"}", 28)));
                if (corsEnabled) applyGuardCors(pl, cDict, corsEnabled);
                *outEarlyResponse = pop();
                return true;
            }
        }
        return true;
    }

    if (strcmp(nameStr, "request_id") == 0) {
        char reqIdBuf[64];
        snprintf(reqIdBuf, sizeof(reqIdBuf), "req_%llx_%04llx",
                 (unsigned long long)time(NULL), (unsigned long long)s_reqIdSeq++);
        ObjString* reqIdStr = copyString(reqIdBuf, (int)strlen(reqIdBuf));
        push(OBJ_VAL(reqIdStr));
        dictSet(resHeaders, OBJ_VAL(copyString("X-Request-Id", 12)), OBJ_VAL(reqIdStr));
        ObjDict* varsDict = getOrCreateVarsDict(cDict);
        dictSet(varsDict, OBJ_VAL(copyString("request_id", 10)), OBJ_VAL(reqIdStr));
        pop(); // reqIdStr
        return true;
    }

    if (strcmp(nameStr, "csrf") == 0) {
        if (strcmp(method, "POST") == 0 || strcmp(method, "PUT") == 0 ||
            strcmp(method, "DELETE") == 0 || strcmp(method, "PATCH") == 0) {
            Value csrfHdr;
            const char* headerToken = NULL;
            if ((dictGetByCString(reqHeaders, "X-CSRF-Token", &csrfHdr) ||
                 dictGetByCString(reqHeaders, "X-Csrf-Token", &csrfHdr) ||
                 dictGetByCString(reqHeaders, "x-csrf-token", &csrfHdr) ||
                 dictGetByCString(reqHeaders, "X-CSRF-TOKEN", &csrfHdr)) &&
                IS_STRING(csrfHdr)) {
                headerToken = AS_CSTRING(csrfHdr);
            }

            /* Session-bound token: c.csrf_token() stores the value in the
             * session dict under "csrf". Read it only when the session
             * middleware already materialised this request's session; the
             * dispatch would otherwise create one (c.session() is lazy), and
             * minting a session from the CSRF gate would let every rejected
             * POST consume a slot in the 8192-entry session store. */
            Value sessVal;
            Value sessData;
            const char* sessionToken = NULL;
            if (dictGetByCString(cDict, "_session_data", &sessData) && IS_DICT(sessData) &&
                webBackendContextDispatch(cDict, "session", 0, NULL, &sessVal) &&
                IS_DICT(sessVal)) {
                Value boundToken;
                if (dictGetByCString(AS_DICT(sessVal), "csrf", &boundToken) &&
                    IS_STRING(boundToken) && AS_CSTRING(boundToken)[0] != '\0') {
                    sessionToken = AS_CSTRING(boundToken);
                }
            }

            /* B-5: the old gate only checked that *some* value was present, so
             * any non-empty header passed. The header must now match the issued
             * token: the session-bound one when it exists, otherwise the
             * csrf_token cookie (stateless double submit). */
            char cookieToken[256];
            bool haveCookieToken = false;
            Value cookieHdr;
            if (dictGetByCString(reqHeaders, "Cookie", &cookieHdr) && IS_STRING(cookieHdr)) {
                haveCookieToken = webCookieValue(AS_CSTRING(cookieHdr), "csrf_token",
                                                 cookieToken, sizeof(cookieToken));
            }

            bool csrfOk = false;
            if (headerToken != NULL && headerToken[0] != '\0') {
                if (sessionToken != NULL) {
                    csrfOk = timing_safe_compare(headerToken, strlen(headerToken),
                                                 sessionToken, strlen(sessionToken));
                } else if (haveCookieToken) {
                    csrfOk = timing_safe_compare(headerToken, strlen(headerToken),
                                                 cookieToken, strlen(cookieToken));
                }
            }
            if (!csrfOk) {
                *outEarlyResponse = webGuardResponse(403,
                    "{\"error\":\"Forbidden: Invalid or missing CSRF token\"}", corsEnabled, cDict);
                return true;
            }
        }
        return true;
    }

    if (strcmp(nameStr, "bearer_auth") == 0) {
        Value tokVal;
        const char* expTok = NULL;
        if (dictGetByCString(mw, "token", &tokVal) && IS_STRING(tokVal)) {
            expTok = AS_CSTRING(tokVal);
        }
        /* B-5: `web.bearer_auth()` with no token used to skip the guard
         * entirely, silently serving protected routes without authentication. */
        if (expTok == NULL || expTok[0] == '\0') {
            *outEarlyResponse = webGuardResponse(500,
                "{\"error\":\"Server misconfigured: bearer_auth requires a non-empty token\"}",
                corsEnabled, cDict);
            return true;
        }

        Value authHdr;
        bool authOk = false;
        if (dictGetByCString(reqHeaders, "Authorization", &authHdr) && IS_STRING(authHdr)) {
            const char* authStr = AS_CSTRING(authHdr);
            if (strncmp(authStr, "Bearer ", 7) == 0 &&
                timing_safe_compare(authStr + 7, strlen(authStr + 7),
                                    expTok, strlen(expTok))) {
                authOk = true;
            }
        }
        if (!authOk) {
            *outEarlyResponse = webGuardResponse(401, "{\"error\":\"Unauthorized\"}", corsEnabled, cDict);
            return true;
        }
        return true;
    }

    if (strcmp(nameStr, "basic_auth") == 0) {
        Value uVal, pVal;
        bool haveUser = (dictGetByCString(mw, "username", &uVal) && IS_STRING(uVal) &&
                         AS_CSTRING(uVal)[0] != '\0');
        bool havePass = (dictGetByCString(mw, "password", &pVal) && IS_STRING(pVal) &&
                         AS_CSTRING(pVal)[0] != '\0');
        /* B-5: a guard without credentials used to be a no-op. */
        if (!haveUser || !havePass) {
            *outEarlyResponse = webGuardResponse(500,
                "{\"error\":\"Server misconfigured: basic_auth requires username and password\"}",
                corsEnabled, cDict);
            return true;
        }
        {
            Value authHdr;
            bool ok = false;
            if (dictGetByCString(reqHeaders, "Authorization", &authHdr) && IS_STRING(authHdr)) {
                ok = verifyBasicAuthHeader(AS_CSTRING(authHdr), AS_CSTRING(uVal), AS_CSTRING(pVal));
            }
            if (!ok) {
                ObjDict* unauth = newDict();
                push(OBJ_VAL(unauth));
                dictSet(unauth, OBJ_VAL(copyString("status", 6)), INT_VAL(401));
                dictSetByCString(unauth, "WWW-Authenticate", OBJ_VAL(copyString("Basic realm=\"Restricted\"", 25)));
                dictSetByCString(unauth, "body", OBJ_VAL(copyString("{\"error\":\"Unauthorized\"}", 24)));
                applyGuardCors(unauth, cDict, corsEnabled);
                *outEarlyResponse = pop();
                return true;
            }
        }
        return true;
    }

    if (strcmp(nameStr, "jwt_auth") == 0) {
        Value secVal;
        const char* secretStr = NULL;
        if (dictGetByCString(mw, "secret", &secVal) && IS_STRING(secVal)) {
            secretStr = AS_CSTRING(secVal);
        }
        /* B-5: an empty secret used to disable the guard instead of failing. */
        if (secretStr == NULL || secretStr[0] == '\0') {
            *outEarlyResponse = webGuardResponse(500,
                "{\"error\":\"Server misconfigured: jwt_auth requires a non-empty secret\"}",
                corsEnabled, cDict);
            return true;
        }
        {
            Value authHdr;
            bool authed = false;
            if (dictGetByCString(reqHeaders, "Authorization", &authHdr) && IS_STRING(authHdr)) {
                const char* authStr = AS_CSTRING(authHdr);
                if (strncmp(authStr, "Bearer ", 7) == 0) {
                    const char* tokenPart = authStr + 7;
                    const char* dot1 = strchr(tokenPart, '.');
                    const char* dot2 = dot1 ? strchr(dot1 + 1, '.') : NULL;
                    if (dot1 && dot2) {
                        Value decodeArgs[2];
                        decodeArgs[0] = OBJ_VAL(copyString(tokenPart, (int)strlen(tokenPart)));
                        decodeArgs[1] = secVal;
                        push(decodeArgs[0]);
                        Value decodedVal = jwtDecodeNative(2, decodeArgs);
                        pop(); // decodeArgs[0]

                        if (IS_DICT(decodedVal)) {
                        push(decodedVal); /* T32: root payload across vars-dict GC */
                        ObjDict* payload = AS_DICT(decodedVal);
                        Value vVal;
                        bool isValid = false;
                        if (dictGetByCString(payload, "verified", &vVal) && IS_BOOL(vVal) && AS_BOOL(vVal)) isValid = true;
                        else if (dictGetByCString(payload, "valid", &vVal) && IS_BOOL(vVal) && AS_BOOL(vVal)) isValid = true;

                        if (isValid) {
                            authed = true;
                            ObjDict* varsDict = getOrCreateVarsDict(cDict);
                            push(OBJ_VAL(varsDict)); /* T32 */
                            dictSetByCString(varsDict, "jwt_payload", decodedVal); /* T32 */
                            Value subVal;
                            if (dictGetByCString(payload, "sub", &subVal)) {
                                dictSetByCString(varsDict, "user_id", subVal); /* T32 */
                            }
                            pop(); /* T32: varsDict */
                        }
                        pop(); /* T32: decodedVal */
                    }
                    }
                }
            }
            if (!authed) {
                ObjDict* unauth = newDict();
                push(OBJ_VAL(unauth));
                dictSet(unauth, OBJ_VAL(copyString("status", 6)), INT_VAL(401));
                dictSetByCString(unauth, "type", OBJ_VAL(copyString("application/json", 16)));
                dictSetByCString(unauth, "body", OBJ_VAL(copyString("{\"error\":\"Unauthorized: Invalid or expired JWT token\"}", 54)));
                applyGuardCors(unauth, cDict, corsEnabled);
                *outEarlyResponse = pop();
                return true;
            }
        }
        return true;
    }

    if (strcmp(nameStr, "ip_filter") == 0) {
        /* B-5: the peer address recorded by the server wins. X-Forwarded-For and
         * friends are attacker-controlled, so they are consulted only when the
         * app explicitly opts in with trust_proxy: true. */
        const char* clientIp = NULL;
        Value reqVal;
        if (dictGetByCString(cDict, "req", &reqVal) && IS_DICT(reqVal)) {
            Value addrVal;
            if (dictGetByCString(AS_DICT(reqVal), "remote_addr", &addrVal) && IS_STRING(addrVal)) {
                clientIp = AS_CSTRING(addrVal);
            }
        }
        Value trustVal;
        bool trustProxy = (dictGetByCString(mw, "trust_proxy", &trustVal) &&
                           IS_BOOL(trustVal) && AS_BOOL(trustVal));
        char forwardedIp[64];
        if (trustProxy) {
            Value ipHdr;
            const char* forwarded = NULL;
            if (dictGetByCString(reqHeaders, "CF-Connecting-IP", &ipHdr) && IS_STRING(ipHdr)) {
                forwarded = AS_CSTRING(ipHdr);
            } else if (dictGetByCString(reqHeaders, "X-Forwarded-For", &ipHdr) && IS_STRING(ipHdr)) {
                forwarded = AS_CSTRING(ipHdr);
            } else if (dictGetByCString(reqHeaders, "X-Real-IP", &ipHdr) && IS_STRING(ipHdr)) {
                forwarded = AS_CSTRING(ipHdr);
            }
            if (forwarded != NULL) {
                /* "client, proxy1, proxy2": the first hop is the client. */
                size_t n = 0;
                while (forwarded[n] != '\0' && forwarded[n] != ',' && forwarded[n] != ' ' &&
                       n < sizeof(forwardedIp) - 1) {
                    n++;
                }
                if (n > 0) {
                    memcpy(forwardedIp, forwarded, n);
                    forwardedIp[n] = '\0';
                    clientIp = forwardedIp;
                }
            }
        }

        if (clientIp == NULL) {
            /* No trustworthy address. An allow list must fail closed; a deny list
             * has nothing to match, so it simply passes. */
            Value allowProbe;
            bool hasAllowList = (dictGetByCString(mw, "allow", &allowProbe) && IS_LIST(allowProbe) &&
                                 AS_LIST(allowProbe)->items.count > 0);
            if (hasAllowList) {
                *outEarlyResponse = webGuardResponse(403,
                    "{\"error\":\"Forbidden: client address is unknown\"}", corsEnabled, cDict);
                return true;
            }
            return true;
        }

        // 1. Check Deny list
        Value denyVal;
        if (dictGetByCString(mw, "deny", &denyVal) && IS_LIST(denyVal)) {
            ObjList* dList = AS_LIST(denyVal);
            for (int i = 0; i < dList->items.count; i++) {
                if (IS_STRING(dList->items.values[i]) &&
                    strcmp(AS_CSTRING(dList->items.values[i]), clientIp) == 0) {
                    ObjDict* forb = newDict();
                    push(OBJ_VAL(forb));
                    dictSet(forb, OBJ_VAL(copyString("status", 6)), INT_VAL(403));
                    dictSetByCString(forb, "type", OBJ_VAL(copyString("application/json", 16)));
                    dictSetByCString(forb, "body", OBJ_VAL(copyString("{\"error\":\"Forbidden: IP address is blacklisted\"}", 48)));
                    applyGuardCors(forb, cDict, corsEnabled);
                    *outEarlyResponse = pop();
                    return true;
                }
            }
        }

        // 2. Check Allow list
        Value allowVal;
        if (dictGetByCString(mw, "allow", &allowVal) && IS_LIST(allowVal)) {
            ObjList* aList = AS_LIST(allowVal);
            if (aList->items.count > 0) {
                bool allowed = false;
                for (int i = 0; i < aList->items.count; i++) {
                    if (IS_STRING(aList->items.values[i]) &&
                        strcmp(AS_CSTRING(aList->items.values[i]), clientIp) == 0) {
                        allowed = true;
                        break;
                    }
                }
                if (!allowed) {
                    ObjDict* forb = newDict();
                    push(OBJ_VAL(forb));
                    dictSet(forb, OBJ_VAL(copyString("status", 6)), INT_VAL(403));
                    dictSetByCString(forb, "type", OBJ_VAL(copyString("application/json", 16)));
                    dictSetByCString(forb, "body", OBJ_VAL(copyString("{\"error\":\"Forbidden: IP address not allowed\"}", 45)));
                    applyGuardCors(forb, cDict, corsEnabled);
                    *outEarlyResponse = pop();
                    return true;
                }
            }
        }
        return true;
    }

    return false;
}

void parseQueryString(const char* queryStr, ObjDict* queryDict) {
    if (!queryStr || !queryDict || !*queryStr) return;
    const char* cur = queryStr;
    while (*cur) {
        char key[64];
        char val[256];
        int kLen = 0;
        int vLen = 0;

        while (*cur && *cur != '=' && *cur != '&' && kLen < 63) {
            key[kLen++] = *cur++;
        }
        key[kLen] = '\0';

        if (*cur == '=') {
            cur++;
            while (*cur && *cur != '&' && vLen < 255) {
                val[vLen++] = *cur++;
            }
        }
        val[vLen] = '\0';

        if (*cur == '&') cur++;

        if (kLen > 0) {
            dictSet(queryDict, OBJ_VAL(copyString(key, kLen)),
                    OBJ_VAL(copyString(val, vLen)));
        }
    }
}

bool webRequestDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (!IS_DICT(receiver)) return false;
    ObjDict* req = AS_DICT(receiver);

    if (strcmp(methodName, "param") == 0) {
        if (argCount < 1) { *outResult = NONE_VAL; return true; }
        Value paramsVal;
        if (dictGetByCString(req, "params", &paramsVal) && IS_DICT(paramsVal)) {
            Value v;
            if (dictGet(AS_DICT(paramsVal), args[0], &v)) {
                *outResult = v;
                return true;
            }
        }
        *outResult = NONE_VAL;
        return true;
    }

    if (strcmp(methodName, "query") == 0) {
        Value qVal;
        if (!dictGetByCString(req, "query", &qVal) || !IS_DICT(qVal)) {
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
        Value hVal;
        if (!dictGetByCString(req, "headers", &hVal) || !IS_DICT(hVal)) {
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

    if (strcmp(methodName, "body") == 0) {
        Value bVal;
        if (dictGetByCString(req, "body", &bVal)) {
            *outResult = bVal;
            return true;
        }
        *outResult = NONE_VAL;
        return true;
    }

    return false;
}

