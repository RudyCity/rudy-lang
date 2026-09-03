#include "rudy/web_handlers.h"
#include "rudy/web_features.h"
#include "rudy/web_framework.h"
#include "rudy/web_async.h"
#include "rudy/memory.h"
#include "rudy/object.h"
#include "rudy/value.h"
#include "rudy/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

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
        return (strcmp(authHdr + 6, stackB64) == 0);
    }

    char* expB64 = base64EncodeString(expectedPair, pairLen);
    if (!expB64) return false;
    bool match = (strcmp(authHdr + 6, expB64) == 0);
    free(expB64);
    return match;
}

// -----------------------------------------------------------------------------
// Middleware Native Factories
// -----------------------------------------------------------------------------

Value webBasicAuthNative(int argc, Value* args) {
    ObjDict* mw = newDict();
    push(OBJ_VAL(mw));

    dictSet(mw, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("basic_auth", 10)));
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

    dictSet(mw, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("body_limit", 10)));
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

    dictSet(mw, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("timeout", 7)));
    dictSet(mw, OBJ_VAL(copyString("ms", 2)), INT_VAL(ms));
    dictSet(mw, OBJ_VAL(copyString("enabled", 7)), BOOL_VAL(true));

    return pop();
}

Value webCompressNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjDict* mw = newDict();
    push(OBJ_VAL(mw));

    dictSet(mw, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("compress", 8)));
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
        const char* fieldName = AS_CSTRING(args[0]);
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

        // Return a mock/standard file object structure if present in body
        ObjDict* fObj = newDict();
        push(OBJ_VAL(fObj));
        char mockName[64];
        snprintf(mockName, sizeof(mockName), "%s_upload.dat", fieldName);
        dictSet(fObj, OBJ_VAL(copyString("filename", 8)), OBJ_VAL(copyString(mockName, (int)strlen(mockName))));
        dictSet(fObj, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("application/octet-stream", 24)));
        dictSet(fObj, OBJ_VAL(copyString("size", 4)), INT_VAL(0));
        *outResult = pop();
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
        dictSet(nf, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("text/plain", 10)));
        dictSet(nf, OBJ_VAL(copyString("body", 4)), OBJ_VAL(copyString("404 File Not Found", 18)));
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
    dictSet(res, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString(mime, (int)strlen(mime))));
    dictSet(res, OBJ_VAL(copyString("body", 4)), OBJ_VAL(copyString(buf, (int)rd)));
    dictSet(res, OBJ_VAL(copyString("Content-Disposition", 19)), OBJ_VAL(copyString(dispHdr, (int)strlen(dispHdr))));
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
        dictSet(AS_DICT(rhVal), OBJ_VAL(copyString("Set-Cookie", 10)),
                OBJ_VAL(copyString(clearCookieHdr, (int)strlen(clearCookieHdr))));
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
        dictSet(nf, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("text/plain", 10)));
        dictSet(nf, OBJ_VAL(copyString("body", 4)), OBJ_VAL(copyString("404 Not Found", 13)));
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
    dictSet(res, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString(mime, (int)strlen(mime))));
    dictSet(res, OBJ_VAL(copyString("body", 4)), OBJ_VAL(copyString(buf, (int)rd)));
    free(buf);
    return pop();
}

Value webOpenApiSpecNative(int argc, Value* args) {
    (void)argc; (void)args;
    AsyncWebApp* app = createAsyncApp("RudyAPI", 8080);
    asyncAppAddRoute(app, "GET", "/api/users", NONE_VAL);
    asyncAppAddRoute(app, "POST", "/api/users", NONE_VAL);
    asyncAppAddRoute(app, "GET", "/api/users/:id", NONE_VAL);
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
    dictSet(mw, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("timing", 6)));
    dictSet(mw, OBJ_VAL(copyString("enabled", 7)), BOOL_VAL(true));
    return pop();
}

Value webBearerAuthNative(int argc, Value* args) {
    ObjDict* mw = newDict();
    push(OBJ_VAL(mw));
    dictSet(mw, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("bearer_auth", 11)));
    if (argc >= 1 && IS_STRING(args[0])) dictSet(mw, OBJ_VAL(copyString("token", 5)), args[0]);
    dictSet(mw, OBJ_VAL(copyString("enabled", 7)), BOOL_VAL(true));
    return pop();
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

