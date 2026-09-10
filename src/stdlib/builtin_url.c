#include "rudy/stdlib/builtin_internal.h"

// ============================================================================
// Rudy Standard Library: URL & Query Parsing Engine (RFC 3986 compliant)
// ============================================================================

static bool isUnreservedChar(unsigned char c, const char* safe) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) {
        return true;
    }
    if (c == '-' || c == '_' || c == '.' || c == '~') {
        return true;
    }
    if (safe != NULL && strchr(safe, c) != NULL) {
        return true;
    }
    return false;
}

static char* percentEncode(const char* str, int len, const char* safe, bool spaceAsPlus) {
    // Worst case expansion: 3x length
    size_t cap = (size_t)len * 3 + 1;
    if (cap < 64) cap = 64;
    char* out = (char*)malloc(cap);
    if (!out) return NULL;

    size_t pos = 0;
    for (int i = 0; i < len; i++) {
        unsigned char c = (unsigned char)str[i];
        if (spaceAsPlus && c == ' ') {
            out[pos++] = '+';
        } else if (isUnreservedChar(c, safe)) {
            out[pos++] = (char)c;
        } else {
            static const char hexChars[] = "0123456789ABCDEF";
            out[pos++] = '%';
            out[pos++] = hexChars[(c >> 4) & 0x0F];
            out[pos++] = hexChars[c & 0x0F];
        }
    }
    out[pos] = '\0';
    return out;
}

static int hexVal(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static char* percentDecode(const char* str, int len, bool plusAsSpace, int* outLen) {
    char* out = (char*)malloc((size_t)len + 1);
    if (!out) return NULL;

    int pos = 0;
    for (int i = 0; i < len; i++) {
        if (plusAsSpace && str[i] == '+') {
            out[pos++] = ' ';
        } else if (str[i] == '%' && i + 2 < len) {
            int h1 = hexVal(str[i + 1]);
            int h2 = hexVal(str[i + 2]);
            if (h1 >= 0 && h2 >= 0) {
                out[pos++] = (char)((h1 << 4) | h2);
                i += 2;
            } else {
                out[pos++] = str[i];
            }
        } else {
            out[pos++] = str[i];
        }
    }
    out[pos] = '\0';
    if (outLen) *outLen = pos;
    return out;
}

// url.quote(string, safe="/")
static Value urlQuoteNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("url.quote() requires a string argument.");
        return NONE_VAL;
    }
    ObjString* str = AS_STRING(args[0]);
    const char* safe = (argCount >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "/";
    char* encoded = percentEncode(str->chars, str->length, safe, false);
    if (!encoded) return OBJ_VAL(copyString("", 0));
    ObjString* res = copyString(encoded, (int)strlen(encoded));
    free(encoded);
    return OBJ_VAL(res);
}

// url.quote_plus(string, safe="")
static Value urlQuotePlusNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("url.quote_plus() requires a string argument.");
        return NONE_VAL;
    }
    ObjString* str = AS_STRING(args[0]);
    const char* safe = (argCount >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "";
    char* encoded = percentEncode(str->chars, str->length, safe, true);
    if (!encoded) return OBJ_VAL(copyString("", 0));
    ObjString* res = copyString(encoded, (int)strlen(encoded));
    free(encoded);
    return OBJ_VAL(res);
}

// url.unquote(string)
static Value urlUnquoteNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("url.unquote() requires a string argument.");
        return NONE_VAL;
    }
    ObjString* str = AS_STRING(args[0]);
    int outLen = 0;
    char* decoded = percentDecode(str->chars, str->length, false, &outLen);
    if (!decoded) return OBJ_VAL(copyString("", 0));
    ObjString* res = copyString(decoded, outLen);
    free(decoded);
    return OBJ_VAL(res);
}

// url.unquote_plus(string)
static Value urlUnquotePlusNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("url.unquote_plus() requires a string argument.");
        return NONE_VAL;
    }
    ObjString* str = AS_STRING(args[0]);
    int outLen = 0;
    char* decoded = percentDecode(str->chars, str->length, true, &outLen);
    if (!decoded) return OBJ_VAL(copyString("", 0));
    ObjString* res = copyString(decoded, outLen);
    free(decoded);
    return OBJ_VAL(res);
}

// url.parse(url_string)
static Value urlParseNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("url.parse() requires a URL string.");
        return NONE_VAL;
    }
    const char* raw = AS_CSTRING(args[0]);
    char scheme[32] = {0};
    char host[256] = {0};
    int port = 0;
    char path[1024] = "/";
    char query[1024] = {0};
    char fragment[256] = {0};

    const char* p = raw;
    const char* schemeEnd = strstr(p, "://");
    if (schemeEnd != NULL) {
        int sLen = (int)(schemeEnd - p);
        if (sLen < (int)sizeof(scheme)) {
            strncpy(scheme, p, sLen);
            scheme[sLen] = '\0';
        }
        if (strcmp(scheme, "https") == 0) port = 443;
        else if (strcmp(scheme, "http") == 0) port = 80;
        p = schemeEnd + 3;
    }

    const char* slash = strchr(p, '/');
    const char* qmark = strchr(p, '?');
    const char* hash = strchr(p, '#');
    const char* hostEnd = slash;
    if (hostEnd == NULL || (qmark != NULL && qmark < hostEnd)) hostEnd = qmark;
    if (hostEnd == NULL || (hash != NULL && hash < hostEnd)) hostEnd = hash;
    if (hostEnd == NULL) hostEnd = p + strlen(p);

    int hLen = (int)(hostEnd - p);
    char hostPort[256] = {0};
    if (hLen < (int)sizeof(hostPort)) {
        strncpy(hostPort, p, hLen);
        hostPort[hLen] = '\0';
    }

    // Check for userinfo (user:pass@host)
    char* atSign = strchr(hostPort, '@');
    char* actualHost = hostPort;
    if (atSign != NULL) {
        actualHost = atSign + 1;
    }

    char* colon = strchr(actualHost, ':');
    if (colon != NULL) {
        *colon = '\0';
        port = atoi(colon + 1);
    }
    snprintf(host, sizeof(host), "%s", actualHost);
    p = hostEnd;

    if (*p == '/') {
        const char* pEnd = strchr(p, '?');
        if (pEnd == NULL) pEnd = strchr(p, '#');
        if (pEnd == NULL) pEnd = p + strlen(p);
        int pLen = (int)(pEnd - p);
        if (pLen < (int)sizeof(path)) {
            strncpy(path, p, pLen);
            path[pLen] = '\0';
        }
        p = pEnd;
    }

    if (*p == '?') {
        p++;
        const char* qEnd = strchr(p, '#');
        if (qEnd == NULL) qEnd = p + strlen(p);
        int qLen = (int)(qEnd - p);
        if (qLen < (int)sizeof(query)) {
            strncpy(query, p, qLen);
            query[qLen] = '\0';
        }
        p = qEnd;
    }

    if (*p == '#') {
        p++;
        strncpy(fragment, p, sizeof(fragment) - 1);
        fragment[sizeof(fragment) - 1] = '\0';
    }

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("scheme", 6)), OBJ_VAL(copyString(scheme, (int)strlen(scheme))));
    dictSet(res, OBJ_VAL(copyString("host", 4)), OBJ_VAL(copyString(host, (int)strlen(host))));
    dictSet(res, OBJ_VAL(copyString("port", 4)), INT_VAL(port));
    dictSet(res, OBJ_VAL(copyString("path", 4)), OBJ_VAL(copyString(path, (int)strlen(path))));
    dictSet(res, OBJ_VAL(copyString("query", 5)), OBJ_VAL(copyString(query, (int)strlen(query))));
    dictSet(res, OBJ_VAL(copyString("fragment", 8)), OBJ_VAL(copyString(fragment, (int)strlen(fragment))));

    ObjDict* params = newDict();
    push(OBJ_VAL(params));
    if (strlen(query) > 0) {
        char qCopy[1024];
        strncpy(qCopy, query, sizeof(qCopy) - 1);
        qCopy[sizeof(qCopy) - 1] = '\0';

        char* token = strtok(qCopy, "&");
        while (token != NULL) {
            char* eq = strchr(token, '=');
            if (eq != NULL) {
                *eq = '\0';
                int kDecLen = 0, vDecLen = 0;
                char* kDec = percentDecode(token, (int)strlen(token), true, &kDecLen);
                char* vDec = percentDecode(eq + 1, (int)strlen(eq + 1), true, &vDecLen);
                dictSet(params, OBJ_VAL(copyString(kDec, kDecLen)),
                                OBJ_VAL(copyString(vDec, vDecLen)));
                free(kDec);
                free(vDec);
            } else {
                int kDecLen = 0;
                char* kDec = percentDecode(token, (int)strlen(token), true, &kDecLen);
                dictSet(params, OBJ_VAL(copyString(kDec, kDecLen)), BOOL_VAL(true));
                free(kDec);
            }
            token = strtok(NULL, "&");
        }
    }
    dictSet(res, OBJ_VAL(copyString("params", 6)), OBJ_VAL(params));
    pop(); // params
    pop(); // res
    return OBJ_VAL(res);
}

// url.encode_query(dict)
static Value urlEncodeQueryNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_DICT(args[0])) {
        runtimeError("url.encode_query() requires a dictionary.");
        return NONE_VAL;
    }
    ObjDict* dict = AS_DICT(args[0]);
    size_t cap = 1024;
    size_t offset = 0;
    char* buf = (char*)malloc(cap);
    if (!buf) return OBJ_VAL(copyString("", 0));
    buf[0] = '\0';

    bool first = true;
    for (int i = 0; i < dict->capacity; i++) {
        if (dict->entries[i].isOccupied) {
            char* kRaw = valueToStringAlloc(dict->entries[i].key);
            char* vRaw = valueToStringAlloc(dict->entries[i].value);

            char* kEnc = percentEncode(kRaw, (int)strlen(kRaw), "", true);
            char* vEnc = percentEncode(vRaw, (int)strlen(vRaw), "", true);

            size_t needed = strlen(kEnc) + strlen(vEnc) + 2;
            if (offset + needed >= cap) {
                cap = (cap + needed) * 2;
                buf = (char*)realloc(buf, cap);
            }

            int n = sprintf(buf + offset, "%s%s=%s", (first ? "" : "&"), kEnc, vEnc);
            first = false;
            if (n > 0) offset += (size_t)n;

            free(kRaw);
            free(vRaw);
            free(kEnc);
            free(vEnc);
        }
    }
    ObjString* res = copyString(buf, (int)offset);
    free(buf);
    return OBJ_VAL(res);
}

// url.decode_query(query_string)
static Value urlDecodeQueryNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("url.decode_query() requires a query string.");
        return NONE_VAL;
    }
    ObjDict* params = newDict();
    push(OBJ_VAL(params));
    const char* raw = AS_CSTRING(args[0]);
    if (*raw == '?') raw++;

    const char* p = raw;
    while (*p != '\0') {
        const char* pairStart = p;
        while (*p != '\0' && *p != '&') p++;
        int pairLen = (int)(p - pairStart);

        if (pairLen > 0) {
            const char* eq = memchr(pairStart, '=', pairLen);
            if (eq != NULL) {
                int kLen = (int)(eq - pairStart);
                int vLen = (int)(pairStart + pairLen - (eq + 1));
                int kDecLen = 0, vDecLen = 0;
                char* kDec = percentDecode(pairStart, kLen, true, &kDecLen);
                char* vDec = percentDecode(eq + 1, vLen, true, &vDecLen);
                dictSet(params, OBJ_VAL(copyString(kDec, kDecLen)),
                                OBJ_VAL(copyString(vDec, vDecLen)));
                free(kDec);
                free(vDec);
            } else {
                int kDecLen = 0;
                char* kDec = percentDecode(pairStart, pairLen, true, &kDecLen);
                dictSet(params, OBJ_VAL(copyString(kDec, kDecLen)), BOOL_VAL(true));
                free(kDec);
            }
        }
        if (*p == '&') p++;
    }
    pop();
    return OBJ_VAL(params);
}

// url.urljoin(base, relative)
static Value urlJoinNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("url.urljoin(base, relative) requires two string arguments.");
        return NONE_VAL;
    }
    const char* base = AS_CSTRING(args[0]);
    const char* rel = AS_CSTRING(args[1]);

    // If rel is an absolute URL (contains ://)
    if (strstr(rel, "://") != NULL) {
        return args[1];
    }

    char scheme[32] = {0};
    char hostPort[256] = {0};
    char basePath[1024] = "/";

    const char* schemeEnd = strstr(base, "://");
    if (schemeEnd != NULL) {
        int sLen = (int)(schemeEnd - base);
        if (sLen < (int)sizeof(scheme)) {
            strncpy(scheme, base, sLen);
            scheme[sLen] = '\0';
        }
        const char* hpStart = schemeEnd + 3;
        const char* pSlash = strchr(hpStart, '/');
        if (pSlash != NULL) {
            int hpLen = (int)(pSlash - hpStart);
            if (hpLen < (int)sizeof(hostPort)) {
                strncpy(hostPort, hpStart, hpLen);
                hostPort[hpLen] = '\0';
            }
            strncpy(basePath, pSlash, sizeof(basePath) - 1);
        } else {
            strncpy(hostPort, hpStart, sizeof(hostPort) - 1);
            basePath[0] = '/';
            basePath[1] = '\0';
        }
    } else {
        strncpy(basePath, base, sizeof(basePath) - 1);
    }

    // Strip query and fragment from basePath
    char* q = strchr(basePath, '?');
    if (q) *q = '\0';
    char* f = strchr(basePath, '#');
    if (f) *f = '\0';

    char resultPath[2048] = {0};
    if (rel[0] == '/') {
        // Absolute path on same host
        snprintf(resultPath, sizeof(resultPath), "%s", rel);
    } else if (rel[0] == '?' || rel[0] == '#') {
        // Query or fragment replacement
        snprintf(resultPath, sizeof(resultPath), "%s%s", basePath, rel);
    } else {
        // Relative path: replace file component of basePath with rel
        char* lastSlash = strrchr(basePath, '/');
        if (lastSlash != NULL) {
            *(lastSlash + 1) = '\0';
            snprintf(resultPath, sizeof(resultPath), "%s%s", basePath, rel);
        } else {
            snprintf(resultPath, sizeof(resultPath), "/%s", rel);
        }
    }

    char fullUrl[4096];
    if (scheme[0] != '\0' && hostPort[0] != '\0') {
        snprintf(fullUrl, sizeof(fullUrl), "%s://%s%s", scheme, hostPort, resultPath);
    } else {
        snprintf(fullUrl, sizeof(fullUrl), "%s", resultPath);
    }

    return OBJ_VAL(copyString(fullUrl, (int)strlen(fullUrl)));
}

// url.urlunparse(dict)
static Value urlUnparseNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_DICT(args[0])) {
        runtimeError("url.urlunparse(dict) requires a URL parts dictionary.");
        return NONE_VAL;
    }
    ObjDict* d = AS_DICT(args[0]);
    Value schemeVal, hostVal, portVal, pathVal, queryVal, fragVal;

    const char* scheme = dictGetByCString(d, "scheme", &schemeVal) && IS_STRING(schemeVal) ? AS_CSTRING(schemeVal) : "http";
    const char* host = dictGetByCString(d, "host", &hostVal) && IS_STRING(hostVal) ? AS_CSTRING(hostVal) : "";
    int port = dictGetByCString(d, "port", &portVal) && IS_INT(portVal) ? (int)AS_INT(portVal) : 0;
    const char* path = dictGetByCString(d, "path", &pathVal) && IS_STRING(pathVal) ? AS_CSTRING(pathVal) : "/";
    const char* query = dictGetByCString(d, "query", &queryVal) && IS_STRING(queryVal) ? AS_CSTRING(queryVal) : "";
    const char* fragment = dictGetByCString(d, "fragment", &fragVal) && IS_STRING(fragVal) ? AS_CSTRING(fragVal) : "";

    char buf[4096];
    int pos = 0;

    if (strlen(scheme) > 0 && strlen(host) > 0) {
        if (port > 0 && !(port == 80 && strcmp(scheme, "http") == 0) && !(port == 443 && strcmp(scheme, "https") == 0)) {
            pos += snprintf(buf + pos, sizeof(buf) - pos, "%s://%s:%d", scheme, host, port);
        } else {
            pos += snprintf(buf + pos, sizeof(buf) - pos, "%s://%s", scheme, host);
        }
    }

    if (path[0] != '/' && pos > 0) {
        pos += snprintf(buf + pos, sizeof(buf) - pos, "/%s", path);
    } else {
        pos += snprintf(buf + pos, sizeof(buf) - pos, "%s", path);
    }

    if (strlen(query) > 0) {
        pos += snprintf(buf + pos, sizeof(buf) - pos, "?%s", query);
    }
    if (strlen(fragment) > 0) {
        pos += snprintf(buf + pos, sizeof(buf) - pos, "#%s", fragment);
    }

    return OBJ_VAL(copyString(buf, pos));
}

void registerBuiltinUrl(void) {
    ObjModule* urlMod = getOrCreateModule("url");
    defineNativeInTable(&urlMod->globals, "parse", urlParseNative, 1);
    defineNativeInTable(&urlMod->globals, "encode_query", urlEncodeQueryNative, 1);
    defineNativeInTable(&urlMod->globals, "decode_query", urlDecodeQueryNative, 1);
    defineNativeInTable(&urlMod->globals, "quote", urlQuoteNative, -1);
    defineNativeInTable(&urlMod->globals, "quote_plus", urlQuotePlusNative, -1);
    defineNativeInTable(&urlMod->globals, "unquote", urlUnquoteNative, 1);
    defineNativeInTable(&urlMod->globals, "unquote_plus", urlUnquotePlusNative, 1);
    defineNativeInTable(&urlMod->globals, "urljoin", urlJoinNative, 2);
    defineNativeInTable(&urlMod->globals, "urlunparse", urlUnparseNative, 1);
}
