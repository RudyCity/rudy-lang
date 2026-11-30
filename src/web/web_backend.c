/*
 * Rudy backend essentials: sessions, rate limiting and multipart uploads.
 *
 * Everything here is transport-agnostic. It runs identically behind the raw
 * HTTP listener (app.listen) and the in-process dispatcher (app.fetch), which
 * is what makes it testable without opening a socket.
 */
#include "rudy/web/web_backend.h"
#include "rudy/web/web_features.h"
#include "rudy/web/web_handlers.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"
#include "rudy/stdlib/builtin_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#pragma comment(lib, "bcrypt.lib")
#endif

#define RUDY_SESSION_DEFAULT_TTL    3600
#define RUDY_SESSION_MAX_STORE      8192
#define RUDY_SESSION_SIG_HEX        16
#define RUDY_UPLOAD_MAX_BODY        (64 * 1024 * 1024)

/* ------------------------------------------------------------------------- */
/* Small helpers                                                             */
/* ------------------------------------------------------------------------- */

static long long backendNow(void) {
    return (long long)time(NULL);
}

static bool backendRandomBytes(uint8_t* out, size_t count) {
#ifdef _WIN32
    return BCryptGenRandom(NULL, out, (ULONG)count, BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0;
#else
    FILE* f = fopen("/dev/urandom", "rb");
    if (!f) return false;
    size_t rd = fread(out, 1, count, f);
    fclose(f);
    return rd == count;
#endif
}

static bool backendRandomHex(char* out, int byteCount) {
    static const char* hex = "0123456789abcdef";
    uint8_t buf[64];
    if (byteCount <= 0 || byteCount > (int)sizeof(buf)) return false;
    if (!backendRandomBytes(buf, (size_t)byteCount)) return false;
    for (int i = 0; i < byteCount; i++) {
        out[i * 2] = hex[buf[i] >> 4];
        out[i * 2 + 1] = hex[buf[i] & 0x0f];
    }
    out[byteCount * 2] = '\0';
    return true;
}

static bool headerNameEquals(const char* a, const char* b) {
    while (*a && *b) {
        unsigned char ca = (unsigned char)*a++;
        unsigned char cb = (unsigned char)*b++;
        if (ca >= 'A' && ca <= 'Z') ca = (unsigned char)(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = (unsigned char)(cb - 'A' + 'a');
        if (ca != cb) return false;
    }
    return *a == '\0' && *b == '\0';
}

/* Case-insensitive header lookup: HTTP header names are not case sensitive. */
static const char* backendHeader(ObjDict* headers, const char* name) {
    if (!headers || !name) return NULL;
    for (int i = 0; i < headers->capacity; i++) {
        DictEntry* e = &headers->entries[i];
        if (!e->isOccupied || e->isTombstone) continue;
        if (!IS_STRING(e->key) || !IS_STRING(e->value)) continue;
        if (headerNameEquals(AS_CSTRING(e->key), name)) return AS_CSTRING(e->value);
    }
    return NULL;
}

/* Long-lived backend state lives in the "web" module globals table, which the
 * GC marks, so the stores survive collections without a bespoke root API. */
static Value backendState(void) {
    ObjModule* m = getOrCreateModule("web");
    Value found;
    if (tableGet(&m->globals, copyString("__backend_state", 15), &found) && IS_DICT(found)) {
        return found;
    }
    ObjDict* state = newDict();
    push(OBJ_VAL(state));
    ObjDict* sessions = newDict();
    push(OBJ_VAL(sessions));
    dictSetByCString(state, "sessions", OBJ_VAL(sessions));
    pop();
    char secretHex[65];
    if (!backendRandomHex(secretHex, 32)) {
        /* Signing without entropy is still better than failing every request;
         * the value is process-unique and never leaves the server. */
        snprintf(secretHex, sizeof(secretHex), "rudy-%lld-%p", backendNow(), (void*)state);
    }
    dictSetByCString(state, "secret", OBJ_VAL(copyString(secretHex, (int)strlen(secretHex))));
    tableSet(&m->globals, copyString("__backend_state", 15), OBJ_VAL(state));
    return pop();
}

static ObjDict* backendSubdict(Value state, const char* key) {
    Value found;
    if (dictGetByCString(AS_DICT(state), key, &found) && IS_DICT(found)) return AS_DICT(found);
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(AS_DICT(state), key, OBJ_VAL(d));
    pop();
    return d;
}

static const char* backendSecret(ObjDict* mw) {
    if (mw) {
        Value v;
        if (dictGetByCString(mw, "secret", &v) && IS_STRING(v) && AS_CSTRING(v)[0] != '\0') {
            return AS_CSTRING(v);
        }
    }
    Value state = backendState();
    Value v;
    if (dictGetByCString(AS_DICT(state), "secret", &v) && IS_STRING(v)) return AS_CSTRING(v);
    return "rudy";
}

static int backendIntOption(ObjDict* d, const char* key, int fallback) {
    Value v;
    if (d && dictGetByCString(d, key, &v)) {
        if (IS_INT(v)) return (int)AS_INT(v);
        if (IS_FLOAT(v)) return (int)AS_FLOAT(v);
    }
    return fallback;
}

static bool backendBoolOption(ObjDict* d, const char* key) {
    Value v;
    if (d && dictGetByCString(d, key, &v)) return IS_BOOL(v) ? AS_BOOL(v) : false;
    return false;
}

static const char* backendStringOption(ObjDict* d, const char* key, const char* fallback) {
    Value v;
    if (d && dictGetByCString(d, key, &v) && IS_STRING(v)) return AS_CSTRING(v);
    return fallback;
}

static void backendHmacHex(const char* secret, const char* sid, char out[RUDY_SESSION_SIG_HEX + 1]) {
    static const char* hex = "0123456789abcdef";
    uint8_t mac[32];
    compute_hmac_sha256_raw((const uint8_t*)secret, strlen(secret),
                            (const uint8_t*)sid, strlen(sid), mac);
    for (int i = 0; i < RUDY_SESSION_SIG_HEX / 2; i++) {
        out[i * 2] = hex[mac[i] >> 4];
        out[i * 2 + 1] = hex[mac[i] & 0x0f];
    }
    out[RUDY_SESSION_SIG_HEX] = '\0';
}

static void applyGuardCors(ObjDict* resp, ObjDict* cDict, bool corsEnabled) {
    if (!corsEnabled || !resp) return;
    const char* origin = "*";
    Value ov;
    if (cDict && dictGetByCString(cDict, "cors_allow_origin", &ov) && IS_STRING(ov)) {
        origin = AS_CSTRING(ov);
    }
    if (origin[0] == '\0') return;
    dictSetByCString(resp, "Access-Control-Allow-Origin",
                     OBJ_VAL(copyString(origin, (int)strlen(origin))));
}

/* ------------------------------------------------------------------------- */
/* Session store                                                             */
/* ------------------------------------------------------------------------- */

static ObjDict* sessionStore(void) {
    return backendSubdict(backendState(), "sessions");
}

static void sessionPrune(ObjDict* store, long long now) {
    ObjString* expired[256];
    int count = 0;
    if (store->count < 1024) return;
    for (int i = 0; i < store->capacity && count < 256; i++) {
        DictEntry* e = &store->entries[i];
        if (!e->isOccupied || e->isTombstone) continue;
        if (!IS_STRING(e->key) || !IS_DICT(e->value)) continue;
        Value exp;
        if (dictGetByCString(AS_DICT(e->value), "exp", &exp) && IS_INT(exp) && AS_INT(exp) <= now) {
            expired[count++] = AS_STRING(e->key);
        }
    }
    for (int i = 0; i < count; i++) {
        dictDelete(store, OBJ_VAL(expired[i]));
    }
}

static void sessionWriteCookie(ObjDict* c, ObjDict* mw, const char* sid) {
    if (!c || !sid) return;
    const char* name = backendStringOption(mw, "cookie", "rudy_session");
    const char* sameSite = backendStringOption(mw, "same_site", "Lax");
    int ttl = backendIntOption(mw, "ttl", RUDY_SESSION_DEFAULT_TTL);
    bool secure = backendBoolOption(mw, "secure");
    char sig[RUDY_SESSION_SIG_HEX + 1];
    backendHmacHex(backendSecret(mw), sid, sig);

    char cookie[512];
    snprintf(cookie, sizeof(cookie), "%s=%s.%s; Path=/; HttpOnly; SameSite=%s; Max-Age=%d%s",
             name, sid, sig, sameSite, ttl, secure ? "; Secure" : "");

    Value rhVal;
    ObjDict* rh = NULL;
    if (dictGetByCString(c, "res_headers", &rhVal) && IS_DICT(rhVal)) {
        rh = AS_DICT(rhVal);
    } else {
        ObjDict* fresh = newDict();
        push(OBJ_VAL(fresh));
        dictSetByCString(c, "res_headers", OBJ_VAL(fresh));
        pop();
        rh = fresh;
    }
    dictSetByCString(rh, "Set-Cookie", OBJ_VAL(copyString(cookie, (int)strlen(cookie))));
}

static void sessionExpireCookie(ObjDict* c, ObjDict* mw) {
    if (!c) return;
    const char* name = backendStringOption(mw, "cookie", "rudy_session");
    char cookie[256];
    snprintf(cookie, sizeof(cookie),
             "%s=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0; Expires=Thu, 01 Jan 1970 00:00:00 GMT",
             name);
    Value rhVal;
    ObjDict* rh = NULL;
    if (dictGetByCString(c, "res_headers", &rhVal) && IS_DICT(rhVal)) {
        rh = AS_DICT(rhVal);
    } else {
        ObjDict* fresh = newDict();
        push(OBJ_VAL(fresh));
        dictSetByCString(c, "res_headers", OBJ_VAL(fresh));
        pop();
        rh = fresh;
    }
    dictSetByCString(rh, "Set-Cookie", OBJ_VAL(copyString(cookie, (int)strlen(cookie))));
}

static ObjDict* sessionCreate(ObjDict* c, ObjDict* mw) {
    ObjDict* store = sessionStore();
    long long now = backendNow();
    sessionPrune(store, now);
    if (store->count >= RUDY_SESSION_MAX_STORE) return NULL;

    char sid[33];
    if (!backendRandomHex(sid, 16)) return NULL;

    int ttl = backendIntOption(mw, "ttl", RUDY_SESSION_DEFAULT_TTL);
    if (ttl <= 0) ttl = RUDY_SESSION_DEFAULT_TTL;

    ObjDict* data = newDict();
    push(OBJ_VAL(data));
    ObjDict* entry = newDict();
    push(OBJ_VAL(entry));
    dictSetByCString(entry, "data", OBJ_VAL(data));
    dictSetByCString(entry, "exp", INT_VAL(now + ttl));
    dictSetByCString(store, sid, OBJ_VAL(entry));
    pop(); /* entry */
    pop(); /* data: now rooted by the store */

    dictSetByCString(c, "_session_id", OBJ_VAL(copyString(sid, 32)));
    dictSetByCString(c, "_session_data", OBJ_VAL(data));
    if (mw) dictSetByCString(c, "_session_cfg", OBJ_VAL(mw));
    sessionWriteCookie(c, mw, sid);
    return data;
}

/* Sliding expiration: refresh the server-side deadline once less than half of
 * the configured ttl remains, so an active client keeps its session without a
 * cookie rewrite on every response. */
static void sessionTouch(ObjDict* entry, ObjDict* mw, long long now) {
    if (!entry) return;
    int ttl = backendIntOption(mw, "ttl", RUDY_SESSION_DEFAULT_TTL);
    if (ttl <= 0) return;
    Value expVal;
    long long exp = 0;
    if (dictGetByCString(entry, "exp", &expVal) && IS_INT(expVal)) exp = AS_INT(expVal);
    if (exp - now >= ttl / 2) return;
    dictSetByCString(entry, "exp", INT_VAL(now + ttl));
}

static void sessionTouchFromContext(ObjDict* c, ObjDict* mw) {
    Value idVal;
    if (!dictGetByCString(c, "_session_id", &idVal) || !IS_STRING(idVal)) return;
    Value entryVal;
    if (!dictGetByCString(sessionStore(), AS_CSTRING(idVal), &entryVal) || !IS_DICT(entryVal)) return;
    sessionTouch(AS_DICT(entryVal), mw, backendNow());
}

static ObjDict* sessionLookup(ObjDict* c, ObjDict* mw, const char* cookieValue) {
    const char* dot = strrchr(cookieValue, '.');
    if (!dot || dot == cookieValue) return NULL;
    size_t sidLen = (size_t)(dot - cookieValue);
    if (sidLen != 32) return NULL;

    char sid[33];
    memcpy(sid, cookieValue, sidLen);
    sid[sidLen] = '\0';

    char expected[RUDY_SESSION_SIG_HEX + 1];
    backendHmacHex(backendSecret(mw), sid, expected);
    if (strlen(dot + 1) != RUDY_SESSION_SIG_HEX ||
        !timing_safe_compare(dot + 1, RUDY_SESSION_SIG_HEX, expected, RUDY_SESSION_SIG_HEX)) {
        return NULL;
    }

    ObjDict* store = sessionStore();
    Value entryVal;
    if (!dictGetByCString(store, sid, &entryVal) || !IS_DICT(entryVal)) return NULL;

    ObjDict* entry = AS_DICT(entryVal);
    Value expVal;
    long long now = backendNow();
    if (dictGetByCString(entry, "exp", &expVal) && IS_INT(expVal) && AS_INT(expVal) <= now) {
        ObjString* key = copyString(sid, 32);
        push(OBJ_VAL(key));
        dictDelete(store, OBJ_VAL(key));
        pop();
        return NULL;
    }

    Value dataVal;
    if (!dictGetByCString(entry, "data", &dataVal) || !IS_DICT(dataVal)) return NULL;
    ObjDict* data = AS_DICT(dataVal);
    sessionTouch(entry, mw, now);

    dictSetByCString(c, "_session_id", OBJ_VAL(copyString(sid, 32)));
    dictSetByCString(c, "_session_data", OBJ_VAL(data));
    return data;
}

/* Session dict accessor: c.session() / c.session(key) / c.session(key, value) */
static bool sessionContext(ObjDict* c, int argCount, Value* args, Value* outResult) {
    ObjDict* mw = NULL;
    Value cfgVal;
    if (dictGetByCString(c, "_session_cfg", &cfgVal) && IS_DICT(cfgVal)) mw = AS_DICT(cfgVal);

    Value dataVal;
    ObjDict* data = NULL;
    if (dictGetByCString(c, "_session_data", &dataVal) && IS_DICT(dataVal)) data = AS_DICT(dataVal);
    if (!data) data = sessionCreate(c, mw);
    if (!data) {
        *outResult = NONE_VAL;
        return true;
    }

    if (argCount == 0) {
        sessionTouchFromContext(c, mw);
        *outResult = OBJ_VAL(data);
        return true;
    }
    if (argCount == 1) {
        Value v;
        sessionTouchFromContext(c, mw);
        *outResult = dictGet(data, args[0], &v) ? v : NONE_VAL;
        return true;
    }
    dictSet(data, args[0], args[1]);
    sessionTouchFromContext(c, mw);
    *outResult = args[1];
    return true;
}

static ObjDict* sessionConfig(ObjDict* c) {
    Value cfgVal;
    if (dictGetByCString(c, "_session_cfg", &cfgVal) && IS_DICT(cfgVal)) return AS_DICT(cfgVal);
    return NULL;
}

/* Rotate the session id: the new session starts empty and the old entry is
 * dropped. Call this after a privilege change (login, role switch) so an
 * attacker-supplied session id cannot become the authenticated one. */
static bool sessionRegenerateContext(ObjDict* c, Value* outResult) {
    Value idVal;
    if (dictGetByCString(c, "_session_id", &idVal) && IS_STRING(idVal)) {
        ObjDict* store = sessionStore();
        Value key = idVal;
        dictDelete(store, key);
    }
    ObjDict* mw = sessionConfig(c);
    dictDelete(c, OBJ_VAL(copyString("_session_id", 11)));
    dictDelete(c, OBJ_VAL(copyString("_session_data", 13)));
    ObjDict* data = sessionCreate(c, mw);
    *outResult = data ? OBJ_VAL(data) : NONE_VAL;
    return true;
}

static bool sessionDestroyContext(ObjDict* c, Value* outResult) {
    Value idVal;
    if (dictGetByCString(c, "_session_id", &idVal) && IS_STRING(idVal)) {
        ObjDict* store = sessionStore();
        Value key = idVal;
        dictDelete(store, key);
    }
    ObjDict* mw = sessionConfig(c);
    sessionExpireCookie(c, mw);

    dictDelete(c, OBJ_VAL(copyString("_session_id", 11)));
    dictDelete(c, OBJ_VAL(copyString("_session_data", 13)));
    *outResult = BOOL_VAL(true);
    return true;
}

/* c.csrf_token(): mint a token and, when the session middleware is installed,
 * bind it to the materialised session under "csrf" so web.csrf() can check the
 * X-CSRF-Token header against the server-side value. Without a session there is
 * nothing to bind to, so this degrades to the module-level web.csrf_token()
 * contract: a fresh token that the app must store itself (double submit). */
static bool csrfTokenContext(ObjDict* c, Value* outResult) {
    char token[33];
    if (!webCsrfMintHex(token)) {
        runtimeError("c.csrf_token(): no secure random source is available on this system.");
        *outResult = NONE_VAL;
        return true;
    }

    Value dataVal;
    ObjDict* data = NULL;
    if (dictGetByCString(c, "_session_data", &dataVal) && IS_DICT(dataVal)) {
        data = AS_DICT(dataVal);
    } else if (sessionConfig(c) != NULL) {
        /* c.session() materialises the session (and emits the signed cookie). */
        Value sessVal = NONE_VAL;
        if (sessionContext(c, 0, NULL, &sessVal) && IS_DICT(sessVal)) data = AS_DICT(sessVal);
    }

    ObjString* tokenStr = copyString(token, 32);
    push(OBJ_VAL(tokenStr));
    if (data) dictSetByCString(data, "csrf", OBJ_VAL(tokenStr));
    *outResult = OBJ_VAL(tokenStr);
    pop();
    return true;
}

/* ------------------------------------------------------------------------- */
/* Multipart / form parsing                                                  */
/* ------------------------------------------------------------------------- */

static const char* findBytes(const char* hay, size_t hayLen, const char* needle,
                             size_t needleLen, size_t from) {
    if (!hay || !needle || needleLen == 0 || hayLen < needleLen) return NULL;
    for (size_t i = from; i + needleLen <= hayLen; i++) {
        if (hay[i] == needle[0] && memcmp(hay + i, needle, needleLen) == 0) return hay + i;
    }
    return NULL;
}

/* Extract `name="value"` / `filename="value"` from a part header block. */
static void extractDispositionParam(const char* hay, size_t len, const char* key,
                                    char* out, size_t cap) {
    size_t keyLen = strlen(key);
    size_t pos = 0;
    while (pos + keyLen <= len) {
        const char* hit = findBytes(hay, len, key, keyLen, pos);
        if (!hit) return;
        size_t at = (size_t)(hit - hay);
        if (at >= 4 && memcmp(hay + at - 4, "file", 4) == 0) {
            pos = at + keyLen; /* skip the "name=" inside "filename=" */
            continue;
        }
        size_t p = at + keyLen;
        size_t w = 0;
        while (p < len && hay[p] != '"' && w + 1 < cap) out[w++] = hay[p++];
        out[w] = '\0';
        return;
    }
}

static void extractContentType(const char* hay, size_t len, char* out, size_t cap) {
    const char* hit = findBytes(hay, len, "Content-Type:", 13, 0);
    if (!hit) {
        out[0] = '\0';
        return;
    }
    size_t p = (size_t)(hit - hay) + 13;
    while (p < len && (hay[p] == ' ' || hay[p] == '\t')) p++;
    size_t w = 0;
    while (p < len && hay[p] != '\r' && hay[p] != '\n' && w + 1 < cap) out[w++] = hay[p++];
    out[w] = '\0';
}

static const char* contentTypeHeader(ObjDict* headers) {
    const char* ct = backendHeader(headers, "Content-Type");
    return ct ? ct : "";
}

static bool parseMultipart(const char* body, size_t len, const char* boundary,
                           ObjDict* form, ObjDict* files) {
    char delim[256];
    int dl = snprintf(delim, sizeof(delim), "--%s", boundary);
    if (dl <= 2 || (size_t)dl >= sizeof(delim)) return false;
    size_t dlLen = (size_t)dl;

    char nextDelim[300];
    int nd = snprintf(nextDelim, sizeof(nextDelim), "\r\n--%s", boundary);
    if (nd <= 4 || (size_t)nd >= sizeof(nextDelim)) return false;
    size_t ndLen = (size_t)nd;

    const char* cur = findBytes(body, len, delim, dlLen, 0);
    if (!cur) return false;

    int parts = 0;
    while (cur && parts < 512) {
        size_t off = (size_t)(cur - body) + dlLen;
        if (off + 1 < len && body[off] == '-' && body[off + 1] == '-') break; /* closing */
        if (off < len && body[off] == '\r') off++;
        if (off < len && body[off] == '\n') off++;

        const char* hdrStart = body + off;
        const char* hdrEnd = findBytes(body, len, "\r\n\r\n", 4, off);
        size_t blankLen = 4;
        if (!hdrEnd) {
            hdrEnd = findBytes(body, len, "\n\n", 2, off);
            blankLen = 2;
        }
        if (!hdrEnd) break;

        size_t hdrLen = (size_t)(hdrEnd - hdrStart);
        size_t contentStart = (size_t)(hdrEnd - body) + blankLen;

        const char* after = findBytes(body, len, nextDelim, ndLen, contentStart);
        size_t contentEnd;
        if (after) {
            contentEnd = (size_t)(after - body);
        } else {
            contentEnd = len;
        }
        if (contentEnd < contentStart) contentEnd = contentStart;
        size_t contentLen = contentEnd - contentStart;
        if (contentLen > RUDY_UPLOAD_MAX_BODY) contentLen = RUDY_UPLOAD_MAX_BODY;

        char name[128];
        char filename[256];
        char ctype[128];
        name[0] = '\0';
        filename[0] = '\0';
        extractDispositionParam(hdrStart, hdrLen, "name=\"", name, sizeof(name));
        extractDispositionParam(hdrStart, hdrLen, "filename=\"", filename, sizeof(filename));
        extractContentType(hdrStart, hdrLen, ctype, sizeof(ctype));

        if (name[0] != '\0') {
            if (filename[0] != '\0') {
                ObjDict* file = newDict();
                push(OBJ_VAL(file));
                dictSetByCString(file, "filename",
                                 OBJ_VAL(copyString(filename, (int)strlen(filename))));
                dictSetByCString(file, "content_type",
                                 OBJ_VAL(copyString(ctype[0] ? ctype : "application/octet-stream",
                                                    (int)strlen(ctype[0] ? ctype : "application/octet-stream"))));
                dictSetByCString(file, "size", INT_VAL((int64_t)contentLen));
                dictSetByCString(file, "content",
                                 OBJ_VAL(copyString(body + contentStart, (int)contentLen)));
                dictSetByCString(files, name, OBJ_VAL(file));
                pop(); /* file */
            } else {
                dictSetByCString(form, name,
                                 OBJ_VAL(copyString(body + contentStart, (int)contentLen)));
            }
        }

        parts++;
        cur = after ? (after + 2) : NULL; /* skip CRLF, land on "--boundary" */
    }
    return true;
}

void webBackendParseBody(ObjDict* c) {
    Value reqVal;
    if (!c || !dictGetByCString(c, "req", &reqVal) || !IS_DICT(reqVal)) return;
    ObjDict* req = AS_DICT(reqVal);

    Value parsedVal;
    if (dictGetByCString(req, "_body_parsed", &parsedVal) && IS_BOOL(parsedVal) && AS_BOOL(parsedVal)) {
        return;
    }
    dictSetByCString(req, "_body_parsed", BOOL_VAL(true));

    ObjDict* form = newDict();
    push(OBJ_VAL(form));
    ObjDict* files = newDict();
    push(OBJ_VAL(files));

    Value bodyVal;
    Value headersVal;
    ObjDict* headers = NULL;
    if (dictGetByCString(req, "headers", &headersVal) && IS_DICT(headersVal)) headers = AS_DICT(headersVal);

    if (dictGetByCString(req, "body", &bodyVal) && IS_STRING(bodyVal)) {
        const char* ct = contentTypeHeader(headers);
        const char* bodyStr = AS_CSTRING(bodyVal);
        size_t bodyLen = (size_t)AS_STRING(bodyVal)->length;

        if (strncmp(ct, "multipart/form-data", 19) == 0) {
            const char* b = strstr(ct, "boundary=");
            if (b) {
                b += 9;
                char boundary[200];
                size_t w = 0;
                if (*b == '"') {
                    b++;
                    while (*b && *b != '"' && w + 1 < sizeof(boundary)) boundary[w++] = *b++;
                } else {
                    while (*b && *b != ';' && *b != ' ' && w + 1 < sizeof(boundary)) boundary[w++] = *b++;
                }
                boundary[w] = '\0';
                if (w > 0) {
                    if (bodyLen > RUDY_UPLOAD_MAX_BODY) bodyLen = RUDY_UPLOAD_MAX_BODY;
                    (void)parseMultipart(bodyStr, bodyLen, boundary, form, files);
                }
            }
        } else if (strncmp(ct, "application/x-www-form-urlencoded", 33) == 0) {
            parseFormUrlencoded(bodyStr, form);
        } else if (strncmp(ct, "application/json", 16) == 0 && bodyLen > 0) {
            /* JSON request bodies are decoded once here so handlers get a dict
             * instead of re-parsing the raw string (and c.validate can use it). */
            Value parsed = jsonLoads(1, &bodyVal);
            if (!IS_NONE(parsed)) {
                push(parsed);
                dictSet(req, OBJ_VAL(copyString("json", 4)), parsed);
                pop();
            }
        }
    }

    dictSet(req, OBJ_VAL(copyString("form", 4)), OBJ_VAL(form));
    dictSet(req, OBJ_VAL(copyString("files", 5)), OBJ_VAL(files));
    pop(); /* files */
    pop(); /* form */
}

static bool saveFileContext(ObjDict* c, int argCount, Value* args, Value* outResult) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        *outResult = BOOL_VAL(false);
        return true;
    }
    webBackendParseBody(c);
    Value reqVal;
    if (!dictGetByCString(c, "req", &reqVal) || !IS_DICT(reqVal)) {
        *outResult = BOOL_VAL(false);
        return true;
    }
    Value filesVal;
    if (!dictGetByCString(AS_DICT(reqVal), "files", &filesVal) || !IS_DICT(filesVal)) {
        *outResult = BOOL_VAL(false);
        return true;
    }
    Value fileVal;
    if (!dictGet(AS_DICT(filesVal), args[0], &fileVal) || !IS_DICT(fileVal)) {
        *outResult = BOOL_VAL(false);
        return true;
    }
    Value contentVal;
    if (!dictGetByCString(AS_DICT(fileVal), "content", &contentVal) || !IS_STRING(contentVal)) {
        *outResult = BOOL_VAL(false);
        return true;
    }
    const char* path = AS_CSTRING(args[1]);
    FILE* f = fopen(path, "wb");
    if (!f) {
        *outResult = BOOL_VAL(false);
        return true;
    }
    int len = AS_STRING(contentVal)->length;
    size_t written = fwrite(AS_CSTRING(contentVal), 1, (size_t)len, f);
    fclose(f);
    *outResult = BOOL_VAL(written == (size_t)len);
    return true;
}

/* ------------------------------------------------------------------------- */
/* Middleware engines                                                        */
/* ------------------------------------------------------------------------- */

static void sessionMiddleware(ObjDict* mw, ObjDict* reqHeaders, ObjDict* cDict) {
    /* Remember the config so c.session() can lazily create a session. */
    if (mw && cDict) dictSetByCString(cDict, "_session_cfg", OBJ_VAL(mw));

    const char* cookieHeader = backendHeader(reqHeaders, "Cookie");
    if (!cookieHeader || cookieHeader[0] == '\0') return;

    ObjDict* jar = newDict();
    push(OBJ_VAL(jar));
    parseCookiesHeader(cookieHeader, jar);

    const char* name = backendStringOption(mw, "cookie", "rudy_session");
    Value rawVal;
    if (dictGetByCString(jar, name, &rawVal) && IS_STRING(rawVal)) {
        (void)sessionLookup(cDict, mw, AS_CSTRING(rawVal));
    }
    pop(); /* jar */
}

static bool rateLimitMiddleware(ObjDict* mw, ObjDict* resHeaders, ObjDict* cDict,
                                bool corsEnabled, Value* outEarlyResponse) {
    int limit = backendIntOption(mw, "limit", 60);
    int window = backendIntOption(mw, "window", 60);
    if (limit <= 0) limit = 60;
    if (window <= 0) window = 60;

    const char* ip = "unknown";
    Value reqVal;
    if (dictGetByCString(cDict, "req", &reqVal) && IS_DICT(reqVal)) {
        Value ipVal;
        if (dictGetByCString(AS_DICT(reqVal), "remote_addr", &ipVal) && IS_STRING(ipVal) &&
            AS_CSTRING(ipVal)[0] != '\0') {
            ip = AS_CSTRING(ipVal);
        }
    }

    ObjDict* buckets = NULL;
    Value bucketsVal;
    if (dictGetByCString(mw, "_buckets", &bucketsVal) && IS_DICT(bucketsVal)) {
        buckets = AS_DICT(bucketsVal);
    } else {
        buckets = newDict();
        push(OBJ_VAL(buckets));
        dictSetByCString(mw, "_buckets", OBJ_VAL(buckets));
        pop(); /* buckets is now rooted by the middleware dict */
    }

    long long now = backendNow();
    ObjDict* bucket = NULL;
    Value bucketVal;
    if (dictGetByCString(buckets, ip, &bucketVal) && IS_DICT(bucketVal)) {
        bucket = AS_DICT(bucketVal);
    }

    long long reset = now + window;
    int used = 0;
    if (bucket) {
        Value resetVal, usedVal;
        if (dictGetByCString(bucket, "reset", &resetVal) && IS_INT(resetVal)) reset = AS_INT(resetVal);
        if (dictGetByCString(bucket, "used", &usedVal) && IS_INT(usedVal)) used = (int)AS_INT(usedVal);
        if (now >= reset) {
            reset = now + window;
            used = 0;
        }
    } else {
        bucket = newDict();
        push(OBJ_VAL(bucket));
        dictSetByCString(buckets, ip, OBJ_VAL(bucket));
        pop(); /* bucket is now rooted by the middleware's bucket table */
        reset = now + window;
        used = 0;
    }

    used++;
    dictSetByCString(bucket, "used", INT_VAL(used));
    dictSetByCString(bucket, "reset", INT_VAL(reset));

    int remaining = limit - used;
    if (remaining < 0) remaining = 0;

    char limitBuf[32];
    char remainingBuf[32];
    char resetBuf[32];
    snprintf(limitBuf, sizeof(limitBuf), "%d", limit);
    snprintf(remainingBuf, sizeof(remainingBuf), "%d", remaining);
    snprintf(resetBuf, sizeof(resetBuf), "%lld", reset);
    dictSetByCString(resHeaders, "X-RateLimit-Limit", OBJ_VAL(copyString(limitBuf, (int)strlen(limitBuf))));
    dictSetByCString(resHeaders, "X-RateLimit-Remaining", OBJ_VAL(copyString(remainingBuf, (int)strlen(remainingBuf))));
    dictSetByCString(resHeaders, "X-RateLimit-Reset", OBJ_VAL(copyString(resetBuf, (int)strlen(resetBuf))));

    if (used > limit) {
        long long retry = reset - now;
        if (retry < 1) retry = 1;
        ObjDict* resp = newDict();
        push(OBJ_VAL(resp));
        dictSetByCString(resp, "status", INT_VAL(429));
        dictSetByCString(resp, "type", OBJ_VAL(copyString("application/json", 16)));
        dictSetByCString(resp, "body",
                         OBJ_VAL(copyString("{\"error\":\"Too Many Requests\"}", 28)));
        dictSetByCString(resp, "X-RateLimit-Limit", OBJ_VAL(copyString(limitBuf, (int)strlen(limitBuf))));
        dictSetByCString(resp, "X-RateLimit-Remaining",
                         OBJ_VAL(copyString(remainingBuf, (int)strlen(remainingBuf))));
        dictSetByCString(resp, "X-RateLimit-Reset", OBJ_VAL(copyString(resetBuf, (int)strlen(resetBuf))));
        char retryBuf[32];
        snprintf(retryBuf, sizeof(retryBuf), "%lld", retry);
        dictSetByCString(resp, "Retry-After", OBJ_VAL(copyString(retryBuf, (int)strlen(retryBuf))));
        applyGuardCors(resp, cDict, corsEnabled);
        *outEarlyResponse = pop();
        return true;
    }
    return false;
}

bool webBackendMiddleware(ObjDict* mw, ObjDict* reqHeaders, ObjDict* resHeaders,
                          ObjDict* cDict, bool corsEnabled, Value* outEarlyResponse) {
    if (!mw || !outEarlyResponse) return false;
    Value nameVal;
    if (!dictGetByCString(mw, "name", &nameVal) || !IS_STRING(nameVal)) return false;
    const char* name = AS_CSTRING(nameVal);

    if (strcmp(name, "session") == 0) {
        sessionMiddleware(mw, reqHeaders, cDict);
        return true;
    }
    if (strcmp(name, "rate_limit") == 0) {
        return rateLimitMiddleware(mw, resHeaders, cDict, corsEnabled, outEarlyResponse);
    }
    return false;
}

/* ------------------------------------------------------------------------- */
/* Native factories                                                          */
/* ------------------------------------------------------------------------- */

Value webSessionNative(int argc, Value* args) {
    ObjDict* mw = newDict();
    push(OBJ_VAL(mw));
    dictSetByCString(mw, "name", OBJ_VAL(copyString("session", 7)));
    int ttl = RUDY_SESSION_DEFAULT_TTL;
    const char* cookie = "rudy_session";
    bool secure = false;
    const char* sameSite = "Lax";

    if (argc >= 1 && IS_DICT(args[0])) {
        ObjDict* opts = AS_DICT(args[0]);
        ttl = backendIntOption(opts, "ttl", ttl);
        cookie = backendStringOption(opts, "cookie", cookie);
        secure = backendBoolOption(opts, "secure");
        sameSite = backendStringOption(opts, "same_site", sameSite);
        Value secretVal;
        if (dictGetByCString(opts, "secret", &secretVal) && IS_STRING(secretVal)) {
            dictSetByCString(mw, "secret", secretVal);
        }
    }

    dictSetByCString(mw, "ttl", INT_VAL(ttl));
    dictSetByCString(mw, "cookie", OBJ_VAL(copyString(cookie, (int)strlen(cookie))));
    dictSetByCString(mw, "same_site", OBJ_VAL(copyString(sameSite, (int)strlen(sameSite))));
    dictSetByCString(mw, "secure", BOOL_VAL(secure));
    dictSetByCString(mw, "enabled", BOOL_VAL(true));
    return pop();
}

Value webRateLimitNative(int argc, Value* args) {
    int limit = 60;
    int window = 60;
    if (argc >= 1 && IS_DICT(args[0])) {
        ObjDict* opts = AS_DICT(args[0]);
        limit = backendIntOption(opts, "limit", limit);
        window = backendIntOption(opts, "window", window);
    } else {
        if (argc >= 1 && IS_INT(args[0])) limit = (int)AS_INT(args[0]);
        if (argc >= 2 && IS_INT(args[1])) window = (int)AS_INT(args[1]);
    }
    if (limit <= 0) limit = 60;
    if (window <= 0) window = 60;

    ObjDict* mw = newDict();
    push(OBJ_VAL(mw));
    dictSetByCString(mw, "name", OBJ_VAL(copyString("rate_limit", 10)));
    dictSetByCString(mw, "limit", INT_VAL(limit));
    dictSetByCString(mw, "window", INT_VAL(window));
    dictSetByCString(mw, "enabled", BOOL_VAL(true));
    return pop();
}

/* ------------------------------------------------------------------------- */
/* Context dispatch                                                          */
/* ------------------------------------------------------------------------- */

bool webBackendContextDispatch(ObjDict* c, const char* methodName, int argCount,
                               Value* args, Value* outResult) {
    if (strcmp(methodName, "session") == 0) {
        return sessionContext(c, argCount, args, outResult);
    }
    if (strcmp(methodName, "session_destroy") == 0) {
        return sessionDestroyContext(c, outResult);
    }
    if (strcmp(methodName, "session_id") == 0) {
        Value idVal;
        *outResult = (dictGetByCString(c, "_session_id", &idVal) && IS_STRING(idVal))
                         ? idVal
                         : NONE_VAL;
        return true;
    }
    if (strcmp(methodName, "session_regenerate") == 0) {
        return sessionRegenerateContext(c, outResult);
    }
    if (strcmp(methodName, "csrf_token") == 0) {
        return csrfTokenContext(c, outResult);
    }
    if (strcmp(methodName, "multipart") == 0) {
        webBackendParseBody(c);
        ObjDict* out = newDict();
        push(OBJ_VAL(out));
        Value reqVal;
        if (dictGetByCString(c, "req", &reqVal) && IS_DICT(reqVal)) {
            Value formVal, filesVal;
            if (dictGetByCString(AS_DICT(reqVal), "form", &formVal)) {
                dictSetByCString(out, "form", formVal);
            }
            if (dictGetByCString(AS_DICT(reqVal), "files", &filesVal)) {
                dictSetByCString(out, "files", filesVal);
            }
        }
        *outResult = pop();
        return true;
    }
    if (strcmp(methodName, "save_file") == 0) {
        return saveFileContext(c, argCount, args, outResult);
    }
    if (strcmp(methodName, "json_body") == 0) {
        webBackendParseBody(c);
        Value reqVal;
        if (dictGetByCString(c, "req", &reqVal) && IS_DICT(reqVal)) {
            Value jsonVal;
            if (dictGetByCString(AS_DICT(reqVal), "json", &jsonVal)) {
                *outResult = jsonVal;
                return true;
            }
        }
        *outResult = NONE_VAL;
        return true;
    }
    return false;
}
