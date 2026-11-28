/* rudy lsp — Language Server Protocol server over stdio (P3-3, Task 36).
 *
 * Implements the LSP base protocol (Content-Length framing over binary
 * stdio) with JSON-RPC 2.0 payloads and the v1 feature set promised by
 * docs/lsp.md:
 *   - textDocument/publishDiagnostics: full-file compile (no execution) on
 *     every open/change; compile errors are captured by the diagnostic
 *     collector (src/core/diagnostic.c) and converted to LSP ranges.
 *   - textDocument/hover: builtin/keyword/stdlib-module docs + user symbols
 *     scanned from the buffer (`def NAME`, `class NAME`, `NAME =`).
 *   - textDocument/completion: keywords, the real builtin catalog, stdlib
 *     modules (with a verified member catalog for `.` triggers) and user
 *     symbols.
 *   - textDocument/definition: go-to-def for `def`/`class` targets in the
 *     same document.
 *
 * The shared framing writer + minimal JSON parser live here too — the DAP
 * adapter (dap_server.c) links against them (see lsp_server.h).
 *
 * Self-test: `rudy lsp --selftest` runs an in-process scripted session and
 * prints `[t36-lsp] N. name ... OK/FAIL` lines. */

#include "rudy/tooling/lsp_server.h"
#include "rudy/stdlib/builtin.h"
#include "rudy/frontend/compiler.h"
#include "rudy/frontend/lexer.h"
#include "rudy/core/diagnostic.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>

#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#else
#include <unistd.h>   /* write(): the framed writer bypasses FILE* on POSIX */
#endif

#define LSP_MAX_DOCS 32
#define LSP_MAX_DIAGS 64

/* ====================================================================
 * Small utilities
 * ==================================================================== */

static char* xstrdup(const char* s) {
    size_t n = strlen(s) + 1;
    char* p = (char*)malloc(n);
    if (p) memcpy(p, s, n);
    return p;
}

void lspSbInit(LspStrBuf* sb) { sb->s = NULL; sb->len = 0; sb->cap = 0; }

void lspSbFree(LspStrBuf* sb) {
    free(sb->s);
    lspSbInit(sb);
}

static void lspSbReserve(LspStrBuf* sb, size_t extra) {
    if (sb->len + extra + 1 > sb->cap) {
        size_t ncap = sb->cap ? sb->cap : 256;
        while (sb->len + extra + 1 > ncap) ncap *= 2;
        char* ns = (char*)realloc(sb->s, ncap);
        if (ns == NULL) return; /* keep old buffer on OOM */
        sb->s = ns;
        sb->cap = ncap;
    }
}

void lspSbAppendN(LspStrBuf* sb, const char* src, size_t n) {
    lspSbReserve(sb, n);
    if (sb->s == NULL && n > 0) return;
    memcpy(sb->s + sb->len, src, n);
    sb->len += n;
    sb->s[sb->len] = '\0';
}

void lspSbAppend(LspStrBuf* sb, const char* src) { lspSbAppendN(sb, src, strlen(src)); }

void lspSbPrintf(LspStrBuf* sb, const char* fmt, ...) {
    char tmp[1024];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if ((size_t)n < sizeof(tmp)) {
        lspSbAppendN(sb, tmp, (size_t)n);
        return;
    }
    /* long output: format again into a heap buffer */
    char* big = (char*)malloc((size_t)n + 1);
    if (big == NULL) return;
    va_start(ap, fmt);
    vsnprintf(big, (size_t)n + 1, fmt, ap);
    va_end(ap);
    lspSbAppendN(sb, big, (size_t)n);
    free(big);
}

/* ====================================================================
 * Minimal JSON parser (shared with the DAP adapter)
 * ==================================================================== */

typedef enum { LJ_NULL, LJ_BOOL, LJ_NUM, LJ_STR, LJ_ARR, LJ_OBJ } LjType;

struct LspJson {
    LjType type;
    bool b;
    double num;
    char* str;                 /* LJ_STR */
    struct LspJson** items;    /* LJ_ARR / LJ_OBJ values */
    char** keys;               /* LJ_OBJ keys (parallel to items) */
    int count;
    int capacity;
};

static LspJson* ljNew(LjType t) {
    LspJson* v = (LspJson*)calloc(1, sizeof(LspJson));
    if (v) v->type = t;
    return v;
}

void lspJsonFree(LspJson* v) {
    if (v == NULL) return;
    for (int i = 0; i < v->count; i++) {
        lspJsonFree(v->items[i]);
        if (v->keys) free(v->keys[i]);
    }
    free(v->items);
    free(v->keys);
    free(v->str);
    free(v);
}

static bool ljPush(LspJson* container, char* key, LspJson* item) {
    if (container->count >= container->capacity) {
        int ncap = container->capacity ? container->capacity * 2 : 8;
        LspJson** ni = (LspJson**)realloc(container->items, sizeof(LspJson*) * (size_t)ncap);
        if (ni == NULL) return false;
        container->items = ni;
        if (container->type == LJ_OBJ) {
            char** nk = (char**)realloc(container->keys, sizeof(char*) * (size_t)ncap);
            if (nk == NULL) return false;
            container->keys = nk;
        }
        container->capacity = ncap;
    }
    if (container->type == LJ_OBJ) container->keys[container->count] = key;
    container->items[container->count] = item;
    container->count++;
    return true;
}

/* Decode one \uXXXX escape (with surrogate pair) at text[*pos] (pos points
 * after the 'u'). Appends UTF-8 bytes to sb. Returns false on bad input. */
static bool ljDecodeUnicodeEscape(const char* text, size_t* pos, LspStrBuf* sb) {
    unsigned cp = 0;
    for (int i = 0; i < 4; i++) {
        char c = text[*pos + (size_t)i];
        int d;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
        else return false;
        cp = cp * 16u + (unsigned)d;
    }
    *pos += 4;
    if (cp >= 0xD800u && cp <= 0xDBFFu && text[*pos] == '\\' && text[*pos + 1] == 'u') {
        /* surrogate pair */
        size_t p2 = *pos + 2;
        unsigned lo = 0;
        bool ok = true;
        for (int i = 0; i < 4; i++) {
            char c = text[p2 + (size_t)i];
            int d;
            if (c >= '0' && c <= '9') d = c - '0';
            else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
            else { ok = false; break; }
            lo = lo * 16u + (unsigned)d;
        }
        if (ok && lo >= 0xDC00u && lo <= 0xDFFFu) {
            cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
            *pos = p2 + 4;
        }
    }
    /* UTF-8 encode */
    char buf[4];
    if (cp < 0x80u) {
        lspSbAppendN(sb, (const char*)&cp, 1);
    } else if (cp < 0x800u) {
        buf[0] = (char)(0xC0 | (cp >> 6));
        buf[1] = (char)(0x80 | (cp & 0x3Fu));
        lspSbAppendN(sb, buf, 2);
    } else if (cp < 0x10000u) {
        buf[0] = (char)(0xE0 | (cp >> 12));
        buf[1] = (char)(0x80 | ((cp >> 6) & 0x3Fu));
        buf[2] = (char)(0x80 | (cp & 0x3Fu));
        lspSbAppendN(sb, buf, 3);
    } else {
        buf[0] = (char)(0xF0 | (cp >> 18));
        buf[1] = (char)(0x80 | ((cp >> 12) & 0x3Fu));
        buf[2] = (char)(0x80 | ((cp >> 6) & 0x3Fu));
        buf[3] = (char)(0x80 | (cp & 0x3Fu));
        lspSbAppendN(sb, buf, 4);
    }
    return true;
}

static void ljSkipWs(const char* text, size_t* pos) {
    while (text[*pos] == ' ' || text[*pos] == '\t' ||
           text[*pos] == '\n' || text[*pos] == '\r') (*pos)++;
}

static LspJson* ljParseValue(const char* text, size_t* pos);

static char* ljParseStringRaw(const char* text, size_t* pos) {
    /* text[*pos] must be the opening quote */
    (*pos)++;
    LspStrBuf sb;
    lspSbInit(&sb);
    while (text[*pos] != '"') {
        char c = text[*pos];
        if (c == '\0') { lspSbFree(&sb); return NULL; }
        if (c == '\\') {
            (*pos)++;
            char e = text[*pos];
            switch (e) {
                case '"': lspSbAppendN(&sb, "\"", 1); (*pos)++; break;
                case '\\': lspSbAppendN(&sb, "\\", 1); (*pos)++; break;
                case '/': lspSbAppendN(&sb, "/", 1); (*pos)++; break;
                case 'b': lspSbAppendN(&sb, "\b", 1); (*pos)++; break;
                case 'f': lspSbAppendN(&sb, "\f", 1); (*pos)++; break;
                case 'n': lspSbAppendN(&sb, "\n", 1); (*pos)++; break;
                case 'r': lspSbAppendN(&sb, "\r", 1); (*pos)++; break;
                case 't': lspSbAppendN(&sb, "\t", 1); (*pos)++; break;
                case 'u': {
                    (*pos)++;
                    if (!ljDecodeUnicodeEscape(text, pos, &sb)) { lspSbFree(&sb); return NULL; }
                    break;
                }
                default: lspSbFree(&sb); return NULL;
            }
        } else {
            lspSbAppendN(&sb, &c, 1);
            (*pos)++;
        }
    }
    (*pos)++; /* closing quote */
    if (sb.s == NULL) {
        sb.s = (char*)malloc(1);
        if (sb.s == NULL) return NULL;
        sb.s[0] = '\0';
    }
    return sb.s; /* ownership transfers */
}

static LspJson* ljParseValue(const char* text, size_t* pos) {
    ljSkipWs(text, pos);
    char c = text[*pos];
    if (c == '{') {
        (*pos)++;
        LspJson* obj = ljNew(LJ_OBJ);
        if (obj == NULL) return NULL;
        ljSkipWs(text, pos);
        if (text[*pos] == '}') { (*pos)++; return obj; }
        for (;;) {
            ljSkipWs(text, pos);
            if (text[*pos] != '"') { lspJsonFree(obj); return NULL; }
            char* key = ljParseStringRaw(text, pos);
            if (key == NULL) { lspJsonFree(obj); return NULL; }
            ljSkipWs(text, pos);
            if (text[*pos] != ':') { free(key); lspJsonFree(obj); return NULL; }
            (*pos)++;
            LspJson* val = ljParseValue(text, pos);
            if (val == NULL) { free(key); lspJsonFree(obj); return NULL; }
            if (!ljPush(obj, key, val)) { free(key); lspJsonFree(val); lspJsonFree(obj); return NULL; }
            ljSkipWs(text, pos);
            if (text[*pos] == ',') { (*pos)++; continue; }
            if (text[*pos] == '}') { (*pos)++; return obj; }
            lspJsonFree(obj);
            return NULL;
        }
    }
    if (c == '[') {
        (*pos)++;
        LspJson* arr = ljNew(LJ_ARR);
        if (arr == NULL) return NULL;
        ljSkipWs(text, pos);
        if (text[*pos] == ']') { (*pos)++; return arr; }
        for (;;) {
            LspJson* val = ljParseValue(text, pos);
            if (val == NULL) { lspJsonFree(arr); return NULL; }
            if (!ljPush(arr, NULL, val)) { lspJsonFree(val); lspJsonFree(arr); return NULL; }
            ljSkipWs(text, pos);
            if (text[*pos] == ',') { (*pos)++; continue; }
            if (text[*pos] == ']') { (*pos)++; return arr; }
            lspJsonFree(arr);
            return NULL;
        }
    }
    if (c == '"') {
        char* s = ljParseStringRaw(text, pos);
        if (s == NULL) return NULL;
        LspJson* v = ljNew(LJ_STR);
        if (v == NULL) { free(s); return NULL; }
        v->str = s;
        return v;
    }
    if (c == 't' && strncmp(text + *pos, "true", 4) == 0) {
        *pos += 4;
        LspJson* v = ljNew(LJ_BOOL);
        if (v) v->b = true;
        return v;
    }
    if (c == 'f' && strncmp(text + *pos, "false", 5) == 0) {
        *pos += 5;
        return ljNew(LJ_BOOL);
    }
    if (c == 'n' && strncmp(text + *pos, "null", 4) == 0) {
        *pos += 4;
        return ljNew(LJ_NULL);
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        char* end = NULL;
        double d = strtod(text + *pos, &end);
        if (end == text + *pos) return NULL;
        *pos = (size_t)(end - text);
        LspJson* v = ljNew(LJ_NUM);
        if (v) v->num = d;
        return v;
    }
    return NULL;
}

LspJson* lspJsonParse(const char* text) {
    if (text == NULL) return NULL;
    size_t pos = 0;
    LspJson* v = ljParseValue(text, &pos);
    if (v == NULL) return NULL;
    ljSkipWs(text, &pos);
    if (text[pos] != '\0') { lspJsonFree(v); return NULL; }
    return v;
}

const LspJson* lspJsonGet(const LspJson* obj, const char* key) {
    if (obj == NULL || obj->type != LJ_OBJ || key == NULL) return NULL;
    for (int i = 0; i < obj->count; i++) {
        if (obj->keys[i] && strcmp(obj->keys[i], key) == 0) return obj->items[i];
    }
    return NULL;
}

const LspJson* lspJsonArrAt(const LspJson* arr, int index) {
    if (arr == NULL || arr->type != LJ_ARR || index < 0 || index >= arr->count) return NULL;
    return arr->items[index];
}

int lspJsonArrLen(const LspJson* arr) {
    if (arr == NULL || arr->type != LJ_ARR) return 0;
    return arr->count;
}

const char* lspJsonStr(const LspJson* v) {
    if (v == NULL || v->type != LJ_STR || v->str == NULL) return "";
    return v->str;
}

double lspJsonNum(const LspJson* v) {
    if (v == NULL || v->type != LJ_NUM) return 0.0;
    return v->num;
}

bool lspJsonBool(const LspJson* v) {
    if (v == NULL || v->type != LJ_BOOL) return false;
    return v->b;
}

bool lspJsonIsStr(const LspJson* v)  { return v && v->type == LJ_STR; }
bool lspJsonIsObj(const LspJson* v)  { return v && v->type == LJ_OBJ; }
bool lspJsonIsArr(const LspJson* v)  { return v && v->type == LJ_ARR; }
bool lspJsonIsNum(const LspJson* v)  { return v && v->type == LJ_NUM; }
bool lspJsonIsBool(const LspJson* v) { return v && v->type == LJ_BOOL; }
bool lspJsonIsNull(const LspJson* v) { return v && v->type == LJ_NULL; }

char* lspJsonEscape(const char* raw) {
    LspStrBuf sb;
    lspSbInit(&sb);
    lspSbAppend(&sb, "\"");
    if (raw != NULL) {
        for (const unsigned char* p = (const unsigned char*)raw; *p; p++) {
            unsigned char c = *p;
            switch (c) {
                case '"': lspSbAppend(&sb, "\\\""); break;
                case '\\': lspSbAppend(&sb, "\\\\"); break;
                case '\b': lspSbAppend(&sb, "\\b"); break;
                case '\f': lspSbAppend(&sb, "\\f"); break;
                case '\n': lspSbAppend(&sb, "\\n"); break;
                case '\r': lspSbAppend(&sb, "\\r"); break;
                case '\t': lspSbAppend(&sb, "\\t"); break;
                default:
                    if (c < 0x20u) lspSbPrintf(&sb, "\\u%04x", (unsigned)c);
                    else lspSbAppendN(&sb, (const char*)&c, 1);
            }
        }
    }
    lspSbAppend(&sb, "\"");
    return sb.s; /* ownership transfers (sb.s != NULL: at least quotes) */
}

/* ====================================================================
 * Framing + URI helpers (shared with the DAP adapter)
 * ==================================================================== */

static int g_protocolFd = -1; /* >= 0: frames go to this handle (DAP mode) */

void lspSetProtocolHandle(int fd) { g_protocolFd = fd; }

/* Write the whole buffer to the protocol fd. write()/_write() are marked
 * warn_unused_result on GCC/Clang, and a partial write must be retried anyway. */
static void lspWriteAll(int fd, const char* data, size_t len) {
    while (len > 0) {
#ifdef _WIN32
        int n = _write(fd, data, (unsigned)(len > 0x7fffffffu ? 0x7fffffffu : len));
#else
        ssize_t n = write(fd, data, len);
#endif
        if (n <= 0) return;   /* peer closed: nothing useful left to do */
        data += (size_t)n;
        len -= (size_t)n;
    }
}

void lspSendFrame(const char* json) {
    size_t len = strlen(json);
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    if (g_protocolFd >= 0) {
        /* DAP debuggee mode: write the protocol to the saved handle so the
         * debuggee's own printf output cannot corrupt the framing. */
        char hdr[64];
        int hn = snprintf(hdr, sizeof(hdr), "Content-Length: %zu\r\n\r\n", len);
        lspWriteAll(g_protocolFd, hdr, (size_t)hn);
        lspWriteAll(g_protocolFd, json, len);
        return;
    }
    printf("Content-Length: %zu\r\n\r\n%s", len, json);
    fflush(stdout);
}

static int hexDigit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

char* lspUriToPath(const char* uri) {
    if (uri == NULL) return NULL;
    if (strncmp(uri, "file://", 7) != 0) return xstrdup(uri);
    const char* rest = uri + 7;
    /* skip authority ("localhost" or empty) */
    if (strncmp(rest, "localhost", 9) == 0) rest += 9;
    /* Windows drive-letter URIs (file:///G:/x) must map to "G:/x", not
     * "/G:/x" (a leading slash anchors to the current drive's root). */
    if (rest[0] == '/' &&
        (((rest[1] >= 'A' && rest[1] <= 'Z') || (rest[1] >= 'a' && rest[1] <= 'z'))) &&
        rest[2] == ':') {
        rest++;
    }
    LspStrBuf sb;
    lspSbInit(&sb);
    for (; *rest; rest++) {
        if (*rest == '%' && hexDigit(rest[1]) >= 0 && hexDigit(rest[2]) >= 0) {
            char b = (char)((hexDigit(rest[1]) << 4) | hexDigit(rest[2]));
            lspSbAppendN(&sb, &b, 1);
            rest += 2;
        } else {
            lspSbAppendN(&sb, rest, 1);
        }
    }
    return sb.s; /* may be empty string but never NULL after "file://" */
}

char* lspPathToUri(const char* path) {
    if (path == NULL) return NULL;
    LspStrBuf sb;
    lspSbInit(&sb);
    lspSbAppend(&sb, "file:///");
    for (const unsigned char* p = (const unsigned char*)path; *p; p++) {
        unsigned char c = *p;
        if (c == '\\') c = '/'; /* Windows separators -> URI form */
        bool keep = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                    (c >= '0' && c <= '9') || strchr("/-._~!$&'()*+,;=:@", c) != NULL;
        if (keep) lspSbAppendN(&sb, (const char*)&c, 1);
        else lspSbPrintf(&sb, "%%%02X", (unsigned)c);
    }
    return sb.s;
}

/* ====================================================================
 * LSP server state
 * ==================================================================== */

typedef struct {
    char* uri;
    char* text;
    int version;
} LspDoc;

typedef struct {
    LspDoc docs[LSP_MAX_DOCS];
    int docCount;
    bool shutdownRequested;
} LspState;

static LspState g_lsp;

static LspDoc* lspFindDoc(const char* uri) {
    for (int i = 0; i < g_lsp.docCount; i++) {
        if (strcmp(g_lsp.docs[i].uri, uri) == 0) return &g_lsp.docs[i];
    }
    return NULL;
}

static LspDoc* lspUpsertDoc(const char* uri, const char* text, int version) {
    LspDoc* doc = lspFindDoc(uri);
    if (doc != NULL) {
        free(doc->text);
        doc->text = xstrdup(text);
        doc->version = version;
        return doc;
    }
    if (g_lsp.docCount >= LSP_MAX_DOCS) return NULL;
    doc = &g_lsp.docs[g_lsp.docCount++];
    doc->uri = xstrdup(uri);
    doc->text = xstrdup(text);
    doc->version = version;
    return doc;
}

static void lspCloseDoc(const char* uri) {
    for (int i = 0; i < g_lsp.docCount; i++) {
        if (strcmp(g_lsp.docs[i].uri, uri) == 0) {
            free(g_lsp.docs[i].uri);
            free(g_lsp.docs[i].text);
            for (int j = i; j < g_lsp.docCount - 1; j++) g_lsp.docs[j] = g_lsp.docs[j + 1];
            g_lsp.docCount--;
            return;
        }
    }
}

/* ====================================================================
 * Diagnostics: compile in memory, capture via the collector, publish
 * ==================================================================== */

typedef struct {
    int line;   /* 0-based LSP line */
    int col;    /* 0-based LSP column */
    char* msg;  /* malloc'd copy of the raw compiler message */
} LspDiag;

/* Compile `source` with the diagnostic collector active. Returns the count
 * of captured diagnostics and fills `out` (caller frees via
 * lspFreeDiags()). Compiler line/col are 1-based; LSP wants 0-based. */
static int lspCollectDiagnostics(const char* source, LspDiag* out, int maxOut) {
    diagnosticCollectorBegin();
    ObjFunction* fn = compile(source);
    (void)fn;
    int n = diagnosticCollectorCount();
    if (n > maxOut) n = maxOut;
    for (int i = 0; i < n; i++) {
        int line = 0, col = 0;
        char msg[512];
        msg[0] = '\0';
        if (diagnosticCollectorGet(i, &line, &col, msg, sizeof(msg))) {
            out[i].line = line > 0 ? line - 1 : 0;
            out[i].col = col > 0 ? col - 1 : 0;
            out[i].msg = xstrdup(msg);
        } else {
            out[i].line = 0;
            out[i].col = 0;
            out[i].msg = NULL;
        }
    }
    diagnosticCollectorEnd();
    return n;
}

static void lspFreeDiags(LspDiag* diags, int count) {
    for (int i = 0; i < count; i++) free(diags[i].msg);
}

/* Compile without emitting anything to stderr (used by lsp.check()). */
static ObjFunction* lspCompileSilent(const char* source) {
    diagnosticCollectorBegin();
    ObjFunction* fn = compile(source);
    diagnosticCollectorEnd();
    return fn;
}

static void lspPublishDiagnostics(const char* uri, const char* text) {
    LspDiag diags[LSP_MAX_DIAGS];
    int count = lspCollectDiagnostics(text, diags, LSP_MAX_DIAGS);

    LspStrBuf sb;
    lspSbInit(&sb);
    char* eur = lspJsonEscape(uri);
    lspSbPrintf(&sb, "{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/publishDiagnostics\","
                  "\"params\":{\"uri\":%s,\"version\":", eur);
    LspDoc* doc = lspFindDoc(uri);
    lspSbPrintf(&sb, "%d,\"diagnostics\":[", doc ? doc->version : 0);
    for (int i = 0; i < count; i++) {
        char* mesc = lspJsonEscape(diags[i].msg ? diags[i].msg : "syntax error");
        lspSbPrintf(&sb, "%s{\"range\":{\"start\":{\"line\":%d,\"character\":%d},"
                      "\"end\":{\"line\":%d,\"character\":%d}},"
                      "\"severity\":1,\"source\":\"rudy\",\"message\":%s}",
                 i > 0 ? "," : "", diags[i].line, diags[i].col, diags[i].line, diags[i].col, mesc);
        free(mesc);
    }
    lspSbAppend(&sb, "]}}");
    lspSendFrame(sb.s);
    lspSbFree(&sb);
    free(eur);
    lspFreeDiags(diags, count);
}

/* ====================================================================
 * Symbol catalogs (verified against src/stdlib at Task 36)
 * ==================================================================== */

typedef struct { const char* name; const char* doc; } SymDoc;

static const SymDoc LSP_BUILTINS[] = {
    {"print", "print(*values) — print values to stdout, space-separated."},
    {"input", "input([prompt]) — read a line from stdin."},
    {"len", "len(obj) — length of a string, list, dict, set or tuple."},
    {"range", "range(stop) / range(start, stop[, step]) — lazy integer sequence."},
    {"type", "type(obj) — runtime type of a value."},
    {"str", "str(obj) — string representation."},
    {"int", "int(x) — convert to integer."},
    {"float", "float(x) — convert to float."},
    {"bool", "bool(x) — convert to boolean."},
    {"abs", "abs(n) — absolute value."},
    {"min", "min(iterable) / min(a, b, ...) — smallest item."},
    {"max", "max(iterable) / max(a, b, ...) — largest item."},
    {"sum", "sum(iterable[, start]) — sum of items."},
    {"round", "round(x[, ndigits]) — round half to even."},
    {"list", "list(iterable) — build a list."},
    {"dict", "dict(pairs) — build a dict."},
    {"set", "set(iterable) — build a set."},
    {"tuple", "tuple(iterable) — build a tuple."},
    {"frozenset", "frozenset(iterable) — immutable set."},
    {"enumerate", "enumerate(iterable[, start]) — (index, item) pairs."},
    {"zip", "zip(*iterables) — parallel iteration."},
    {"any", "any(iterable) — true if any item is truthy."},
    {"all", "all(iterable) — true if every item is truthy."},
    {"isinstance", "isinstance(obj, cls) — type test."},
    {"sorted", "sorted(iterable[, reverse]) — new sorted list."},
    {"reversed", "reversed(seq) — reversed iterator."},
    {"map", "map(fn, iterable) — apply fn to each item."},
    {"filter", "filter(fn, iterable) — keep truthy results."},
    {"iter", "iter(obj) — iterator over obj."},
    {"next", "next(it[, default]) — advance an iterator."},
    {"open", "open(path, mode) — file object."},
    {"readFile", "readFile(path) — whole file as a string."},
    {"writeFile", "writeFile(path, text) — write text to a file."},
    {"appendFile", "appendFile(path, text) — append text to a file."},
    {"bytes", "bytes(...) — byte sequence."},
    {"bytearray", "bytearray(...) — mutable byte sequence."},
    {"complex", "complex(re, im) — complex number."},
    {"divmod", "divmod(a, b) — (a // b, a % b)."},
    {"exit", "exit([code]) — terminate the interpreter."},
    {"eval", "eval(src) — evaluate a Rudy expression."},
    {"exec", "exec(src) — execute Rudy source."},
    {"help", "help(obj) — print help."},
    {"clock", "clock() — high-resolution seconds."},
    {"time", "time() — wall-clock seconds since epoch."},
    {"Ok", "Ok(v) — success variant of the result type."},
    {"Err", "Err(e) — error variant of the result type."},
    {"Some", "Some(v) — optional wrapper."},
    {"unwrap", "unwrap(opt) — unwrap or panic."},
    {"unwrap_or", "unwrap_or(opt, default) — unwrap with fallback."},
    {"unwrap_or_else", "unwrap_or_else(opt, fn) — lazy fallback."},
    {"panic", "panic(msg) — abort with a message."},
    {"memoryview", "memoryview(obj) — zero-copy view."},
    {NULL, NULL},
};

static const char* LSP_KEYWORDS[] = {
    "if", "elif", "else", "for", "while", "def", "class", "return", "import",
    "from", "as", "with", "try", "except", "finally", "raise", "lambda",
    "global", "nonlocal", "pass", "break", "continue", "and", "or", "not",
    "in", "is", "del", "yield", "assert", "async", "await", "match", "case",
    "None", "True", "False",
    NULL,
};

typedef struct { const char* name; const char* members; } ModuleDoc;

/* Member lists verified against src/stdlib sources (Task 36 recon). */
static const ModuleDoc LSP_MODULES[] = {
    {"asyncio", "run create_task sleep gather"},
    {"json", "dumps loads dump load"},
    {"math", "pi sqrt floor ceil log exp"},
    {"tensor", "zeros ones matmul randn"},
    {"time", "time sleep"},
    {"random", "random randint choice seed"},
    {"sys", "argv version path"},
    {"web", ""},
    {"pkg", ""},
    {"actor", ""},
    {"sqlite3", ""},
    {"tempfile", ""},
    {"lsp", "start check"},
    {NULL, NULL},
};

static const SymDoc LSP_KEYWORD_DOCS[] = {
    {"def", "def name(args): — function definition."},
    {"class", "class Name: — class definition."},
    {"if", "if cond: — conditional."},
    {"elif", "elif cond: — alternative branch."},
    {"else", "else: — fallback branch."},
    {"for", "for x in it: — iteration loop."},
    {"while", "while cond: — condition loop."},
    {"return", "return [v] — return from function."},
    {"import", "import mod — import a module."},
    {"from", "from mod import name — named import."},
    {"try", "try: ... except E: — exception handling."},
    {"except", "except [E [as name]]: — catch exceptions."},
    {"finally", "finally: — always-run cleanup."},
    {"raise", "raise E — raise an exception."},
    {"with", "with expr as name: — context manager."},
    {"lambda", "lambda args: expr — anonymous function."},
    {"yield", "yield v — generator suspension."},
    {"async", "async def — coroutine definition."},
    {"await", "await task — await a coroutine/task."},
    {"None", "None — absence of a value."},
    {"True", "True — boolean true."},
    {"False", "False — boolean false."},
    {NULL, NULL},
};

static const char* lspFindBuiltinDoc(const char* name) {
    for (int i = 0; LSP_BUILTINS[i].name != NULL; i++) {
        if (strcmp(LSP_BUILTINS[i].name, name) == 0) return LSP_BUILTINS[i].doc;
    }
    return NULL;
}

static const char* lspFindKeywordDoc(const char* name) {
    for (int i = 0; LSP_KEYWORD_DOCS[i].name != NULL; i++) {
        if (strcmp(LSP_KEYWORD_DOCS[i].name, name) == 0) return LSP_KEYWORD_DOCS[i].doc;
    }
    return NULL;
}

static bool lspIsKeyword(const char* name) {
    for (int i = 0; LSP_KEYWORDS[i] != NULL; i++) {
        if (strcmp(LSP_KEYWORDS[i], name) == 0) return true;
    }
    return false;
}

static const char* lspFindModuleDoc(const char* name) {
    for (int i = 0; LSP_MODULES[i].name != NULL; i++) {
        if (strcmp(LSP_MODULES[i].name, name) == 0) return LSP_MODULES[i].name;
    }
    return NULL;
}

static const char* lspFindModuleMembers(const char* name) {
    for (int i = 0; LSP_MODULES[i].name != NULL; i++) {
        if (strcmp(LSP_MODULES[i].name, name) == 0) return LSP_MODULES[i].members;
    }
    return NULL;
}

/* ====================================================================
 * Buffer utilities: line access, word extraction, user symbol scan
 * ==================================================================== */

/* Copy the 0-based line `lineNo` of text into buf (no trailing newline). */
static void lspGetLine(const char* text, int lineNo, char* buf, size_t cap) {
    buf[0] = '\0';
    if (text == NULL || lineNo < 0) return;
    int cur = 0;
    const char* p = text;
    while (*p != '\0' && cur < lineNo) {
        if (*p == '\n') cur++;
        p++;
    }
    if (cur != lineNo) return;
    const char* end = strchr(p, '\n');
    size_t len = end ? (size_t)(end - p) : strlen(p);
    if (len >= cap) len = cap - 1;
    memcpy(buf, p, len);
    buf[len] = '\0';
    /* strip trailing \r */
    size_t bl = strlen(buf);
    while (bl > 0 && (buf[bl - 1] == '\r' || buf[bl - 1] == '\n')) buf[--bl] = '\0';
}

static int lspCountLines(const char* text) {
    int n = 1;
    for (const char* p = text; *p; p++) if (*p == '\n') n++;
    return n;
}

/* Extract the identifier covering 0-based (line, col). Malloc'd, or NULL. */
static char* lspWordAt(const char* text, int line, int col) {
    char lbuf[2048];
    lspGetLine(text, line, lbuf, sizeof(lbuf));
    size_t len = strlen(lbuf);
    if ((size_t)col >= len) return NULL;
    int start = col;
    if (!(((lbuf[start] >= 'a' && lbuf[start] <= 'z') ||
           (lbuf[start] >= 'A' && lbuf[start] <= 'Z') || lbuf[start] == '_'))) {
        if (start > 0) start--;
        if (!(((lbuf[start] >= 'a' && lbuf[start] <= 'z') ||
               (lbuf[start] >= 'A' && lbuf[start] <= 'Z') || lbuf[start] == '_'))) {
            return NULL;
        }
    }
    int end = start;
    while (start > 0 && ((lbuf[start - 1] >= 'a' && lbuf[start - 1] <= 'z') ||
                         (lbuf[start - 1] >= 'A' && lbuf[start - 1] <= 'Z') ||
                         (lbuf[start - 1] >= '0' && lbuf[start - 1] <= '9') ||
                         lbuf[start - 1] == '_')) start--;
    while (lbuf[end] != '\0' && ((lbuf[end] >= 'a' && lbuf[end] <= 'z') ||
                                 (lbuf[end] >= 'A' && lbuf[end] <= 'Z') ||
                                 (lbuf[end] >= '0' && lbuf[end] <= '9') ||
                                 lbuf[end] == '_')) end++;
    size_t wl = (size_t)(end - start);
    if (wl == 0) return NULL;
    char* w = (char*)malloc(wl + 1);
    memcpy(w, lbuf + start, wl);
    w[wl] = '\0';
    return w;
}

typedef struct {
    char name[128];
    char decl[256];   /* trimmed declaration line */
    int line;         /* 0-based */
} LspUserSym;

typedef struct {
    LspUserSym syms[256];
    int count;
} LspUserSyms;

/* Scan a buffer for user definitions: `def NAME`, `class NAME`, `NAME =`. */
static void lspScanUserSymbols(const char* text, LspUserSyms* out) {
    out->count = 0;
    int lines = lspCountLines(text);
    for (int ln = 0; ln < lines && out->count < 256; ln++) {
        char lbuf[2048];
        lspGetLine(text, ln, lbuf, sizeof(lbuf));
        char* s = lbuf;
        while (*s == ' ' || *s == '\t') s++;
        const char* kind = NULL;
        if (strncmp(s, "def ", 4) == 0) kind = "def";
        else if (strncmp(s, "async def ", 10) == 0) kind = "def";
        else if (strncmp(s, "class ", 6) == 0) kind = "class";
        char name[128];
        name[0] = '\0';
        if (kind != NULL) {
            const char* p = s + (kind[0] == 'd' ? (s[0] == 'a' ? 10 : 4) : 6);
            const char* q = p;
            while ((*q >= 'a' && *q <= 'z') || (*q >= 'A' && *q <= 'Z') ||
                   (*q >= '0' && *q <= '9') || *q == '_') q++;
            size_t n = (size_t)(q - p);
            if (n > 0 && n < sizeof(name)) {
                memcpy(name, p, n);
                name[n] = '\0';
            }
        } else {
            /* NAME = ... (identifier at statement start, not == or +=) */
            const char* p = s;
            const char* q = p;
            if ((*q >= 'a' && *q <= 'z') || (*q >= 'A' && *q <= 'Z') || *q == '_') {
                while ((*q >= 'a' && *q <= 'z') || (*q >= 'A' && *q <= 'Z') ||
                       (*q >= '0' && *q <= '9') || *q == '_') q++;
                size_t n = (size_t)(q - p);
                if (n > 0 && n < sizeof(name) && q[0] == ' ' && q[1] == '=' && q[2] != '=') {
                    memcpy(name, p, n);
                    name[n] = '\0';
                    kind = "var";
                }
            }
        }
        if (name[0] == '\0') continue;
        /* skip keywords accidentally captured */
        if (lspIsKeyword(name)) continue;
        LspUserSym* sym = &out->syms[out->count];
        memset(sym, 0, sizeof(*sym));
        snprintf(sym->name, sizeof(sym->name), "%s", name);
        snprintf(sym->decl, sizeof(sym->decl), "%s", s);
        sym->line = ln;
        /* dedupe: keep the first declaration */
        bool dup = false;
        for (int i = 0; i < out->count; i++) {
            if (strcmp(out->syms[i].name, name) == 0) { dup = true; break; }
        }
        if (!dup) out->count++;
    }
}

static LspUserSym* lspFindUserSym(LspUserSyms* syms, const char* name) {
    for (int i = 0; i < syms->count; i++) {
        if (strcmp(syms->syms[i].name, name) == 0) return &syms->syms[i];
    }
    return NULL;
}

/* ====================================================================
 * Feature implementations: hover, completion, definition
 * ==================================================================== */

static char* lspBuildHoverMarkdown(const char* word, const char* text) {
    const char* doc = lspFindBuiltinDoc(word);
    if (doc != NULL) {
        LspStrBuf sb;
        lspSbInit(&sb);
        lspSbPrintf(&sb, "```rudy\n%s\n```\n%s", word, doc);
        return sb.s;
    }
    const char* kdoc = lspFindKeywordDoc(word);
    if (kdoc != NULL) {
        LspStrBuf sb;
        lspSbInit(&sb);
        lspSbPrintf(&sb, "```rudy\n%s\n```\n%s", word, kdoc);
        return sb.s;
    }
    if (lspFindModuleDoc(word) != NULL) {
        LspStrBuf sb;
        lspSbInit(&sb);
        lspSbPrintf(&sb, "```rudy\nimport %s\n```\nRudy standard module **%s**.", word, word);
        return sb.s;
    }
    LspUserSyms syms;
    lspScanUserSymbols(text, &syms);
    LspUserSym* sym = lspFindUserSym(&syms, word);
    if (sym != NULL) {
        LspStrBuf sb;
        lspSbInit(&sb);
        lspSbPrintf(&sb, "```rudy\n%s\n```\nDefined in this document at line %d.",
                 sym->decl, sym->line + 1);
        return sb.s;
    }
    return NULL;
}

static void lspAppendItem(LspStrBuf* items, int* n, const char* label, int kind,
                          const char* detail, const char* docText) {
    char* lesc = lspJsonEscape(label);
    char* desc = lspJsonEscape(detail);
    char* dsc = lspJsonEscape(docText);
    lspSbPrintf(items, "%s{\"label\":%s,\"kind\":%d,\"detail\":%s,\"documentation\":%s}",
             *n > 0 ? "," : "", lesc, kind, desc, dsc);
    free(lesc);
    free(desc);
    free(dsc);
    (*n)++;
}

/* Completion for position. `afterDot` triggers module-member mode. */
static void lspBuildCompletionList(LspStrBuf* sb, const char* text, int line, int col) {
    /* Detect "mod." trigger: walk back over the identifier before the dot. */
    char lbuf[2048];
    lspGetLine(text, line, lbuf, sizeof(lbuf));
    int dotCol = col - 2; /* char right before the typed prefix position */
    const char* members = NULL;
    if (dotCol >= 0 && (size_t)dotCol < strlen(lbuf) && lbuf[dotCol] == '.') {
        int s = dotCol - 1;
        while (s >= 0 && ((lbuf[s] >= 'a' && lbuf[s] <= 'z') ||
                          (lbuf[s] >= 'A' && lbuf[s] <= 'Z') ||
                          (lbuf[s] >= '0' && lbuf[s] <= '9') || lbuf[s] == '_')) s--;
        if (dotCol - s - 1 > 0) {
            char mod[128];
            size_t n = (size_t)(dotCol - s - 1);
            memcpy(mod, lbuf + s + 1, n);
            mod[n] = '\0';
            members = lspFindModuleMembers(mod);
        }
    }

    LspStrBuf items;
    lspSbInit(&items);
    int n = 0;

    if (members != NULL) {
        /* module member completion (space-separated verified catalog) */
        const char* m = members;
        while (*m != '\0') {
            while (*m == ' ') m++;
            if (*m == '\0') break;
            const char* e = m;
            while (*e != '\0' && *e != ' ') e++;
            char tok[64];
            size_t tlen = (size_t)(e - m);
            if (tlen > 63) tlen = 63;
            memcpy(tok, m, tlen);
            tok[tlen] = '\0';
            lspAppendItem(&items, &n, tok, 3, tok, NULL);
            m = e;
        }
    } else {
        for (int i = 0; LSP_KEYWORDS[i] != NULL; i++) {
            lspAppendItem(&items, &n, LSP_KEYWORDS[i], 14, "keyword", NULL);
        }
        for (int i = 0; LSP_BUILTINS[i].name != NULL; i++) {
            lspAppendItem(&items, &n, LSP_BUILTINS[i].name, 3, "builtin",
                          LSP_BUILTINS[i].doc);
        }
        for (int i = 0; LSP_MODULES[i].name != NULL; i++) {
            lspAppendItem(&items, &n, LSP_MODULES[i].name, 9, "module", NULL);
        }
        LspUserSyms syms;
        lspScanUserSymbols(text, &syms);
        for (int i = 0; i < syms.count; i++) {
            lspAppendItem(&items, &n, syms.syms[i].name, 3, syms.syms[i].decl, NULL);
        }
    }

    char* iesc = lspJsonEscape(items.s ? items.s : "");
    lspSbPrintf(sb, "{\"isIncomplete\":false,\"items\":[%s]}", items.s ? items.s : "");
    free(iesc);
    lspSbFree(&items);
}

/* Go-to-definition within the current document. Returns malloc'd JSON
 * Location or NULL when the word has no declaration here. */
static char* lspFindDefinition(const char* uri, const char* text, const char* word) {
    LspUserSyms syms;
    lspScanUserSymbols(text, &syms);
    LspUserSym* sym = lspFindUserSym(&syms, word);
    if (sym == NULL) return NULL;
    char* uesc = lspJsonEscape(uri);
    LspStrBuf sb;
    lspSbInit(&sb);
    lspSbPrintf(&sb, "{\"uri\":%s,\"range\":{\"start\":{\"line\":%d,\"character\":0},"
                  "\"end\":{\"line\":%d,\"character\":%zu}}}",
             uesc, sym->line, sym->line, strlen(word));
    free(uesc);
    return sb.s;
}

/* ====================================================================
 * JSON-RPC dispatch
 * ==================================================================== */

static void lspRespond(int id, const char* resultJson) {
    LspStrBuf sb;
    lspSbInit(&sb);
    lspSbPrintf(&sb, "{\"jsonrpc\":\"2.0\",\"id\":%d,\"result\":%s}", id, resultJson);
    lspSendFrame(sb.s);
    lspSbFree(&sb);
}

static void lspRespondError(int id, int code, const char* message) {
    char* mesc = lspJsonEscape(message);
    LspStrBuf sb;
    lspSbInit(&sb);
    lspSbPrintf(&sb, "{\"jsonrpc\":\"2.0\",\"id\":%d,\"error\":{\"code\":%d,\"message\":%s}}",
             id, code, mesc);
    lspSendFrame(sb.s);
    lspSbFree(&sb);
    free(mesc);
}

#define LSP_ERR_METHOD -32601

static char* lspInitResult(void) {
    char* versc = lspJsonEscape(RUDY_VERSION);
    const char* tmpl =
        "{\"capabilities\":{"
        "\"textDocumentSync\":{\"openClose\":true,\"change\":1},"
        "\"hoverProvider\":true,"
        "\"definitionProvider\":true,"
        "\"completionProvider\":{\"triggerCharacters\":[\".\"]}"
        "},\"serverInfo\":{\"name\":\"rudy-lsp\",\"version\":%s}}";
    size_t cap = strlen(tmpl) + strlen(versc) + 8;
    char* out = (char*)malloc(cap);
    snprintf(out, cap, tmpl, versc);
    free(versc);
    return out;
}

/* Extract params.textDocument.uri from a request. */
static const char* lParamUri(const LspJson* params) {
    return lspJsonStr(lspJsonGet(lspJsonGet(params, "textDocument"), "uri"));
}

static void lspDispatch(const LspJson* msg) {
    const char* method = lspJsonStr(lspJsonGet(msg, "method"));
    const LspJson* idj = lspJsonGet(msg, "id");
    bool isRequest = (idj != NULL && !lspJsonIsNull(idj));
    int id = isRequest ? (int)lspJsonNum(idj) : 0;
    const LspJson* params = lspJsonGet(msg, "params");

    if (method == NULL || method[0] == '\0') {
        /* response from client — ignore */
        return;
    }

    if (strcmp(method, "initialize") == 0 && isRequest) {
        char* res = lspInitResult();
        lspRespond(id, res);
        free(res);
        return;
    }
    if (strcmp(method, "shutdown") == 0 && isRequest) {
        g_lsp.shutdownRequested = true;
        lspRespond(id, "null");
        return;
    }
    if (strcmp(method, "exit") == 0) {
        exit(g_lsp.shutdownRequested ? 0 : 1);
    }
    if (strcmp(method, "textDocument/didOpen") == 0) {
        const char* uri = lParamUri(params);
        const char* text = lspJsonStr(lspJsonGet(lspJsonGet(params, "textDocument"), "text"));
        int version = (int)lspJsonNum(lspJsonGet(lspJsonGet(params, "textDocument"), "version"));
        if (uri[0] != '\0') {
            lspUpsertDoc(uri, text, version);
            lspPublishDiagnostics(uri, text);
        }
        return;
    }
    if (strcmp(method, "textDocument/didChange") == 0) {
        const char* uri = lParamUri(params);
        const LspJson* changes = lspJsonGet(params, "contentChanges");
        const char* text = lspJsonStr(lspJsonArrAt(changes, lspJsonArrLen(changes) - 1));
        int version = (int)lspJsonNum(lspJsonGet(lspJsonGet(params, "textDocument"), "version"));
        if (uri[0] != '\0' && text[0] != '\0') {
            lspUpsertDoc(uri, text, version);
            lspPublishDiagnostics(uri, text);
        }
        return;
    }
    if (strcmp(method, "textDocument/didClose") == 0) {
        const char* uri = lParamUri(params);
        if (uri[0] != '\0') lspCloseDoc(uri);
        return;
    }
    if (strcmp(method, "textDocument/hover") == 0 && isRequest) {
        const char* uri = lParamUri(params);
        int line = (int)lspJsonNum(lspJsonGet(lspJsonGet(params, "position"), "line"));
        int col = (int)lspJsonNum(lspJsonGet(lspJsonGet(params, "position"), "character"));
        LspDoc* doc = lspFindDoc(uri);
        char* result = NULL;
        if (doc != NULL) {
            char* word = lspWordAt(doc->text, line, col);
            if (word != NULL) {
                char* md = lspBuildHoverMarkdown(word, doc->text);
                if (md != NULL) {
                    char* mesc = lspJsonEscape(md);
                    size_t cap = strlen(mesc) + 96;
                    result = (char*)malloc(cap);
                    if (result != NULL) {
                        snprintf(result, cap,
                                 "{\"contents\":{\"kind\":\"markdown\",\"value\":%s}}",
                                 mesc);
                    }
                    free(mesc);
                    free(md);
                }
                free(word);
            }
        }
        lspRespond(id, result ? result : "null");
        free(result);
        return;
    }
    if (strcmp(method, "textDocument/completion") == 0 && isRequest) {
        const char* uri = lParamUri(params);
        int line = (int)lspJsonNum(lspJsonGet(lspJsonGet(params, "position"), "line"));
        int col = (int)lspJsonNum(lspJsonGet(lspJsonGet(params, "position"), "character"));
        LspDoc* doc = lspFindDoc(uri);
        LspStrBuf sb;
        lspSbInit(&sb);
        lspBuildCompletionList(&sb, doc ? doc->text : "", line, col);
        lspRespond(id, sb.s ? sb.s : "{\"isIncomplete\":false,\"items\":[]}");
        lspSbFree(&sb);
        return;
    }
    if (strcmp(method, "textDocument/definition") == 0 && isRequest) {
        const char* uri = lParamUri(params);
        int line = (int)lspJsonNum(lspJsonGet(lspJsonGet(params, "position"), "line"));
        int col = (int)lspJsonNum(lspJsonGet(lspJsonGet(params, "position"), "character"));
        LspDoc* doc = lspFindDoc(uri);
        char* result = NULL;
        if (doc != NULL) {
            char* word = lspWordAt(doc->text, line, col);
            if (word != NULL) {
                result = lspFindDefinition(uri, doc->text, word);
                free(word);
            }
        }
        lspRespond(id, result ? result : "null");
        free(result);
        return;
    }

    /* $/ notifications and anything unknown: error only for requests. */
    if (isRequest) {
        char buf[128];
        snprintf(buf, sizeof(buf), "method not found: %s", method);
        lspRespondError(id, LSP_ERR_METHOD, buf);
    }
}

/* ====================================================================
 * Stdio framing reader
 * ==================================================================== */

static int lspReadHeaderLine(char* buf, size_t cap) {
    size_t i = 0;
    int c;
    while ((c = getchar()) != EOF) {
        if (c == '\n') break;
        if (c != '\r' && i + 1 < cap) buf[i++] = (char)c;
    }
    buf[i] = '\0';
    if (c == EOF && i == 0) return -1;
    return 0;
}

/* Read one framed message. Returns a malloc'd body string, or NULL on EOF. */
#define LSP_MAX_FRAME_BYTES (16u * 1024u * 1024u)
char* lspReadFrame(void) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    char line[256];
    size_t contentLength = 0;
    bool sawHeader = false;
    for (;;) {
        if (lspReadHeaderLine(line, sizeof(line)) != 0) return NULL;
        if (line[0] == '\0') break; /* end of headers */
        if (strncmp(line, "Content-Length:", 15) == 0) {
            /* Triage 10.2: the length is attacker-controlled. Unbounded, it
             * wrapped malloc(len+1) to a tiny buffer while fread() asked for
             * size_t-max bytes. Reject anything that is not a plausible frame
             * instead of allocating from the claimed size. */
            char* endp = NULL;
            unsigned long long parsed = strtoull(line + 15, &endp, 10);
            if (endp == line + 15) {
                fprintf(stderr, "[RUDY LSP] Protocol error: non-numeric Content-Length; closing.\n");
                return NULL;
            }
            if (parsed == 0 || parsed > (unsigned long long)LSP_MAX_FRAME_BYTES) {
                fprintf(stderr,
                        "[RUDY LSP] Protocol error: Content-Length %llu outside 1..%u "
                        "(frame cap); closing to stay in sync.\n",
                        parsed, (unsigned)LSP_MAX_FRAME_BYTES);
                return NULL;
            }
            contentLength = (size_t)parsed;
            sawHeader = true;
        }
    }
    if (!sawHeader || contentLength == 0) return NULL;
    char* body = (char*)malloc(contentLength + 1);
    if (body == NULL) return NULL;
    size_t got = fread(body, 1, contentLength, stdin);
    body[got] = '\0';
    return body;
}

int runLspServer(void) {
    fprintf(stderr, "[RUDY LSP] Language Server v%s initialized on stdio (P3-3).\n",
            RUDY_VERSION);
    for (;;) {
        char* body = lspReadFrame();
        if (body == NULL) break; /* EOF: parent closed the pipe */
        LspJson* msg = lspJsonParse(body);
        free(body);
        if (msg == NULL) continue; /* drop malformed frames */
        lspDispatch(msg);
        lspJsonFree(msg);
    }
    return 0;
}

int lspSelftest(void); /* defined below (selftest section) */

int handleLspCommand(int argc, const char* argv[]) {
    if (argc >= 3 && strcmp(argv[2], "--selftest") == 0) {
        return lspSelftest();
    }
    return runLspServer();
}

/* ====================================================================
 * Self-test (in-process; no stdio framing involved)
 * ==================================================================== */

static int g_lspTests;
static int g_lspFails;

#define LSP_CHECK(cond, name)                                              \
    do {                                                                   \
        g_lspTests++;                                                      \
        bool okc_ = (cond);                                                \
        if (!okc_) g_lspFails++;                                           \
        fprintf(stderr, "[t36-lsp] %d. %s ... %s\n", g_lspTests, name,     \
                okc_ ? "OK" : "FAIL");                                     \
    } while (0)

static void lspSelftestDiagCase(const char* name, const char* src, int* outLine) {
    LspDiag diags[8];
    int n = lspCollectDiagnostics(src, diags, 8);
    LSP_CHECK(n >= 1, name);
    if (n >= 1) {
        fprintf(stderr, "[t36-lsp]    first diag: line=%d col=%d msg=\"%.60s\"\n",
                diags[0].line, diags[0].col, diags[0].msg ? diags[0].msg : "");
        if (outLine != NULL) *outLine = diags[0].line;
    }
    lspFreeDiags(diags, n);
}

int lspSelftest(void) {
    fprintf(stderr, "[t36-lsp] selftest start\n");

    /* 1. JSON parse: nested request with escapes */
    LspJson* req = lspJsonParse(
        "{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"textDocument/hover\","
        "\"params\":{\"textDocument\":{\"uri\":\"file:///G:/a%20b/x.rdy\"},"
        "\"position\":{\"line\":3,\"character\":5}}}");
    LSP_CHECK(req != NULL, "json parse nested request");
    LSP_CHECK(lspJsonNum(lspJsonGet(req, "id")) == 7.0, "json id extract");
    LSP_CHECK(strcmp(lspJsonStr(lspJsonGet(lspJsonGet(lspJsonGet(req, "params"),
                 "textDocument"), "uri")), "file:///G:/a%20b/x.rdy") == 0, "json uri extract");
    LSP_CHECK(lspJsonGet(lspJsonGet(req, "params"), "position") != NULL,
              "json position object");
    lspJsonFree(req);

    /* 2. JSON escape round trip */
    char* esc = lspJsonEscape("a\"b\\c\nd\x01");
    LSP_CHECK(esc != NULL && strcmp(esc, "\"a\\\"b\\\\c\\nd\\u0001\"") == 0,
              "json escape round trip");
    LspJson* rt = lspJsonParse(esc ? esc : "\"\"");
    LSP_CHECK(rt != NULL && strcmp(lspJsonStr(rt), "a\"b\\c\nd\x01") == 0,
              "json escape parse back");
    lspJsonFree(rt);
    free(esc);

    /* 3. unicode escape decode */
    LspJson* uni = lspJsonParse("\"caf\\u00e9 \\ud83d\\ude00\"");
    LSP_CHECK(uni != NULL && strncmp(lspJsonStr(uni), "caf\xc3\xa9 ", 6) == 0,
              "json \\u escape decode");
    lspJsonFree(uni);

    /* 4. URI conversion */
    char* p = lspUriToPath("file:///G:/a%20b/x.rdy");
    LSP_CHECK(p != NULL && strcmp(p, "G:/a b/x.rdy") == 0, "uri to path");
    free(p);
    char* u = lspPathToUri("G:\\proj\\a.rdy");
    LSP_CHECK(u != NULL && strncmp(u, "file:///G:/proj/a.rdy", 21) == 0,
              "path to uri");
    free(u);

    /* 5. valid source -> zero diagnostics */
    LspDiag diags[8];
    int n = lspCollectDiagnostics("def compute(x):\n    return x * 2\n\nprint(compute(3))\n",
                                  diags, 8);
    LSP_CHECK(n == 0, "valid source zero diagnostics");
    lspFreeDiags(diags, n);

    /* 6-13. fuzzer crash classes: diagnostics before runtime */
    int line0 = -1;
    lspSelftestDiagCase("diag: broken def", "def broken(\n    return\n", &line0);
    lspSelftestDiagCase("diag: double assign", "x = = 1\n", NULL);
    lspSelftestDiagCase("diag: missing colon", "if True\n    pass\n", NULL);
    lspSelftestDiagCase("diag: unterminated string", "s = \"unterminated\n", NULL);
    lspSelftestDiagCase("diag: bad dedent", "def f():\n  pass\n pass\n", NULL);
    lspSelftestDiagCase("diag: class paren", "class C(\n    pass\n", NULL);
    lspSelftestDiagCase("diag: range paren", "for i in range(10\n    print(i)\n", NULL);
    lspSelftestDiagCase("diag: bracket mismatch", "xs = [1, 2,\n", NULL);

    /* 14. hover: builtin */
    char* md = lspBuildHoverMarkdown("print", "print(1)\n");
    LSP_CHECK(md != NULL && strstr(md, "print(*values)") != NULL, "hover builtin doc");
    free(md);

    /* 15. hover: user symbol */
    const char* sample = "def compute(x):\n    return x * 2\n\ncompute(3)\n";
    md = lspBuildHoverMarkdown("compute", sample);
    LSP_CHECK(md != NULL && strstr(md, "def compute(x):") != NULL, "hover user symbol");
    free(md);

    /* 16. hover: keyword */
    md = lspBuildHoverMarkdown("lambda", sample);
    LSP_CHECK(md != NULL && strstr(md, "anonymous function") != NULL, "hover keyword");
    free(md);

    /* 17. completion: full catalog */
    LspStrBuf sb;
    lspSbInit(&sb);
    lspBuildCompletionList(&sb, sample, 0, 0);
    LSP_CHECK(sb.s != NULL && strstr(sb.s, "\"print\"") != NULL &&
              strstr(sb.s, "\"def\"") != NULL && strstr(sb.s, "\"compute\"") != NULL &&
              strstr(sb.s, "\"asyncio\"") != NULL,
              "completion full catalog");
    lspSbFree(&sb);

    /* 18. completion: module members after dot */
    const char* dot = "import asyncio\nasyncio.\n";
    lspSbInit(&sb);
    lspBuildCompletionList(&sb, dot, 1, 9);
    LSP_CHECK(sb.s != NULL && strstr(sb.s, "\"create_task\"") != NULL &&
              strstr(sb.s, "\"run\"") != NULL,
              "completion module members");
    lspSbFree(&sb);

    /* 19. definition */
    char* loc = lspFindDefinition("file:///t.rdy", sample, "compute");
    LSP_CHECK(loc != NULL && strstr(loc, "\"line\":0") != NULL, "definition of def");
    free(loc);
    loc = lspFindDefinition("file:///t.rdy", sample, "nosuch");
    LSP_CHECK(loc == NULL, "definition miss returns null");
    free(loc);

    /* 20. lsp.check native path stays silent + correct */
    ObjFunction* fn = lspCompileSilent("def compute(x):\n    return x * 2\n");
    LSP_CHECK(fn != NULL, "silent compile valid");
    fn = lspCompileSilent("def broken(\n");
    LSP_CHECK(fn == NULL, "silent compile invalid");

    fprintf(stderr, "[t36-lsp] selftest %s (%d/%d passed)\n",
            g_lspFails == 0 ? "PASS" : "FAIL", g_lspTests - g_lspFails, g_lspTests);
    return g_lspFails == 0 ? 0 : 1;
}

/* ====================================================================
 * `import lsp` module (docs/lsp.md section 3)
 * ==================================================================== */

static Value lspStartNative(int argc, Value* args) {
    (void)argc; (void)args;
    return INT_VAL(runLspServer());
}

static Value lspCheckNative(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return BOOL_VAL(false);
    const char* source = AS_CSTRING(args[0]);
    ObjFunction* fn = lspCompileSilent(source);
    return BOOL_VAL(fn != NULL);
}

Value createLspModule(void) {
    ObjDict* mod = newDict();
    push(OBJ_VAL(mod));

    dictSetByCString(mod, "name", OBJ_VAL(copyString("lsp", 3)));
    dictSetByCString(mod, "version", OBJ_VAL(copyString(RUDY_VERSION, (int)strlen(RUDY_VERSION))));

    ObjModule* m = getOrCreateModule("lsp");
    tableSet(&m->globals, copyString("name", 4), OBJ_VAL(copyString("lsp", 3)));
    tableSet(&m->globals, copyString("version", 7), OBJ_VAL(copyString(RUDY_VERSION, (int)strlen(RUDY_VERSION))));
    defineNativeInTable(&m->globals, "start", lspStartNative, 0);
    defineNativeInTable(&m->globals, "check", lspCheckNative, 1);

    return pop();
}
