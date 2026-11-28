// =============================================================================
// db_wire.c — Redis (RESP2) and PostgreSQL (v3 simple query) wire clients
// =============================================================================
// Blocking TCP with a timeout, implemented directly on the platform socket API.
// Redis: command encoder + RESP reply parser.
// PostgreSQL: startup/authentication (trust, cleartext, md5) and the simple
// query protocol (RowDescription / DataRow / CommandComplete).
// =============================================================================

#include "rudy/stdlib/db_wire.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/runtime/vm.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
typedef SOCKET db_socket;
#define DB_INVALID INVALID_SOCKET
#define db_close_socket closesocket
#else
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <netdb.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
typedef int db_socket;
#define DB_INVALID (-1)
#define db_close_socket close
#endif

struct DbWire {
    db_socket fd;
    char host[128];
    int port;
    /* Small read-ahead buffer: protocol frames are parsed byte-wise. */
    char buf[8192];
    size_t pos;
    size_t len;
};

static void werr(char* err, size_t errLen, const char* fmt, ...) {
    if (!err || errLen == 0) return;
    va_list args;
    va_start(args, fmt);
    vsnprintf(err, errLen, fmt, args);
    va_end(args);
}

#ifdef _WIN32
static bool ensureWinsock(void) {
    static bool ready = false;
    if (!ready) {
        WSADATA wsa;
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return false;
        ready = true;
    }
    return true;
}
#else
static bool ensureWinsock(void) { return true; }
#endif

DbWire* dbWireOpen(const char* host, int port, int timeoutMs, char* err, size_t errLen) {
    if (!ensureWinsock()) { werr(err, errLen, "socket subsystem unavailable"); return NULL; }
    if (!host || port <= 0 || port > 65535) { werr(err, errLen, "invalid host/port"); return NULL; }

    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    char portStr[16];
    snprintf(portStr, sizeof(portStr), "%d", port);

    struct addrinfo* result = NULL;
    if (getaddrinfo(host, portStr, &hints, &result) != 0 || !result) {
        werr(err, errLen, "cannot resolve '%s'", host);
        return NULL;
    }

    int waitMs = (timeoutMs > 0) ? timeoutMs : 800;
    db_socket fd = DB_INVALID;
    for (struct addrinfo* ai = result; ai; ai = ai->ai_next) {
        fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd == DB_INVALID) continue;
#ifdef _WIN32
        u_long nonBlocking = 1;
        ioctlsocket(fd, FIONBIO, &nonBlocking);
        int rc = connect(fd, ai->ai_addr, (int)ai->ai_addrlen);
        int lastErr = (rc == 0) ? 0 : WSAGetLastError();
        bool inProgress = (rc != 0 && (lastErr == WSAEWOULDBLOCK || lastErr == WSAEINPROGRESS));
        if (inProgress) {
            fd_set writeSet;
            FD_ZERO(&writeSet);
            FD_SET(fd, &writeSet);
            struct timeval tv;
            tv.tv_sec = waitMs / 1000;
            tv.tv_usec = (waitMs % 1000) * 1000;
            if (select((int)fd + 1, NULL, &writeSet, NULL, &tv) > 0) {
                int soError = 0;
                int optLen = (int)sizeof(soError);
                getsockopt(fd, SOL_SOCKET, SO_ERROR, (char*)&soError, &optLen);
                rc = (soError == 0) ? 0 : -1;
            } else {
                rc = -1;
            }
        }
        if (rc != 0) { db_close_socket(fd); fd = DB_INVALID; continue; }
        nonBlocking = 0;
        ioctlsocket(fd, FIONBIO, &nonBlocking);
#else
        int flags = fcntl(fd, F_GETFL, 0);
        fcntl(fd, F_SETFL, flags | O_NONBLOCK);
        int rc = connect(fd, ai->ai_addr, ai->ai_addrlen);
        if (rc != 0 && errno == EINPROGRESS) {
            fd_set writeSet;
            FD_ZERO(&writeSet);
            FD_SET(fd, &writeSet);
            struct timeval tv;
            tv.tv_sec = waitMs / 1000;
            tv.tv_usec = (waitMs % 1000) * 1000;
            if (select(fd + 1, NULL, &writeSet, NULL, &tv) > 0) {
                int soError = 0;
                socklen_t optLen = sizeof(soError);
                getsockopt(fd, SOL_SOCKET, SO_ERROR, &soError, &optLen);
                rc = (soError == 0) ? 0 : -1;
            } else {
                rc = -1;
            }
        }
        if (rc != 0) { db_close_socket(fd); fd = DB_INVALID; continue; }
        fcntl(fd, F_SETFL, flags);
#endif
        break;
    }
    freeaddrinfo(result);
    if (fd == DB_INVALID) {
        werr(err, errLen, "cannot connect to %s:%d", host, port);
        return NULL;
    }

    if (timeoutMs > 0) {
#ifdef _WIN32
        DWORD tv = (DWORD)timeoutMs;
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, (const char*)&tv, sizeof(tv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, (const char*)&tv, sizeof(tv));
#else
        struct timeval tv;
        tv.tv_sec = timeoutMs / 1000;
        tv.tv_usec = (timeoutMs % 1000) * 1000;
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
    }
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, (const char*)&one, sizeof(one));

    DbWire* w = (DbWire*)calloc(1, sizeof(DbWire));
    if (!w) { db_close_socket(fd); werr(err, errLen, "out of memory"); return NULL; }
    w->fd = fd;
    snprintf(w->host, sizeof(w->host), "%s", host);
    w->port = port;
    return w;
}

void dbWireFree(DbWire* w) {
    if (!w) return;
    if (w->fd != DB_INVALID) db_close_socket(w->fd);
    free(w);
}

bool dbWireAlive(DbWire* w) { return w && w->fd != DB_INVALID; }

static bool wireWriteAll(DbWire* w, const void* data, size_t len, char* err, size_t errLen) {
    const char* p = (const char*)data;
    while (len > 0) {
        int sent = send(w->fd, p, (int)(len > 65536 ? 65536 : len), 0);
        if (sent <= 0) { werr(err, errLen, "connection write failed"); return false; }
        p += sent;
        len -= (size_t)sent;
    }
    return true;
}

static int wireReadRaw(DbWire* w) {
    if (w->pos < w->len) return (unsigned char)w->buf[w->pos++];
    int got = recv(w->fd, w->buf, (int)sizeof(w->buf), 0);
    if (got <= 0) return -1;
    w->pos = 0;
    w->len = (size_t)got;
    return (unsigned char)w->buf[w->pos++];
}

static bool wireReadExact(DbWire* w, void* out, size_t len, char* err, size_t errLen) {
    char* p = (char*)out;
    while (len > 0) {
        int c = wireReadRaw(w);
        if (c < 0) { werr(err, errLen, "connection closed while reading"); return false; }
        *p++ = (char)c;
        len--;
    }
    return true;
}

static bool wireReadLine(DbWire* w, char* out, size_t cap, char* err, size_t errLen) {
    size_t n = 0;
    for (;;) {
        int c = wireReadRaw(w);
        if (c < 0) { werr(err, errLen, "connection closed while reading a line"); return false; }
        if (c == '\n') break;
        if (c == '\r') continue;
        if (n + 1 < cap) out[n++] = (char)c;
    }
    out[n] = '\0';
    return true;
}

// =============================================================================
// Redis RESP2
// =============================================================================
bool redisWireCommand(DbWire* w, int argc, const char** argv, char* err, size_t errLen) {
    char header[64];
    int hn = snprintf(header, sizeof(header), "*%d\r\n", argc);
    if (!wireWriteAll(w, header, (size_t)hn, err, errLen)) return false;
    for (int i = 0; i < argc; i++) {
        size_t l = strlen(argv[i]);
        hn = snprintf(header, sizeof(header), "$%zu\r\n", l);
        if (!wireWriteAll(w, header, (size_t)hn, err, errLen)) return false;
        if (!wireWriteAll(w, argv[i], l, err, errLen)) return false;
        if (!wireWriteAll(w, "\r\n", 2, err, errLen)) return false;
    }
    return true;
}

static bool respParse(DbWire* w, Value* out, char* err, size_t errLen, int depth);

static bool respParseBulk(DbWire* w, Value* out, char* err, size_t errLen) {
    char line[128];
    if (!wireReadLine(w, line, sizeof(line), err, errLen)) return false;
    long len = atol(line);
    if (len < 0) { *out = NONE_VAL; return true; }
    if (len > 64 * 1024 * 1024) { werr(err, errLen, "bulk reply too large"); return false; }
    char* buf = (char*)malloc((size_t)len + 1);
    if (!buf) { werr(err, errLen, "out of memory"); return false; }
    if (!wireReadExact(w, buf, (size_t)len, err, errLen)) { free(buf); return false; }
    char crlf[2];
    if (!wireReadExact(w, crlf, 2, err, errLen)) { free(buf); return false; }
    buf[len] = '\0';
    *out = OBJ_VAL(copyString(buf, (int)len));
    free(buf);
    return true;
}

static bool respParse(DbWire* w, Value* out, char* err, size_t errLen, int depth) {
    if (depth > 8) { werr(err, errLen, "RESP nesting too deep"); return false; }
    int type = wireReadRaw(w);
    if (type < 0) { werr(err, errLen, "connection closed"); return false; }
    char line[1024];
    switch (type) {
        case '+':
            if (!wireReadLine(w, line, sizeof(line), err, errLen)) return false;
            *out = OBJ_VAL(copyString(line, (int)strlen(line)));
            return true;
        case '-':
            if (!wireReadLine(w, line, sizeof(line), err, errLen)) return false;
            werr(err, errLen, "redis error: %s", line);
            return false;
        case ':':
            if (!wireReadLine(w, line, sizeof(line), err, errLen)) return false;
            *out = INT_VAL((int64_t)atoll(line));
            return true;
        case '$':
            return respParseBulk(w, out, err, errLen);
        case '*': {
            if (!wireReadLine(w, line, sizeof(line), err, errLen)) return false;
            long count = atol(line);
            if (count < 0) { *out = NONE_VAL; return true; }
            if (count > 1000000) { werr(err, errLen, "array reply too large"); return false; }
            ObjList* list = newList();
            push(OBJ_VAL(list));
            for (long i = 0; i < count; i++) {
                Value elem = NONE_VAL;
                if (!respParse(w, &elem, err, errLen, depth + 1)) { pop(); return false; }
                push(elem);
                listAppend(list, elem);
                pop();
            }
            *out = pop();
            return true;
        }
        default:
            werr(err, errLen, "unexpected RESP type byte 0x%02X", type);
            return false;
    }
}

bool redisWireReply(DbWire* w, Value* out, char* err, size_t errLen) {
    return respParse(w, out, err, errLen, 0);
}

// =============================================================================
// PostgreSQL v3
// =============================================================================
static void putInt32(char* p, uint32_t v) {
    p[0] = (char)((v >> 24) & 0xFF);
    p[1] = (char)((v >> 16) & 0xFF);
    p[2] = (char)((v >> 8) & 0xFF);
    p[3] = (char)(v & 0xFF);
}

static uint32_t getInt32(const unsigned char* p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static uint16_t getInt16(const unsigned char* p) {
    return (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}

/* --- MD5 (RFC 1321), used only for PostgreSQL md5 authentication ---------- */
typedef struct { uint32_t a, b, c, d; uint64_t len; unsigned char block[64]; size_t blockLen; } Md5Ctx;

static uint32_t md5Rotl(uint32_t x, int c) { return (x << c) | (x >> (32 - c)); }

static void md5Transform(Md5Ctx* ctx, const unsigned char* data) {
    static const uint32_t K[64] = {
        0xd76aa478,0xe8c7b756,0x242070db,0xc1bdceee,0xf57c0faf,0x4787c62a,0xa8304613,0xfd469501,
        0x698098d8,0x8b44f7af,0xffff5bb1,0x895cd7be,0x6b901122,0xfd987193,0xa679438e,0x49b40821,
        0xf61e2562,0xc040b340,0x265e5a51,0xe9b6c7aa,0xd62f105d,0x02441453,0xd8a1e681,0xe7d3fbc8,
        0x21e1cde6,0xc33707d6,0xf4d50d87,0x455a14ed,0xa9e3e905,0xfcefa3f8,0x676f02d9,0x8d2a4c8a,
        0xfffa3942,0x8771f681,0x6d9d6122,0xfde5380c,0xa4beea44,0x4bdecfa9,0xf6bb4b60,0xbebfbc70,
        0x289b7ec6,0xeaa127fa,0xd4ef3085,0x04881d05,0xd9d4d039,0xe6db99e5,0x1fa27cf8,0xc4ac5665,
        0xf4292244,0x432aff97,0xab9423a7,0xfc93a039,0x655b59c3,0x8f0ccc92,0xffeff47d,0x85845dd1,
        0x6fa87e4f,0xfe2ce6e0,0xa3014314,0x4e0811a1,0xf7537e82,0xbd3af235,0x2ad7d2bb,0xeb86d391
    };
    static const int S[64] = {
        7,12,17,22,7,12,17,22,7,12,17,22,7,12,17,22,
        5,9,14,20,5,9,14,20,5,9,14,20,5,9,14,20,
        4,11,16,23,4,11,16,23,4,11,16,23,4,11,16,23,
        6,10,15,21,6,10,15,21,6,10,15,21,6,10,15,21
    };
    uint32_t M[16];
    for (int i = 0; i < 16; i++) {
        /* MD5 consumes 32-bit words little-endian. */
        const unsigned char* w = data + i * 4;
        M[i] = (uint32_t)w[0] | ((uint32_t)w[1] << 8) | ((uint32_t)w[2] << 16) | ((uint32_t)w[3] << 24);
    }

    uint32_t a = ctx->a, b = ctx->b, c = ctx->c, d = ctx->d;
    for (int i = 0; i < 64; i++) {
        uint32_t f;
        int g;
        if (i < 16) { f = (b & c) | (~b & d); g = i; }
        else if (i < 32) { f = (d & b) | (~d & c); g = (5 * i + 1) % 16; }
        else if (i < 48) { f = b ^ c ^ d; g = (3 * i + 5) % 16; }
        else { f = c ^ (b | ~d); g = (7 * i) % 16; }
        uint32_t tmp = d;
        d = c;
        c = b;
        b = b + md5Rotl(a + f + K[i] + M[g], S[i]);
        a = tmp;
    }
    ctx->a += a; ctx->b += b; ctx->c += c; ctx->d += d;
}

static void md5Init(Md5Ctx* ctx) {
    ctx->a = 0x67452301; ctx->b = 0xefcdab89; ctx->c = 0x98badcfe; ctx->d = 0x10325476;
    ctx->len = 0; ctx->blockLen = 0;
}

static void md5Update(Md5Ctx* ctx, const void* data, size_t len) {
    const unsigned char* p = (const unsigned char*)data;
    ctx->len += len;
    while (len > 0) {
        size_t take = 64 - ctx->blockLen;
        if (take > len) take = len;
        memcpy(ctx->block + ctx->blockLen, p, take);
        ctx->blockLen += take;
        p += take;
        len -= take;
        if (ctx->blockLen == 64) {
            md5Transform(ctx, ctx->block);
            ctx->blockLen = 0;
        }
    }
}

static void md5Final(Md5Ctx* ctx, unsigned char digest[16]) {
    uint64_t bits = ctx->len * 8;
    unsigned char pad[72];
    size_t padLen = (ctx->blockLen < 56) ? (56 - ctx->blockLen) : (120 - ctx->blockLen);
    memset(pad, 0, sizeof(pad));
    pad[0] = 0x80;
    md5Update(ctx, pad, padLen);
    unsigned char lenBytes[8];
    for (int i = 0; i < 8; i++) lenBytes[i] = (unsigned char)((bits >> (8 * i)) & 0xFF);
    md5Update(ctx, lenBytes, 8);
    uint32_t vals[4] = { ctx->a, ctx->b, ctx->c, ctx->d };
    for (int i = 0; i < 4; i++) {
        digest[i * 4 + 0] = (unsigned char)(vals[i] & 0xFF);
        digest[i * 4 + 1] = (unsigned char)((vals[i] >> 8) & 0xFF);
        digest[i * 4 + 2] = (unsigned char)((vals[i] >> 16) & 0xFF);
        digest[i * 4 + 3] = (unsigned char)((vals[i] >> 24) & 0xFF);
    }
}

static void md5Hex(const void* data, size_t len, char out[33]) {
    static const char* hex = "0123456789abcdef";
    Md5Ctx ctx;
    md5Init(&ctx);
    md5Update(&ctx, data, len);
    unsigned char digest[16];
    md5Final(&ctx, digest);
    for (int i = 0; i < 16; i++) {
        out[i * 2] = hex[digest[i] >> 4];
        out[i * 2 + 1] = hex[digest[i] & 0x0F];
    }
    out[32] = '\0';
}

/* --- PostgreSQL protocol ------------------------------------------------- */

static bool pgSendMessage(DbWire* w, char type, const char* payload, size_t len, char* err, size_t errLen) {
    char header[5];
    header[0] = type;
    putInt32(header + 1, (uint32_t)(len + 4));
    if (!wireWriteAll(w, header, 5, err, errLen)) return false;
    if (len > 0 && !wireWriteAll(w, payload, len, err, errLen)) return false;
    return true;
}

static bool pgReadMessage(DbWire* w, char* type, char** payload, uint32_t* payloadLen,
                          char* err, size_t errLen) {
    unsigned char lenBuf[4];
    int t = wireReadRaw(w);
    if (t < 0) { werr(err, errLen, "connection closed"); return false; }
    if (!wireReadExact(w, lenBuf, 4, err, errLen)) return false;
    uint32_t len = getInt32(lenBuf);
    if (len < 4 || len > 64 * 1024 * 1024) { werr(err, errLen, "invalid message length"); return false; }
    uint32_t body = len - 4;
    char* buf = (char*)malloc(body + 1);
    if (!buf) { werr(err, errLen, "out of memory"); return false; }
    if (body > 0 && !wireReadExact(w, buf, body, err, errLen)) { free(buf); return false; }
    buf[body] = '\0';
    *type = (char)t;
    *payload = buf;
    *payloadLen = body;
    return true;
}

static void pgErrorMessage(const char* payload, uint32_t len, char* err, size_t errLen) {
    /* ErrorResponse: repeated (field byte, C string). 'M' = message. */
    const char* p = payload;
    const char* end = payload + len;
    const char* message = NULL;
    while (p < end && *p) {
        char field = *p++;
        const char* value = p;
        size_t l = strlen(p);
        if (field == 'M') message = value;
        p += l + 1;
    }
    if (message) werr(err, errLen, "postgres: %s", message);
    else werr(err, errLen, "postgres returned an error");
}

static bool pgSkipUntilReady(DbWire* w, char* err, size_t errLen) {
    for (;;) {
        char type = 0;
        char* payload = NULL;
        uint32_t len = 0;
        if (!pgReadMessage(w, &type, &payload, &len, err, errLen)) return false;
        if (type == 'E') { pgErrorMessage(payload, len, err, errLen); free(payload); return false; }
        free(payload);
        if (type == 'Z') return true;
    }
}

bool pgWireStartup(DbWire* w, const char* user, const char* password,
                   const char* database, char* err, size_t errLen) {
    const char* dbName = (database && *database) ? database : user;
    char body[1024];
    size_t pos = 0;
    putInt32(body + pos, 196608); pos += 4; /* protocol 3.0 */
    const char* params[8];
    int nParams = 0;
    params[nParams++] = "user"; params[nParams++] = user ? user : "postgres";
    if (dbName && *dbName) { params[nParams++] = "database"; params[nParams++] = dbName; }
    params[nParams++] = "client_encoding"; params[nParams++] = "UTF8";
    for (int i = 0; i < nParams; i += 2) {
        size_t k = strlen(params[i]) + 1;
        size_t v = strlen(params[i + 1]) + 1;
        if (pos + k + v + 1 >= sizeof(body)) { werr(err, errLen, "startup packet too large"); return false; }
        memcpy(body + pos, params[i], k); pos += k;
        memcpy(body + pos, params[i + 1], v); pos += v;
    }
    body[pos++] = '\0';

    char header[4];
    putInt32(header, (uint32_t)(pos + 4));
    if (!wireWriteAll(w, header, 4, err, errLen)) return false;
    if (!wireWriteAll(w, body, pos, err, errLen)) return false;

    for (;;) {
        char type = 0;
        char* payload = NULL;
        uint32_t len = 0;
        if (!pgReadMessage(w, &type, &payload, &len, err, errLen)) return false;
        if (type == 'E') { pgErrorMessage(payload, len, err, errLen); free(payload); return false; }
        if (type == 'R') {
            uint32_t code = (len >= 4) ? getInt32((const unsigned char*)payload) : 0;
            if (code == 0) { free(payload); continue; } /* AuthenticationOk */
            if (code == 3) { /* cleartext */
                size_t plen = strlen(password ? password : "");
                bool ok = pgSendMessage(w, 'p', password ? password : "", plen, err, errLen);
                free(payload);
                if (!ok) return false;
                continue;
            }
            if (code == 5) { /* md5 + 4 byte salt */
                if (len < 8) { free(payload); werr(err, errLen, "malformed md5 auth request"); return false; }
                const char* pw = password ? password : "";
                char inner[33];
                char joined[512];
                snprintf(joined, sizeof(joined), "%s%s", pw, user ? user : "postgres");
                md5Hex(joined, strlen(joined), inner);
                char outerInput[64];
                memcpy(outerInput, inner, 32);
                memcpy(outerInput + 32, payload + 4, 4);
                char outer[33];
                md5Hex(outerInput, 36, outer);
                char msg[40];
                snprintf(msg, sizeof(msg), "md5%s", outer);
                bool ok = pgSendMessage(w, 'p', msg, strlen(msg), err, errLen);
                free(payload);
                if (!ok) return false;
                continue;
            }
            free(payload);
            werr(err, errLen, "unsupported PostgreSQL authentication method (code %u); "
                              "this client implements trust, cleartext and md5", code);
            return false;
        }
        free(payload);
        if (type == 'Z') return true; /* ReadyForQuery */
    }
}

static Value pgParseValue(const char* text, int textLen, uint32_t typeOid) {
    if (!text || textLen < 0) return NONE_VAL;
    switch (typeOid) {
        case 16: /* bool */
            return BOOL_VAL(textLen >= 1 && (text[0] == 't' || text[0] == 'T' || text[0] == '1'));
        case 20: case 21: case 23: case 26: { /* int8/int2/int4/oid */
            char buf[64];
            int n = textLen < 63 ? textLen : 63;
            memcpy(buf, text, (size_t)n);
            buf[n] = '\0';
            return INT_VAL((int64_t)strtoll(buf, NULL, 10));
        }
        case 700: case 701: case 1700: { /* float4/float8/numeric */
            char buf[128];
            int n = textLen < 127 ? textLen : 127;
            memcpy(buf, text, (size_t)n);
            buf[n] = '\0';
            return FLOAT_VAL(strtod(buf, NULL));
        }
        default:
            return OBJ_VAL(copyString(text, textLen));
    }
}

bool pgWireQuery(DbWire* w, const char* sql, Value* out, char* err, size_t errLen) {
    if (!sql) { werr(err, errLen, "empty query"); return false; }
    size_t qlen = strlen(sql);
    char* q = (char*)malloc(qlen + 1);
    if (!q) { werr(err, errLen, "out of memory"); return false; }
    memcpy(q, sql, qlen);
    q[qlen] = '\0';
    bool sent = pgSendMessage(w, 'Q', q, qlen + 1, err, errLen);
    free(q);
    if (!sent) return false;

    ObjList* rows = newList();
    push(OBJ_VAL(rows));
    ObjList* columns = newList();
    push(OBJ_VAL(columns));
    char command[128] = "";
    int rowCount = 0;
    /* Column names / type oids from the last RowDescription. */
    char** colNames = NULL;
    uint32_t* colTypes = NULL;
    int colCount = 0;

    for (;;) {
        char type = 0;
        char* payload = NULL;
        uint32_t len = 0;
        if (!pgReadMessage(w, &type, &payload, &len, err, errLen)) goto fail;

        if (type == 'E') {
            pgErrorMessage(payload, len, err, errLen);
            free(payload);
            goto fail;
        }
        if (type == 'T') { /* RowDescription */
            for (int i = 0; i < colCount; i++) free(colNames[i]);
            free(colNames); free(colTypes);
            colNames = NULL; colTypes = NULL; colCount = 0;
            if (len < 2) { free(payload); continue; }
            colCount = getInt16((const unsigned char*)payload);
            colNames = (char**)calloc((size_t)colCount, sizeof(char*));
            colTypes = (uint32_t*)calloc((size_t)colCount, sizeof(uint32_t));
            size_t p = 2;
            for (int i = 0; i < colCount; i++) {
                const char* nm = payload + p;
                size_t nl = strlen(nm);
                p += nl + 1;
                p += 4 + 2;             /* table oid + column number */
                uint32_t oid = getInt32((const unsigned char*)payload + p);
                p += 4 + 2 + 4 + 2;     /* type oid, typlen, typmod, format */
                colNames[i] = (char*)malloc(nl + 1);
                if (colNames[i]) { memcpy(colNames[i], nm, nl); colNames[i][nl] = '\0'; }
                if (colTypes) colTypes[i] = oid;
                if (p > len) break;
            }
            free(payload);
            continue;
        }
        if (type == 'D') { /* DataRow */
            if (len < 2 || !colNames) { free(payload); continue; }
            int ncols = getInt16((const unsigned char*)payload);
            ObjDict* row = newDict();
            push(OBJ_VAL(row));
            size_t p = 2;
            for (int i = 0; i < ncols; i++) {
                if (p + 4 > len) break;
                int32_t vlen = (int32_t)getInt32((const unsigned char*)payload + p);
                p += 4;
                Value v = NONE_VAL;
                if (vlen >= 0 && p + (size_t)vlen <= len) {
                    v = pgParseValue(payload + p, vlen, colTypes ? colTypes[i] : 0);
                    p += (size_t)vlen;
                }
                if (i < colCount && colNames[i]) {
                    ObjString* key = copyString(colNames[i], (int)strlen(colNames[i]));
                    push(OBJ_VAL(key));
                    push(v);
                    dictSet(row, OBJ_VAL(key), v);
                    pop();
                    pop();
                }
            }
            listAppend(rows, OBJ_VAL(row));
            pop();
            rowCount++;
            free(payload);
            continue;
        }
        if (type == 'C') { /* CommandComplete */
            snprintf(command, sizeof(command), "%s", payload);
            free(payload);
            continue;
        }
        if (type == 'Z') { free(payload); break; }
        free(payload);
    }

    if (colNames) {
        for (int i = 0; i < colCount; i++) {
            if (colNames[i]) {
                ObjString* s = copyString(colNames[i], (int)strlen(colNames[i]));
                push(OBJ_VAL(s));
                listAppend(columns, OBJ_VAL(s));
                pop();
                free(colNames[i]);
            }
        }
        free(colNames);
        free(colTypes);
    }

    {
        ObjDict* result = newDict();
        push(OBJ_VAL(result));
        dictSetByCString(result, "status", OBJ_VAL(copyString("success", 7)));
        dictSetByCString(result, "engine", OBJ_VAL(copyString("PostgreSQL (wire)", 17)));
        dictSetByCString(result, "command", OBJ_VAL(copyString(command, (int)strlen(command))));
        dictSet(result, OBJ_VAL(copyString("columns", 7)), OBJ_VAL(columns));
        dictSet(result, OBJ_VAL(copyString("rows", 4)), OBJ_VAL(rows));
        dictSet(result, OBJ_VAL(copyString("row_count", 9)), INT_VAL(rowCount));
        Value val = pop();
        pop(); /* rows */
        pop(); /* columns */
        *out = val;
        return true;
    }

fail:
    if (colNames) {
        for (int i = 0; i < colCount; i++) free(colNames[i]);
        free(colNames);
        free(colTypes);
    }
    pop(); /* columns */
    pop(); /* rows */
    return false;
}

void pgParseUrl(const char* url, char* host, size_t hostLen, int* port,
                char* user, size_t userLen, char* password, size_t passLen,
                char* database, size_t dbLen) {
    snprintf(host, hostLen, "localhost");
    *port = 5432;
    snprintf(user, userLen, "postgres");
    password[0] = '\0';
    snprintf(database, dbLen, "postgres");
    if (!url || !*url) return;

    const char* p = url;
    if (strncmp(p, "postgresql://", 13) == 0) p += 13;
    else if (strncmp(p, "postgres://", 11) == 0) p += 11;

    /* user[:password]@ */
    const char* at = strchr(p, '@');
    const char* slash = strchr(p, '/');
    if (at && (!slash || at < slash)) {
        const char* colon = NULL;
        for (const char* q = p; q < at; q++) if (*q == ':') { colon = q; break; }
        if (colon) {
            size_t ul = (size_t)(colon - p);
            if (ul >= userLen) ul = userLen - 1;
            memcpy(user, p, ul); user[ul] = '\0';
            size_t pl = (size_t)(at - colon - 1);
            if (pl >= passLen) pl = passLen - 1;
            memcpy(password, colon + 1, pl); password[pl] = '\0';
        } else {
            size_t ul = (size_t)(at - p);
            if (ul >= userLen) ul = userLen - 1;
            memcpy(user, p, ul); user[ul] = '\0';
        }
        p = at + 1;
    }

    /* host[:port][/db] */
    const char* rest = p;
    const char* colon = NULL;
    const char* endHost = rest;
    while (*endHost && *endHost != ':' && *endHost != '/') endHost++;
    if (*endHost == ':') colon = endHost;
    size_t hl = (size_t)(endHost - rest);
    if (hl > 0) {
        if (hl >= hostLen) hl = hostLen - 1;
        memcpy(host, rest, hl); host[hl] = '\0';
    }
    if (colon) {
        int v = atoi(colon + 1);
        if (v > 0 && v < 65536) *port = v;
    }
    const char* dbSlash = strchr(rest, '/');
    if (dbSlash && dbSlash[1]) {
        snprintf(database, dbLen, "%s", dbSlash + 1);
    }
}
