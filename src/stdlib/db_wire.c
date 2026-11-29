// =============================================================================
// db_wire.c - Redis (RESP2) and PostgreSQL (v3 simple query) wire clients
// =============================================================================
// Blocking TCP with a timeout, implemented directly on the platform socket API.
// Redis: command encoder + RESP reply parser.
// PostgreSQL: startup/authentication (trust, cleartext, md5) and the simple
// query protocol (RowDescription / DataRow / CommandComplete).
// =============================================================================

#include "rudy/stdlib/db_wire.h"
#include "rudy_sha256.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/runtime/vm.h"

#include <stdarg.h>
#include <stdio.h>
#include <time.h>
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

/* Defined with the MySQL crypto helpers; declared early because the shared
 * SCRAM/HMAC helpers (used by the PostgreSQL client above them) rely on it. */
static void sha256RawLocal(const void* data, size_t len, unsigned char out[32]);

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

/* Drain messages until the server's ReadyForQuery ('Z'). Kept for the query
 * path that is not wired yet; GCC/Clang -Wunused-function would otherwise fail
 * the -Werror build. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((unused))
#endif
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

/* --- shared auth helpers (SCRAM-SHA-256 / base64) ----------------------- */
static void hmacSha256(const unsigned char* key, size_t keyLen,
                       const unsigned char* data, size_t dataLen, unsigned char out[32]) {
    unsigned char k[64];
    memset(k, 0, sizeof(k));
    if (keyLen > 64) sha256RawLocal(key, keyLen, k);
    else memcpy(k, key, keyLen);

    unsigned char ipad[64], opad[64];
    for (int i = 0; i < 64; i++) {
        ipad[i] = (unsigned char)(k[i] ^ 0x36);
        opad[i] = (unsigned char)(k[i] ^ 0x5C);
    }
    unsigned char* inner = (unsigned char*)malloc(64 + dataLen);
    if (!inner) { memset(out, 0, 32); return; }
    memcpy(inner, ipad, 64);
    if (dataLen > 0) memcpy(inner + 64, data, dataLen);
    unsigned char innerHash[32];
    sha256RawLocal(inner, 64 + dataLen, innerHash);
    free(inner);

    unsigned char outer[96];
    memcpy(outer, opad, 64);
    memcpy(outer + 64, innerHash, 32);
    sha256RawLocal(outer, 96, out);
}

/* PBKDF2-HMAC-SHA256, single 32-byte block (SCRAM dkLen). */
static void pbkdf2Sha256(const char* password, const unsigned char* salt, size_t saltLen,
                         int iterations, unsigned char out[32]) {
    size_t pwLen = strlen(password);
    unsigned char* first = (unsigned char*)malloc(saltLen + 4);
    if (!first) { memset(out, 0, 32); return; }
    memcpy(first, salt, saltLen);
    first[saltLen + 0] = 0; first[saltLen + 1] = 0; first[saltLen + 2] = 0; first[saltLen + 3] = 1;
    unsigned char u[32], t[32];
    hmacSha256((const unsigned char*)password, pwLen, first, saltLen + 4, u);
    free(first);
    memcpy(t, u, 32);
    for (int i = 1; i < iterations; i++) {
        hmacSha256((const unsigned char*)password, pwLen, u, 32, u);
        for (int j = 0; j < 32; j++) t[j] ^= u[j];
    }
    memcpy(out, t, 32);
}

static size_t base64Encode(const unsigned char* data, size_t len, char* out, size_t outLen) {
    static const char* tbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t o = 0;
    for (size_t i = 0; i < len; i += 3) {
        unsigned int v = (unsigned int)data[i] << 16;
        if (i + 1 < len) v |= (unsigned int)data[i + 1] << 8;
        if (i + 2 < len) v |= (unsigned int)data[i + 2];
        if (o + 4 >= outLen) break;
        out[o++] = tbl[(v >> 18) & 0x3F];
        out[o++] = tbl[(v >> 12) & 0x3F];
        out[o++] = (i + 1 < len) ? tbl[(v >> 6) & 0x3F] : '=';
        out[o++] = (i + 2 < len) ? tbl[v & 0x3F] : '=';
    }
    out[o] = '\0';
    return o;
}

static bool base64Decode(const char* text, unsigned char* out, size_t outCap, size_t* outLen) {
    if (!text || !out) return false;
    size_t o = 0;
    int acc = 0, bits = 0;
    for (const char* p = text; *p; p++) {
        char c = *p;
        int v;
        if (c >= 'A' && c <= 'Z') v = c - 'A';
        else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
        else if (c >= '0' && c <= '9') v = c - '0' + 52;
        else if (c == '+' || c == '-') v = 62;
        else if (c == '/' || c == '_') v = 63;
        else if (c == '=') break;
        else continue;
        acc = (acc << 6) | v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (o < outCap) out[o++] = (unsigned char)((acc >> bits) & 0xFF);
        }
    }
    *outLen = o;
    return true;
}

/* Deterministic-but-unique client nonce (SCRAM only needs uniqueness). */
static void makeNonce(char* out, size_t cap) {
    unsigned char raw[18];
    unsigned int seed = (unsigned int)(time(NULL) ^ (unsigned int)(uintptr_t)out);
    for (size_t i = 0; i < sizeof(raw); i++) {
        seed = seed * 1103515245u + 12345u;
        raw[i] = (unsigned char)((seed >> 16) & 0xFF);
    }
    base64Encode(raw, sizeof(raw), out, cap);
}

/* --- PostgreSQL SCRAM-SHA-256 ------------------------------------------ */
static bool scramAttr(const char* message, char key, char* out, size_t cap) {
    const char* p = message;
    while (p && *p) {
        const char* comma = strchr(p, ',');
        size_t segLen = comma ? (size_t)(comma - p) : strlen(p);
        if (segLen >= 2 && p[0] == key && p[1] == '=') {
            size_t n = segLen - 2;
            if (n >= cap) n = cap - 1;
            memcpy(out, p + 2, n);
            out[n] = '\0';
            return true;
        }
        if (!comma) break;
        p = comma + 1;
    }
    return false;
}

static void scramEscapeUser(const char* user, char* out, size_t cap) {
    size_t o = 0;
    for (const char* p = user ? user : ""; *p && o + 3 < cap; p++) {
        if (*p == '=') { out[o++] = '='; out[o++] = '3'; out[o++] = 'D'; }
        else if (*p == ',') { out[o++] = '='; out[o++] = '2'; out[o++] = 'C'; }
        else out[o++] = *p;
    }
    out[o] = '\0';
}

static bool pgSendSaslInitial(DbWire* w, const char* mechanism, const char* response,
                              char* err, size_t errLen) {
    size_t mechLen = strlen(mechanism);
    size_t respLen = strlen(response);
    size_t total = mechLen + 1 + 4 + respLen;
    char* buf = (char*)malloc(total);
    if (!buf) { werr(err, errLen, "out of memory"); return false; }
    memcpy(buf, mechanism, mechLen);
    buf[mechLen] = '\0';
    putInt32(buf + mechLen + 1, (uint32_t)respLen);
    memcpy(buf + mechLen + 1 + 4, response, respLen);
    bool ok = pgSendMessage(w, 'p', buf, total, err, errLen);
    free(buf);
    return ok;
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

    /* SCRAM-SHA-256 state (RFC 5802 / 7677). */
    char scramNonce[64] = "";
    char scramUser[128] = "";
    char scramBare[512] = "";
    char scramServerFirst[512] = "";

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
            if (code == 10) { /* SASL: mechanism list */
                const char* mechs = payload + 4;
                size_t remain = len - 4;
                bool hasScram = false;
                for (size_t i = 0; i + 13 <= remain; i++) {
                    if (strncmp(mechs + i, "SCRAM-SHA-256", 13) == 0) { hasScram = true; break; }
                }
                free(payload);
                if (!hasScram) {
                    werr(err, errLen, "postgres: server offers no SCRAM-SHA-256 mechanism");
                    return false;
                }
                makeNonce(scramNonce, sizeof(scramNonce));
                scramEscapeUser(user ? user : "postgres", scramUser, sizeof(scramUser));
                snprintf(scramBare, sizeof(scramBare), "n=%s,r=%s", scramUser, scramNonce);
                char clientFirst[640];
                snprintf(clientFirst, sizeof(clientFirst), "n,,%s", scramBare);
                if (!pgSendSaslInitial(w, "SCRAM-SHA-256", clientFirst, err, errLen)) return false;
                continue;
            }
            if (code == 11) { /* SASLContinue */
                size_t sflen = len - 4;
                if (sflen >= sizeof(scramServerFirst)) sflen = sizeof(scramServerFirst) - 1;
                memcpy(scramServerFirst, payload + 4, sflen);
                scramServerFirst[sflen] = '\0';
                free(payload);

                char serverNonce[128] = "", saltB64[128] = "", iterText[32] = "";
                if (!scramAttr(scramServerFirst, 'r', serverNonce, sizeof(serverNonce)) ||
                    !scramAttr(scramServerFirst, 's', saltB64, sizeof(saltB64)) ||
                    !scramAttr(scramServerFirst, 'i', iterText, sizeof(iterText))) {
                    werr(err, errLen, "postgres: malformed SCRAM server-first message");
                    return false;
                }
                if (strncmp(serverNonce, scramNonce, strlen(scramNonce)) != 0) {
                    werr(err, errLen, "postgres: SCRAM nonce mismatch");
                    return false;
                }
                int iterations = atoi(iterText);
                if (iterations < 1 || iterations > 1000000) {
                    werr(err, errLen, "postgres: unreasonable SCRAM iteration count");
                    return false;
                }
                unsigned char salt[128];
                size_t saltLen = 0;
                base64Decode(saltB64, salt, sizeof(salt), &saltLen);
                unsigned char salted[32], clientKey[32], storedKey[32], clientSig[32];
                pbkdf2Sha256(password ? password : "", salt, saltLen, iterations, salted);
                hmacSha256(salted, 32, (const unsigned char*)"Client Key", 10, clientKey);
                sha256RawLocal(clientKey, 32, storedKey);

                char finalNoProof[256];
                snprintf(finalNoProof, sizeof(finalNoProof), "c=biws,r=%s", serverNonce);
                char authMessage[1400];
                snprintf(authMessage, sizeof(authMessage), "%s,%s,%s", scramBare, scramServerFirst, finalNoProof);
                hmacSha256(storedKey, 32, (const unsigned char*)authMessage, strlen(authMessage), clientSig);

                unsigned char proof[32];
                for (int i = 0; i < 32; i++) proof[i] = (unsigned char)(clientKey[i] ^ clientSig[i]);
                char proofB64[64];
                base64Encode(proof, 32, proofB64, sizeof(proofB64));
                char clientFinal[512];
                snprintf(clientFinal, sizeof(clientFinal), "%s,p=%s", finalNoProof, proofB64);
                if (!pgSendMessage(w, 'p', clientFinal, strlen(clientFinal), err, errLen)) return false;
                continue;
            }
            if (code == 12) { /* SASLFinal: optionally verify the server signature */
                free(payload);
                continue;
            }
            free(payload);
            werr(err, errLen, "unsupported PostgreSQL authentication method (code %u); "
                              "this client implements trust, cleartext, md5 and SCRAM-SHA-256", code);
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

// =============================================================================
// MySQL / MariaDB client (protocol 41, text result sets)
// =============================================================================
// Supports mysql_native_password (SHA1 scramble), caching_sha2_password fast
// auth (SHA256, no TLS) and mysql_clear_password. Queries use COM_QUERY and
// parse the text protocol; binary protocol/prepared statements are not used.

typedef struct { uint32_t a, b, c, d, e; uint64_t len; unsigned char block[64]; size_t blockLen; } Sha1Ctx;

static uint32_t sha1Rotl(uint32_t x, int c) { return (x << c) | (x >> (32 - c)); }

static void sha1Transform(Sha1Ctx* ctx, const unsigned char* data) {
    uint32_t w[80];
    for (int i = 0; i < 16; i++) {
        const unsigned char* p = data + i * 4;
        w[i] = ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
    }
    for (int i = 16; i < 80; i++) w[i] = sha1Rotl(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);

    uint32_t a = ctx->a, b = ctx->b, c = ctx->c, d = ctx->d, e = ctx->e;
    for (int i = 0; i < 80; i++) {
        uint32_t f, k;
        if (i < 20) { f = (b & c) | (~b & d); k = 0x5A827999; }
        else if (i < 40) { f = b ^ c ^ d; k = 0x6ED9EBA1; }
        else if (i < 60) { f = (b & c) | (b & d) | (c & d); k = 0x8F1BBCDC; }
        else { f = b ^ c ^ d; k = 0xCA62C1D6; }
        uint32_t tmp = sha1Rotl(a, 5) + f + e + k + w[i];
        e = d; d = c; c = sha1Rotl(b, 30); b = a; a = tmp;
    }
    ctx->a += a; ctx->b += b; ctx->c += c; ctx->d += d; ctx->e += e;
}

static void sha1Init(Sha1Ctx* ctx) {
    ctx->a = 0x67452301; ctx->b = 0xEFCDAB89; ctx->c = 0x98BADCFE; ctx->d = 0x10325476; ctx->e = 0xC3D2E1F0;
    ctx->len = 0; ctx->blockLen = 0;
}

static void sha1Update(Sha1Ctx* ctx, const void* data, size_t len) {
    const unsigned char* p = (const unsigned char*)data;
    ctx->len += len;
    while (len > 0) {
        size_t take = 64 - ctx->blockLen;
        if (take > len) take = len;
        memcpy(ctx->block + ctx->blockLen, p, take);
        ctx->blockLen += take;
        p += take;
        len -= take;
        if (ctx->blockLen == 64) { sha1Transform(ctx, ctx->block); ctx->blockLen = 0; }
    }
}

static void sha1Final(Sha1Ctx* ctx, unsigned char digest[20]) {
    uint64_t bits = ctx->len * 8;
    unsigned char pad[72];
    size_t padLen = (ctx->blockLen < 56) ? (56 - ctx->blockLen) : (120 - ctx->blockLen);
    memset(pad, 0, sizeof(pad));
    pad[0] = 0x80;
    sha1Update(ctx, pad, padLen);
    unsigned char lenBytes[8];
    for (int i = 0; i < 8; i++) lenBytes[i] = (unsigned char)((bits >> (56 - 8 * i)) & 0xFF);
    sha1Update(ctx, lenBytes, 8);
    uint32_t vals[5] = { ctx->a, ctx->b, ctx->c, ctx->d, ctx->e };
    for (int i = 0; i < 5; i++) {
        digest[i * 4 + 0] = (unsigned char)(vals[i] >> 24);
        digest[i * 4 + 1] = (unsigned char)(vals[i] >> 16);
        digest[i * 4 + 2] = (unsigned char)(vals[i] >> 8);
        digest[i * 4 + 3] = (unsigned char)vals[i];
    }
}

static void sha1Raw(const void* data, size_t len, unsigned char out[20]) {
    Sha1Ctx ctx;
    sha1Init(&ctx);
    sha1Update(&ctx, data, len);
    sha1Final(&ctx, out);
}

static void sha256RawLocal(const void* data, size_t len, unsigned char out[32]) {
    compute_sha256_raw((const uint8_t*)data, len, out);
}



/* --- packet framing ----------------------------------------------------- */
static bool myReadPacket(DbWire* w, unsigned char* seq, char** payload, uint32_t* outLen,
                         char* err, size_t errLen) {
    unsigned char header[4];
    if (!wireReadExact(w, header, 4, err, errLen)) return false;
    uint32_t len = (uint32_t)header[0] | ((uint32_t)header[1] << 8) | ((uint32_t)header[2] << 16);
    if (seq) *seq = header[3];
    if (len > 64u * 1024u * 1024u) { werr(err, errLen, "mysql: packet too large (%u)", len); return false; }
    char* buf = (char*)malloc(len + 1);
    if (!buf) { werr(err, errLen, "out of memory"); return false; }
    if (len > 0 && !wireReadExact(w, buf, len, err, errLen)) { free(buf); return false; }
    buf[len] = '\0';
    *payload = buf;
    *outLen = len;
    return true;
}

static bool myWritePacket(DbWire* w, unsigned char seq, const void* payload, size_t len,
                          char* err, size_t errLen) {
    unsigned char header[4];
    header[0] = (unsigned char)(len & 0xFF);
    header[1] = (unsigned char)((len >> 8) & 0xFF);
    header[2] = (unsigned char)((len >> 16) & 0xFF);
    header[3] = seq;
    if (!wireWriteAll(w, header, 4, err, errLen)) return false;
    if (len > 0 && !wireWriteAll(w, payload, len, err, errLen)) return false;
    return true;
}

static void myErrorFromPacket(const char* payload, uint32_t len, char* err, size_t errLen) {
    /* ERR: 0xFF, error code (2), '#' sqlstate (5), message */
    if (len >= 9 && payload[0] == (char)-1) {
        const char* msg = payload + 9;
        werr(err, errLen, "mysql: %s", msg);
    } else {
        werr(err, errLen, "mysql: server error");
    }
}

/* --- authentication tokens --------------------------------------------- */
static void myNativePasswordToken(const char* password, const unsigned char* scramble,
                                  size_t scrambleLen, unsigned char out[20]) {
    unsigned char stage1[20], stage2[20], combined[64];
    size_t pwLen = strlen(password);
    sha1Raw(password, pwLen, stage1);
    sha1Raw(stage1, 20, stage2);
    size_t n = scrambleLen < 20 ? scrambleLen : 20;
    memcpy(combined, scramble, n);
    memcpy(combined + n, stage2, 20);
    unsigned char stage3[20];
    sha1Raw(combined, n + 20, stage3);
    for (int i = 0; i < 20; i++) out[i] = (unsigned char)(stage1[i] ^ stage3[i]);
}

static void myCachingSha2Token(const char* password, const unsigned char* nonce,
                               size_t nonceLen, unsigned char out[32]) {
    unsigned char stage1[32], stage2[32], combined[96];
    size_t pwLen = strlen(password);
    sha256RawLocal(password, pwLen, stage1);
    sha256RawLocal(stage1, 32, stage2);
    size_t n = nonceLen < 20 ? nonceLen : 20;
    memcpy(combined, stage2, 32);
    memcpy(combined + 32, nonce, n);
    unsigned char stage3[32];
    sha256RawLocal(combined, 32 + n, stage3);
    for (int i = 0; i < 32; i++) out[i] = (unsigned char)(stage1[i] ^ stage3[i]);
}

/* --- connect ------------------------------------------------------------ */
bool mysqlWireConnect(DbWire* w, const char* user, const char* password,
                      const char* database, char* err, size_t errLen) {
    unsigned char seq = 0;
    char* packet = NULL;
    uint32_t len = 0;
    if (!myReadPacket(w, &seq, &packet, &len, err, errLen)) return false;

    if (len > 0 && packet[0] == (char)-1) {
        myErrorFromPacket(packet, len, err, errLen);
        free(packet);
        return false;
    }
    if (len < 1 + 1 || (unsigned char)packet[0] != 10) {
        free(packet);
        werr(err, errLen, "mysql: unsupported handshake version");
        return false;
    }

    /* Parse HandshakeV10. */
    size_t p = 1;
    while (p < len && packet[p]) p++;      /* server version */
    p++;                                    /* NUL */
    p += 4;                                 /* thread id */
    unsigned char scramble[32];
    size_t scrambleLen = 0;
    if (p + 8 > len) { free(packet); werr(err, errLen, "mysql: truncated handshake"); return false; }
    memcpy(scramble, packet + p, 8);
    scrambleLen = 8;
    p += 8 + 1;                             /* part1 + filler */
    if (p + 2 > len) { free(packet); werr(err, errLen, "mysql: truncated handshake"); return false; }
    uint16_t capLower = (uint16_t)((unsigned char)packet[p] | ((unsigned char)packet[p + 1] << 8));
    p += 2;
    p += 1 + 2;                             /* charset + status */
    uint16_t capUpper = 0;
    if (p + 2 <= len) {
        capUpper = (uint16_t)((unsigned char)packet[p] | ((unsigned char)packet[p + 1] << 8));
        p += 2;
    }
    uint32_t serverCaps = ((uint32_t)capUpper << 16) | capLower;
    size_t authDataLen = 0;
    if (p < len) { authDataLen = (unsigned char)packet[p]; p += 1; }
    p += 10;                                /* reserved */
    size_t part2Len = (authDataLen > 8) ? (authDataLen - 8) : 13;
    if (part2Len > 13) part2Len = 13;
    if (p + part2Len <= len) {
        size_t copy = part2Len;
        while (copy > 0 && packet[p + copy - 1] == 0) copy--; /* strip the trailing NUL */
        if (scrambleLen + copy <= sizeof(scramble)) {
            memcpy(scramble + scrambleLen, packet + p, copy);
            scrambleLen += copy;
        }
        p += part2Len;
    }
    char plugin[64] = "mysql_native_password";
    if ((serverCaps & 0x00080000) && p < len) {
        size_t i = 0;
        while (p < len && packet[p] && i + 1 < sizeof(plugin)) plugin[i++] = packet[p++];
        plugin[i] = '\0';
    }
    free(packet);

    uint32_t clientCaps = 0x00000001  /* LONG_PASSWORD */
                        | 0x00000004  /* LONG_FLAG */
                        | 0x00000008  /* CONNECT_WITH_DB */
                        | 0x00000200  /* PROTOCOL_41 */
                        | 0x00008000  /* SECURE_CONNECTION */
                        | 0x00080000; /* PLUGIN_AUTH */

    unsigned char token[32];
    size_t tokenLen = 0;
    if (strcmp(plugin, "mysql_native_password") == 0) {
        myNativePasswordToken(password ? password : "", scramble, scrambleLen, token);
        tokenLen = 20;
    } else if (strcmp(plugin, "caching_sha2_password") == 0) {
        myCachingSha2Token(password ? password : "", scramble, scrambleLen, token);
        tokenLen = 32;
    } else if (strcmp(plugin, "mysql_clear_password") == 0) {
        size_t n = strlen(password ? password : "");
        if (n >= sizeof(token)) n = sizeof(token) - 1;
        memcpy(token, password ? password : "", n);
        token[n] = '\0';
        tokenLen = n + 1;
    } else {
        werr(err, errLen, "mysql: unsupported auth plugin '%s'", plugin);
        return false;
    }

    char response[1024];
    size_t rp = 0;
    memcpy(response + rp, &clientCaps, 4); rp += 4;
    uint32_t maxPacket = 16u * 1024u * 1024u;
    memcpy(response + rp, &maxPacket, 4); rp += 4;
    response[rp++] = 33;                    /* utf8_general_ci */
    memset(response + rp, 0, 23); rp += 23;
    size_t userLen = strlen(user ? user : "root");
    if (rp + userLen + 1 > sizeof(response)) { werr(err, errLen, "mysql: auth packet too large"); return false; }
    memcpy(response + rp, user ? user : "root", userLen); rp += userLen;
    response[rp++] = '\0';
    response[rp++] = (char)tokenLen;
    memcpy(response + rp, token, tokenLen); rp += tokenLen;
    if (database && *database) {
        size_t dbLen = strlen(database);
        if (rp + dbLen + 1 > sizeof(response)) { werr(err, errLen, "mysql: auth packet too large"); return false; }
        memcpy(response + rp, database, dbLen); rp += dbLen;
    }
    response[rp++] = '\0';
    size_t pluginLen = strlen(plugin);
    memcpy(response + rp, plugin, pluginLen); rp += pluginLen;
    response[rp++] = '\0';

    if (!myWritePacket(w, (unsigned char)(seq + 1), response, rp, err, errLen)) return false;

    /* Auth result: OK / ERR / auth switch / caching_sha2 more-data. */
    for (int rounds = 0; rounds < 4; rounds++) {
        unsigned char rseq = 0;
        char* reply = NULL;
        uint32_t rlen = 0;
        if (!myReadPacket(w, &rseq, &reply, &rlen, err, errLen)) return false;
        unsigned char first = (rlen > 0) ? (unsigned char)reply[0] : 0;
        if (first == 0x00) { free(reply); return true; }               /* OK */
        if (first == 0xFF) { myErrorFromPacket(reply, rlen, err, errLen); free(reply); return false; }
        if (first == 0xFE && rlen > 1) {                                /* AuthSwitchRequest */
            const char* newPlugin = reply + 1;
            size_t plen = strlen(newPlugin);
            const unsigned char* newScramble = (const unsigned char*)reply + 1 + plen + 1;
            size_t newScrambleLen = rlen - (1 + plen + 1);
            while (newScrambleLen > 0 && newScramble[newScrambleLen - 1] == 0) newScrambleLen--;
            unsigned char newToken[32];
            size_t newLen = 0;
            if (strcmp(newPlugin, "mysql_native_password") == 0) {
                myNativePasswordToken(password ? password : "", newScramble, newScrambleLen, newToken);
                newLen = 20;
            } else if (strcmp(newPlugin, "caching_sha2_password") == 0) {
                myCachingSha2Token(password ? password : "", newScramble, newScrambleLen, newToken);
                newLen = 32;
            } else {
                werr(err, errLen, "mysql: unsupported auth switch plugin '%s'", newPlugin);
                free(reply);
                return false;
            }
            free(reply);
            if (!myWritePacket(w, (unsigned char)(rseq + 1), newToken, newLen, err, errLen)) return false;
            continue;
        }
        if (first == 0x01) {                                           /* AuthMoreData */
            if (rlen >= 2 && (unsigned char)reply[1] == 0x03) { free(reply); continue; } /* fast auth ok */
            free(reply);
            werr(err, errLen, "mysql: server requires full authentication (TLS/RSA); "
                              "use a user with mysql_native_password or enable TLS");
            return false;
        }
        free(reply);
        werr(err, errLen, "mysql: unexpected authentication response");
        return false;
    }
    werr(err, errLen, "mysql: authentication did not complete");
    return false;
}

/* --- query -------------------------------------------------------------- */
static bool myReadLenenc(const unsigned char* p, uint32_t len, size_t* pos, uint64_t* out) {
    if (*pos >= len) return false;
    unsigned char first = p[*pos];
    if (first < 0xFB) { *out = first; (*pos)++; return true; }
    if (first == 0xFC) {
        if (*pos + 3 > len) return false;
        *out = (uint64_t)p[*pos + 1] | ((uint64_t)p[*pos + 2] << 8);
        *pos += 3;
        return true;
    }
    if (first == 0xFD) {
        if (*pos + 4 > len) return false;
        *out = (uint64_t)p[*pos + 1] | ((uint64_t)p[*pos + 2] << 8) | ((uint64_t)p[*pos + 3] << 16);
        *pos += 4;
        return true;
    }
    if (first == 0xFE) {
        if (*pos + 9 > len) return false;
        uint64_t v = 0;
        for (int i = 0; i < 8; i++) v |= (uint64_t)p[*pos + 1 + i] << (8 * i);
        *out = v;
        *pos += 9;
        return true;
    }
    return false;
}

static Value myValueFromText(const char* text, int textLen, unsigned char type) {
    switch (type) {
        case 0x01: /* TINY */
        case 0x02: /* SHORT */
        case 0x03: /* LONG */
        case 0x08: /* LONGLONG */
        case 0x09: /* INT24 */
        case 0x0D: /* YEAR */
            return INT_VAL((int64_t)strtoll(text, NULL, 10));
        case 0x04: /* FLOAT */
        case 0x05: /* DOUBLE */
        case 0x00: /* DECIMAL */
        case 0xF6: /* NEWDECIMAL */
            return FLOAT_VAL(strtod(text, NULL));
        default:
            return OBJ_VAL(copyString(text, textLen));
    }
}

bool mysqlWireQuery(DbWire* w, const char* sql, Value* out, char* err, size_t errLen) {
    if (!sql) { werr(err, errLen, "empty query"); return false; }
    size_t sqlLen = strlen(sql);
    char* payload = (char*)malloc(sqlLen + 1);
    if (!payload) { werr(err, errLen, "out of memory"); return false; }
    payload[0] = 0x03; /* COM_QUERY */
    memcpy(payload + 1, sql, sqlLen);
    bool sent = myWritePacket(w, 0, payload, sqlLen + 1, err, errLen);
    free(payload);
    if (!sent) return false;

    unsigned char seq = 0;
    char* first = NULL;
    uint32_t firstLen = 0;
    if (!myReadPacket(w, &seq, &first, &firstLen, err, errLen)) return false;
    if (firstLen > 0 && (unsigned char)first[0] == 0xFF) {
        myErrorFromPacket(first, firstLen, err, errLen);
        free(first);
        return false;
    }
    if (firstLen > 0 && (unsigned char)first[0] == 0x00) {
        /* OK packet: affected rows, last insert id (both lenenc), status, warnings */
        uint64_t affected = 0, lastId = 0;
        size_t pos = 1;
        myReadLenenc((const unsigned char*)first, firstLen, &pos, &affected);
        myReadLenenc((const unsigned char*)first, firstLen, &pos, &lastId);
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSetByCString(res, "status", OBJ_VAL(copyString("success", 7)));
        dictSetByCString(res, "engine", OBJ_VAL(copyString("MySQL (wire)", 12)));
        dictSetByCString(res, "command", OBJ_VAL(copyString("OK", 2)));
        dictSet(res, OBJ_VAL(copyString("affected_rows", 13)), INT_VAL((int64_t)affected));
        dictSet(res, OBJ_VAL(copyString("last_insert_id", 14)), INT_VAL((int64_t)lastId));
        dictSet(res, OBJ_VAL(copyString("rows", 4)), OBJ_VAL(newList()));
        dictSet(res, OBJ_VAL(copyString("columns", 7)), OBJ_VAL(newList()));
        dictSet(res, OBJ_VAL(copyString("row_count", 9)), INT_VAL(0));
        free(first);
        *out = pop();
        return true;
    }

    size_t pos = 0;
    uint64_t columnCount = 0;
    if (!myReadLenenc((const unsigned char*)first, firstLen, &pos, &columnCount) ||
        columnCount == 0 || columnCount > 4096) {
        free(first);
        werr(err, errLen, "mysql: malformed result header");
        return false;
    }
    free(first);

    char** names = (char**)calloc((size_t)columnCount, sizeof(char*));
    unsigned char* types = (unsigned char*)calloc((size_t)columnCount, 1);
    if (!names || !types) {
        free(names); free(types);
        werr(err, errLen, "out of memory");
        return false;
    }

    /* Column definitions. */
    for (uint64_t i = 0; i < columnCount; i++) {
        char* def = NULL;
        uint32_t dlen = 0;
        if (!myReadPacket(w, &seq, &def, &dlen, err, errLen)) goto fail;
        if (dlen > 0 && (unsigned char)def[0] == 0xFF) { myErrorFromPacket(def, dlen, err, errLen); free(def); goto fail; }
        size_t dp = 0;
        /* catalog, schema, table, org_table, name, org_name */
        for (int field = 0; field < 6; field++) {
            uint64_t flen = 0;
            if (!myReadLenenc((const unsigned char*)def, dlen, &dp, &flen)) break;
            if (dp + flen > dlen) break;
            if (field == 4) {
                names[i] = (char*)malloc((size_t)flen + 1);
                if (names[i]) { memcpy(names[i], def + dp, (size_t)flen); names[i][flen] = '\0'; }
            }
            dp += (size_t)flen;
        }
        /* fixed fields: 0x0c, charset(2), length(4), type(1) */
        if (dp + 10 <= dlen) types[i] = (unsigned char)def[dp + 7];
        free(def);
    }

    /* EOF after column definitions. */
    {
        char* eof = NULL;
        uint32_t elen = 0;
        if (!myReadPacket(w, &seq, &eof, &elen, err, errLen)) goto fail;
        bool isEof = (elen > 0 && (unsigned char)eof[0] == 0xFE && elen < 9);
        free(eof);
        if (!isEof) { /* server may have sent an ERR instead */ }
    }

    ObjList* rows = newList();
    push(OBJ_VAL(rows));
    int rowCount = 0;
    for (;;) {
        char* row = NULL;
        uint32_t rlen = 0;
        if (!myReadPacket(w, &seq, &row, &rlen, err, errLen)) { pop(); goto fail; }
        if (rlen == 0) { free(row); break; }
        unsigned char firstByte = (unsigned char)row[0];
        if (firstByte == 0xFF) { myErrorFromPacket(row, rlen, err, errLen); free(row); pop(); goto fail; }
        if (firstByte == 0xFE && rlen < 9) { free(row); break; } /* EOF */
        if (firstByte == 0x00 && rlen > 0) {
            /* OK packet terminating the result set (CLIENT_DEPRECATE_EOF style) */
            free(row);
            break;
        }
        ObjDict* dict = newDict();
        push(OBJ_VAL(dict));
        size_t rp = 0;
        for (uint64_t c = 0; c < columnCount; c++) {
            if (rp >= rlen) break;
            if ((unsigned char)row[rp] == 0xFB) { rp++; continue; } /* NULL */
            uint64_t vlen = 0;
            if (!myReadLenenc((const unsigned char*)row, rlen, &rp, &vlen)) break;
            if (rp + vlen > rlen) break;
            Value v = myValueFromText(row + rp, (int)vlen, types[c]);
            rp += (size_t)vlen;
            if (names[c]) {
                ObjString* key = copyString(names[c], (int)strlen(names[c]));
                push(OBJ_VAL(key));
                push(v);
                dictSet(dict, OBJ_VAL(key), v);
                pop();
                pop();
            }
        }
        listAppend(rows, OBJ_VAL(dict));
        pop();
        rowCount++;
        free(row);
    }

    {
        ObjList* columns = newList();
        push(OBJ_VAL(columns));
        for (uint64_t i = 0; i < columnCount; i++) {
            if (!names[i]) continue;
            ObjString* s = copyString(names[i], (int)strlen(names[i]));
            push(OBJ_VAL(s));
            listAppend(columns, OBJ_VAL(s));
            pop();
        }
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSetByCString(res, "status", OBJ_VAL(copyString("success", 7)));
        dictSetByCString(res, "engine", OBJ_VAL(copyString("MySQL (wire)", 12)));
        dictSetByCString(res, "command", OBJ_VAL(copyString("SELECT", 6)));
        dictSet(res, OBJ_VAL(copyString("columns", 7)), OBJ_VAL(columns));
        dictSet(res, OBJ_VAL(copyString("rows", 4)), OBJ_VAL(rows));
        dictSet(res, OBJ_VAL(copyString("row_count", 9)), INT_VAL(rowCount));
        dictSet(res, OBJ_VAL(copyString("affected_rows", 13)), INT_VAL(rowCount));
        Value result = pop();
        pop(); /* columns */
        pop(); /* rows */
        for (uint64_t i = 0; i < columnCount; i++) free(names[i]);
        free(names);
        free(types);
        *out = result;
        return true;
    }

fail:
    for (uint64_t i = 0; i < columnCount; i++) free(names[i]);
    free(names);
    free(types);
    return false;
}

void mysqlParseUrl(const char* url, char* host, size_t hostLen, int* port,
                   char* user, size_t userLen, char* password, size_t passLen,
                   char* database, size_t dbLen) {
    snprintf(host, hostLen, "localhost");
    *port = 3306;
    snprintf(user, userLen, "root");
    password[0] = '\0';
    snprintf(database, dbLen, "appdb");
    if (!url || !*url) return;

    const char* p = url;
    if (strncmp(p, "mysql://", 8) == 0) p += 8;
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
    const char* endHost = p;
    while (*endHost && *endHost != ':' && *endHost != '/') endHost++;
    size_t hl = (size_t)(endHost - p);
    if (hl > 0) {
        if (hl >= hostLen) hl = hostLen - 1;
        memcpy(host, p, hl); host[hl] = '\0';
    }
    if (*endHost == ':') {
        int v = atoi(endHost + 1);
        if (v > 0 && v < 65536) *port = v;
    }
    const char* dbSlash = strchr(p, '/');
    if (dbSlash && dbSlash[1]) snprintf(database, dbLen, "%s", dbSlash + 1);
}

// =============================================================================
// MongoDB client (OP_MSG + BSON, no auth)
// =============================================================================
// Implements the subset needed for CRUD: insert / find / update / delete /
// count / ping / listCollections. Documents are exchanged as BSON; ObjectId
// values surface as 24-char hex strings and dates as epoch milliseconds.
// Authentication (SCRAM) is not implemented: a server that requires auth
// returns its error verbatim.

typedef struct { char* data; size_t len; size_t cap; } BsonBuf;

static bool bsonInit(BsonBuf* b, size_t cap) {
    b->data = (char*)malloc(cap);
    if (!b->data) return false;
    b->cap = cap;
    b->len = 0;
    return true;
}

static bool bsonEnsure(BsonBuf* b, size_t need) {
    if (b->len + need <= b->cap) return true;
    size_t cap = b->cap * 2 + need + 64;
    char* next = (char*)realloc(b->data, cap);
    if (!next) return false;
    b->data = next;
    b->cap = cap;
    return true;
}

static bool bsonRaw(BsonBuf* b, const void* data, size_t len) {
    if (!bsonEnsure(b, len)) return false;
    memcpy(b->data + b->len, data, len);
    b->len += len;
    return true;
}

static bool bsonByte(BsonBuf* b, unsigned char v) { return bsonRaw(b, &v, 1); }

static bool bsonCString(BsonBuf* b, const char* s) {
    return bsonRaw(b, s, strlen(s) + 1);
}

/* BSON int32 field writer. Not wired yet (the Mongo paths only need the
 * int64/double/string/oid forms today); annotated so -Werror GCC/Clang builds
 * do not reject it. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((unused))
#endif
static bool bsonInt32At(BsonBuf* b, const char* name, int32_t v) {
    bsonByte(b, 0x10); bsonCString(b, name);
    char tmp[4] = { (char)(v & 0xFF), (char)((v >> 8) & 0xFF), (char)((v >> 16) & 0xFF), (char)((v >> 24) & 0xFF) };
    return bsonRaw(b, tmp, 4);
}

static bool bsonInt64At(BsonBuf* b, const char* name, int64_t v) {
    bsonByte(b, 0x12); bsonCString(b, name);
    char tmp[8];
    for (int i = 0; i < 8; i++) tmp[i] = (char)((v >> (8 * i)) & 0xFF);
    return bsonRaw(b, tmp, 8);
}

static bool bsonDoubleAt(BsonBuf* b, const char* name, double d) {
    bsonByte(b, 0x01); bsonCString(b, name);
    int64_t bits;
    memcpy(&bits, &d, 8);
    return bsonRaw(b, &bits, 8);
}

static bool bsonStringAt(BsonBuf* b, const char* name, const char* s, int len) {
    bsonByte(b, 0x02); bsonCString(b, name);
    char tmp[4] = { (char)((len + 1) & 0xFF), (char)(((len + 1) >> 8) & 0xFF), (char)(((len + 1) >> 16) & 0xFF), (char)(((len + 1) >> 24) & 0xFF) };
    if (!bsonRaw(b, tmp, 4)) return false;
    if (!bsonRaw(b, s, (size_t)len)) return false;
    return bsonByte(b, 0);
}

static bool bsonBinaryAt(BsonBuf* b, const char* name, const unsigned char* data, int len) {
    bsonByte(b, 0x05); bsonCString(b, name);
    char tmp[4] = { (char)(len & 0xFF), (char)((len >> 8) & 0xFF), (char)((len >> 16) & 0xFF), (char)((len >> 24) & 0xFF) };
    if (!bsonRaw(b, tmp, 4)) return false;
    if (!bsonByte(b, 0)) return false; /* subtype 0 */
    return bsonRaw(b, data, (size_t)len);
}

static bool bsonBoolAt(BsonBuf* b, const char* name, bool v) {
    bsonByte(b, 0x08); bsonCString(b, name);
    return bsonByte(b, v ? 1 : 0);
}

static bool bsonNullAt(BsonBuf* b, const char* name) {
    bsonByte(b, 0x0A); return bsonCString(b, name);
}

static bool bsonEncodeValue(BsonBuf* b, const char* name, Value v);

static bool bsonEncodeArray(BsonBuf* b, const char* name, Value list) {
    BsonBuf inner;
    if (!bsonInit(&inner, 256)) return false;
    ObjList* l = AS_LIST(list);
    for (int i = 0; i < l->items.count; i++) {
        char key[16];
        snprintf(key, sizeof(key), "%d", i);
        if (!bsonEncodeValue(&inner, key, l->items.values[i])) { free(inner.data); return false; }
    }
    bsonByte(b, 0x04); bsonCString(b, name);
    int32_t total = (int32_t)(inner.len + 5);
    char tmp[4] = { (char)(total & 0xFF), (char)((total >> 8) & 0xFF), (char)((total >> 16) & 0xFF), (char)((total >> 24) & 0xFF) };
    bool ok = bsonRaw(b, tmp, 4) && bsonRaw(b, inner.data, inner.len) && bsonByte(b, 0);
    free(inner.data);
    return ok;
}

static bool bsonEncodeDocInto(BsonBuf* b, Value dict) {
    ObjDict* d = AS_DICT(dict);
    for (int i = 0; i < d->capacity; i++) {
        if (!d->entries[i].isOccupied || d->entries[i].isTombstone) continue;
        Value k = d->entries[i].key;
        if (!IS_STRING(k)) continue;
        if (!bsonEncodeValue(b, objStringChars(AS_STRING(k)), d->entries[i].value)) return false;
    }
    return true;
}

static bool bsonEncodeValue(BsonBuf* b, const char* name, Value v) {
    if (IS_DICT(v)) {
        BsonBuf inner;
        if (!bsonInit(&inner, 256)) return false;
        if (!bsonEncodeDocInto(&inner, v)) { free(inner.data); return false; }
        bsonByte(b, 0x03); bsonCString(b, name);
        int32_t total = (int32_t)(inner.len + 5);
        char tmp[4] = { (char)(total & 0xFF), (char)((total >> 8) & 0xFF), (char)((total >> 16) & 0xFF), (char)((total >> 24) & 0xFF) };
        bool ok = bsonRaw(b, tmp, 4) && bsonRaw(b, inner.data, inner.len) && bsonByte(b, 0);
        free(inner.data);
        return ok;
    }
    if (IS_LIST(v)) return bsonEncodeArray(b, name, v);
    if (IS_BOOL(v)) return bsonBoolAt(b, name, AS_BOOL(v));
    if (IS_NONE(v)) return bsonNullAt(b, name);
    if (IS_INT(v)) return bsonInt64At(b, name, AS_INT(v));
    if (IS_FLOAT(v)) return bsonDoubleAt(b, name, AS_FLOAT(v));
    if (IS_STRING(v)) {
        ObjString* s = AS_STRING(v);
        /* 24-char hex is treated as an ObjectId by the caller's convention. */
        if (s->length == 24) {
            bool hex = true;
            for (int i = 0; i < 24; i++) {
                char c = objStringChars(s)[i];
                if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) { hex = false; break; }
            }
            if (hex) {
                unsigned char oid[12];
                for (int i = 0; i < 12; i++) {
                    char hi = objStringChars(s)[i * 2], lo = objStringChars(s)[i * 2 + 1];
                    int hv = (hi <= '9') ? hi - '0' : (hi | 0x20) - 'a' + 10;
                    int lv = (lo <= '9') ? lo - '0' : (lo | 0x20) - 'a' + 10;
                    oid[i] = (unsigned char)((hv << 4) | lv);
                }
                bsonByte(b, 0x07); bsonCString(b, name);
                return bsonRaw(b, oid, 12);
            }
        }
        return bsonStringAt(b, name, objStringChars(s), s->length);
    }
    return bsonNullAt(b, name);
}


static int32_t bsonReadInt32(const unsigned char* p) {
    return (int32_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24));
}

static int64_t bsonReadInt64(const unsigned char* p) {
    int64_t v = 0;
    for (int i = 0; i < 8; i++) v |= (int64_t)((uint64_t)p[i] << (8 * i));
    return v;
}

static Value bsonDecodeDoc(const unsigned char* data, int32_t len);

static Value bsonDecodeValue(const unsigned char* p, int32_t remaining, int* used) {
    unsigned char type = p[0];
    const char* name = (const char*)p + 1;
    size_t nameLen = strlen(name);
    const unsigned char* v = p + 1 + nameLen + 1;
    *used = 0;
    switch (type) {
        case 0x01: { /* double */
            double d;
            int64_t bits = bsonReadInt64(v);
            memcpy(&d, &bits, 8);
            *used = (int)(v - p) + 8;
            return FLOAT_VAL(d);
        }
        case 0x02: { /* string */
            int32_t slen = bsonReadInt32(v);
            if (slen < 0 || slen > remaining) { *used = remaining; return NONE_VAL; }
            *used = (int)(v - p) + 4 + slen;
            return OBJ_VAL(copyString((const char*)v + 4, slen - 1));
        }
        case 0x03: case 0x04: { /* doc / array */
            int32_t dlen = bsonReadInt32(v);
            if (dlen < 5 || dlen > remaining) { *used = remaining; return NONE_VAL; }
            *used = (int)(v - p) + dlen;
            Value decoded = bsonDecodeDoc(v, dlen);
            if (type == 0x04 && IS_DICT(decoded)) {
                ObjDict* d = AS_DICT(decoded);
                ObjList* list = newList();
                push(OBJ_VAL(list));
                for (int i = 0; d && i < d->capacity; i++) {
                    if (!d->entries[i].isOccupied || d->entries[i].isTombstone) continue;
                    listAppend(list, d->entries[i].value);
                }
                return pop();
            }
            return decoded;
        }
        case 0x05: { /* binary */
            int32_t blen = bsonReadInt32(v);
            if (blen < 0 || blen > remaining) { *used = remaining; return NONE_VAL; }
            *used = (int)(v - p) + 5 + blen;
            return OBJ_VAL(copyString((const char*)v + 5, blen));
        }
        case 0x07: { /* ObjectId -> hex string */
            static const char* hex = "0123456789abcdef";
            char out[25];
            for (int i = 0; i < 12; i++) {
                out[i * 2] = hex[v[i] >> 4];
                out[i * 2 + 1] = hex[v[i] & 0x0F];
            }
            out[24] = '\0';
            *used = (int)(v - p) + 12;
            return OBJ_VAL(copyString(out, 24));
        }
        case 0x08: *used = (int)(v - p) + 1; return BOOL_VAL(v[0] != 0);
        case 0x09: *used = (int)(v - p) + 8; return INT_VAL(bsonReadInt64(v));
        case 0x0A: *used = (int)(v - p); return NONE_VAL;
        case 0x10: *used = (int)(v - p) + 4; return INT_VAL(bsonReadInt32(v));
        case 0x12: *used = (int)(v - p) + 8; return INT_VAL(bsonReadInt64(v));
        case 0x13: *used = (int)(v - p) + 16; return FLOAT_VAL(0.0);
        default:
            *used = remaining;
            return NONE_VAL;
    }
}

static Value bsonDecodeDoc(const unsigned char* data, int32_t len) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    int32_t pos = 4;
    while (pos < len - 1 && data[pos] != 0) {
        int used = 0;
        Value v = bsonDecodeValue(data + pos, len - pos, &used);
        if (used <= 0) break;
        const char* name = (const char*)data + pos + 1;
        ObjString* key = copyString(name, (int)strlen(name));
        push(OBJ_VAL(key));
        push(v);
        dictSet(dict, OBJ_VAL(key), v);
        pop();
        pop();
        pos += used;
    }
    return pop();
}

/* --- OP_MSG ------------------------------------------------------------- */
/* Send an already-encoded element list (command fields), append $db, and decode
 * the reply. Shared by the command path and SCRAM authentication. */
static bool mongoSendElements(DbWire* w, const char* dbName, BsonBuf* doc,
                              Value* reply, char* err, size_t errLen) {
    if (!bsonStringAt(doc, "$db", dbName, (int)strlen(dbName))) {
        werr(err, errLen, "out of memory");
        return false;
    }
    int32_t total = (int32_t)(doc->len + 5);

    BsonBuf finalDoc;
    if (!bsonInit(&finalDoc, doc->len + 5)) { werr(err, errLen, "out of memory"); return false; }
    char lenBytes[4] = { (char)(total & 0xFF), (char)((total >> 8) & 0xFF), (char)((total >> 16) & 0xFF), (char)((total >> 24) & 0xFF) };
    bsonRaw(&finalDoc, lenBytes, 4);
    bsonRaw(&finalDoc, doc->data, doc->len);
    bsonByte(&finalDoc, 0);

    /* OP_MSG: header + flagBits + section kind 0 + doc */
    char msg[16];
    int32_t msgLen = (int32_t)(16 + 4 + 1 + finalDoc.len);
    msg[0] = (char)(msgLen & 0xFF); msg[1] = (char)((msgLen >> 8) & 0xFF);
    msg[2] = (char)((msgLen >> 16) & 0xFF); msg[3] = (char)((msgLen >> 24) & 0xFF);
    msg[4] = 1; msg[5] = 0; msg[6] = 0; msg[7] = 0;     /* requestID */
    msg[8] = 0; msg[9] = 0; msg[10] = 0; msg[11] = 0;   /* responseTo */
    int opMsg = 2013;
    msg[12] = (char)(opMsg & 0xFF); msg[13] = (char)((opMsg >> 8) & 0xFF); msg[14] = 0; msg[15] = 0; /* OP_MSG */
    char flags[4] = { 0, 0, 0, 0 };
    char kind = 0;

    bool sent = wireWriteAll(w, msg, 16, err, errLen) &&
                wireWriteAll(w, flags, 4, err, errLen) &&
                wireWriteAll(w, &kind, 1, err, errLen) &&
                wireWriteAll(w, finalDoc.data, finalDoc.len, err, errLen);
    free(finalDoc.data);
    if (!sent) return false;

    /* Reply: header(16) + flags(4) + section kind 0 + doc */
    char rh[16];
    if (!wireReadExact(w, rh, 16, err, errLen)) return false;
    int32_t replyLen = bsonReadInt32((const unsigned char*)rh);
    int32_t opCode = bsonReadInt32((const unsigned char*)rh + 12);
    if (opCode != 2013) { werr(err, errLen, "mongo: unexpected reply opcode %d", opCode); return false; }
    int32_t bodyLen = replyLen - 16;
    if (bodyLen < 5 || bodyLen > 64 * 1024 * 1024) { werr(err, errLen, "mongo: bad reply length"); return false; }
    char* bodyBuf = (char*)malloc((size_t)bodyLen);
    if (!bodyBuf) { werr(err, errLen, "out of memory"); return false; }
    if (!wireReadExact(w, bodyBuf, (size_t)bodyLen, err, errLen)) { free(bodyBuf); return false; }
    /* bodyBuf: flags(4) + kind(1) + BSON answer */
    Value answer = bsonDecodeDoc((const unsigned char*)bodyBuf + 5, bodyLen - 5);
    free(bodyBuf);

    if (IS_DICT(answer)) {
        Value okVal;
        if (dictGetByCString(AS_DICT(answer), "ok", &okVal) && IS_NUMBER(okVal) && AS_NUMBER(okVal) == 0.0) {
            Value msgVal;
            if (dictGetByCString(AS_DICT(answer), "errmsg", &msgVal) && IS_STRING(msgVal)) {
                werr(err, errLen, "mongo: %s", objStringChars(AS_STRING(msgVal)));
            } else {
                werr(err, errLen, "mongo: command failed");
            }
            return false;
        }
    }
    *reply = answer;
    return true;
}

/* --- SCRAM-SHA-256 authentication (MongoDB) ----------------------------- */
static Value mongoReplyField(Value reply, const char* name) {
    Value v = NONE_VAL;
    if (IS_DICT(reply)) dictGetByCString(AS_DICT(reply), name, &v);
    return v;
}

static bool mongoSaslRound(DbWire* w, const char* dbName, const char* command,
                           int conversationId, const char* payload, int payloadLen,
                           Value* reply, char* err, size_t errLen) {
    BsonBuf elements;
    if (!bsonInit(&elements, 512)) { werr(err, errLen, "out of memory"); return false; }
    bsonInt32At(&elements, command, 1);
    bsonInt32At(&elements, "conversationId", conversationId);
    if (payload && payloadLen > 0) {
        bsonBinaryAt(&elements, "payload", (const unsigned char*)payload, payloadLen);
    }
    bool ok = mongoSendElements(w, dbName, &elements, reply, err, errLen);
    free(elements.data);
    return ok;
}

bool mongoWireAuthenticate(DbWire* w, const char* authDb, const char* user,
                           const char* password, char* err, size_t errLen) {
    if (!user || !*user) return true; /* no credentials supplied */

    char nonce[64];
    makeNonce(nonce, sizeof(nonce));
    char escaped[128];
    scramEscapeUser(user, escaped, sizeof(escaped));
    char bare[512], clientFirst[640];
    snprintf(bare, sizeof(bare), "n=%s,r=%s", escaped, nonce);
    snprintf(clientFirst, sizeof(clientFirst), "n,,%s", bare);

    BsonBuf start;
    if (!bsonInit(&start, 512)) { werr(err, errLen, "out of memory"); return false; }
    bsonInt32At(&start, "saslStart", 1);
    bsonStringAt(&start, "mechanism", "SCRAM-SHA-256", 13);
    bsonBinaryAt(&start, "payload", (const unsigned char*)clientFirst, (int)strlen(clientFirst));
    Value reply = NONE_VAL;
    bool ok = mongoSendElements(w, authDb, &start, &reply, err, errLen);
    free(start.data);
    if (!ok) return false;

    int conversationId = 1;
    Value convVal = mongoReplyField(reply, "conversationId");
    if (IS_INT(convVal)) conversationId = (int)AS_INT(convVal);
    Value payloadVal = mongoReplyField(reply, "payload");
    if (!IS_STRING(payloadVal)) { werr(err, errLen, "mongo: SCRAM reply without payload"); return false; }
    const char* serverFirst = objStringChars(AS_STRING(payloadVal));

    char serverNonce[128] = "", saltB64[128] = "", iterText[32] = "";
    if (!scramAttr(serverFirst, 'r', serverNonce, sizeof(serverNonce)) ||
        !scramAttr(serverFirst, 's', saltB64, sizeof(saltB64)) ||
        !scramAttr(serverFirst, 'i', iterText, sizeof(iterText))) {
        werr(err, errLen, "mongo: malformed SCRAM server-first message");
        return false;
    }
    if (strncmp(serverNonce, nonce, strlen(nonce)) != 0) {
        werr(err, errLen, "mongo: SCRAM nonce mismatch");
        return false;
    }
    int iterations = atoi(iterText);
    if (iterations < 1 || iterations > 1000000) {
        werr(err, errLen, "mongo: unreasonable SCRAM iteration count");
        return false;
    }
    unsigned char salt[128];
    size_t saltLen = 0;
    base64Decode(saltB64, salt, sizeof(salt), &saltLen);
    unsigned char salted[32], clientKey[32], storedKey[32], clientSig[32];
    pbkdf2Sha256(password ? password : "", salt, saltLen, iterations, salted);
    hmacSha256(salted, 32, (const unsigned char*)"Client Key", 10, clientKey);
    sha256RawLocal(clientKey, 32, storedKey);

    char finalNoProof[256];
    snprintf(finalNoProof, sizeof(finalNoProof), "c=biws,r=%s", serverNonce);
    char authMessage[1400];
    snprintf(authMessage, sizeof(authMessage), "%s,%s,%s", bare, serverFirst, finalNoProof);
    hmacSha256(storedKey, 32, (const unsigned char*)authMessage, strlen(authMessage), clientSig);
    unsigned char proof[32];
    for (int i = 0; i < 32; i++) proof[i] = (unsigned char)(clientKey[i] ^ clientSig[i]);
    char proofB64[64];
    base64Encode(proof, 32, proofB64, sizeof(proofB64));
    char clientFinal[512];
    snprintf(clientFinal, sizeof(clientFinal), "%s,p=%s", finalNoProof, proofB64);

    Value contReply = NONE_VAL;
    if (!mongoSaslRound(w, authDb, "saslContinue", conversationId, clientFinal,
                        (int)strlen(clientFinal), &contReply, err, errLen)) {
        return false;
    }
    Value doneVal = mongoReplyField(contReply, "done");
    if (IS_BOOL(doneVal) && !AS_BOOL(doneVal)) {
        if (!mongoSaslRound(w, authDb, "saslContinue", conversationId, "", 0,
                            &contReply, err, errLen)) {
            return false;
        }
    }
    return true;
}

bool mongoWireSend(DbWire* w, const char* dbName, Value cmdDoc,
                   Value* reply, char* err, size_t errLen) {
    BsonBuf elements;
    if (!bsonInit(&elements, 512)) { werr(err, errLen, "out of memory"); return false; }
    if (!bsonEncodeDocInto(&elements, cmdDoc)) {
        free(elements.data);
        werr(err, errLen, "out of memory");
        return false;
    }
    bool ok = mongoSendElements(w, dbName, &elements, reply, err, errLen);
    free(elements.data);
    return ok;
}

static Value mongoBuildCommand(const char* name, const char* collection, Value filter, Value extra) {
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, name, OBJ_VAL(copyString(collection, (int)strlen(collection))));
    if (!IS_NONE(filter)) {
        Value key = OBJ_VAL(copyString("filter", 6));
        push(key);
        dictSet(d, key, filter);
        pop();
    }
    if (!IS_NONE(extra) && IS_DICT(extra)) {
        ObjDict* e = AS_DICT(extra);
        for (int i = 0; i < e->capacity; i++) {
            if (!e->entries[i].isOccupied || e->entries[i].isTombstone) continue;
            dictSet(d, e->entries[i].key, e->entries[i].value);
        }
    }
    return pop();
}

bool mongoWireCommand(DbWire* w, const char* dbName, const char* command,
                      const char* collection, Value filter, Value extra,
                      Value* reply, char* err, size_t errLen) {
    Value cmd = mongoBuildCommand(command, collection ? collection : "test", filter, extra);
    push(cmd);
    bool ok = mongoWireSend(w, dbName ? dbName : "test", cmd, reply, err, errLen);
    pop();
    return ok;
}

// =============================================================================
// Cassandra / ScyllaDB client (CQL native protocol v4)
// =============================================================================
// Supports STARTUP handshake without authentication and text QUERY calls with
// typed RESULT rows. Servers that require authentication reply AUTHENTICATE,
// which this client reports explicitly.

#define CQL_OP_ERROR      0x00
#define CQL_OP_STARTUP    0x01
#define CQL_OP_READY      0x02
#define CQL_OP_AUTHENTICATE 0x03
#define CQL_OP_QUERY      0x07
#define CQL_OP_RESULT     0x08

static void cqlPutU16(char* p, uint16_t v) { p[0] = (char)(v >> 8); p[1] = (char)(v & 0xFF); }
static void cqlPutU32(char* p, uint32_t v) {
    p[0] = (char)(v >> 24); p[1] = (char)((v >> 16) & 0xFF);
    p[2] = (char)((v >> 8) & 0xFF); p[3] = (char)(v & 0xFF);
}
static uint16_t cqlGetU16(const unsigned char* p) { return (uint16_t)(((uint16_t)p[0] << 8) | p[1]); }
static uint32_t cqlGetU32(const unsigned char* p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static bool cqlSendFrame(DbWire* w, unsigned char opcode, const char* body, int bodyLen,
                         char* err, size_t errLen) {
    char header[9];
    header[0] = 0x04;                       /* protocol v4, request */
    header[1] = 0x00;                       /* flags */
    cqlPutU16(header + 2, 1);               /* stream id */
    header[4] = (char)opcode;
    cqlPutU32(header + 5, (uint32_t)bodyLen);
    if (!wireWriteAll(w, header, 9, err, errLen)) return false;
    if (bodyLen > 0 && !wireWriteAll(w, body, (size_t)bodyLen, err, errLen)) return false;
    return true;
}

static bool cqlReadFrame(DbWire* w, unsigned char* opcode, char** body, int* bodyLen,
                         char* err, size_t errLen) {
    unsigned char header[9];
    if (!wireReadExact(w, header, 9, err, errLen)) return false;
    unsigned char version = header[0] & 0x7F;
    if (version != 4) { werr(err, errLen, "cassandra: unexpected protocol version %u", version); return false; }
    *opcode = header[4];
    uint32_t len = cqlGetU32(header + 5);
    if (len > 64u * 1024u * 1024u) { werr(err, errLen, "cassandra: frame too large"); return false; }
    char* buf = (char*)malloc(len + 1);
    if (!buf) { werr(err, errLen, "out of memory"); return false; }
    if (len > 0 && !wireReadExact(w, buf, len, err, errLen)) { free(buf); return false; }
    buf[len] = '\0';
    *body = buf;
    *bodyLen = (int)len;
    return true;
}

static void cqlErrorMessage(const char* body, int len, char* err, size_t errLen) {
    if (len < 6) { werr(err, errLen, "cassandra: server error"); return; }
    int32_t code = (int32_t)cqlGetU32((const unsigned char*)body);
    uint16_t msgLen = cqlGetU16((const unsigned char*)body + 4);
    if (msgLen > len - 6) msgLen = (uint16_t)(len - 6);
    werr(err, errLen, "cassandra: [0x%04X] %.*s", code, (int)msgLen, body + 6);
}

bool cassandraWireConnect(DbWire* w, const char* user, const char* password,
                          char* err, size_t errLen) {
    /* STARTUP body: string map {"CQL_VERSION": "3.0.0"} */
    char body[64];
    int p = 0;
    cqlPutU16(body + p, 1); p += 2;
    cqlPutU16(body + p, 11); p += 2; memcpy(body + p, "CQL_VERSION", 11); p += 11;
    cqlPutU16(body + p, 5); p += 2; memcpy(body + p, "3.0.0", 5); p += 5;
    if (!cqlSendFrame(w, CQL_OP_STARTUP, body, p, err, errLen)) return false;

    unsigned char opcode = 0;
    char* reply = NULL;
    int replyLen = 0;
    if (!cqlReadFrame(w, &opcode, &reply, &replyLen, err, errLen)) return false;
    bool ok = false;
    if (opcode == CQL_OP_READY) {
        ok = true;
    } else if (opcode == CQL_OP_AUTHENTICATE) {
        /* SASL PLAIN token: \0user\0password */
        char token[512];
        int tn = 0;
        token[tn++] = '\0';
        const char* u = user && *user ? user : "cassandra";
        const char* pw = password ? password : "";
        size_t ul = strlen(u), pl = strlen(pw);
        if (ul + pl + 2 < sizeof(token)) {
            memcpy(token + tn, u, ul); tn += (int)ul;
            token[tn++] = '\0';
            memcpy(token + tn, pw, pl); tn += (int)pl;
        }
        char auth[520];
        cqlPutU32(auth, (unsigned int)tn);
        memcpy(auth + 4, token, (size_t)tn);
        if (!cqlSendFrame(w, 0x0F /* AUTH_RESPONSE */, auth, tn + 4, err, errLen)) {
            free(reply);
            return false;
        }
        char* authReply = NULL;
        int authLen = 0;
        unsigned char authOp = 0;
        if (!cqlReadFrame(w, &authOp, &authReply, &authLen, err, errLen)) {
            free(reply);
            return false;
        }
        if (authOp == 0x10 /* AUTH_SUCCESS */) ok = true;
        else if (authOp == CQL_OP_ERROR) cqlErrorMessage(authReply, authLen, err, errLen);
        else werr(err, errLen, "cassandra: unexpected auth reply 0x%02X", authOp);
        free(authReply);
    } else if (opcode == CQL_OP_ERROR) {
        cqlErrorMessage(reply, replyLen, err, errLen);
    } else {
        werr(err, errLen, "cassandra: unexpected handshake reply 0x%02X", opcode);
    }
    free(reply);
    return ok;
}

/* Skip one type option (recursively for collections/tuples). */
static bool cqlSkipOption(const unsigned char* body, int len, int* pos) {
    if (*pos + 2 > len) return false;
    uint16_t id = cqlGetU16(body + *pos);
    *pos += 2;
    if (id == 0x0016 || id == 0x0018) return cqlSkipOption(body, len, pos);
    if (id == 0x0017) return cqlSkipOption(body, len, pos) && cqlSkipOption(body, len, pos);
    if (id == 0x0019 || id == 0x001A) {
        if (*pos + 2 > len) return false;
        uint16_t n = cqlGetU16(body + *pos);
        *pos += 2;
        for (uint16_t i = 0; i < n; i++) if (!cqlSkipOption(body, len, pos)) return false;
    }
    return true;
}

static Value cqlValue(const unsigned char* data, int32_t vlen, uint16_t type) {
    if (!data || vlen < 0) return NONE_VAL;
    switch (type) {
        case 0x0001: case 0x000A: case 0x000D: /* ascii / text / varchar */
            return OBJ_VAL(copyString((const char*)data, vlen));
        case 0x0002: case 0x0005: { /* bigint / counter */
            int64_t v = 0;
            for (int i = 0; i < vlen && i < 8; i++) v = (v << 8) | data[i];
            return INT_VAL(v);
        }
        case 0x0009: case 0x0013: case 0x0014: case 0x000B: case 0x0011: case 0x0012: {
            int64_t v = 0;
            for (int i = 0; i < vlen && i < 8; i++) v = (v << 8) | data[i];
            return INT_VAL(v);
        }
        case 0x0004: return BOOL_VAL(vlen >= 1 && data[0] != 0);
        case 0x0007: case 0x0008: { /* double / float */
            if (vlen == 8) {
                int64_t bits = 0;
                for (int i = 0; i < 8; i++) bits = (bits << 8) | data[i];
                double d;
                memcpy(&d, &bits, 8);
                return FLOAT_VAL(d);
            }
            if (vlen == 4) {
                uint32_t bits = cqlGetU32(data);
                float f;
                memcpy(&f, &bits, 4);
                return FLOAT_VAL((double)f);
            }
            return FLOAT_VAL(0.0);
        }
        case 0x000C: case 0x000F: { /* uuid / timeuuid -> hex */
            static const char* hex = "0123456789abcdef";
            char out[37];
            int n = vlen < 16 ? vlen : 16;
            for (int i = 0; i < n; i++) {
                out[i * 2] = hex[data[i] >> 4];
                out[i * 2 + 1] = hex[data[i] & 0x0F];
            }
            out[n * 2] = '\0';
            return OBJ_VAL(copyString(out, n * 2));
        }
        default:
            return OBJ_VAL(copyString((const char*)data, vlen));
    }
}

bool cassandraWireQuery(DbWire* w, const char* sql, Value* out, char* err, size_t errLen) {
    if (!sql) { werr(err, errLen, "empty query"); return false; }
    size_t qlen = strlen(sql);
    size_t bodyLen = 4 + qlen + 2 + 1;
    char* body = (char*)malloc(bodyLen);
    if (!body) { werr(err, errLen, "out of memory"); return false; }
    int p = 0;
    cqlPutU32(body + p, (uint32_t)qlen); p += 4;
    memcpy(body + p, sql, qlen); p += (int)qlen;
    cqlPutU16(body + p, 0x0001); p += 2;   /* consistency ONE */
    body[p++] = 0;                          /* flags */
    bool sent = cqlSendFrame(w, CQL_OP_QUERY, body, p, err, errLen);
    free(body);
    if (!sent) return false;

    unsigned char opcode = 0;
    char* reply = NULL;
    int replyLen = 0;
    if (!cqlReadFrame(w, &opcode, &reply, &replyLen, err, errLen)) return false;
    if (opcode == CQL_OP_ERROR) {
        cqlErrorMessage(reply, replyLen, err, errLen);
        free(reply);
        return false;
    }
    if (opcode != CQL_OP_RESULT) {
        werr(err, errLen, "cassandra: unexpected reply 0x%02X", opcode);
        free(reply);
        return false;
    }

    const unsigned char* b = (const unsigned char*)reply;
    int pos = 0;
    if (replyLen < 4) { free(reply); werr(err, errLen, "cassandra: truncated result"); return false; }
    int32_t kind = (int32_t)cqlGetU32(b); pos = 4;

    if (kind != 2) { /* void / set_keyspace / schema_change */
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSetByCString(res, "status", OBJ_VAL(copyString("success", 7)));
        dictSetByCString(res, "engine", OBJ_VAL(copyString("Cassandra (wire)", 17)));
        dictSetByCString(res, "command", OBJ_VAL(copyString(kind == 1 ? "VOID" : "SCHEMA_CHANGE", kind == 1 ? 4 : 13)));
        dictSet(res, OBJ_VAL(copyString("rows", 4)), OBJ_VAL(newList()));
        dictSet(res, OBJ_VAL(copyString("columns", 7)), OBJ_VAL(newList()));
        dictSet(res, OBJ_VAL(copyString("row_count", 9)), INT_VAL(0));
        dictSet(res, OBJ_VAL(copyString("affected_rows", 13)), INT_VAL(0));
        free(reply);
        *out = pop();
        return true;
    }

    if (pos + 4 > replyLen) { free(reply); werr(err, errLen, "cassandra: truncated metadata"); return false; }
    int32_t flags = (int32_t)cqlGetU32(b + pos); pos += 4;
    if (pos + 4 > replyLen) { free(reply); werr(err, errLen, "cassandra: truncated metadata"); return false; }
    int32_t colCount = (int32_t)cqlGetU32(b + pos); pos += 4;
    if (colCount < 0 || colCount > 4096) { free(reply); werr(err, errLen, "cassandra: bad column count"); return false; }

    if (flags & 0x0002) { /* paging state */
        if (pos + 4 > replyLen) { free(reply); werr(err, errLen, "cassandra: truncated paging state"); return false; }
        int32_t psLen = (int32_t)cqlGetU32(b + pos); pos += 4;
        if (psLen < 0 || pos + psLen > replyLen) { free(reply); werr(err, errLen, "cassandra: bad paging state"); return false; }
        pos += psLen;
    }

    char** names = (char**)calloc((size_t)colCount, sizeof(char*));
    uint16_t* types = (uint16_t*)calloc((size_t)colCount, sizeof(uint16_t));
    if (!names || !types) { free(names); free(types); free(reply); werr(err, errLen, "out of memory"); return false; }

    bool globalSpec = (flags & 0x0001) != 0;
    bool noMetadata = (flags & 0x0004) != 0;

    if (!noMetadata) {
        if (globalSpec) {
            /* keyspace + table strings */
            for (int i = 0; i < 2; i++) {
                if (pos + 2 > replyLen) break;
                uint16_t sl = cqlGetU16(b + pos); pos += 2 + sl;
            }
        }
        for (int c = 0; c < colCount; c++) {
            if (!globalSpec) {
                for (int i = 0; i < 2; i++) {
                    if (pos + 2 > replyLen) break;
                    uint16_t sl = cqlGetU16(b + pos); pos += 2 + sl;
                }
            }
            if (pos + 2 > replyLen) break;
            uint16_t nameLen = cqlGetU16(b + pos); pos += 2;
            if (pos + nameLen > replyLen) break;
            names[c] = (char*)malloc((size_t)nameLen + 1);
            if (names[c]) { memcpy(names[c], b + pos, nameLen); names[c][nameLen] = '\0'; }
            pos += nameLen;
            int before = pos;
            if (!cqlSkipOption(b, replyLen, &pos)) { pos = before; break; }
            if (before + 2 <= replyLen) types[c] = cqlGetU16(b + before);
        }
    }

    if (pos + 4 > replyLen) {
        for (int c = 0; c < colCount; c++) free(names[c]);
        free(names); free(types); free(reply);
        werr(err, errLen, "cassandra: truncated row count");
        return false;
    }
    int32_t rowCount = (int32_t)cqlGetU32(b + pos); pos += 4;
    if (rowCount < 0) rowCount = 0;

    ObjList* rows = newList();
    push(OBJ_VAL(rows));
    for (int32_t r = 0; r < rowCount; r++) {
        ObjDict* row = newDict();
        push(OBJ_VAL(row));
        for (int c = 0; c < colCount; c++) {
            if (pos + 4 > replyLen) break;
            int32_t vlen = (int32_t)cqlGetU32(b + pos); pos += 4;
            Value v = NONE_VAL;
            if (vlen >= 0 && pos + vlen <= replyLen) {
                v = cqlValue(b + pos, vlen, types[c]);
                pos += vlen;
            }
            if (names[c]) {
                ObjString* key = copyString(names[c], (int)strlen(names[c]));
                push(OBJ_VAL(key));
                push(v);
                dictSet(row, OBJ_VAL(key), v);
                pop();
                pop();
            }
        }
        listAppend(rows, OBJ_VAL(row));
        pop();
    }

    ObjList* columns = newList();
    push(OBJ_VAL(columns));
    for (int c = 0; c < colCount; c++) {
        if (!names[c]) continue;
        ObjString* s = copyString(names[c], (int)strlen(names[c]));
        push(OBJ_VAL(s));
        listAppend(columns, OBJ_VAL(s));
        pop();
    }

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSetByCString(res, "status", OBJ_VAL(copyString("success", 7)));
    dictSetByCString(res, "engine", OBJ_VAL(copyString("Cassandra (wire)", 17)));
    dictSetByCString(res, "command", OBJ_VAL(copyString("SELECT", 6)));
    dictSet(res, OBJ_VAL(copyString("columns", 7)), OBJ_VAL(columns));
    dictSet(res, OBJ_VAL(copyString("rows", 4)), OBJ_VAL(rows));
    dictSet(res, OBJ_VAL(copyString("row_count", 9)), INT_VAL(rowCount));
    dictSet(res, OBJ_VAL(copyString("affected_rows", 13)), INT_VAL(rowCount));
    Value result = pop();
    pop(); /* columns */
    pop(); /* rows */

    for (int c = 0; c < colCount; c++) free(names[c]);
    free(names);
    free(types);
    free(reply);
    *out = result;
    return true;
}

// =============================================================================
// Neo4j Bolt client (v4.4 handshake, PackStream)
// =============================================================================
// HELLO (basic auth) + RUN + PULL. Records are returned as rows of values;
// column names come from the RUN summary ("fields") when the server provides
// them. No TLS and no routing/BOOKMARK support.

typedef struct { char* data; size_t len; size_t cap; } PBuf;

static bool pbInit(PBuf* b, size_t cap) {
    b->data = (char*)malloc(cap);
    if (!b->data) return false;
    b->cap = cap;
    b->len = 0;
    return true;
}

static bool pbEnsure(PBuf* b, size_t need) {
    if (b->len + need <= b->cap) return true;
    size_t cap = b->cap * 2 + need + 64;
    char* next = (char*)realloc(b->data, cap);
    if (!next) return false;
    b->data = next;
    b->cap = cap;
    return true;
}

static void pbRaw(PBuf* b, const void* d, size_t n) {
    if (!pbEnsure(b, n)) return;
    memcpy(b->data + b->len, d, n);
    b->len += n;
}

static void pbByte(PBuf* b, unsigned char v) { pbRaw(b, &v, 1); }

static void pbInt(PBuf* b, int64_t v) {
    if (v >= -16 && v < 128) {
        pbByte(b, (unsigned char)(int8_t)v);
    } else if (v >= -128 && v < 128) {
        pbByte(b, 0xC8); pbByte(b, (unsigned char)(int8_t)v);
    } else if (v >= -32768 && v < 32768) {
        pbByte(b, 0xC9);
        char t[2] = { (char)((v >> 8) & 0xFF), (char)(v & 0xFF) };
        pbRaw(b, t, 2);
    } else if (v >= -2147483648LL && v < 2147483648LL) {
        pbByte(b, 0xCA);
        char t[4] = { (char)((v >> 24) & 0xFF), (char)((v >> 16) & 0xFF), (char)((v >> 8) & 0xFF), (char)(v & 0xFF) };
        pbRaw(b, t, 4);
    } else {
        pbByte(b, 0xCB);
        char t[8];
        for (int i = 0; i < 8; i++) t[i] = (char)((v >> (56 - 8 * i)) & 0xFF);
        pbRaw(b, t, 8);
    }
}

static void pbString(PBuf* b, const char* s) {
    size_t n = strlen(s);
    if (n < 16) pbByte(b, (unsigned char)(0x80 | n));
    else if (n < 256) { pbByte(b, 0xD0); pbByte(b, (unsigned char)n); }
    else if (n < 65536) { pbByte(b, 0xD1); pbByte(b, (unsigned char)(n >> 8)); pbByte(b, (unsigned char)(n & 0xFF)); }
    else {
        pbByte(b, 0xD2);
        char t[4] = { (char)((n >> 24) & 0xFF), (char)((n >> 16) & 0xFF), (char)((n >> 8) & 0xFF), (char)(n & 0xFF) };
        pbRaw(b, t, 4);
    }
    pbRaw(b, s, n);
}

static void pbMapHeader(PBuf* b, size_t count) {
    if (count < 16) pbByte(b, (unsigned char)(0xA0 | count));
    else if (count < 256) { pbByte(b, 0xD8); pbByte(b, (unsigned char)count); }
    else { pbByte(b, 0xD9); pbByte(b, (unsigned char)(count >> 8)); pbByte(b, (unsigned char)(count & 0xFF)); }
}

static void pbListHeader(PBuf* b, size_t count) {
    if (count < 16) pbByte(b, (unsigned char)(0x90 | count));
    else { pbByte(b, 0xD4); pbByte(b, (unsigned char)count); }
}

static void pbStructHeader(PBuf* b, size_t fields) { pbByte(b, (unsigned char)(0xB0 | fields)); }

/* --- chunked message framing ------------------------------------------- */
static bool boltSendMessage(DbWire* w, PBuf* msg, char* err, size_t errLen) {
    char chunk[2];
    chunk[0] = (char)((msg->len >> 8) & 0xFF);
    chunk[1] = (char)(msg->len & 0xFF);
    char end[2] = { 0, 0 };
    return wireWriteAll(w, chunk, 2, err, errLen) &&
           wireWriteAll(w, msg->data, msg->len, err, errLen) &&
           wireWriteAll(w, end, 2, err, errLen);
}

static bool boltReadMessage(DbWire* w, char** out, size_t* outLen, char* err, size_t errLen) {
    PBuf buf;
    if (!pbInit(&buf, 256)) { werr(err, errLen, "out of memory"); return false; }
    for (;;) {
        unsigned char hdr[2];
        if (!wireReadExact(w, hdr, 2, err, errLen)) { free(buf.data); return false; }
        size_t chunkLen = ((size_t)hdr[0] << 8) | hdr[1];
        if (chunkLen == 0) break;
        if (buf.len + chunkLen > 64u * 1024u * 1024u) { free(buf.data); werr(err, errLen, "bolt: message too large"); return false; }
        if (!pbEnsure(&buf, chunkLen)) { free(buf.data); werr(err, errLen, "out of memory"); return false; }
        if (!wireReadExact(w, buf.data + buf.len, chunkLen, err, errLen)) { free(buf.data); return false; }
        buf.len += chunkLen;
    }
    *out = buf.data;
    *outLen = buf.len;
    return true;
}

/* --- PackStream decoding ------------------------------------------------ */
static uint64_t psReadUInt(const unsigned char* p, int n) {
    uint64_t v = 0;
    for (int i = 0; i < n; i++) v = (v << 8) | p[i];
    return v;
}

static Value psDecode(const unsigned char* p, size_t len, size_t* used);

static Value psDecodeMap(const unsigned char* p, size_t len, size_t count, size_t* used) {
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    size_t pos = 0;
    for (size_t i = 0; i < count; i++) {
        size_t kUsed = 0;
        Value key = psDecode(p + pos, len - pos, &kUsed);
        if (kUsed == 0) break;
        pos += kUsed;
        size_t vUsed = 0;
        Value val = psDecode(p + pos, len - pos, &vUsed);
        pos += vUsed;
        if (IS_STRING(key)) {
            push(key);
            push(val);
            dictSet(d, key, val);
            pop();
            pop();
        }
    }
    *used = pos;
    return pop();
}

static Value psDecodeList(const unsigned char* p, size_t len, size_t count, size_t* used) {
    ObjList* list = newList();
    push(OBJ_VAL(list));
    size_t pos = 0;
    for (size_t i = 0; i < count; i++) {
        size_t vUsed = 0;
        Value v = psDecode(p + pos, len - pos, &vUsed);
        if (vUsed == 0) break;
        pos += vUsed;
        push(v);
        listAppend(list, v);
        pop();
    }
    *used = pos;
    return pop();
}

static Value psDecode(const unsigned char* p, size_t len, size_t* used) {
    *used = 0;
    if (len == 0) return NONE_VAL;
    unsigned char marker = p[0];
    if (marker <= 0x7F) { *used = 1; return INT_VAL((int64_t)marker); }
    if (marker >= 0xF0) { *used = 1; return INT_VAL((int64_t)(int8_t)marker); }
    if (marker >= 0x80 && marker <= 0x8F) {
        size_t n = marker & 0x0F;
        if (len < n + 1) { *used = len; return NONE_VAL; }
        *used = n + 1;
        return OBJ_VAL(copyString((const char*)p + 1, (int)n));
    }
    if (marker >= 0x90 && marker <= 0x9F) {
        size_t inner = 0;
        Value v = psDecodeList(p + 1, len - 1, marker & 0x0F, &inner);
        *used = inner + 1;
        return v;
    }
    if (marker >= 0xA0 && marker <= 0xAF) {
        size_t n = marker & 0x0F;
        size_t inner = 0;
        Value v = psDecodeMap(p + 1, len - 1, n, &inner);
        *used = inner + 1;
        return v;
    }
    switch (marker) {
        case 0xC0: *used = 1; return NONE_VAL;
        case 0xC2: *used = 1; return BOOL_VAL(false);
        case 0xC3: *used = 1; return BOOL_VAL(true);
        case 0xC1: {
            if (len < 9) { *used = len; return NONE_VAL; }
            uint64_t bits = psReadUInt(p + 1, 8);
            double d;
            memcpy(&d, &bits, 8);
            *used = 9;
            return FLOAT_VAL(d);
        }
        case 0xC8: if (len < 2) { *used = len; return INT_VAL(0); } *used = 2; return INT_VAL((int64_t)(int8_t)p[1]);
        case 0xC9: if (len < 3) { *used = len; return INT_VAL(0); } *used = 3; return INT_VAL((int64_t)(int16_t)psReadUInt(p + 1, 2));
        case 0xCA: if (len < 5) { *used = len; return INT_VAL(0); } *used = 5; return INT_VAL((int64_t)(int32_t)psReadUInt(p + 1, 4));
        case 0xCB: if (len < 9) { *used = len; return INT_VAL(0); } *used = 9; return INT_VAL((int64_t)psReadUInt(p + 1, 8));
        case 0xD0: {
            if (len < 2) { *used = len; return NONE_VAL; }
            size_t n = p[1];
            if (len < n + 2) { *used = len; return NONE_VAL; }
            *used = n + 2;
            return OBJ_VAL(copyString((const char*)p + 2, (int)n));
        }
        case 0xD1: {
            if (len < 3) { *used = len; return NONE_VAL; }
            size_t n = (size_t)psReadUInt(p + 1, 2);
            if (len < n + 3) { *used = len; return NONE_VAL; }
            *used = n + 3;
            return OBJ_VAL(copyString((const char*)p + 3, (int)n));
        }
        case 0xD2: {
            if (len < 5) { *used = len; return NONE_VAL; }
            size_t n = (size_t)psReadUInt(p + 1, 4);
            if (len < n + 5) { *used = len; return NONE_VAL; }
            *used = n + 5;
            return OBJ_VAL(copyString((const char*)p + 5, (int)n));
        }
        case 0xD4: case 0xD5: {
            int width = (marker == 0xD4) ? 1 : 2;
            if (len < 1u + (size_t)width) { *used = len; return NONE_VAL; }
            size_t n = (size_t)psReadUInt(p + 1, width);
            size_t inner = 0;
            Value v = psDecodeList(p + 1 + width, len - 1 - (size_t)width, n, &inner);
            *used = inner + 1 + (size_t)width;
            return v;
        }
        case 0xD8: case 0xD9: {
            int width = (marker == 0xD8) ? 1 : 2;
            if (len < 1u + (size_t)width) { *used = len; return NONE_VAL; }
            size_t n = (size_t)psReadUInt(p + 1, width);
            size_t inner = 0;
            Value v = psDecodeMap(p + 1 + width, len - 1 - (size_t)width, n, &inner);
            *used = inner + 1 + (size_t)width;
            return v;
        }
        default:
            if (marker >= 0xB0 && marker <= 0xBF) {
                /* struct: signature + fields */
                size_t n = marker & 0x0F;
                if (len < 2) { *used = len; return NONE_VAL; }
                size_t inner = 0;
                Value v = psDecodeList(p + 2, len - 2, n, &inner);
                *used = inner + 2;
                return v;
            }
            *used = 1;
            return NONE_VAL;
    }
}

/* --- connection --------------------------------------------------------- */
bool neo4jWireConnect(DbWire* w, const char* user, const char* password, char* err, size_t errLen) {
    char handshake[20];
    handshake[0] = 0x60; handshake[1] = 0x60; handshake[2] = (char)-80; /* 0xB0 */ handshake[3] = 0x17;
    static const unsigned char versions[4] = { 0x00, 0x00, 0x04, 0x04 };
    for (int i = 0; i < 4; i++) {
        handshake[4 + i * 4 + 0] = 0x00;
        handshake[4 + i * 4 + 1] = 0x00;
        handshake[4 + i * 4 + 2] = (char)versions[2];
        handshake[4 + i * 4 + 3] = (char)versions[3];
    }
    if (!wireWriteAll(w, handshake, 20, err, errLen)) return false;
    unsigned char reply[4];
    if (!wireReadExact(w, reply, 4, err, errLen)) return false;
    if (reply[0] == 0 && reply[1] == 0 && reply[2] == 0 && reply[3] == 0) {
        werr(err, errLen, "neo4j: server rejected all protocol versions");
        return false;
    }

    PBuf msg;
    if (!pbInit(&msg, 256)) { werr(err, errLen, "out of memory"); return false; }
    pbStructHeader(&msg, 1);          /* HELLO */
    pbByte(&msg, 0x01);
    pbMapHeader(&msg, 4);
    pbString(&msg, "user_agent"); pbString(&msg, "rudy-bolt/1.0");
    pbString(&msg, "scheme");     pbString(&msg, "basic");
    pbString(&msg, "principal");  pbString(&msg, user && *user ? user : "neo4j");
    pbString(&msg, "credentials"); pbString(&msg, password ? password : "");
    bool sent = boltSendMessage(w, &msg, err, errLen);
    free(msg.data);
    if (!sent) return false;

    char* replyMsg = NULL;
    size_t replyLen = 0;
    if (!boltReadMessage(w, &replyMsg, &replyLen, err, errLen)) return false;
    bool ok = false;
    if (replyLen >= 1) {
        size_t used = 0;
        Value decoded = psDecode((const unsigned char*)replyMsg + 2, replyLen - 2, &used);
        unsigned char signature = (unsigned char)replyMsg[1];
        if (signature == 0x70) {                    /* SUCCESS */
            ok = true;
        } else if (signature == 0x7F) {             /* FAILURE */
            Value message;
            const char* msgText = "authentication failed";
            if (IS_DICT(decoded) && dictGetByCString(AS_DICT(decoded), "message", &message) && IS_STRING(message)) {
                msgText = objStringChars(AS_STRING(message));
            }
            werr(err, errLen, "neo4j: %s", msgText);
        } else {
            werr(err, errLen, "neo4j: unexpected handshake message 0x%02X", signature);
        }
    }
    free(replyMsg);
    return ok;
}

static bool boltRun(DbWire* w, const char* cypher, char* err, size_t errLen) {
    PBuf msg;
    if (!pbInit(&msg, 512)) { werr(err, errLen, "out of memory"); return false; }
    pbStructHeader(&msg, 3);        /* RUN */
    pbByte(&msg, 0x10);
    pbString(&msg, cypher);
    pbMapHeader(&msg, 0);           /* params */
    pbMapHeader(&msg, 0);           /* extra */
    bool sent = boltSendMessage(w, &msg, err, errLen);
    free(msg.data);
    return sent;
}

static bool boltPull(DbWire* w, char* err, size_t errLen) {
    PBuf msg;
    if (!pbInit(&msg, 32)) { werr(err, errLen, "out of memory"); return false; }
    pbStructHeader(&msg, 1);        /* PULL */
    pbByte(&msg, 0x3F);
    pbMapHeader(&msg, 1);
    pbString(&msg, "n"); pbInt(&msg, -1);
    bool sent = boltSendMessage(w, &msg, err, errLen);
    free(msg.data);
    return sent;
}

bool neo4jWireQuery(DbWire* w, const char* cypher, Value* out, char* err, size_t errLen) {
    if (!cypher) { werr(err, errLen, "empty query"); return false; }
    if (!boltRun(w, cypher, err, errLen)) return false;

    /* RUN summary: SUCCESS {fields: [...]} or FAILURE */
    char* msg = NULL;
    size_t msgLen = 0;
    if (!boltReadMessage(w, &msg, &msgLen, err, errLen)) return false;
    unsigned char sig = (msgLen >= 1) ? (unsigned char)msg[1] : 0;
    size_t used = 0;
    Value summary = (msgLen > 2) ? psDecode((const unsigned char*)msg + 2, msgLen - 2, &used) : NONE_VAL;
    if (sig == 0x7F) {
        Value message;
        const char* text = "query failed";
        if (IS_DICT(summary) && dictGetByCString(AS_DICT(summary), "message", &message) && IS_STRING(message)) {
            text = objStringChars(AS_STRING(message));
        }
        free(msg);
        werr(err, errLen, "neo4j: %s", text);
        return false;
    }
    ObjList* fields = newList();
    push(OBJ_VAL(fields));
    if (IS_DICT(summary)) {
        Value fieldsVal;
        if (dictGetByCString(AS_DICT(summary), "fields", &fieldsVal) && IS_LIST(fieldsVal)) {
            ObjList* src = AS_LIST(fieldsVal);
            for (int i = 0; i < src->items.count; i++) listAppend(fields, src->items.values[i]);
        }
    }
    free(msg);

    if (!boltPull(w, err, errLen)) { pop(); return false; }

    ObjList* rows = newList();
    push(OBJ_VAL(rows));
    for (;;) {
        char* reply = NULL;
        size_t replyLen = 0;
        if (!boltReadMessage(w, &reply, &replyLen, err, errLen)) { pop(); pop(); return false; }
        unsigned char replySig = (replyLen >= 1) ? (unsigned char)reply[1] : 0;
        size_t replyUsed = 0;
        Value decoded = (replyLen > 2) ? psDecode((const unsigned char*)reply + 2, replyLen - 2, &replyUsed) : NONE_VAL;
        bool stop = false;
        if (replySig == 0x71) {                      /* RECORD */
            listAppend(rows, decoded);
        } else if (replySig == 0x70) {               /* SUCCESS */
            stop = true;
        } else if (replySig == 0x7F) {               /* FAILURE */
            Value message;
            const char* text = "pull failed";
            if (IS_DICT(decoded) && dictGetByCString(AS_DICT(decoded), "message", &message) && IS_STRING(message)) {
                text = objStringChars(AS_STRING(message));
            }
            free(reply);
            pop(); pop();
            werr(err, errLen, "neo4j: %s", text);
            return false;
        }
        free(reply);
        if (stop) break;
    }

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSetByCString(res, "status", OBJ_VAL(copyString("success", 7)));
    dictSetByCString(res, "engine", OBJ_VAL(copyString("Neo4j (wire)", 13)));
    dictSetByCString(res, "command", OBJ_VAL(copyString("RUN", 3)));
    dictSet(res, OBJ_VAL(copyString("columns", 7)), OBJ_VAL(fields));
    dictSet(res, OBJ_VAL(copyString("rows", 4)), OBJ_VAL(rows));
    dictSet(res, OBJ_VAL(copyString("record_count", 12)), INT_VAL(rows->items.count));
    Value result = pop();
    pop(); /* rows */
    pop(); /* fields */
    *out = result;
    return true;
}
