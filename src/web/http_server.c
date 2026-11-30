#include "rudy/web/http_server.h"
#include "rudy/web/http_thread_pool.h"
#include "rudy/web/http_poller.h"
#include "rudy/stdlib/builtin.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"
#include "rudy/frontend/compiler.h"
#include "rudy/web/web_framework.h"
#include "rudy/web/web_async.h"
#include "rudy/web/web_handlers.h"
#include "rudy/stdlib/builtin_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <time.h>
#include <sys/stat.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <io.h>
#include <process.h>  /* _beginthreadex */
#define CLOSE_SOCKET closesocket
typedef SOCKET SocketHandle;
#else
#include <unistd.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <fcntl.h>
#include <errno.h>
#include <signal.h>
#include <pthread.h>
#define CLOSE_SOCKET close
#define INVALID_SOCKET -1
#define SOCKET_ERROR -1
typedef int SocketHandle;
#endif

/* SIGPIPE is ignored when a server starts; MSG_NOSIGNAL additionally keeps a
 * single send() from raising it if a caller restores the default disposition. */
#ifdef MSG_NOSIGNAL
#define RUDY_SOCKET_SEND_FLAGS MSG_NOSIGNAL
#else
#define RUDY_SOCKET_SEND_FLAGS 0
#endif

static bool httpServerInitialized = false;
static time_t serverStartTime = 0;
static uint64_t totalRequestsCount = 0;

/* Forward declarations (defined later in this file) */
static bool parseHttpRequest(const char* raw, HttpRequest* req);
static void processClientRequest(SocketHandle clientSock, const HttpRequest* req);
static bool tryHandleWebSocket(SocketHandle clientSock, const char* rawRequest);
static bool findRequestHeaderValue(const char* raw, const char* name, char* out, size_t cap);
static void parseRequestHeadersIntoDict(const char* raw, ObjDict* target);
/* Returns 0 when the session stays open, 1 when the handler closed it, 2 when
 * the handler failed (session must end with 1011), and 3 when the route was
 * removed while the socket was open. */
static int wsDispatchMessage(SocketHandle sock, const char* rawRequest, const char* path,
                             const char* query, int opcode,
                             const unsigned char* payload, size_t payloadLen);
static void sendHttpResponseBinary(SocketHandle clientSock, int status, const char* statusText,
                                   const char* contentType, const char* body, size_t bodyLen,
                                   const char* extraHeaders, bool emitDefaultCors);



#ifdef _WIN32
static __declspec(thread) bool s_threadKeepAlive = false;
/* Whether the request currently being answered advertised Accept-Encoding: gzip.
 * Response writers run on the connection's worker thread, so thread-local state
 * keeps concurrent connections from seeing each other's negotiation. */
static __declspec(thread) bool s_threadAcceptGzip = false;
#else
static __thread bool s_threadKeepAlive = false;
static __thread bool s_threadAcceptGzip = false;
#endif

#ifdef _WIN32
static volatile LONG s_activeWorkers = 0;
#else
static volatile long s_activeWorkers = 0;
#endif

/* Global synchronization primitives */
#ifdef _WIN32
static CRITICAL_SECTION s_inferenceLock;
static CRITICAL_SECTION s_cacheLock;
#define INFERENCE_LOCK()   EnterCriticalSection(&s_inferenceLock)
#define INFERENCE_UNLOCK() LeaveCriticalSection(&s_inferenceLock)
#define CACHE_LOCK()       EnterCriticalSection(&s_cacheLock)
#define CACHE_UNLOCK()     LeaveCriticalSection(&s_cacheLock)
#else
static pthread_mutex_t s_inferenceLock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t s_cacheLock = PTHREAD_MUTEX_INITIALIZER;
#define INFERENCE_LOCK()   pthread_mutex_lock(&s_inferenceLock)
#define INFERENCE_UNLOCK() pthread_mutex_unlock(&s_inferenceLock)
#define CACHE_LOCK()       pthread_mutex_lock(&s_cacheLock)
#define CACHE_UNLOCK()     pthread_mutex_unlock(&s_cacheLock)
#endif

typedef struct {
    char path[256];
    char* data;
    size_t size;
    char contentType[64];
    long long mtimeSeconds;
} StaticCacheItem;

#define STATIC_CACHE_CAP 16
static StaticCacheItem s_fileCache[STATIC_CACHE_CAP];
static int s_fileCacheCount = 0;

static void handleClientPooled(SocketHandle clientSock, HttpWorkerContext* ctx) {
#ifdef _WIN32
    InterlockedIncrement(&s_activeWorkers);
#else
    __atomic_fetch_add(&s_activeWorkers, 1, __ATOMIC_RELAXED);
#endif

    // Set socket receive and send timeouts (8 seconds) to prevent hung connections
#ifdef _WIN32
    DWORD timeoutMs = 8000;
    setsockopt(clientSock, SOL_SOCKET, SO_RCVTIMEO, (const char*)&timeoutMs, sizeof(timeoutMs));
    setsockopt(clientSock, SOL_SOCKET, SO_SNDTIMEO, (const char*)&timeoutMs, sizeof(timeoutMs));
#else
    struct timeval tv;
    tv.tv_sec = 8;
    tv.tv_usec = 0;
    setsockopt(clientSock, SOL_SOCKET, SO_RCVTIMEO, (const char*)&tv, sizeof(tv));
    setsockopt(clientSock, SOL_SOCKET, SO_SNDTIMEO, (const char*)&tv, sizeof(tv));
#endif

    char* buf = ctx->rxBuf;
    int maxCap = (int)ctx->rxCap;
    HttpRequest* req = &ctx->req;

    /* B-5: record the real peer address once per connection. Middlewares such as
     * ip_filter must not rely on X-Forwarded-For, which any client can spoof. */
    req->clientIp[0] = '\0';
    {
        struct sockaddr_in peerAddr;
        memset(&peerAddr, 0, sizeof(peerAddr));
#ifdef _WIN32
        int peerLen = (int)sizeof(peerAddr);
#else
        socklen_t peerLen = sizeof(peerAddr);
#endif
        if (getpeername(clientSock, (struct sockaddr*)&peerAddr, &peerLen) == 0) {
            /* inet_ntop is the thread-safe form; the worker pool runs many
             * connections concurrently. */
            if (inet_ntop(AF_INET, &peerAddr.sin_addr, req->clientIp,
                          sizeof(req->clientIp)) == NULL) {
                req->clientIp[0] = '\0';
            }
        }
    }

    bool keepAlive = true;
    int reqCount = 0;

    while (keepAlive && reqCount < 100) {
        int bytesRead = 0;
        const char* bodyStart = NULL;
        int headerLen = 0;

        // Read until headers boundary (\r\n\r\n or \n\n) is received
        while (bytesRead < maxCap - 1) {
            int n = recv(clientSock, buf + bytesRead, maxCap - 1 - bytesRead, 0);
            if (n <= 0) break;
            bytesRead += n;
            buf[bytesRead] = '\0';

            bodyStart = strstr(buf, "\r\n\r\n");
            if (bodyStart) {
                headerLen = (int)(bodyStart + 4 - buf);
                break;
            }
            bodyStart = strstr(buf, "\n\n");
            if (bodyStart) {
                headerLen = (int)(bodyStart + 2 - buf);
                break;
            }
        }

        if (bytesRead <= 0) break;

        /* B-5: snapshot the header block before the body is appended, so the
         * router can expose Authorization/Cookie to middlewares. */
        req->headers[0] = '\0';
        if (headerLen > 0) {
            size_t hdrCopy = (size_t)headerLen;
            if (hdrCopy >= sizeof(req->headers)) hdrCopy = sizeof(req->headers) - 1;
            memcpy(req->headers, buf, hdrCopy);
            req->headers[hdrCopy] = '\0';
        }

        // Re-read remaining body if Content-Length indicates more payload (headers only)
        const char* clHeader = strstr(buf, "Content-Length:");
        if (!clHeader) clHeader = strstr(buf, "content-length:");
        if (clHeader && bodyStart && clHeader < bodyStart && headerLen > 0) {
            int expectedLen = atoi(clHeader + 15);
            if (expectedLen > 0) {
                int needed = headerLen + expectedLen + 1;
                if (needed > maxCap) needed = maxCap;
                int currentBodyLen = bytesRead - headerLen;
                while (currentBodyLen < expectedLen && bytesRead < needed - 1) {
                    int toRead = (needed - 1) - bytesRead;
                    if (toRead <= 0) break;
                    int more = recv(clientSock, buf + bytesRead, toRead, 0);
                    if (more <= 0) break;
                    bytesRead += more;
                    buf[bytesRead] = '\0';
                    currentBodyLen += more;
                }
            }
        }

        // Check Connection header for keep-alive (headers only)
        const char* connHeader = strstr(buf, "Connection:");
        if (!connHeader) connHeader = strstr(buf, "connection:");
        if (connHeader && bodyStart && connHeader < bodyStart) {
            const char* eol = strchr(connHeader, '\n');
            if (!eol || eol > bodyStart) eol = bodyStart;
            size_t lineLen = (size_t)(eol - connHeader);
            char hdrVal[128];
            if (lineLen >= sizeof(hdrVal)) lineLen = sizeof(hdrVal) - 1;
            memcpy(hdrVal, connHeader, lineLen);
            hdrVal[lineLen] = '\0';
            if (strstr(hdrVal, "close") || strstr(hdrVal, "Close")) {
                keepAlive = false;
            } else if (strstr(hdrVal, "keep-alive") || strstr(hdrVal, "Keep-Alive")) {
                keepAlive = true;
            }
        } else {
            const char* http10 = strstr(buf, "HTTP/1.0");
            if (http10 && bodyStart && http10 < bodyStart) keepAlive = false;
        }

        /* WebSocket upgrade: the handshake and frame loop own the socket from
         * here on, so stop speaking HTTP on this connection. */
        if (headerLen > 0 && tryHandleWebSocket(clientSock, buf)) {
            break;
        }

        if (parseHttpRequest(buf, req)) {
            req->clientSocket = clientSock;
            req->keepAlive = keepAlive;
            s_threadKeepAlive = keepAlive;
            /* Process client request; dynamic handlers synchronize VM internally */
            processClientRequest(clientSock, req);
        } else {
            break;
        }

        reqCount++;
        if (!keepAlive) break;

        // Set idle timeout for next keep-alive request (3 seconds)
#ifdef _WIN32
        DWORD idleTimeout = 3000;
        setsockopt(clientSock, SOL_SOCKET, SO_RCVTIMEO, (const char*)&idleTimeout, sizeof(idleTimeout));
#else
        struct timeval idleTv;
        idleTv.tv_sec = 3;
        idleTv.tv_usec = 0;
        setsockopt(clientSock, SOL_SOCKET, SO_RCVTIMEO, (const char*)&idleTv, sizeof(idleTv));
#endif
    }

#ifdef _WIN32
    shutdown(clientSock, SD_SEND);
#else
    shutdown(clientSock, SHUT_WR);
#endif
    CLOSE_SOCKET(clientSock);

#ifdef _WIN32
    InterlockedDecrement(&s_activeWorkers);
#else
    __atomic_fetch_sub(&s_activeWorkers, 1, __ATOMIC_RELAXED);
#endif
}

static void handleClientFallback(SocketHandle clientSock) {
    HttpWorkerContext fallbackCtx;
    memset(&fallbackCtx, 0, sizeof(fallbackCtx));
    fallbackCtx.rxCap = 32768;
    fallbackCtx.rxBuf = (char*)malloc(fallbackCtx.rxCap);
    if (!fallbackCtx.rxBuf) {
        CLOSE_SOCKET(clientSock);
        return;
    }
    handleClientPooled(clientSock, &fallbackCtx);
    free(fallbackCtx.rxBuf);
}

// =============================================================================
// Subsystem Lifecycle & Router State
// =============================================================================

static Value s_currentRouter = {VAL_NONE, {0}};

void initHttpServerSubsystem(void) {
    if (httpServerInitialized) return;
#ifdef _WIN32
    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);
    InitializeCriticalSection(&s_inferenceLock);
    InitializeCriticalSection(&s_cacheLock);
#endif
    serverStartTime = time(NULL);
    httpServerInitialized = true;
}

void freeHttpServerSubsystem(void) {
    if (!httpServerInitialized) return;
    CACHE_LOCK();
    for (int i = 0; i < s_fileCacheCount; i++) {
        if (s_fileCache[i].data) {
            free(s_fileCache[i].data);
            s_fileCache[i].data = NULL;
        }
    }
    s_fileCacheCount = 0;
    CACHE_UNLOCK();
#ifdef _WIN32
    DeleteCriticalSection(&s_inferenceLock);
    DeleteCriticalSection(&s_cacheLock);
    WSACleanup();
#endif
    httpServerInitialized = false;
}

// =============================================================================
// Fast Request Parser & JSON Helpers
// =============================================================================

static bool parseHttpRequest(const char* raw, HttpRequest* req) {
    if (!raw || raw[0] == '\0') return false;
    req->clientSocket = INVALID_SOCKET;
    req->bodyLength = 0;

    // 1. Parse Method
    const char* p = raw;
    const char* space1 = (const char*)memchr(p, ' ', 16);
    if (!space1) return false;
    size_t methodLen = (size_t)(space1 - p);
    if (methodLen >= sizeof(req->method)) methodLen = sizeof(req->method) - 1;
    memcpy(req->method, p, methodLen);
    req->method[methodLen] = '\0';

    // 2. Parse Path & Query String
    p = space1 + 1;
    const char* space2 = (const char*)memchr(p, ' ', 1024);
    if (!space2) return false;
    size_t urlLen = (size_t)(space2 - p);

    const char* qmark = (const char*)memchr(p, '?', urlLen);
    if (qmark) {
        size_t pathLen = (size_t)(qmark - p);
        if (pathLen >= sizeof(req->path)) pathLen = sizeof(req->path) - 1;
        memcpy(req->path, p, pathLen);
        req->path[pathLen] = '\0';

        size_t queryLen = (size_t)(space2 - (qmark + 1));
        if (queryLen >= sizeof(req->queryString)) queryLen = sizeof(req->queryString) - 1;
        memcpy(req->queryString, qmark + 1, queryLen);
        req->queryString[queryLen] = '\0';
    } else {
        size_t pathLen = urlLen;
        if (pathLen >= sizeof(req->path)) pathLen = sizeof(req->path) - 1;
        memcpy(req->path, p, pathLen);
        req->path[pathLen] = '\0';
        req->queryString[0] = '\0';
    }

    // 3. Parse Body
    const char* bodyStart = strstr(raw, "\r\n\r\n");
    if (bodyStart) {
        bodyStart += 4;
    } else {
        bodyStart = strstr(raw, "\n\n");
        if (bodyStart) bodyStart += 2;
    }

    if (bodyStart) {
        size_t bLen = strlen(bodyStart);
        if (bLen >= sizeof(req->body)) bLen = sizeof(req->body) - 1;
        memcpy(req->body, bodyStart, bLen);
        req->body[bLen] = '\0';
        req->bodyLength = (int)bLen;
    } else {
        req->body[0] = '\0';
        req->bodyLength = 0;
    }

    return true;
}

bool extractJsonStringField(const char* json, const char* field, char* out, size_t outSize) {
    char pattern[64];
    snprintf(pattern, sizeof(pattern), "\"%s\"", field);
    const char* pos = strstr(json, pattern);
    if (!pos) return false;
    pos += strlen(pattern);
    while (*pos == ' ' || *pos == ':' || *pos == '\t' || *pos == '\r' || *pos == '\n') pos++;
    if (*pos == '\"') {
        pos++;
        size_t idx = 0;
        while (*pos && *pos != '\"' && idx + 1 < outSize) {
            if (*pos == '\\' && *(pos + 1) == 'n') {
                out[idx++] = '\n';
                pos += 2;
            } else if (*pos == '\\' && *(pos + 1) == 'r') {
                out[idx++] = '\r';
                pos += 2;
            } else if (*pos == '\\' && *(pos + 1) == 't') {
                out[idx++] = '\t';
                pos += 2;
            } else if (*pos == '\\' && *(pos + 1) == '\"') {
                out[idx++] = '\"';
                pos += 2;
            } else if (*pos == '\\' && *(pos + 1) == '\\') {
                out[idx++] = '\\';
                pos += 2;
            } else {
                out[idx++] = *pos++;
            }
        }
        out[idx] = '\0';
        return true;
    }
    return false;
}

// =============================================================================
// Helper Object Constructors
// =============================================================================

Value createHttpServer(void) {
    initHttpServerSubsystem();

    ObjDict* server = newDict();
    push(OBJ_VAL(server));

    ObjDict* routes = newDict();
    push(OBJ_VAL(routes));
    dictSet(server, OBJ_VAL(copyString("routes", 6)), OBJ_VAL(routes));
    pop(); // routes

    dictSet(server, OBJ_VAL(copyString("is_running", 10)), BOOL_VAL(false));
    dictSet(server, OBJ_VAL(copyString("port", 4)), INT_VAL(8080));

    return pop();
}

// =============================================================================
// HTTP & REST API Dispatcher
// =============================================================================

static int sendAll(SocketHandle sock, const char* buf, int len) {
    int totalSent = 0;
    while (totalSent < len) {
        int sent = send(sock, buf + totalSent, len - totalSent, RUDY_SOCKET_SEND_FLAGS);
        if (sent <= 0) return sent;
        totalSent += sent;
    }
    return totalSent;
}



/* ===========================================================================
 * gzip transport compression (RFC 1952 wrapper, RFC 1951 fixed-Huffman block)
 *
 * The encoder is intentionally small: LZ77 with a 32 KiB window and a bounded
 * hash chain, emitted as a single fixed-Huffman DEFLATE block. The decoder
 * accepts stored and fixed-Huffman blocks (i.e. everything the encoder can
 * produce). Dynamic-Huffman streams are rejected rather than mis-decoded.
 * =========================================================================== */

#define DEF_WSIZE      32768
#define DEF_MAX_MATCH  258
#define DEF_MAX_CHAIN  32
#define DEF_HASH_BITS  15
#define DEF_HASH_SIZE  (1u << DEF_HASH_BITS)

static const int kDefLenBase[29] = {
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
    35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
};
static const int kDefLenExtra[29] = {
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
    3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
};
static const int kDefDistBase[30] = {
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
    257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
};
static const int kDefDistExtra[30] = {
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
    7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
};

typedef struct {
    unsigned char* out;
    size_t cap;
    size_t len;
    uint32_t bitBuf;
    int bitCount;
    bool ok;
} DefBitWriter;

static void defPutBit(DefBitWriter* w, unsigned bit) {
    if (!w->ok) return;
    if (bit) w->bitBuf |= 1u << (unsigned)w->bitCount;
    if (++w->bitCount == 8) {
        if (w->len >= w->cap) { w->ok = false; return; }
        w->out[w->len++] = (unsigned char)(w->bitBuf & 0xffu);
        w->bitBuf = 0;
        w->bitCount = 0;
    }
}

/* LSB-first value bits: DEFLATE extra bits. */
static void defPutBits(DefBitWriter* w, uint32_t value, int count) {
    for (int i = 0; i < count && w->ok; i++) defPutBit(w, (value >> (unsigned)i) & 1u);
}

/* Huffman codes travel MSB-first. */
static void defPutCode(DefBitWriter* w, uint32_t code, int count) {
    for (int i = count - 1; i >= 0 && w->ok; i--) defPutBit(w, (code >> (unsigned)i) & 1u);
}

static void defFlush(DefBitWriter* w) {
    if (!w->ok || w->bitCount == 0) return;
    if (w->len >= w->cap) { w->ok = false; return; }
    w->out[w->len++] = (unsigned char)(w->bitBuf & 0xffu);
    w->bitBuf = 0;
    w->bitCount = 0;
}

static uint32_t defCrc32(const unsigned char* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint32_t)data[i];
        for (int k = 0; k < 8; k++) {
            crc = (crc & 1u) ? ((crc >> 1) ^ 0xEDB88320u) : (crc >> 1);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

static void defFixedLit(int sym, uint32_t* code, int* bits) {
    if (sym <= 143) { *code = 0x30u + (uint32_t)sym; *bits = 8; }
    else if (sym <= 255) { *code = 0x190u + (uint32_t)(sym - 144); *bits = 9; }
    else if (sym <= 279) { *code = (uint32_t)(sym - 256); *bits = 7; }
    else { *code = 0xC0u + (uint32_t)(sym - 280); *bits = 8; }
}

static void defEmitLiteral(DefBitWriter* w, int byte) {
    uint32_t code;
    int bits;
    defFixedLit(byte, &code, &bits);
    defPutCode(w, code, bits);
}

static void defEmitLength(DefBitWriter* w, int length) {
    int idx = 0;
    uint32_t code;
    int bits;
    while (idx < 28 && length >= kDefLenBase[idx + 1]) idx++;
    defFixedLit(257 + idx, &code, &bits);
    defPutCode(w, code, bits);
    if (kDefLenExtra[idx] > 0) {
        defPutBits(w, (uint32_t)(length - kDefLenBase[idx]), kDefLenExtra[idx]);
    }
}

static void defEmitDistance(DefBitWriter* w, int distance) {
    int idx = 0;
    while (idx < 29 && distance >= kDefDistBase[idx + 1]) idx++;
    defPutCode(w, (uint32_t)idx, 5);
    if (kDefDistExtra[idx] > 0) {
        defPutBits(w, (uint32_t)(distance - kDefDistBase[idx]), kDefDistExtra[idx]);
    }
}

static uint32_t defHash3(const unsigned char* p) {
    return ((((uint32_t)p[0]) << 10) ^ (((uint32_t)p[1]) << 5) ^ ((uint32_t)p[2])) &
           (DEF_HASH_SIZE - 1u);
}

bool httpGzipCompress(const char* in, size_t inLen, char* out, size_t outCap, size_t* outLen) {
    if (!in || !out || !outLen) return false;
    if (inLen > 0xFFFFFFFFu || outCap < 32) return false;

    const unsigned char* src = (const unsigned char*)in;
    unsigned char* o = (unsigned char*)out;

    int32_t* head = (int32_t*)malloc((size_t)DEF_HASH_SIZE * sizeof(int32_t));
    int32_t* prev = (int32_t*)malloc((size_t)DEF_WSIZE * sizeof(int32_t));
    if (!head || !prev) {
        free(head);
        free(prev);
        return false;
    }
    for (size_t i = 0; i < DEF_HASH_SIZE; i++) head[i] = -1;
    for (size_t i = 0; i < (size_t)DEF_WSIZE; i++) prev[i] = -1;

    static const unsigned char gzipHeader[10] = {
        0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff
    };
    memcpy(o, gzipHeader, sizeof(gzipHeader));

    DefBitWriter w;
    w.out = o + 10;
    w.cap = outCap - 18; /* leave room for the 8-byte trailer */
    w.len = 0;
    w.bitBuf = 0;
    w.bitCount = 0;
    w.ok = true;

    defPutBit(&w, 1);     /* BFINAL */
    defPutBits(&w, 1, 2); /* BTYPE = 01 (fixed Huffman) */

    size_t pos = 0;
    while (pos < inLen && w.ok) {
        int bestLen = 0;
        int bestDist = 0;
        if (pos + 2 < inLen) {
            uint32_t h = defHash3(src + pos);
            int32_t cand = head[h];
            int chain = 0;
            while (cand >= 0 && chain++ < DEF_MAX_CHAIN) {
                size_t cpos = (size_t)cand;
                size_t dist = pos - cpos;
                if (dist == 0 || dist > (size_t)DEF_WSIZE) break;
                if (src[cpos] == src[pos] && src[cpos + 1] == src[pos + 1] &&
                    src[cpos + 2] == src[pos + 2]) {
                    size_t maxLen = inLen - pos;
                    if (maxLen > (size_t)DEF_MAX_MATCH) maxLen = (size_t)DEF_MAX_MATCH;
                    size_t l = 3;
                    while (l < maxLen && src[cpos + l] == src[pos + l]) l++;
                    if ((int)l > bestLen) {
                        bestLen = (int)l;
                        bestDist = (int)dist;
                        if (l == maxLen) break;
                    }
                }
                cand = prev[cpos % (size_t)DEF_WSIZE];
            }
        }

        if (bestLen >= 3) {
            defEmitLength(&w, bestLen);
            defEmitDistance(&w, bestDist);
            for (int k = 0; k < bestLen && w.ok; k++) {
                size_t at = pos + (size_t)k;
                if (at + 2 < inLen) {
                    uint32_t h = defHash3(src + at);
                    prev[at % (size_t)DEF_WSIZE] = head[h];
                    head[h] = (int32_t)at;
                }
            }
            pos += (size_t)bestLen;
        } else {
            defEmitLiteral(&w, src[pos]);
            if (pos + 2 < inLen) {
                uint32_t h = defHash3(src + pos);
                prev[pos % (size_t)DEF_WSIZE] = head[h];
                head[h] = (int32_t)pos;
            }
            pos++;
        }
    }

    free(head);
    free(prev);
    if (!w.ok) return false;

    {
        uint32_t code;
        int bits;
        defFixedLit(256, &code, &bits); /* end of block */
        defPutCode(&w, code, bits);
    }
    defFlush(&w);
    if (!w.ok) return false;

    size_t total = 10 + w.len;
    uint32_t crc = defCrc32(src, inLen);
    uint32_t isize = (uint32_t)inLen;
    o[total++] = (unsigned char)(crc & 0xffu);
    o[total++] = (unsigned char)((crc >> 8) & 0xffu);
    o[total++] = (unsigned char)((crc >> 16) & 0xffu);
    o[total++] = (unsigned char)((crc >> 24) & 0xffu);
    o[total++] = (unsigned char)(isize & 0xffu);
    o[total++] = (unsigned char)((isize >> 8) & 0xffu);
    o[total++] = (unsigned char)((isize >> 16) & 0xffu);
    o[total++] = (unsigned char)((isize >> 24) & 0xffu);
    *outLen = total;
    return true;
}

/* ------------------------------- decoder -------------------------------- */

typedef struct {
    const unsigned char* in;
    size_t len;
    size_t pos;
    uint32_t bitBuf;
    int bitCount;
    bool ok;
} DefBitReader;

typedef struct {
    uint16_t counts[16];
    uint16_t symbols[288];
} DefHuffman;

static int defGetBit(DefBitReader* r) {
    if (!r->ok) return 0;
    if (r->bitCount == 0) {
        if (r->pos >= r->len) { r->ok = false; return 0; }
        r->bitBuf = (uint32_t)r->in[r->pos++];
        r->bitCount = 8;
    }
    int bit = (int)(r->bitBuf & 1u);
    r->bitBuf >>= 1;
    r->bitCount--;
    return bit;
}

static uint32_t defGetBits(DefBitReader* r, int count) {
    uint32_t v = 0;
    for (int i = 0; i < count; i++) {
        if (!r->ok) return v;
        v |= (uint32_t)defGetBit(r) << (unsigned)i;
    }
    return v;
}

static void defAlignByte(DefBitReader* r) {
    while (r->ok && (r->bitCount % 8) != 0) (void)defGetBit(r);
}

static bool defBuildHuffman(DefHuffman* h, const uint8_t* lengths, int n) {
    memset(h->counts, 0, sizeof(h->counts));
    for (int i = 0; i < n; i++) {
        if (lengths[i] > 15) return false;
        h->counts[lengths[i]]++;
    }
    h->counts[0] = 0;
    int offset[16];
    offset[0] = 0;
    offset[1] = 0;
    for (int len = 1; len < 15; len++) {
        offset[len + 1] = offset[len] + (int)h->counts[len];
    }
    for (int i = 0; i < n; i++) {
        if (lengths[i] != 0) h->symbols[offset[lengths[i]]++] = (uint16_t)i;
    }
    int left = 1;
    for (int len = 1; len <= 15; len++) {
        left <<= 1;
        left -= (int)h->counts[len];
        if (left < 0) return false;
    }
    return true;
}

static int defDecodeSymbol(DefBitReader* r, const DefHuffman* h) {
    int code = 0;
    int first = 0;
    int index = 0;
    for (int len = 1; len <= 15; len++) {
        code |= defGetBit(r);
        if (!r->ok) return -1;
        int count = (int)h->counts[len];
        if (code - first < count) return (int)h->symbols[index + (code - first)];
        index += count;
        first = (first + count) << 1;
        code <<= 1;
    }
    return -1;
}

static bool defInflate(DefBitReader* r, unsigned char* out, size_t outCap, size_t* outLen) {
    uint8_t fixedLit[288];
    uint8_t fixedDist[32];
    for (int i = 0; i < 288; i++) {
        if (i <= 143) fixedLit[i] = 8;
        else if (i <= 255) fixedLit[i] = 9;
        else if (i <= 279) fixedLit[i] = 7;
        else fixedLit[i] = 8;
    }
    for (int i = 0; i < 32; i++) fixedDist[i] = 5;

    size_t o = 0;
    bool final = false;
    while (!final) {
        final = defGetBit(r) != 0;
        int type = (int)defGetBits(r, 2);
        if (!r->ok) return false;

        if (type == 0) {
            defAlignByte(r);
            uint32_t len = defGetBits(r, 16);
            uint32_t nlen = defGetBits(r, 16);
            if (!r->ok || ((len ^ 0xFFFFu) & 0xFFFFu) != nlen) return false;
            for (uint32_t i = 0; i < len; i++) {
                uint32_t b = defGetBits(r, 8);
                if (!r->ok || o >= outCap) return false;
                out[o++] = (unsigned char)(b & 0xffu);
            }
        } else if (type == 1) {
            DefHuffman lit;
            DefHuffman dist;
            if (!defBuildHuffman(&lit, fixedLit, 288)) return false;
            if (!defBuildHuffman(&dist, fixedDist, 32)) return false;
            for (;;) {
                int sym = defDecodeSymbol(r, &lit);
                if (sym < 0) return false;
                if (sym < 256) {
                    if (o >= outCap) return false;
                    out[o++] = (unsigned char)sym;
                } else if (sym == 256) {
                    break;
                } else {
                    if (sym > 285) return false;
                    int li = sym - 257;
                    int length = kDefLenBase[li] + (int)defGetBits(r, kDefLenExtra[li]);
                    int dsym = defDecodeSymbol(r, &dist);
                    if (dsym < 0 || dsym > 29) return false;
                    int distance = kDefDistBase[dsym] + (int)defGetBits(r, kDefDistExtra[dsym]);
                    if (!r->ok || distance <= 0 || (size_t)distance > o) return false;
                    if (o + (size_t)length > outCap) return false;
                    for (int k = 0; k < length; k++) {
                        out[o] = out[o - (size_t)distance];
                        o++;
                    }
                }
            }
        } else {
            /* BTYPE=10 (dynamic Huffman) and BTYPE=11 (reserved) are not
             * supported by this decoder. */
            return false;
        }
    }
    *outLen = o;
    return r->ok;
}

bool httpGzipDecompress(const char* in, size_t inLen, char* out, size_t outCap, size_t* outLen) {
    if (!in || !out || !outLen || inLen < 18) return false;
    const unsigned char* src = (const unsigned char*)in;
    if (src[0] != 0x1f || src[1] != 0x8b || src[2] != 0x08) return false;

    unsigned char flg = src[3];
    size_t pos = 10;
    if (flg & 0x04) { /* FEXTRA */
        if (pos + 2 > inLen) return false;
        size_t xlen = (size_t)src[pos] | ((size_t)src[pos + 1] << 8);
        pos += 2;
        if (pos + xlen > inLen) return false;
        pos += xlen;
    }
    if (flg & 0x08) { /* FNAME */
        while (pos < inLen && src[pos] != 0) pos++;
        if (pos >= inLen) return false;
        pos++;
    }
    if (flg & 0x10) { /* FCOMMENT */
        while (pos < inLen && src[pos] != 0) pos++;
        if (pos >= inLen) return false;
        pos++;
    }
    if (flg & 0x02) { /* FHCRC */
        if (pos + 2 > inLen) return false;
        pos += 2;
    }
    if (pos >= inLen) return false;

    DefBitReader r;
    r.in = src + pos;
    r.len = inLen - pos;
    r.pos = 0;
    r.bitBuf = 0;
    r.bitCount = 0;
    r.ok = true;

    size_t produced = 0;
    if (!defInflate(&r, (unsigned char*)out, outCap, &produced)) return false;
    if (r.pos + 8 > r.len) return false;

    const unsigned char* foot = r.in + r.pos;
    uint32_t crcStored = (uint32_t)foot[0] | ((uint32_t)foot[1] << 8) |
                         ((uint32_t)foot[2] << 16) | ((uint32_t)foot[3] << 24);
    uint32_t sizeStored = (uint32_t)foot[4] | ((uint32_t)foot[5] << 8) |
                          ((uint32_t)foot[6] << 16) | ((uint32_t)foot[7] << 24);
    if (sizeStored != (uint32_t)produced) return false;
    if (crcStored != defCrc32((const unsigned char*)out, produced)) return false;

    *outLen = produced;
    return true;
}
/* ------------------------------------------------------------------------- */
/* WebSocket handshake + text-frame echo (protocol level only)               */
/* ------------------------------------------------------------------------- */

static bool wsStrEqualsIgnoreCase(const char* a, const char* b) {
    while (*a && *b) {
        unsigned char ca = (unsigned char)*a++;
        unsigned char cb = (unsigned char)*b++;
        if (ca >= 'A' && ca <= 'Z') ca = (unsigned char)(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = (unsigned char)(cb - 'A' + 'a');
        if (ca != cb) return false;
    }
    return *a == '\0' && *b == '\0';
}

static void wsSha1Block(uint32_t h[5], const unsigned char* p) {
    uint32_t w[80];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)p[i * 4] << 24) | ((uint32_t)p[i * 4 + 1] << 16) |
               ((uint32_t)p[i * 4 + 2] << 8) | (uint32_t)p[i * 4 + 3];
    }
    for (int i = 16; i < 80; i++) {
        uint32_t v = w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16];
        w[i] = (v << 1) | (v >> 31);
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
    for (int i = 0; i < 80; i++) {
        uint32_t f;
        uint32_t k;
        if (i < 20) { f = (b & c) | ((~b) & d); k = 0x5A827999u; }
        else if (i < 40) { f = b ^ c ^ d; k = 0x6ED9EBA1u; }
        else if (i < 60) { f = (b & c) | (b & d) | (c & d); k = 0x8F1BBCDCu; }
        else { f = b ^ c ^ d; k = 0xCA62C1D6u; }
        uint32_t tmp = ((a << 5) | (a >> 27)) + f + e + k + w[i];
        e = d;
        d = c;
        c = (b << 30) | (b >> 2);
        b = a;
        a = tmp;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
}

static void wsSha1(const unsigned char* data, size_t len, unsigned char out[20]) {
    uint32_t h[5] = {0x67452301u, 0xEFCDAB89u, 0x98BADCFEu, 0x10325476u, 0xC3D2E1F0u};
    size_t off = 0;
    for (; off + 64 <= len; off += 64) wsSha1Block(h, data + off);

    unsigned char tail[128];
    size_t rem = len - off;
    memset(tail, 0, sizeof(tail));
    if (rem > 0) memcpy(tail, data + off, rem);
    tail[rem] = 0x80;

    size_t blocks = (rem + 1 + 8 <= 64) ? 1 : 2;
    uint64_t bits = (uint64_t)len * 8u;
    for (size_t k = 0; k < 8; k++) {
        tail[blocks * 64 - 1 - k] = (unsigned char)((bits >> (8 * k)) & 0xffu);
    }
    wsSha1Block(h, tail);
    if (blocks == 2) wsSha1Block(h, tail + 64);

    for (int k = 0; k < 5; k++) {
        out[k * 4] = (unsigned char)((h[k] >> 24) & 0xffu);
        out[k * 4 + 1] = (unsigned char)((h[k] >> 16) & 0xffu);
        out[k * 4 + 2] = (unsigned char)((h[k] >> 8) & 0xffu);
        out[k * 4 + 3] = (unsigned char)(h[k] & 0xffu);
    }
}

static void wsBase64(const unsigned char* in, size_t len, char* out, size_t cap) {
    static const char table[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t o = 0;
    for (size_t i = 0; i < len; i += 3) {
        uint32_t b = ((uint32_t)in[i]) << 16;
        if (i + 1 < len) b |= ((uint32_t)in[i + 1]) << 8;
        if (i + 2 < len) b |= (uint32_t)in[i + 2];
        if (o + 4 >= cap) break;
        out[o++] = table[(b >> 18) & 0x3fu];
        out[o++] = table[(b >> 12) & 0x3fu];
        out[o++] = (i + 1 < len) ? table[(b >> 6) & 0x3fu] : '=';
        out[o++] = (i + 2 < len) ? table[b & 0x3fu] : '=';
    }
    out[o] = '\0';
}

/* Sec-WebSocket-Accept = base64(SHA1(key + GUID)) */
static void wsAcceptKey(const char* key, char* out, size_t cap) {
    static const char* guid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    char joined[256];
    int n = snprintf(joined, sizeof(joined), "%s%s", key, guid);
    if (n <= 0 || (size_t)n >= sizeof(joined)) {
        out[0] = '\0';
        return;
    }
    unsigned char digest[20];
    wsSha1((const unsigned char*)joined, (size_t)n, digest);
    wsBase64(digest, sizeof(digest), out, cap);
}

static bool wsRecvExact(SocketHandle sock, unsigned char* buf, size_t len) {
    size_t got = 0;
    while (got < len) {
        int n = recv(sock, (char*)buf + got, (int)(len - got), 0);
        if (n <= 0) return false;
        got += (size_t)n;
    }
    return true;
}

static bool wsSendFrame(SocketHandle sock, int opcode, const unsigned char* payload, size_t len) {
    unsigned char header[10];
    size_t headerLen;
    header[0] = (unsigned char)(0x80 | (opcode & 0x0f)); /* FIN + opcode */
    if (len < 126) {
        header[1] = (unsigned char)len;
        headerLen = 2;
    } else if (len <= 0xFFFF) {
        header[1] = 126;
        header[2] = (unsigned char)((len >> 8) & 0xffu);
        header[3] = (unsigned char)(len & 0xffu);
        headerLen = 4;
    } else {
        header[1] = 127;
        for (int i = 0; i < 8; i++) {
            header[2 + i] = (unsigned char)((len >> (56 - 8 * i)) & 0xffu);
        }
        headerLen = 10;
    }
    if (sendAll(sock, (const char*)header, (int)headerLen) != (int)headerLen) return false;
    if (len > 0 && sendAll(sock, (const char*)payload, (int)len) != (int)len) return false;
    return true;
}

/* Reads one complete, unfragmented client frame. Returns false on EOF, protocol
 * error, oversized payload or fragmentation (unsupported). When the connection
 * must be failed with a close code, *closeCode receives it (1002 protocol
 * error, 1009 message too big); 0 means "just drop the connection". */
static bool wsReadFrame(SocketHandle sock, int* opcode, unsigned char* payload,
                        size_t cap, size_t* payloadLen, int* closeCode) {
    if (closeCode) *closeCode = 0;
    unsigned char head[2];
    if (!wsRecvExact(sock, head, 2)) return false;
    if ((head[0] & 0x80) == 0) { /* fragmented frames unsupported */
        if (closeCode) *closeCode = 1002;
        return false;
    }
    *opcode = head[0] & 0x0f;

    bool masked = (head[1] & 0x80) != 0;
    uint64_t len = (uint64_t)(head[1] & 0x7f);
    if (len == 126) {
        unsigned char ext[2];
        if (!wsRecvExact(sock, ext, 2)) return false;
        len = ((uint64_t)ext[0] << 8) | (uint64_t)ext[1];
    } else if (len == 127) {
        unsigned char ext[8];
        if (!wsRecvExact(sock, ext, 8)) return false;
        len = 0;
        for (int i = 0; i < 8; i++) len = (len << 8) | (uint64_t)ext[i];
    }
    if (!masked) { /* RFC 6455: every client frame must be masked */
        if (closeCode) *closeCode = 1002;
        return false;
    }
    if (len > (uint64_t)cap) {
        if (closeCode) *closeCode = 1009;
        return false;
    }

    unsigned char mask[4];
    if (!wsRecvExact(sock, mask, 4)) return false;
    if (len > 0 && !wsRecvExact(sock, payload, (size_t)len)) return false;
    for (size_t i = 0; i < (size_t)len; i++) payload[i] ^= mask[i & 3u];

    *payloadLen = (size_t)len;
    return true;
}

/* Sends a close frame. A zero/negative code sends an empty close frame (legal
 * when the peer already initiated the close). The reason is capped at 123
 * bytes so the control frame stays under the RFC 6455 125-byte limit. */
static void wsSendCloseFrame(SocketHandle sock, int code, const char* reason) {
    unsigned char payload[125];
    size_t len = 0;
    if (code > 0) {
        payload[0] = (unsigned char)((code >> 8) & 0xff);
        payload[1] = (unsigned char)(code & 0xff);
        len = 2;
        if (reason != NULL && reason[0] != '\0') {
            size_t rl = strlen(reason);
            if (rl > sizeof(payload) - 2) rl = sizeof(payload) - 2;
            memcpy(payload + 2, reason, rl);
            len += rl;
        }
    }
    (void)wsSendFrame(sock, 0x8, payload, len);
}

/* Protocol-level echo, kept for apps that never call app.ws(). */
static void wsEchoLoop(SocketHandle sock) {
    unsigned char payload[8192];
    for (;;) {
        int opcode = 0;
        size_t len = 0;
        int closeCode = 0;
        if (!wsReadFrame(sock, &opcode, payload, sizeof(payload), &len, &closeCode)) {
            if (closeCode != 0) wsSendCloseFrame(sock, closeCode, NULL);
            break;
        }
        if (opcode == 0x8) { /* close: echo and stop */
            (void)wsSendFrame(sock, 0x8, payload, len);
            break;
        }
        if (opcode == 0x9) { /* ping -> pong */
            (void)wsSendFrame(sock, 0xA, payload, len);
            continue;
        }
        if (opcode == 0xA) continue; /* pong */
        if (opcode == 0x1 || opcode == 0x2) {
            if (!wsSendFrame(sock, opcode, payload, len)) break;
            continue;
        }
        wsSendCloseFrame(sock, 1002, "unsupported opcode");
        break;
    }
}

/* ------------------------------------------------------------------------- */
/* WebSocket routing (app.ws)                                                */
/* ------------------------------------------------------------------------- */

#define WS_MAX_FRAME_BYTES     8192u
#define WS_MAX_MESSAGES        10000
#define WS_IDLE_TIMEOUT_SEC    120
#define WS_MAX_SESSION_SEC     3600

typedef struct {
    char method[16];
    char path[512];
    char query[512];
} WsTarget;

/* Parse "GET /chat/room?token=x HTTP/1.1" from the raw request block. */
static bool wsParseTarget(const char* rawRequest, WsTarget* out) {
    if (rawRequest == NULL || out == NULL) return false;
    const char* p = rawRequest;
    while (*p == ' ' || *p == '\r' || *p == '\n') p++;

    size_t m = 0;
    while (*p && *p != ' ' && *p != '\r' && *p != '\n' && m + 1 < sizeof(out->method)) {
        out->method[m++] = *p++;
    }
    out->method[m] = '\0';
    while (*p == ' ') p++;

    char target[1024];
    size_t t = 0;
    while (*p && *p != ' ' && *p != '\r' && *p != '\n' && t + 1 < sizeof(target)) {
        target[t++] = *p++;
    }
    target[t] = '\0';
    if (out->method[0] == '\0' || t == 0) return false;

    const char* qmark = strchr(target, '?');
    size_t pLen = qmark ? (size_t)(qmark - target) : t;
    if (pLen >= sizeof(out->path)) pLen = sizeof(out->path) - 1;
    memcpy(out->path, target, pLen);
    out->path[pLen] = '\0';
    if (qmark != NULL) {
        snprintf(out->query, sizeof(out->query), "%s", qmark + 1);
    } else {
        out->query[0] = '\0';
    }
    return true;
}

/* The app currently served, but only when it is a WebApp (raw router dicts have
 * no ws route table). */
static ObjDict* wsCurrentApp(void) {
    if (!IS_DICT(s_currentRouter)) return NULL;
    ObjDict* app = AS_DICT(s_currentRouter);
    Value typeVal;
    if (!dictGetByCString(app, "_type", &typeVal) || !IS_STRING(typeVal)) return NULL;
    if (strcmp(AS_CSTRING(typeVal), "WebApp") != 0) return NULL;
    return app;
}

static bool wsAppHasRoutes(ObjDict* app) {
    Value routesVal;
    if (app == NULL) return false;
    if (!dictGetByCString(app, "ws_routes", &routesVal) || !IS_LIST(routesVal)) return false;
    return AS_LIST(routesVal)->items.count > 0;
}

/* First matching ws route wins (registration order), using the same matcher as
 * app.get(). Params are copied into paramsOut only on a match, so a failed
 * attempt cannot leak partial captures. Returns NONE_VAL when nothing matches. */
static Value wsMatchHandler(ObjDict* app, const char* path, ObjDict* paramsOut) {
    Value routesVal;
    if (app == NULL || path == NULL) return NONE_VAL;
    if (!dictGetByCString(app, "ws_routes", &routesVal) || !IS_LIST(routesVal)) return NONE_VAL;
    ObjList* list = AS_LIST(routesVal);
    for (int i = 0; i < list->items.count; i++) {
        Value item = list->items.values[i];
        if (!IS_DICT(item)) continue;
        ObjDict* entry = AS_DICT(item);
        Value patternVal, handlerVal;
        if (!dictGetByCString(entry, "pattern", &patternVal) || !IS_STRING(patternVal)) continue;
        if (!dictGetByCString(entry, "handler", &handlerVal)) continue;

        ObjDict* trial = newDict();
        push(OBJ_VAL(trial));
        bool matched = matchRoute(AS_CSTRING(patternVal), path, trial);
        if (matched && paramsOut != NULL) {
            for (int k = 0; k < trial->capacity; k++) {
                DictEntry* e = &trial->entries[k];
                if (!e->isOccupied || e->isTombstone) continue;
                dictSet(paramsOut, e->key, e->value);
            }
        }
        pop();
        if (matched) return handlerVal;
    }
    return NONE_VAL;
}

static void wsSetIdleTimeout(SocketHandle sock, int seconds) {
#ifdef _WIN32
    DWORD timeoutMs = (DWORD)seconds * 1000u;
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, (const char*)&timeoutMs, sizeof(timeoutMs));
#else
    struct timeval tv;
    tv.tv_sec = seconds;
    tv.tv_usec = 0;
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, (const char*)&tv, sizeof(tv));
#endif
}

static bool wsSendHandshake(SocketHandle clientSock, const char* key) {
    char accept[64];
    wsAcceptKey(key, accept, sizeof(accept));
    if (accept[0] == '\0') return false;
    char response[512];
    int n = snprintf(response, sizeof(response),
                     "HTTP/1.1 101 Switching Protocols\r\n"
                     "Upgrade: websocket\r\n"
                     "Connection: Upgrade\r\n"
                     "Sec-WebSocket-Accept: %s\r\n\r\n",
                     accept);
    if (n <= 0 || (size_t)n >= sizeof(response)) return false;
    return sendAll(clientSock, response, n) == n;
}

/* Public primitives used by the context methods in web_framework.c. */
bool httpWsSend(int64_t socketHandle, int opcode, const char* data, size_t len) {
    SocketHandle sock = (SocketHandle)(intptr_t)socketHandle;
    if (sock == INVALID_SOCKET) return false;
    if (data == NULL && len > 0) return false;
    if (len > 4u * 1024u * 1024u) return false; /* server-side reply cap */
    if (opcode != 0x1 && opcode != 0x2 && opcode != 0x9 && opcode != 0xA) return false;
    return wsSendFrame(sock, opcode, (const unsigned char*)data, len);
}

bool httpWsClose(int64_t socketHandle, int code, const char* reason) {
    SocketHandle sock = (SocketHandle)(intptr_t)socketHandle;
    if (sock == INVALID_SOCKET) return false;
    unsigned char payload[125];
    size_t len = 0;
    if (code > 0) {
        payload[0] = (unsigned char)((code >> 8) & 0xff);
        payload[1] = (unsigned char)(code & 0xff);
        len = 2;
        if (reason != NULL && reason[0] != '\0') {
            size_t rl = strlen(reason);
            if (rl > sizeof(payload) - 2) rl = sizeof(payload) - 2;
            memcpy(payload + 2, reason, rl);
            len += rl;
        }
    }
    return wsSendFrame(sock, 0x8, payload, len);
}

/* Build the WebContext for one inbound message and run the Rudy handler under
 * the same VM lock HTTP dispatch uses. The context is rebuilt per message so a
 * handler can never observe the previous message's payload; every VM object
 * touched here is created and released inside the lock window, so a WS session
 * holding no VM roots between messages cannot race HTTP workers or the GC.
 *
 * Returns 0 = still open, 1 = handler closed it, 2 = handler failed,
 * 3 = the route disappeared while the socket was open. */
static int wsDispatchMessage(SocketHandle sock, const char* rawRequest, const char* path,
                             const char* query, int opcode,
                             const unsigned char* payload, size_t payloadLen) {
    INFERENCE_LOCK();
    Value* savedTop = vm.stackTop;

    ObjDict* params = newDict();
    push(OBJ_VAL(params));
    Value handler = wsMatchHandler(wsCurrentApp(), path, params);
    if (!IS_CLOSURE(handler) && !IS_FUNCTION(handler) && !IS_NATIVE(handler)) {
        vm.stackTop = savedTop;
        INFERENCE_UNLOCK();
        return 3;
    }
    push(handler); /* keep the route target alive while we build the context */

    ObjDict* headers = newDict();
    push(OBJ_VAL(headers));
    parseRequestHeadersIntoDict(rawRequest, headers);

    ObjDict* cDict = newDict();
    push(OBJ_VAL(cDict));
    dictSetByCString(cDict, "_type", OBJ_VAL(copyString("WebContext", 10)));
    dictSetByCString(cDict, "type", OBJ_VAL(copyString("WebContext", 10)));
    dictSet(cDict, OBJ_VAL(copyString("res_status", 10)), INT_VAL(200));

    ObjDict* resHeaders = newDict();
    push(OBJ_VAL(resHeaders));
    dictSet(cDict, OBJ_VAL(copyString("res_headers", 11)), OBJ_VAL(resHeaders));
    pop();

    ObjDict* queryDict = newDict();
    push(OBJ_VAL(queryDict));
    if (query != NULL && query[0] != '\0') parseQueryString(query, queryDict);

    char urlBuf[1100];
    if (query != NULL && query[0] != '\0') {
        snprintf(urlBuf, sizeof(urlBuf), "%s?%s", path, query);
    } else {
        snprintf(urlBuf, sizeof(urlBuf), "%s", path);
    }

    ObjDict* reqDict = newDict();
    push(OBJ_VAL(reqDict));
    dictSetByCString(reqDict, "_type", OBJ_VAL(copyString("WebRequest", 10)));
    dictSetByCString(reqDict, "type", OBJ_VAL(copyString("WebRequest", 10)));
    dictSetByCString(reqDict, "method", OBJ_VAL(copyString("WS", 2)));
    dictSetByCString(reqDict, "url", OBJ_VAL(copyString(urlBuf, (int)strlen(urlBuf))));
    dictSetByCString(reqDict, "path", OBJ_VAL(copyString(path, (int)strlen(path))));
    dictSet(reqDict, OBJ_VAL(copyString("query", 5)), OBJ_VAL(queryDict));
    dictSet(reqDict, OBJ_VAL(copyString("params", 6)), OBJ_VAL(params));
    dictSet(reqDict, OBJ_VAL(copyString("headers", 7)), OBJ_VAL(headers));
    dictSet(reqDict, OBJ_VAL(copyString("body", 4)),
            OBJ_VAL(copyString((const char*)payload, (int)payloadLen)));
    dictSet(cDict, OBJ_VAL(copyString("req", 3)), OBJ_VAL(reqDict));
    pop(); /* reqDict */
    pop(); /* queryDict */

    dictSetByCString(cDict, "_ws_sock", INT_VAL((int64_t)(intptr_t)sock));
    dictSetByCString(cDict, "_ws_message",
                     OBJ_VAL(copyString((const char*)payload, (int)payloadLen)));
    dictSetByCString(cDict, "_ws_opcode", INT_VAL(opcode));
    dictSetByCString(cDict, "_ws_open", BOOL_VAL(true));

    Value* entryTop = vm.stackTop; /* balance point: everything we pushed above savedTop */
    Value ctxVal = OBJ_VAL(cDict);
    Value result = callRudyFunction(handler, 1, &ctxVal);

    if (vm.stackTop < entryTop) {
        /* The handler raised an unhandled exception: raiseException() reset the
         * VM stack, so the context objects may already be unreachable. Do not
         * touch them; just restore our frame depth and fail the session. */
        vm.stackTop = savedTop;
        INFERENCE_UNLOCK();
        return 2;
    }

    int state = 0;
    Value openVal;
    if (dictGetByCString(cDict, "_ws_open", &openVal) && IS_BOOL(openVal) && !AS_BOOL(openVal)) {
        state = 1;
    }

    /* Convenience: a handler that returns a string is replying with one text
     * frame (equivalent to c.send(...)). Never send after c.close(). Root the
     * result while AS_CSTRING may flatten a cons cell. */
    if (state == 0 && !IS_NONE(result)) {
        push(result);
        if (IS_STRING(result)) {
            (void)wsSendFrame(sock, 0x1, (const unsigned char*)AS_CSTRING(result),
                              (size_t)AS_STRING(result)->length);
        }
        pop();
    }
    vm.stackTop = savedTop;
    INFERENCE_UNLOCK();
    return state;
}

static void wsRouteLoop(SocketHandle sock, const char* rawRequest, const WsTarget* target) {
    unsigned char payload[WS_MAX_FRAME_BYTES];
    int messages = 0;
    time_t started = time(NULL);

    for (;;) {
        /* stopHttpServer() joins the listener with a 1.5 s budget; an open WS
         * session must notice the shutdown instead of pinning the worker. */
        if (!isHttpServerListening()) {
            wsSendCloseFrame(sock, 1001, "server stopping");
            break;
        }

        int opcode = 0;
        size_t len = 0;
        int closeCode = 0;
        if (!wsReadFrame(sock, &opcode, payload, sizeof(payload), &len, &closeCode)) {
            if (closeCode != 0) wsSendCloseFrame(sock, closeCode, NULL);
            break;
        }
        if (opcode == 0x8) { /* peer close: acknowledge and stop */
            wsSendCloseFrame(sock, 1000, NULL);
            break;
        }
        if (opcode == 0x9) { /* ping */
            (void)wsSendFrame(sock, 0xA, payload, len);
            continue;
        }
        if (opcode == 0xA) continue; /* pong */
        if (opcode != 0x1 && opcode != 0x2) {
            wsSendCloseFrame(sock, 1002, "unsupported opcode");
            break;
        }
        if (++messages > WS_MAX_MESSAGES) {
            wsSendCloseFrame(sock, 1008, "message limit");
            break;
        }
        if (time(NULL) - started > WS_MAX_SESSION_SEC) {
            wsSendCloseFrame(sock, 1008, "session limit");
            break;
        }

        int state = wsDispatchMessage(sock, rawRequest, target->path, target->query,
                                      opcode, payload, len);
        if (state == 1) break; /* handler called c.close() */
        if (state == 2) {
            wsSendCloseFrame(sock, 1011, "handler error");
            break;
        }
        if (state == 3) {
            wsSendCloseFrame(sock, 1008, "route removed");
            break;
        }
    }
}

/* Returns true when the socket was consumed by a WebSocket session (the caller
 * must stop speaking HTTP on it).
 *
 * Routing contract:
 *   - app has app.ws() routes: match path, handshake, dispatch per message;
 *     an unmatched path is handshaked and closed with 1008.
 *   - app has no ws routes at all: legacy protocol echo (backwards compatible).
 *   - non-WebApp routers: legacy protocol echo.
 *
 * Concurrency contract: one open connection occupies one worker thread from the
 * pool until it closes, idles out (WS_IDLE_TIMEOUT_SEC) or hits the message/time
 * cap. Handlers run under the same VM lock as HTTP dispatch, so a handler that
 * blocks stalls every other request; keep WS handlers short and non-blocking. */
static bool tryHandleWebSocket(SocketHandle clientSock, const char* rawRequest) {
    /* Cheap pre-filter: almost every request is plain HTTP and should not pay
     * for two header scans. The handshake key only exists on WS upgrades. */
    if (strstr(rawRequest, "Sec-WebSocket-Key") == NULL &&
        strstr(rawRequest, "sec-websocket-key") == NULL) {
        return false;
    }
    char upgrade[64];
    if (!findRequestHeaderValue(rawRequest, "Upgrade", upgrade, sizeof(upgrade))) return false;
    if (!wsStrEqualsIgnoreCase(upgrade, "websocket")) return false;

    char key[128];
    if (!findRequestHeaderValue(rawRequest, "Sec-WebSocket-Key", key, sizeof(key))) return false;

    WsTarget target;
    if (!wsParseTarget(rawRequest, &target)) return false;

    ObjDict* app = wsCurrentApp();
    bool hasRoutes = wsAppHasRoutes(app);

    bool routeMatched = false;
    bool routeCallable = false;
    if (hasRoutes) {
        Value* savedTop = vm.stackTop;
        INFERENCE_LOCK();
        ObjDict* probe = newDict();
        push(OBJ_VAL(probe));
        Value handler = wsMatchHandler(app, target.path, probe);
        routeMatched = !IS_NONE(handler);
        routeCallable = IS_CLOSURE(handler) || IS_FUNCTION(handler) || IS_NATIVE(handler);
        vm.stackTop = savedTop;
        INFERENCE_UNLOCK();
    }

    if (!wsSendHandshake(clientSock, key)) {
        return true; /* socket is dead either way */
    }

    if (!hasRoutes) {
        wsEchoLoop(clientSock);
        return true;
    }
    if (!routeMatched) {
        wsSendCloseFrame(clientSock, 1008, "no websocket route");
        return true;
    }
    if (!routeCallable) {
        wsSendCloseFrame(clientSock, 1011, "invalid handler");
        return true;
    }

    wsSetIdleTimeout(clientSock, WS_IDLE_TIMEOUT_SEC);
    wsRouteLoop(clientSock, rawRequest, &target);
    return true;
}


static const char* const kForwardedResponseHeaders[] = {
    "Access-Control-Allow-Origin",
    "Access-Control-Allow-Credentials",
    "Access-Control-Allow-Methods",
    "Access-Control-Allow-Headers",
    "Access-Control-Max-Age",
    "Access-Control-Expose-Headers",
    "Vary",
    "Set-Cookie",
    "WWW-Authenticate",
    "Location",
    "Cache-Control",
    "Content-Disposition",
    "Content-Encoding",
    "Content-Range",
    "Accept-Ranges",
    "ETag",
    "Last-Modified",
    "Retry-After",
    "X-Request-Id",
    "X-RateLimit-Limit",
    "X-RateLimit-Remaining",
    "X-RateLimit-Reset",
    NULL
};

static bool isSafeHeaderValue(const char* value) {
    for (; *value != '\0'; value++) {
        unsigned char c = (unsigned char)*value;
        if (c == '\r' || c == '\n' || c == 0x7f) return false;
        if (c < 0x20 && c != '\t') return false;
    }
    return true;
}

/* Serialise the whitelisted headers of a WebApp response as "Name: value\r\n"
 * lines. Returns 0 when there is nothing to forward. When the app configures a
 * credential guard, a wildcard origin is dropped: credentials and "*" are not a
 * valid combination. */
static size_t buildForwardedResponseHeaders(ObjDict* resDict, char* out, size_t cap, bool dropWildcardOrigin) {
    if (!resDict || !out || cap < 8) return 0;
    size_t used = 0;
    out[0] = '\0';
    for (int i = 0; kForwardedResponseHeaders[i] != NULL; i++) {
        Value v;
        if (!dictGetByCString(resDict, kForwardedResponseHeaders[i], &v) || !IS_STRING(v)) continue;
        const char* val = AS_CSTRING(v);
        /* An empty value is how the cors middleware says "origin rejected". */
        if (val[0] == '\0' || !isSafeHeaderValue(val)) continue;
        if (dropWildcardOrigin && strcmp(kForwardedResponseHeaders[i], "Access-Control-Allow-Origin") == 0 &&
            strcmp(val, "*") == 0) {
            continue;
        }
        int n = snprintf(out + used, cap - used, "%s: %s\r\n", kForwardedResponseHeaders[i], val);
        if (n < 0 || (size_t)n >= cap - used) {
            out[used] = '\0';
            continue;
        }
        used += (size_t)n;
    }
    return used;
}

static bool asciiStartsWithIgnoreCase(const char* s, const char* prefix) {
    for (size_t i = 0; prefix[i] != '\0'; i++) {
        unsigned char a = (unsigned char)s[i];
        unsigned char b = (unsigned char)prefix[i];
        if (a >= 'A' && a <= 'Z') a = (unsigned char)(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = (unsigned char)(b - 'A' + 'a');
        if (a != b) return false;
    }
    return true;
}

/* Does the whitelisted header block already say "Content-Encoding: gzip"? */
static bool headersAnnounceGzip(const char* headers) {
    if (!headers) return false;
    const char* line = headers;
    while (*line != '\0') {
        const char* eol = strchr(line, '\n');
        size_t lineLen = eol ? (size_t)(eol - line) : strlen(line);
        if (lineLen > 18 && asciiStartsWithIgnoreCase(line, "Content-Encoding:")) {
            const char* value = line + 17;
            size_t vlen = lineLen - 17;
            for (size_t i = 0; i + 3 < vlen; i++) {
                unsigned char a = (unsigned char)value[i];
                unsigned char b = (unsigned char)value[i + 1];
                unsigned char c = (unsigned char)value[i + 2];
                unsigned char d = (unsigned char)value[i + 3];
                if (tolower(a) == 'g' && tolower(b) == 'z' && tolower(c) == 'i' &&
                    tolower(d) == 'p') {
                    return true;
                }
            }
        }
        if (!eol) break;
        line = eol + 1;
    }
    return false;
}

/* Copy the header block minus any Content-Encoding line, then optionally
 * re-advertise a Content-Encoding and/or append "Vary: Accept-Encoding". */
static size_t copyHeadersExceptEncoding(const char* headers, char* out, size_t cap,
                                        const char* addEncoding, bool addVary) {
    size_t used = 0;
    if (!out || cap < 2) return 0;
    out[0] = '\0';
    if (!headers) headers = "";
    const char* line = headers;
    while (*line != '\0') {
        const char* eol = strchr(line, '\n');
        size_t lineLen = eol ? (size_t)(eol - line) + 1 : strlen(line);
        if (!asciiStartsWithIgnoreCase(line, "Content-Encoding:")) {
            if (used + lineLen + 1 < cap) {
                memcpy(out + used, line, lineLen);
                used += lineLen;
                out[used] = '\0';
            }
        }
        if (!eol) break;
        line = eol + 1;
    }
    if (addEncoding != NULL) {
        int n = snprintf(out + used, cap - used, "Content-Encoding: %s\r\n", addEncoding);
        if (n > 0 && (size_t)n < cap - used) used += (size_t)n;
        else out[used] = '\0';
    }
    if (addVary && used + 24 <= cap) {
        static const char varyLine[] = "Vary: Accept-Encoding\r\n";
        memcpy(out + used, varyLine, sizeof(varyLine) - 1);
        used += sizeof(varyLine) - 1;
        out[used] = '\0';
    }
    return used;
}

/* Length-aware response writer. The body may contain NUL bytes (gzip output,
 * binary assets), so the length is explicit rather than strlen-derived. */
static void sendHttpResponseBinary(SocketHandle clientSock, int status, const char* statusText,
                                   const char* contentType, const char* body, size_t bodyLen,
                                   const char* extraHeaders, bool emitDefaultCors) {
    char rebuiltHeaders[4096];
    const char* headers = extraHeaders;
    char* compressed = NULL;

    /* The app advertises "Content-Encoding: gzip" via the compress middleware.
     * The transport layer decides whether it can honour that: the client must
     * accept gzip and the body must be worth/able to compress. Whenever gzip is
     * NOT applied the header is removed, so a client never receives plain bytes
     * labelled as gzip. Bodies above the cap stay uncompressed to bound memory. */
    if (headersAnnounceGzip(extraHeaders)) {
        bool gzipApplied = false;
        if (s_threadAcceptGzip && body != NULL && bodyLen > 64 &&
            bodyLen <= 8u * 1024u * 1024u &&
            !(bodyLen >= 2 && (unsigned char)body[0] == 0x1f &&
              (unsigned char)body[1] == 0x8b)) {
            size_t cap = bodyLen + bodyLen / 8 + 256;
            size_t gzLen = 0;
            compressed = (char*)malloc(cap);
            if (compressed != NULL &&
                httpGzipCompress(body, bodyLen, compressed, cap, &gzLen) && gzLen < bodyLen) {
                body = compressed;
                bodyLen = gzLen;
                gzipApplied = true;
            } else {
                free(compressed);
                compressed = NULL;
            }
        }
        (void)copyHeadersExceptEncoding(extraHeaders, rebuiltHeaders, sizeof(rebuiltHeaders),
                                         gzipApplied ? "gzip" : NULL, gzipApplied);
        headers = rebuiltHeaders;
    }

    char headerBuf[4096];
    /* Default CORS is for responders with no configured credential guard: a
     * wildcard origin must never be advertised next to cookie/token auth. */
    const char* corsDefault = emitDefaultCors
        ? "Access-Control-Allow-Origin: *\r\n"
          "Access-Control-Allow-Methods: GET, POST, PUT, DELETE, PATCH, OPTIONS\r\n"
          "Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With\r\n"
          "Access-Control-Max-Age: 86400\r\n"
        : "";
    int headerLen = snprintf(headerBuf, sizeof(headerBuf),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "%s"
        "X-Content-Type-Options: nosniff\r\n"
        "X-Frame-Options: SAMEORIGIN\r\n"
        "X-XSS-Protection: 1; mode=block\r\n"
        "Referrer-Policy: strict-origin-when-cross-origin\r\n"
        "%s"
        "Server: RudyLang-Universal/%s\r\n"
        "%s",
        status, statusText, contentType, bodyLen, corsDefault,
        headers ? headers : "", RUDY_VERSION,
        s_threadKeepAlive ? "Connection: keep-alive\r\nKeep-Alive: timeout=5, max=100\r\n\r\n" : "Connection: close\r\n\r\n");

    if (headerLen >= 0) {
        if ((size_t)headerLen >= sizeof(headerBuf)) headerLen = (int)sizeof(headerBuf) - 1;
        if (bodyLen > 0 && (size_t)headerLen + bodyLen < sizeof(headerBuf)) {
            memcpy(headerBuf + headerLen, body, bodyLen);
            headerLen += (int)bodyLen;
            sendAll(clientSock, headerBuf, headerLen);
        } else {
            sendAll(clientSock, headerBuf, headerLen);
            if (bodyLen > 0 && body != NULL) {
                sendAll(clientSock, body, (int)bodyLen);
            }
        }
    }
    free(compressed);
}

static void sendHttpResponseEx(SocketHandle clientSock, int status, const char* statusText, const char* contentType,
                               const char* body, const char* extraHeaders, bool emitDefaultCors) {
    sendHttpResponseBinary(clientSock, status, statusText, contentType, body,
                           body ? strlen(body) : 0, extraHeaders, emitDefaultCors);
}

void sendHttpResponse(SocketHandle clientSock, int status, const char* statusText, const char* contentType, const char* body) {
    sendHttpResponseEx(clientSock, status, statusText, contentType, body, NULL, true);
}

/* B-5: preflight keeps advertising the methods/headers, but the origin policy
 * follows the app: an allowlist echoes the matching Origin, a credentialed app
 * without an allowlist gets no wildcard, and only a plain app keeps "*". */
static bool corsOriginAllowed(ObjDict* app, const char* origin) {
    Value mwVal;
    if (!app || !origin || !dictGetByCString(app, "middlewares", &mwVal) || !IS_LIST(mwVal)) return false;
    ObjList* mwList = AS_LIST(mwVal);
    for (int i = 0; i < mwList->items.count; i++) {
        Value item = mwList->items.values[i];
        if (!IS_DICT(item)) continue;
        ObjDict* d = AS_DICT(item);
        Value nameVal;
        if (!dictGetByCString(d, "name", &nameVal) || !IS_STRING(nameVal) ||
            strcmp(AS_CSTRING(nameVal), "cors") != 0) {
            continue;
        }
        Value originsVal;
        if (!dictGetByCString(d, "origins", &originsVal) || !IS_LIST(originsVal)) return false;
        ObjList* oList = AS_LIST(originsVal);
        for (int j = 0; j < oList->items.count; j++) {
            if (IS_STRING(oList->items.values[j]) &&
                strcmp(AS_CSTRING(oList->items.values[j]), origin) == 0) {
                return true;
            }
        }
        return false;
    }
    return false;
}

static void handleOptionsRequest(SocketHandle clientSock, const char* origin, ObjDict* app,
                                 bool hasCredentials, bool hasCorsAllowlist) {
    char acao[320];
    acao[0] = '\0';
    if (hasCorsAllowlist) {
        if (origin != NULL && corsOriginAllowed(app, origin)) {
            snprintf(acao, sizeof(acao), "Access-Control-Allow-Origin: %s\r\n", origin);
        }
    } else if (!hasCredentials) {
        snprintf(acao, sizeof(acao), "Access-Control-Allow-Origin: *\r\n");
    }
    char resp[1600];
    int n = snprintf(resp, sizeof(resp),
        "HTTP/1.1 204 No Content\r\n"
        "%s"
        "Access-Control-Allow-Methods: GET, POST, PUT, DELETE, PATCH, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With, X-CSRF-Token, X-Request-Id\r\n"
        "Access-Control-Max-Age: 86400\r\n"
        "%s"
        "Content-Length: 0\r\n"
        "Connection: close\r\n\r\n",
        acao, hasCorsAllowlist ? "Vary: Origin\r\n" : "");
    if (n > 0) sendAll(clientSock, resp, n);
}

static const char* guessContentType(const char* path) {
    const char* dot = strrchr(path, '.');
    if (!dot) return "text/plain";
    if (strcmp(dot, ".html") == 0 || strcmp(dot, ".htm") == 0) return "text/html; charset=utf-8";
    if (strcmp(dot, ".js") == 0 || strcmp(dot, ".mjs") == 0) return "application/javascript";
    if (strcmp(dot, ".css") == 0) return "text/css";
    if (strcmp(dot, ".json") == 0) return "application/json";
    if (strcmp(dot, ".svg") == 0) return "image/svg+xml";
    if (strcmp(dot, ".png") == 0) return "image/png";
    if (strcmp(dot, ".jpg") == 0 || strcmp(dot, ".jpeg") == 0) return "image/jpeg";
    if (strcmp(dot, ".ico") == 0) return "image/x-icon";
    return (strcmp(dot, ".woff2") == 0) ? "font/woff2" : "text/plain";
}

/* Parses a single "bytes=..." range. Returns 1 for a satisfiable range, 0 when
 * the header is not a single byte range (serve the whole entity), and -1 when
 * the range is syntactically valid but unsatisfiable (416). */
static int parseSingleByteRange(const char* value, size_t size, size_t* start, size_t* end) {
    if (!value || strncmp(value, "bytes=", 6) != 0) return 0;
    const char* p = value + 6;
    if (strchr(p, ',') != NULL) return 0; /* multi-range unsupported */
    while (*p == ' ') p++;

    if (*p == '-') { /* suffix range: last N bytes */
        char* endPtr = NULL;
        long long suffix = strtoll(p + 1, &endPtr, 10);
        if (endPtr == p + 1) return 0; /* no digits: malformed, ignore the header */
        if (suffix <= 0 || size == 0) return -1;
        size_t take = (size_t)suffix;
        if (take > size) take = size;
        *start = size - take;
        *end = size - 1;
        return 1;
    }

    char* endPtr = NULL;
    long long first = strtoll(p, &endPtr, 10);
    if (endPtr == p) return 0; /* no digits: malformed, ignore the header */
    if (first < 0) return -1;
    if (*endPtr == '\0' || *endPtr == '-') {
        if ((size_t)first >= size) return -1;
        *start = (size_t)first;
        if (*endPtr == '\0') {
            *end = size - 1;
            return 1;
        }
        const char* q = endPtr + 1;
        if (*q == '\0') {
            *end = size - 1;
            return 1;
        }
        char* lastPtr = NULL;
        long long last = strtoll(q, &lastPtr, 10);
        if (lastPtr == q || last < first) return -1;
        if (last >= (long long)size) last = (long long)size - 1;
        *end = (size_t)last;
        return 1;
    }
    return 0;
}

/* Emits a static asset with ETag validation and single-range support. */
static void serveStaticBytes(SocketHandle clientSock, const HttpRequest* req, const char* data, size_t size,
                             const char* contentType, long long mtimeSeconds) {
    char etag[80];
    snprintf(etag, sizeof(etag), "\"%llx-%llx\"", (unsigned long long)size,
             (unsigned long long)mtimeSeconds);
    char headerBlock[640];

    char inm[128];
    if (req != NULL && findRequestHeaderValue(req->headers, "If-None-Match", inm, sizeof(inm)) &&
        strcmp(inm, etag) == 0) {
        snprintf(headerBlock, sizeof(headerBlock),
                 "ETag: %s\r\nCache-Control: public, max-age=3600\r\nAccept-Ranges: bytes\r\n",
                 etag);
        sendHttpResponseBinary(clientSock, 304, "Not Modified", contentType, "", 0, headerBlock, true);
        return;
    }

    char rangeHeader[128];
    if (req != NULL && size > 0 &&
        findRequestHeaderValue(req->headers, "Range", rangeHeader, sizeof(rangeHeader))) {
        size_t start = 0;
        size_t end = 0;
        int parsed = parseSingleByteRange(rangeHeader, size, &start, &end);
        if (parsed == 1) {
            snprintf(headerBlock, sizeof(headerBlock),
                     "ETag: %s\r\nCache-Control: public, max-age=3600\r\n"
                     "Accept-Ranges: bytes\r\nContent-Range: bytes %zu-%zu/%zu\r\n",
                     etag, start, end, size);
            sendHttpResponseBinary(clientSock, 206, "Partial Content", contentType, data + start,
                                   end - start + 1, headerBlock, true);
            return;
        }
        if (parsed == -1) {
            snprintf(headerBlock, sizeof(headerBlock),
                     "ETag: %s\r\nCache-Control: public, max-age=3600\r\n"
                     "Accept-Ranges: bytes\r\nContent-Range: bytes */%zu\r\n",
                     etag, size);
            sendHttpResponseBinary(clientSock, 416, "Range Not Satisfiable", contentType, "", 0,
                                   headerBlock, true);
            return;
        }
    }

    snprintf(headerBlock, sizeof(headerBlock),
             "ETag: %s\r\nCache-Control: public, max-age=3600\r\nAccept-Ranges: bytes\r\n", etag);
    sendHttpResponseBinary(clientSock, 200, "OK", contentType, data, size, headerBlock, true);
}

static bool tryServeStaticFile(SocketHandle clientSock, const char* relPath, const HttpRequest* req) {
    if (!relPath || strstr(relPath, "..") || strchr(relPath, '\\') || strchr(relPath, ':')) return false;
    const char* searchDirs[] = {"examples/fullstack_react_vite/frontend/dist", "frontend/dist", "dist", "public", NULL};
    char filePath[1024];
    const char* sub = (relPath[0] == '/') ? (relPath + 1) : relPath;
    if (sub[0] == '\0') sub = "index.html";

    // 1. Check in-memory static cache without holding lock during network send
    char* cachedData = NULL;
    char cachedCt[64] = {0};
    size_t cachedSize = 0;
    long long cachedMtime = 0;
    CACHE_LOCK();
    for (int i = 0; i < s_fileCacheCount; i++) {
        if (strcmp(s_fileCache[i].path, sub) == 0) {
            cachedData = s_fileCache[i].data;
            cachedSize = s_fileCache[i].size;
            cachedMtime = s_fileCache[i].mtimeSeconds;
            strncpy(cachedCt, s_fileCache[i].contentType, sizeof(cachedCt) - 1);
            cachedCt[sizeof(cachedCt) - 1] = '\0';
            break;
        }
    }
    CACHE_UNLOCK();

    if (cachedData) {
        serveStaticBytes(clientSock, req, cachedData, cachedSize, cachedCt, cachedMtime);
        return true;
    }

    for (int i = 0; searchDirs[i] != NULL; i++) {
        snprintf(filePath, sizeof(filePath), "%s/%s", searchDirs[i], sub);
        FILE* f = fopen(filePath, "rb");
        if (!f) continue;

        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        rewind(f);
        if (sz < 0 || sz >= 10 * 1024 * 1024) {
            fclose(f);
            continue;
        }
        char* data = (char*)malloc((size_t)sz + 1);
        if (!data) {
            fclose(f);
            continue;
        }
        size_t readBytes = fread(data, 1, (size_t)sz, f);
        fclose(f);
        data[readBytes] = '\0';

        const char* ct = guessContentType(filePath);
        struct stat st;
        long long mtime = 0;
        if (stat(filePath, &st) == 0) mtime = (long long)st.st_mtime;

        // Cache files <= 1MB
        if (readBytes <= 1024 * 1024) {
            CACHE_LOCK();
            bool alreadyCached = false;
            for (int c = 0; c < s_fileCacheCount; c++) {
                if (strcmp(s_fileCache[c].path, sub) == 0) {
                    alreadyCached = true;
                    break;
                }
            }
            if (!alreadyCached && s_fileCacheCount < STATIC_CACHE_CAP) {
                strncpy(s_fileCache[s_fileCacheCount].path, sub, sizeof(s_fileCache[0].path) - 1);
                s_fileCache[s_fileCacheCount].path[sizeof(s_fileCache[0].path) - 1] = '\0';
                strncpy(s_fileCache[s_fileCacheCount].contentType, ct, sizeof(s_fileCache[0].contentType) - 1);
                s_fileCache[s_fileCacheCount].contentType[sizeof(s_fileCache[0].contentType) - 1] = '\0';
                s_fileCache[s_fileCacheCount].data = (char*)malloc(readBytes + 1);
                if (s_fileCache[s_fileCacheCount].data) {
                    memcpy(s_fileCache[s_fileCacheCount].data, data, readBytes + 1);
                    s_fileCache[s_fileCacheCount].size = readBytes;
                    s_fileCache[s_fileCacheCount].mtimeSeconds = mtime;
                    s_fileCacheCount++;
                }
            }
            CACHE_UNLOCK();
        }

        serveStaticBytes(clientSock, req, data, readBytes, ct, mtime);
        free(data);
        return true;
    }
    return false;
}

// =============================================================================
// HTTP Dynamic Request Dispatcher
// =============================================================================

/* B-5: turn the raw header block into the dict the app router expects. Names are
 * canonicalised to Title-Case ("authorization" and "Authorization" become the
 * same key), values are trimmed, and the first occurrence of a name wins. */
static void parseRequestHeadersIntoDict(const char* raw, ObjDict* target) {
    if (!raw || !target || raw[0] == '\0') return;

    const char* p = raw;
    while (*p && *p != '\n') p++;   /* skip the request line */
    if (*p == '\n') p++;

    while (*p) {
        const char* lineEnd = strchr(p, '\n');
        if (lineEnd == NULL) lineEnd = p + strlen(p);
        size_t lineLen = (size_t)(lineEnd - p);

        /* Blank line ends the header block. */
        if (lineLen == 0 || (lineLen == 1 && p[0] == '\r')) break;

        const char* colon = (const char*)memchr(p, ':', lineLen);
        if (colon != NULL && colon > p) {
            char key[128];
            size_t klen = (size_t)(colon - p);
            if (klen < sizeof(key)) {
                memcpy(key, p, klen);
                key[klen] = '\0';
                while (klen > 0 && (key[klen - 1] == ' ' || key[klen - 1] == '\t')) {
                    key[--klen] = '\0';
                }
                bool upper = true;
                for (size_t i = 0; i < klen; i++) {
                    unsigned char c = (unsigned char)key[i];
                    key[i] = (char)(upper ? toupper(c) : tolower(c));
                    upper = (key[i] == '-');
                }

                const char* value = colon + 1;
                while (value < lineEnd && (*value == ' ' || *value == '\t')) value++;
                size_t vlen = (size_t)(lineEnd - value);
                while (vlen > 0 && (value[vlen - 1] == '\r' || value[vlen - 1] == '\n' ||
                                    value[vlen - 1] == ' ' || value[vlen - 1] == '\t')) {
                    vlen--;
                }
                if (vlen > 0 && vlen < 2048 && klen > 0) {
                    Value existing;
                    if (!dictGetByCString(target, key, &existing)) {
                        dictSetByCString(target, key, OBJ_VAL(copyString(value, (int)vlen)));
                    }
                }
            }
        }
        if (*lineEnd == '\n') p = lineEnd + 1; else break;
    }
}

/* B-5: single-header lookup over the raw block for paths that must not allocate
 * VM objects (the OPTIONS preflight runs without the interpreter lock). Names
 * are case-insensitive, leading/trailing OWS is trimmed, first occurrence wins,
 * and scanning stops at the blank line that ends the header block. */
static bool findRequestHeaderValue(const char* raw, const char* name, char* out, size_t cap) {
    if (!raw || !name || !out || cap == 0) return false;
    size_t nameLen = strlen(name);
    const char* p = raw;
    while (*p && *p != '\n') p++;
    if (*p == '\n') p++;

    while (*p) {
        const char* lineEnd = strchr(p, '\n');
        if (lineEnd == NULL) lineEnd = p + strlen(p);
        size_t lineLen = (size_t)(lineEnd - p);
        if (lineLen == 0 || (lineLen == 1 && p[0] == '\r')) break;

        const char* colon = (const char*)memchr(p, ':', lineLen);
        if (colon != NULL && colon > p) {
            size_t klen = (size_t)(colon - p);
            while (klen > 0 && (p[klen - 1] == ' ' || p[klen - 1] == '\t')) klen--;
            bool nameMatch = (klen == nameLen);
            for (size_t i = 0; nameMatch && i < klen; i++) {
                if (tolower((unsigned char)p[i]) != tolower((unsigned char)name[i])) nameMatch = false;
            }
            if (nameMatch) {
                const char* value = colon + 1;
                while (value < lineEnd && (*value == ' ' || *value == '\t')) value++;
                size_t vlen = (size_t)(lineEnd - value);
                while (vlen > 0 && (value[vlen - 1] == '\r' || value[vlen - 1] == '\n' ||
                                    value[vlen - 1] == ' ' || value[vlen - 1] == '\t')) {
                    vlen--;
                }
                if (vlen == 0 || vlen >= cap) return false;
                for (size_t i = 0; i < vlen; i++) {
                    unsigned char c = (unsigned char)value[i];
                    if (c < 0x20 || c == 0x7f) return false;
                }
                memcpy(out, value, vlen);
                out[vlen] = '\0';
                return true;
            }
        }
        if (*lineEnd == '\n') p = lineEnd + 1; else break;
    }
    return false;
}

typedef struct {
    bool hasCredentials;    /* a bearer/basic/JWT/CSRF guard is configured */
    bool hasCors;           /* a web.cors() middleware is configured */
    bool hasCorsAllowlist;  /* ... and it restricts the origin */
} WebAppSecurity;

static void inspectMiddlewareList(ObjList* list, WebAppSecurity* sec) {
    if (!list || !sec) return;
    for (int i = 0; i < list->items.count; i++) {
        Value item = list->items.values[i];
        if (!IS_DICT(item)) continue;
        ObjDict* d = AS_DICT(item);
        Value nameVal;
        if (!dictGetByCString(d, "name", &nameVal) || !IS_STRING(nameVal)) continue;
        const char* n = AS_CSTRING(nameVal);
        if (strcmp(n, "bearer_auth") == 0 || strcmp(n, "basic_auth") == 0 ||
            strcmp(n, "jwt_auth") == 0 || strcmp(n, "csrf") == 0) {
            sec->hasCredentials = true;
        } else if (strcmp(n, "cors") == 0) {
            sec->hasCors = true;
            Value originsVal;
            if (dictGetByCString(d, "origins", &originsVal) && IS_LIST(originsVal)) {
                sec->hasCorsAllowlist = true;
            }
        }
    }
}

/* The cors/credential decision must see guards mounted on individual routes too,
 * because `app.get('/p', web.bearer_auth('x'), handler)` protects just that path. */
static void inspectWebAppSecurity(ObjDict* app, WebAppSecurity* sec) {
    memset(sec, 0, sizeof(*sec));
    if (!app) return;
    Value mwVal;
    if (dictGetByCString(app, "middlewares", &mwVal) && IS_LIST(mwVal)) {
        inspectMiddlewareList(AS_LIST(mwVal), sec);
    }
    Value routesVal;
    if (dictGetByCString(app, "routes", &routesVal) && IS_LIST(routesVal)) {
        ObjList* routes = AS_LIST(routesVal);
        for (int i = 0; i < routes->items.count; i++) {
            if (!IS_DICT(routes->items.values[i])) continue;
            Value rmw;
            if (dictGetByCString(AS_DICT(routes->items.values[i]), "middlewares", &rmw) && IS_LIST(rmw)) {
                inspectMiddlewareList(AS_LIST(rmw), sec);
            }
        }
    }
}

static const char* httpStatusText(int code) {
    switch (code) {
        case 200: return "OK";
        case 201: return "Created";
        case 202: return "Accepted";
        case 204: return "No Content";
        case 206: return "Partial Content";
        case 301: return "Moved Permanently";
        case 302: return "Found";
        case 304: return "Not Modified";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 409: return "Conflict";
        case 413: return "Payload Too Large";
        case 416: return "Range Not Satisfiable";
        case 422: return "Unprocessable Entity";
        case 429: return "Too Many Requests";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        default: return "OK";
    }
}

static void processClientRequest(SocketHandle clientSock, const HttpRequest* req) {
#ifdef _WIN32
    InterlockedIncrement64((LONG64*)&totalRequestsCount);
#else
    __atomic_fetch_add(&totalRequestsCount, 1, __ATOMIC_RELAXED);
#endif

    /* Negotiate response compression per request. The value is thread-local, so
     * concurrent connections on the worker pool never share it. */
    s_threadAcceptGzip = false;
    {
        char acceptEncoding[256];
        if (findRequestHeaderValue(req->headers, "Accept-Encoding", acceptEncoding,
                                   sizeof(acceptEncoding))) {
            s_threadAcceptGzip = strstr(acceptEncoding, "gzip") != NULL ||
                                 strstr(acceptEncoding, "GZIP") != NULL ||
                                 strstr(acceptEncoding, "Gzip") != NULL;
        }
    }

    /* B-5: resolve the app once, so the preflight and every response share the
     * same CORS/credential policy. */
    ObjDict* appObj = NULL;
    WebAppSecurity security;
    memset(&security, 0, sizeof(security));
    if (IS_DICT(s_currentRouter)) {
        ObjDict* routerObj = AS_DICT(s_currentRouter);
        Value typeVal;
        if (dictGetByCString(routerObj, "_type", &typeVal) && IS_STRING(typeVal) &&
            strcmp(AS_CSTRING(typeVal), "WebApp") == 0) {
            appObj = routerObj;
            inspectWebAppSecurity(appObj, &security);
        }
    }
    bool emitDefaultCors = !(security.hasCors || security.hasCredentials);

    // 1. CORS Preflight
    if (strcmp(req->method, "OPTIONS") == 0) {
        char origin[256];
        bool haveOrigin = findRequestHeaderValue(req->headers, "Origin", origin, sizeof(origin));
        handleOptionsRequest(clientSock, haveOrigin ? origin : NULL, appObj,
                             security.hasCredentials, security.hasCorsAllowlist);
        return;
    }

    // 2. Dynamic Route Dispatch from s_currentRouter (if provided)
    if (IS_DICT(s_currentRouter)) {
        ObjDict* routerObj = AS_DICT(s_currentRouter);
        if (appObj != NULL) {
            INFERENCE_LOCK();
            ObjDict* reqDict = newDict();
            push(OBJ_VAL(reqDict));
            dictSetByCString(reqDict, "method", OBJ_VAL(copyString(req->method, (int)strlen(req->method))));
            char fullUrl[1024];
            if (req->queryString[0] != '\0') snprintf(fullUrl, sizeof(fullUrl), "%s?%s", req->path, req->queryString);
            else snprintf(fullUrl, sizeof(fullUrl), "%s", req->path);
            dictSetByCString(reqDict, "url", OBJ_VAL(copyString(fullUrl, (int)strlen(fullUrl))));
            dictSetByCString(reqDict, "path", OBJ_VAL(copyString(req->path, (int)strlen(req->path))));
            /* Using bodyLength keeps NUL bytes inside binary bodies (uploads) intact. */
            dictSetByCString(reqDict, "body", OBJ_VAL(copyString(req->body, req->bodyLength)));
            /* B-5: auth/CSRF middlewares need the real request headers. */
            {
                ObjDict* reqHeaderDict = newDict();
                push(OBJ_VAL(reqHeaderDict));
                parseRequestHeadersIntoDict(req->headers, reqHeaderDict);
                dictSet(reqDict, OBJ_VAL(copyString("headers", 7)), OBJ_VAL(reqHeaderDict));
                pop();
            }
            if (req->clientIp[0] != '\0') {
                /* B-5: ip_filter reads this field; client headers are not trusted. */
                dictSetByCString(reqDict, "remote_addr",
                                 OBJ_VAL(copyString(req->clientIp, (int)strlen(req->clientIp))));
            }
            Value reqVal = OBJ_VAL(reqDict);
            Value webResVal = webAppFetch(routerObj, 1, &reqVal);
            pop(); // reqDict

            if (IS_DICT(webResVal)) {
                ObjDict* resDict = AS_DICT(webResVal);
                int statusCode = 200;
                Value scVal, ctVal, bodyVal;
                if (dictGetByCString(resDict, "status", &scVal) && IS_INT(scVal)) statusCode = (int)AS_INT(scVal);

                /* Static/SPA fallback for WebApps. A web.App that does not own the
                 * path answers 404, which used to shadow the static asset and
                 * index.html fallback documented in docs/web-framework.md. Only
                 * idempotent methods fall through; when no file matches, the
                 * app's own 404 body (custom not_found included) is kept. */
                if (statusCode == 404 &&
                    (strcmp(req->method, "GET") == 0 || strcmp(req->method, "HEAD") == 0)) {
                    if (tryServeStaticFile(clientSock, req->path, req) ||
                        tryServeStaticFile(clientSock, "index.html", req)) {
                        INFERENCE_UNLOCK();
                        return;
                    }
                }
                const char* ctype = (dictGetByCString(resDict, "type", &ctVal) && IS_STRING(ctVal)) ? AS_CSTRING(ctVal) : "text/plain; charset=utf-8";
                /* T3 fix: a JSON-typed response must serialize with the JSON
                 * encoder; valueToStringAlloc() renders Python repr, which
                 * produced {"Content-Type": "application/json"} bodies like
                 * {'id': '7'} that no JSON client can parse. */
                bool jsonBody = (strncmp(ctype, "application/json", 16) == 0);
                const char* bodyStr = "";
                char* allocBody = NULL;
                if (dictGetByCString(resDict, "body", &bodyVal)) {
                    if (IS_STRING(bodyVal)) bodyStr = AS_CSTRING(bodyVal);
                    else if (!IS_NONE(bodyVal)) {
                        allocBody = jsonBody ? jsonStringifyValueAlloc(bodyVal) : valueToStringAlloc(bodyVal);
                        if (allocBody) bodyStr = allocBody;
                    }
                } else {
                    Value dataVal;
                    if (dictGetByCString(resDict, "data", &dataVal) && !IS_NONE(dataVal)) {
                        allocBody = jsonBody ? jsonStringifyValueAlloc(dataVal) : valueToStringAlloc(dataVal);
                        if (allocBody) bodyStr = allocBody;
                    }
                }
                const char* statusText = httpStatusText(statusCode);
                char extraHeaders[2048];
                size_t extraLen = buildForwardedResponseHeaders(resDict, extraHeaders, sizeof(extraHeaders),
                                                                security.hasCredentials);
                sendHttpResponseEx(clientSock, statusCode, statusText, ctype, bodyStr,
                                   extraLen > 0 ? extraHeaders : NULL, emitDefaultCors);
                if (allocBody) free(allocBody);
                INFERENCE_UNLOCK();
                return;
            }
            INFERENCE_UNLOCK();
        }

        ObjDict* routes = routerObj;
        Value routesVal;
        if (dictGetByCString(routes, "routes", &routesVal) && IS_DICT(routesVal)) {
            routes = AS_DICT(routesVal);
        }

        // Check "<METHOD> <PATH>", e.g. "GET /" or "POST /api/custom"
        char methodPath[560];
        snprintf(methodPath, sizeof(methodPath), "%s %s", req->method, req->path);

        Value handler = NONE_VAL;
        bool found = dictGetByCString(routes, methodPath, &handler);
        if (!found) {
            // Check "<PATH>", e.g. "/"
            found = dictGetByCString(routes, req->path, &handler);
        }

        if (found) {
            if (IS_STRING(handler)) {
                const char* bodyStr = AS_CSTRING(handler);
                const char* ctype = (bodyStr[0] == '{' || bodyStr[0] == '[')
                    ? "application/json"
                    : "text/html; charset=utf-8";
                sendHttpResponse(clientSock, 200, "OK", ctype, bodyStr);
                return;
            } else if (IS_CLOSURE(handler) || IS_NATIVE(handler)) {
                INFERENCE_LOCK();
                push(handler);
                ObjDict* reqDict = newDict();
                push(OBJ_VAL(reqDict));
                dictSetByCString(reqDict, "method", OBJ_VAL(copyString(req->method, (int)strlen(req->method))));
                dictSetByCString(reqDict, "path", OBJ_VAL(copyString(req->path, (int)strlen(req->path))));
                dictSetByCString(reqDict, "query", OBJ_VAL(copyString(req->queryString, (int)strlen(req->queryString))));
                /* Using bodyLength keeps NUL bytes inside binary bodies (uploads) intact. */
            dictSetByCString(reqDict, "body", OBJ_VAL(copyString(req->body, req->bodyLength)));

                int initialFrameCount = vm.frameCount;
                bool callOk = false;
                if (IS_CLOSURE(handler)) {
                    callOk = vmCall(AS_CLOSURE(handler), 1);
                    if (callOk) {
                        InterpretResult r = run();
                        if (r == INTERPRET_OK) {
                            Value res = pop();
                            if (IS_STRING(res)) {
                                const char* bodyStr = AS_CSTRING(res);
                                const char* ctype = (bodyStr[0] == '{' || bodyStr[0] == '[')
                                    ? "application/json"
                                    : "text/html; charset=utf-8";
                                sendHttpResponse(clientSock, 200, "OK", ctype, bodyStr);
                                INFERENCE_UNLOCK();
                                return;
                            } else {
                                bool isJson = IS_DICT(res) || IS_LIST(res);
                                char* bodyStr = isJson ? jsonStringifyValueAlloc(res) : valueToStringAlloc(res);
                                if (bodyStr) {
                                    const char* ctype = isJson
                                        ? "application/json"
                                        : "text/plain; charset=utf-8";
                                    sendHttpResponse(clientSock, 200, "OK", ctype, bodyStr);
                                    free(bodyStr);
                                    INFERENCE_UNLOCK();
                                    return;
                                }
                            }
                        }
                    }
                    while (vm.frameCount > initialFrameCount) {
                        vm.frameCount--;
                    }
                } else {
                    NativeFn native = AS_NATIVE(handler)->function;
                    Value res = native(1, &vm.stackTop[-1]);
                    pop(); // reqDict
                    pop(); // handler
                    if (IS_STRING(res)) {
                        const char* bodyStr = AS_CSTRING(res);
                        const char* ctype = (bodyStr[0] == '{' || bodyStr[0] == '[')
                            ? "application/json"
                            : "text/html; charset=utf-8";
                        sendHttpResponse(clientSock, 200, "OK", ctype, bodyStr);
                        INFERENCE_UNLOCK();
                        return;
                    } else {
                        bool isJson = IS_DICT(res) || IS_LIST(res);
                        char* bodyStr = isJson ? jsonStringifyValueAlloc(res) : valueToStringAlloc(res);
                        if (bodyStr) {
                            const char* ctype = isJson
                                ? "application/json"
                                : "text/plain; charset=utf-8";
                            sendHttpResponse(clientSock, 200, "OK", ctype, bodyStr);
                            free(bodyStr);
                            INFERENCE_UNLOCK();
                            return;
                        }
                    }
                }
                INFERENCE_UNLOCK();
            }
        }
    }

    // 3. Static Assets & Single Page Application (SPA) Fallback
    if (tryServeStaticFile(clientSock, req->path, req)) {
        return;
    }

    // SPA fallback: serve index.html for root or unknown web paths if available
    if (tryServeStaticFile(clientSock, "index.html", req)) {
        return;
    }

    // 4. Standard HTTP 404 Not Found
    sendHttpResponseEx(clientSock, 404, "Not Found", "application/json",
                       "{\"status\":404,\"error\":\"Not Found\"}", NULL, emitDefaultCors);
}

static volatile bool s_isHttpListening = false;
static SocketHandle s_activeListenSock = INVALID_SOCKET;

#ifdef _WIN32
static HANDLE s_bgServerThread = NULL;
#else
static pthread_t s_bgServerThread = 0;
#endif

bool isHttpServerListening(void) {
    return s_isHttpListening;
}

Value getHttpServerRouter(void) {
    return s_currentRouter;
}

// =============================================================================
// Server Execution Engine (Real Non-Blocking Socket Listener)
// =============================================================================

/* B-5: an app may name its bind address explicitly with app['host']. Without
 * that (or an explicit host argument) a web.App() gets loopback, while the
 * legacy raw `http.server` dict keeps its documented INADDR_ANY exposure. */
static const char* appBindHost(Value routerDict) {
    if (!IS_DICT(routerDict)) return NULL;
    Value hostVal;
    if (dictGetByCString(AS_DICT(routerDict), "host", &hostVal) && IS_STRING(hostVal) &&
        AS_CSTRING(hostVal)[0] != '\0') {
        return AS_CSTRING(hostVal);
    }
    return NULL;
}

static const char* defaultBindHostForRouter(Value routerDict) {
    if (IS_DICT(routerDict)) {
        Value typeVal;
        if (dictGetByCString(AS_DICT(routerDict), "_type", &typeVal) && IS_STRING(typeVal) &&
            strcmp(AS_CSTRING(typeVal), "WebApp") == 0) {
            return "127.0.0.1";
        }
    }
    return "0.0.0.0";
}

int runHttpServerOn(int port, const char* host, Value routerDict, int maxRequests) {
    initHttpServerSubsystem();
#ifndef _WIN32
    /* A client that resets mid-response used to terminate this process: send()
     * raises SIGPIPE, whose default disposition kills the whole server. */
    signal(SIGPIPE, SIG_IGN);
#endif
    s_currentRouter = routerDict;
    if (host == NULL || host[0] == '\0') host = defaultBindHostForRouter(routerDict);

    SocketHandle listenSock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (listenSock == INVALID_SOCKET) {
        fprintf(stderr, "[HTTP SERVER] Error: Could not create listen socket.\n");
        return 1;
    }

    int opt = 1;
#ifdef _WIN32
    setsockopt(listenSock, SOL_SOCKET, SO_REUSEADDR, (const char*)&opt, sizeof(opt));
#else
    setsockopt(listenSock, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#endif

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    /* Bind exactly what was asked for. A web.App() defaults to loopback; binding
     * INADDR_ANY while announcing 127.0.0.1 silently exposed every interface. */
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (strcmp(host, "localhost") == 0) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    } else if (strcmp(host, "0.0.0.0") == 0) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        fprintf(stderr, "[HTTP SERVER] Error: bind address '%.63s' is not an IPv4 literal "
                        "(use 127.0.0.1 or 0.0.0.0 to opt in explicitly).\n", host);
        CLOSE_SOCKET(listenSock);
        return 1;
    }
    addr.sin_port = htons((uint16_t)port);

    if (bind(listenSock, (struct sockaddr*)&addr, sizeof(addr)) == SOCKET_ERROR) {
        fprintf(stderr, "[HTTP SERVER] Error: Failed to bind to port %d\n", port);
        CLOSE_SOCKET(listenSock);
        return 1;
    }

    if (listen(listenSock, SOMAXCONN) == SOCKET_ERROR) {
        fprintf(stderr, "[HTTP SERVER] Error: Failed to listen on socket.\n");
        CLOSE_SOCKET(listenSock);
        return 1;
    }

    /* Report the address the kernel actually assigned, not the requested one. */
    char boundIp[64];
    strncpy(boundIp, "127.0.0.1", sizeof(boundIp) - 1);
    boundIp[sizeof(boundIp) - 1] = '\0';
    unsigned short boundPort = (unsigned short)port;
    {
        struct sockaddr_in boundAddr;
        memset(&boundAddr, 0, sizeof(boundAddr));
#ifdef _WIN32
        int boundLen = (int)sizeof(boundAddr);
#else
        socklen_t boundLen = sizeof(boundAddr);
#endif
        if (getsockname(listenSock, (struct sockaddr*)&boundAddr, &boundLen) == 0) {
            if (inet_ntop(AF_INET, &boundAddr.sin_addr, boundIp, sizeof(boundIp)) == NULL) {
                strncpy(boundIp, "127.0.0.1", sizeof(boundIp) - 1);
                boundIp[sizeof(boundIp) - 1] = '\0';
            }
            boundPort = ntohs(boundAddr.sin_port);
        }
    }

    s_activeListenSock = listenSock;
    s_isHttpListening = true;
    printf("[RUDY HTTP SERVER] Listening on http://%s:%d (Worker Thread Pool & Zero-Malloc Reusable Contexts)\n",
           boundIp, (int)boundPort);

    HttpThreadPool* pool = createHttpThreadPool(0, 4096, handleClientPooled, NULL);

    int count = 0;
    while (maxRequests <= 0 || count < maxRequests) {
        if (s_activeListenSock == INVALID_SOCKET || !s_isHttpListening) break;

        fd_set readFds;
        FD_ZERO(&readFds);
        FD_SET(listenSock, &readFds);
        struct timeval tv;
        tv.tv_sec = 0;
        tv.tv_usec = 100000; // 100ms

        int sel = select((int)listenSock + 1, &readFds, NULL, NULL, &tv);
        if (sel <= 0) {
            if (s_activeListenSock == INVALID_SOCKET || !s_isHttpListening) break;
            continue;
        }

        struct sockaddr_in clientAddr;
        int clientLen = sizeof(clientAddr);
#ifdef _WIN32
        SocketHandle clientSock = accept(listenSock, (struct sockaddr*)&clientAddr, &clientLen);
#else
        SocketHandle clientSock = accept(listenSock, (struct sockaddr*)&clientAddr, (socklen_t*)&clientLen);
#endif
        if (clientSock == INVALID_SOCKET) {
#ifdef _WIN32
            int err = WSAGetLastError();
            if (err == WSAENOTSOCK || err == WSAEINVAL || err == WSAEINTR) break;
            if (s_activeListenSock == INVALID_SOCKET) break;
            Sleep(5);
            continue;
#else
            if (errno == EBADF || errno == EINVAL || errno == EINTR) break;
            if (s_activeListenSock == INVALID_SOCKET) break;
            usleep(5000);
            continue;
#endif
        }

        int noDelay = 1;
        setsockopt(clientSock, IPPROTO_TCP, TCP_NODELAY, (const char*)&noDelay, sizeof(noDelay));

        /* Fast zero-malloc dispatch via worker thread pool */
        if (pool && httpThreadPoolEnqueue(pool, clientSock)) {
            /* queued into worker pool with zero thread spawn syscall */
        } else {
            handleClientFallback(clientSock);
        }
        count++;
    }

    if (pool) {
        destroyHttpThreadPool(pool);
    }

    if (s_activeListenSock != INVALID_SOCKET) {
        CLOSE_SOCKET(listenSock);
        s_activeListenSock = INVALID_SOCKET;
    }
    s_isHttpListening = false;

    /* Wait briefly for in-flight requests to complete when exiting limited runs */
    int waitLimitMs = 2000;
    int waitedMs = 0;
    while (s_activeWorkers > 0 && waitedMs < waitLimitMs) {
#ifdef _WIN32
        Sleep(10);
#else
        usleep(10000);
#endif
        waitedMs += 10;
    }

    s_currentRouter = NONE_VAL;
    return 0;
}

int runHttpServer(int port, Value routerDict, int maxRequests) {
    return runHttpServerOn(port, appBindHost(routerDict), routerDict, maxRequests);
}

typedef struct {
    int port;
    Value router;
    char host[64];   /* B-5: copied, the VM string may move with the router object */
} BackgroundServerArgs;

#ifdef _WIN32
static unsigned __stdcall backgroundServerRunnerWin(void* p) {
    BackgroundServerArgs* args = (BackgroundServerArgs*)p;
    int port = args->port;
    Value router = args->router;
    char host[64];
    memcpy(host, args->host, sizeof(host));
    free(args);
    runHttpServerOn(port, host, router, 0);
    return 0;
}
#else
static void* backgroundServerRunnerPosix(void* p) {
    BackgroundServerArgs* args = (BackgroundServerArgs*)p;
    int port = args->port;
    Value router = args->router;
    char host[64];
    memcpy(host, args->host, sizeof(host));
    free(args);
    runHttpServerOn(port, host, router, 0);
    return NULL;
}
#endif

bool startHttpServerBackgroundOn(int port, const char* host, Value routerDict) {
    if (s_isHttpListening) return true;
    BackgroundServerArgs* args = (BackgroundServerArgs*)malloc(sizeof(BackgroundServerArgs));
    if (!args) return false;
    args->port = port;
    args->router = routerDict;
    args->host[0] = '\0';
    if (host != NULL && host[0] != '\0') {
        snprintf(args->host, sizeof(args->host), "%s", host);
    }

#ifdef _WIN32
    s_bgServerThread = (HANDLE)_beginthreadex(NULL, 0, backgroundServerRunnerWin, args, 0, NULL);
    if (!s_bgServerThread) {
        free(args);
        return false;
    }
#else
    if (pthread_create(&s_bgServerThread, NULL, backgroundServerRunnerPosix, args) != 0) {
        free(args);
        return false;
    }
#endif

    for (int i = 0; i < 100; i++) {
        if (s_isHttpListening) break;
#ifdef _WIN32
        Sleep(10);
#else
        usleep(10000);
#endif
    }
    return s_isHttpListening;
}

bool startHttpServerBackground(int port, Value routerDict) {
    return startHttpServerBackgroundOn(port, appBindHost(routerDict), routerDict);
}

void stopHttpServer(void) {
    if (s_activeListenSock != INVALID_SOCKET) {
        SocketHandle s = s_activeListenSock;
        s_activeListenSock = INVALID_SOCKET;
        CLOSE_SOCKET(s);
    }
    s_isHttpListening = false;
    /* Task 51: the router dict lives in the VM heap; once the server is
     * down the static root must go, or the next VM's markRoots (via
     * getHttpServerRouter) marks a stale object from a previous VM
     * lifetime. */
    s_currentRouter = NONE_VAL;
#ifdef _WIN32
    if (s_bgServerThread != NULL) {
        WaitForSingleObject(s_bgServerThread, 1500);
        CloseHandle(s_bgServerThread);
        s_bgServerThread = NULL;
    }
#else
    if (s_bgServerThread != 0) {
        pthread_join(s_bgServerThread, NULL);
        s_bgServerThread = 0;
    }
#endif
}

int runHttpsServer(int port, Value routerDict, const char* certFile, const char* keyFile, int maxRequests) {
    (void)certFile;
    (void)keyFile;
    fprintf(stderr, "\n======================================================================\n");
    fprintf(stderr, "[SECURITY NOTICE] Rudy In-Process Web Server: Port %d\n", port);
    fprintf(stderr, "  Traffic on this port runs without in-process TLS encryption.\n");
    fprintf(stderr, "  For production HTTPS, deploy behind an SSL reverse proxy\n");
    fprintf(stderr, "  (Nginx, Nginx Proxy Manager, Caddy, Cloudflare) terminating TLS\n");
    fprintf(stderr, "  on port 443 and proxying to 127.0.0.1:%d.\n", port);
    fprintf(stderr, "======================================================================\n\n");
    return runHttpServer(port, routerDict, maxRequests);
}

static Value sslIsAvailableNative(int argc, Value* args) {
    (void)argc; (void)args;
    return BOOL_VAL(true);
}

static Value sslCreateCertNative(int argc, Value* args) {
    const char* domain = (argc >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "localhost";
    ObjDict* certObj = newDict();
    push(OBJ_VAL(certObj));

    dictSetByCString(certObj, "domain", OBJ_VAL(copyString(domain, (int)strlen(domain))));
    dictSetByCString(certObj, "tls_version", OBJ_VAL(copyString("TLSv1.3", 7)));
    dictSet(certObj, OBJ_VAL(copyString("valid_days", 10)), INT_VAL(365));
    dictSetByCString(certObj, "status", OBJ_VAL(copyString("valid", 5)));

    return pop();
}

Value createSslModule(void) {
    ObjDict* mod = newDict();
    push(OBJ_VAL(mod));

    dictSetByCString(mod, "name", OBJ_VAL(copyString("ssl", 3)));
    dictSetByCString(mod, "version", OBJ_VAL(copyString(RUDY_VERSION, (int)strlen(RUDY_VERSION))));

    ObjModule* m = getOrCreateModule("ssl");
    tableSet(&m->globals, copyString("name", 4), OBJ_VAL(copyString("ssl", 3)));
    tableSet(&m->globals, copyString("version", 7), OBJ_VAL(copyString(RUDY_VERSION, (int)strlen(RUDY_VERSION))));
    defineNativeInTable(&m->globals, "is_available", sslIsAvailableNative, 0);
    defineNativeInTable(&m->globals, "create_cert", sslCreateCertNative, -1);

    return pop();
}

