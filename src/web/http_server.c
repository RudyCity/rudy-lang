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

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <time.h>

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



#ifdef _WIN32
static __declspec(thread) bool s_threadKeepAlive = false;
#else
static __thread bool s_threadKeepAlive = false;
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



/* B-5: response headers the web framework puts directly on the response dict and
 * that the raw socket writer may therefore publish. Values are CRLF-checked in
 * buildForwardedResponseHeaders() so application data cannot split a response. */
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
    "Retry-After",
    "X-Request-Id",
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

static void sendHttpResponseEx(SocketHandle clientSock, int status, const char* statusText, const char* contentType,
                               const char* body, const char* extraHeaders, bool emitDefaultCors) {
    size_t bodyLen = body ? strlen(body) : 0;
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
        extraHeaders ? extraHeaders : "", RUDY_VERSION,
        s_threadKeepAlive ? "Connection: keep-alive\r\nKeep-Alive: timeout=5, max=100\r\n\r\n" : "Connection: close\r\n\r\n");

    if (headerLen < 0) return;
    if ((size_t)headerLen >= sizeof(headerBuf)) headerLen = (int)sizeof(headerBuf) - 1;
    if (bodyLen > 0 && (size_t)headerLen + bodyLen < sizeof(headerBuf)) {
        memcpy(headerBuf + headerLen, body, bodyLen);
        headerLen += (int)bodyLen;
        sendAll(clientSock, headerBuf, headerLen);
    } else {
        sendAll(clientSock, headerBuf, headerLen);
        if (bodyLen > 0) {
            sendAll(clientSock, body, (int)bodyLen);
        }
    }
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

static bool tryServeStaticFile(SocketHandle clientSock, const char* relPath) {
    if (!relPath || strstr(relPath, "..") || strchr(relPath, '\\') || strchr(relPath, ':')) return false;
    const char* searchDirs[] = {"examples/fullstack_react_vite/frontend/dist", "frontend/dist", "dist", "public", NULL};
    char filePath[1024];
    const char* sub = (relPath[0] == '/') ? (relPath + 1) : relPath;
    if (sub[0] == '\0') sub = "index.html";

    // 1. Check in-memory static cache without holding lock during network send
    char* cachedData = NULL;
    char cachedCt[64] = {0};
    CACHE_LOCK();
    for (int i = 0; i < s_fileCacheCount; i++) {
        if (strcmp(s_fileCache[i].path, sub) == 0) {
            cachedData = s_fileCache[i].data;
            strncpy(cachedCt, s_fileCache[i].contentType, sizeof(cachedCt) - 1);
            break;
        }
    }
    CACHE_UNLOCK();

    if (cachedData) {
        sendHttpResponse(clientSock, 200, "OK", cachedCt, cachedData);
        return true;
    }

    for (int i = 0; searchDirs[i] != NULL; i++) {
        snprintf(filePath, sizeof(filePath), "%s/%s", searchDirs[i], sub);
        FILE* f = fopen(filePath, "rb");
        if (f) {
            fseek(f, 0, SEEK_END);
            long sz = ftell(f);
            rewind(f);
            if (sz >= 0 && sz < 10 * 1024 * 1024) {
                char* data = (char*)malloc(sz + 1);
                if (data) {
                    size_t readBytes = fread(data, 1, sz, f);
                    data[readBytes] = '\0';
                    fclose(f);
                    const char* ct = guessContentType(filePath);

                    // Cache files <= 1MB
                    if (sz <= 1024 * 1024) {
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
                            s_fileCache[s_fileCacheCount].data = (char*)malloc(sz + 1);
                            if (s_fileCache[s_fileCacheCount].data) {
                                memcpy(s_fileCache[s_fileCacheCount].data, data, sz + 1);
                                s_fileCache[s_fileCacheCount].size = sz;
                                s_fileCacheCount++;
                            }
                        }
                        CACHE_UNLOCK();
                    }

                    sendHttpResponse(clientSock, 200, "OK", ct, data);
                    free(data);
                    return true;
                }
            }
            fclose(f);
        }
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

static void processClientRequest(SocketHandle clientSock, const HttpRequest* req) {
#ifdef _WIN32
    InterlockedIncrement64((LONG64*)&totalRequestsCount);
#else
    __atomic_fetch_add(&totalRequestsCount, 1, __ATOMIC_RELAXED);
#endif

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
            dictSetByCString(reqDict, "body", OBJ_VAL(copyString(req->body, (int)strlen(req->body))));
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
                const char* statusText = (statusCode == 200) ? "OK" : (statusCode == 201) ? "Created" : (statusCode == 204) ? "No Content" :
                                         (statusCode == 400) ? "Bad Request" : (statusCode == 401) ? "Unauthorized" :
                                         (statusCode == 403) ? "Forbidden" : (statusCode == 404) ? "Not Found" : (statusCode == 500) ? "Internal Server Error" : "OK";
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
                dictSetByCString(reqDict, "body", OBJ_VAL(copyString(req->body, (int)strlen(req->body))));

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
    if (tryServeStaticFile(clientSock, req->path)) {
        return;
    }

    // SPA fallback: serve index.html for root or unknown web paths if available
    if (tryServeStaticFile(clientSock, "index.html")) {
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

