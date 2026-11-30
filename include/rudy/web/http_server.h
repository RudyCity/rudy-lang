#ifndef RUDY_HTTP_SERVER_H
#define RUDY_HTTP_SERVER_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include <stdbool.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
typedef SOCKET SocketHandle;
#else
typedef int SocketHandle;
#endif

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// Ultra-Fast C-Native HTTP Server Subsystem
// =============================================================================

typedef struct RouteHandler RouteHandler;

typedef struct {
    char method[16];
    char path[512];
    char queryString[512];
    char body[262144];
    int bodyLength;
    bool keepAlive;
    SocketHandle clientSocket;
    /* B-5: peer address of the connection (from getpeername). The ip_filter
     * middleware uses this instead of trusting X-Forwarded-For. */
    char clientIp[64];
    /* B-5: raw request header block, so Authorization/Cookie reach the app
     * router's middlewares on real HTTP requests (they used to be dropped). */
    char headers[4096];
} HttpRequest;

typedef struct {
    int statusCode;
    char contentType[64];
    char headers[1024];
    char body[8192];
    int bodyLength;
    bool isClosed;
    SocketHandle clientSocket;
} HttpResponse;

void initHttpServerSubsystem(void);
void freeHttpServerSubsystem(void);

// Factory function returning an HttpServer dictionary object
Value createHttpServer(void);

// Core HTTP server execution loop (can be run synchronously or non-blocking)
int runHttpServer(int port, Value routerDict, int maxRequests);
/* B-5: explicit bind address. `host` is an IPv4 literal; NULL resolves to
 * loopback for a web.App() and to the legacy INADDR_ANY for a raw http.server,
 * so port-only callers keep working without silently exposing every interface. */
int runHttpServerOn(int port, const char* host, Value routerDict, int maxRequests);
int runHttpsServer(int port, Value routerDict, const char* certFile, const char* keyFile, int maxRequests);
bool isHttpServerListening(void);
bool startHttpServerBackground(int port, Value routerDict);
bool startHttpServerBackgroundOn(int port, const char* host, Value routerDict);
void stopHttpServer(void);
Value getHttpServerRouter(void);
Value createSslModule(void);

// Response and JSON utility helpers
void sendHttpResponse(SocketHandle clientSock, int status, const char* statusText, const char* contentType, const char* body);
bool extractJsonStringField(const char* json, const char* field, char* outVal, size_t maxLen);

/* gzip (RFC 1952) transport compression.
 *
 * Compress emits a complete gzip member: header, one fixed-Huffman DEFLATE
 * block (LZ77 with a 32 KiB window), CRC32 and ISIZE. Compress returns false if
 * the caller's buffer is too small. Callers normally compare outLen with inLen
 * and send the original bytes when compression made the payload larger.
 *
 * Decompress accepts gzip members whose DEFLATE stream uses stored or
 * fixed-Huffman blocks (exactly what Compress emits). Dynamic-Huffman streams
 * written by other encoders are rejected instead of decoded incorrectly; the
 * function returns false in that case.
 *
 * Both functions are pure and thread-safe (no shared state). */
bool httpGzipCompress(const char* in, size_t inLen, char* out, size_t outCap, size_t* outLen);
bool httpGzipDecompress(const char* in, size_t inLen, char* out, size_t outCap, size_t* outLen);

/* WebSocket send primitives used by the WS context methods (c.send / c.close).
 *
 * The socket handle is passed as an int64 so a context dictionary can carry it
 * as a plain integer Value instead of a raw pointer. `opcode` is the RFC 6455
 * opcode to write (0x1 text, 0x2 binary, 0x8 close). Both return false when the
 * socket is gone or the write fails; they never close the descriptor. */
bool httpWsSend(int64_t socketHandle, int opcode, const char* data, size_t len);
/* Sends a close frame (status code + optional reason <=123 bytes) and returns
 * whether the frame reached the socket. Callers still own the descriptor. */
bool httpWsClose(int64_t socketHandle, int code, const char* reason);

#ifdef __cplusplus
}
#endif

#endif // RUDY_HTTP_SERVER_H
