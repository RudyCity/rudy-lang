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

#ifdef __cplusplus
}
#endif

#endif // RUDY_HTTP_SERVER_H
