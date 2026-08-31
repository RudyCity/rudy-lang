#ifndef RUDY_HTTP_SERVER_H
#define RUDY_HTTP_SERVER_H

#include "rudy/common.h"
#include "rudy/value.h"
#include <stdbool.h>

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
    char body[4096];
    int bodyLength;
    int clientSocket;
} HttpRequest;

typedef struct {
    int statusCode;
    char contentType[64];
    char headers[1024];
    char body[8192];
    int bodyLength;
    bool isClosed;
    int clientSocket;
} HttpResponse;

void initHttpServerSubsystem(void);
void freeHttpServerSubsystem(void);

// Factory function returning an HttpServer dictionary object
Value createHttpServer(void);

// Core HTTP server execution loop (can be run synchronously or non-blocking)
int runHttpServer(int port, Value routerDict, int maxRequests);

#ifdef __cplusplus
}
#endif

#endif // RUDY_HTTP_SERVER_H
