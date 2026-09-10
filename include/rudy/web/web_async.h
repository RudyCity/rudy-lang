#ifndef RUDY_WEB_ASYNC_H
#define RUDY_WEB_ASYNC_H

#include "rudy/common.h"
#include "rudy/core/value.h"

typedef struct {
    char method[16];
    char pattern[128];
    char handlerName[64];
    Value handlerFn;
} WebRoute;

typedef struct {
    char name[64];
    char basePath[64];
    WebRoute routes[128];
    int routeCount;
    int port;
} AsyncWebApp;

#include "rudy/core/object.h"

// Async Router & Application APIs
AsyncWebApp* createAsyncApp(const char* name, int port);
void asyncAppAddRoute(AsyncWebApp* app, const char* method, const char* pattern, Value handler);
bool equalIgnoreCase(const char* a, const char* b);
bool matchRoute(const char* pattern, const char* path, ObjDict* paramsDict);
bool matchRoutePattern(const char* pattern, const char* path, char paramKeys[8][64], char paramVals[8][64], int* paramCount);
Value generateOpenApiSpec(const AsyncWebApp* app);
Value createSseEvent(const char* event, const char* data, int id);

#endif // RUDY_WEB_ASYNC_H
