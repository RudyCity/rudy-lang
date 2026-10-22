#include "rudy/web/web_async.h"
#include "rudy/core/object.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

bool equalIgnoreCase(const char* a, const char* b) {
    if (!a || !b) return false;
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return false;
        a++;
        b++;
    }
    return *a == *b;
}

bool matchRoute(const char* pattern, const char* path, ObjDict* paramsDict) {
    if (!pattern || !path) return false;
    if (strcmp(pattern, "*") == 0 || strcmp(pattern, "/*") == 0) return true;
    if (strcmp(pattern, path) == 0) return true;

    const char* p = pattern;
    const char* u = path;

    while (*p && *u) {
        if (*p == '/' && *u == '/') {
            p++;
            u++;
            continue;
        }

        if (*p == '*') {
            if (paramsDict) {
                dictSet(paramsDict, OBJ_VAL(copyString("wildcard", 8)),
                        OBJ_VAL(copyString(u, (int)strlen(u))));
            }
            return true;
        }

        if (*p == ':') {
            p++;
            char keyBuf[64];
            int kLen = 0;
            bool isNumericOnly = false;

            while (*p && *p != '/' && kLen < 63) {
                if (*p == '?') {
                    p++;
                    break;
                }
                if (*p == '{' || *p == ':') {
                    while (*p && *p != '/' && *p != '}') {
                        if (*p == 'd' || *p == 'i') isNumericOnly = true;
                        p++;
                    }
                    if (*p == '}') p++;
                    break;
                }
                keyBuf[kLen++] = *p++;
            }
            keyBuf[kLen] = '\0';

            char valBuf[256];
            int vLen = 0;
            while (*u && *u != '/' && vLen < 255) {
                valBuf[vLen++] = *u++;
            }
            valBuf[vLen] = '\0';

            if (isNumericOnly && vLen > 0) {
                for (int n = 0; n < vLen; n++) {
                    if (!isdigit((unsigned char)valBuf[n])) return false;
                }
            }

            if (paramsDict && vLen > 0) {
                dictSet(paramsDict, OBJ_VAL(copyString(keyBuf, kLen)),
                        OBJ_VAL(copyString(valBuf, vLen)));
            }
        } else {
            if (*p != *u) return false;
            p++;
            u++;
        }
    }

    while (*p == '/') p++;
    while (*u == '/') u++;

    if (*p == ':') {
        const char* checkOpt = strchr(p, '?');
        if (checkOpt) return true;
    }

    if (*p == '*' && *(p + 1) == '\0') return true;

    return (*p == '\0' && *u == '\0');
}

static AsyncWebApp g_defaultApp;

AsyncWebApp* createAsyncApp(const char* name, int port) {
    g_defaultApp.routeCount = 0;
    strncpy(g_defaultApp.name, name ? name : "RudyAsyncApp", sizeof(g_defaultApp.name) - 1);
    strncpy(g_defaultApp.basePath, "/", sizeof(g_defaultApp.basePath) - 1);
    g_defaultApp.port = port > 0 ? port : 8000;
    return &g_defaultApp;
}

void asyncAppAddRoute(AsyncWebApp* app, const char* method, const char* pattern, Value handler) {
    if (!app || app->routeCount >= 128) return;
    WebRoute* r = &app->routes[app->routeCount++];
    strncpy(r->method, method ? method : "GET", sizeof(r->method) - 1);
    strncpy(r->pattern, pattern ? pattern : "/", sizeof(r->pattern) - 1);
    r->handlerFn = handler;
}

bool matchRoutePattern(const char* pattern, const char* path, char paramKeys[8][64], char paramVals[8][64], int* paramCount) {
    if (!pattern || !path) return false;
    if (strcmp(pattern, path) == 0) {
        if (paramCount) *paramCount = 0;
        return true;
    }

    int pCount = 0;
    const char* p = pattern;
    const char* u = path;

    while (*p && *u) {
        if (*p == ':') {
            // Named parameter extraction
            p++;
            int kLen = 0;
            while (*p && *p != '/' && kLen < 63) {
                paramKeys[pCount][kLen++] = *p++;
            }
            paramKeys[pCount][kLen] = '\0';

            int vLen = 0;
            while (*u && *u != '/' && vLen < 63) {
                paramVals[pCount][vLen++] = *u++;
            }
            paramVals[pCount][vLen] = '\0';
            pCount++;
        } else if (*p == *u) {
            p++;
            u++;
        } else {
            return false;
        }
    }

    if (*p == '\0' && *u == '\0') {
        if (paramCount) *paramCount = pCount;
        return true;
    }
    return false;
}

Value generateOpenApiSpec(const AsyncWebApp* app) {
    ObjDict* spec = newDict();
    push(OBJ_VAL(spec));

    dictSet(spec, OBJ_VAL(copyString("openapi", 7)), OBJ_VAL(copyString("3.0.3", 5)));
    
    ObjDict* info = newDict();
    push(OBJ_VAL(info));
    dictSet(info, OBJ_VAL(copyString("title", 5)), OBJ_VAL(copyString(app ? app->name : "Rudy App", (int)strlen(app ? app->name : "Rudy App"))));
    dictSet(info, OBJ_VAL(copyString("version", 7)), OBJ_VAL(copyString("1.0.0", 5)));
    dictSet(spec, OBJ_VAL(copyString("info", 4)), OBJ_VAL(info));
    pop();

    ObjDict* paths = newDict();
    push(OBJ_VAL(paths));
    if (app) {
        for (int i = 0; i < app->routeCount; i++) {
            const WebRoute* r = &app->routes[i];
            ObjDict* pItem = newDict();
            push(OBJ_VAL(pItem));
            dictSet(pItem, OBJ_VAL(copyString("method", 6)), OBJ_VAL(copyString(r->method, (int)strlen(r->method))));
            dictSet(pItem, OBJ_VAL(copyString("summary", 7)), OBJ_VAL(copyString("Auto-generated OpenAPI endpoint", 31)));
            dictSet(paths, OBJ_VAL(copyString(r->pattern, (int)strlen(r->pattern))), OBJ_VAL(pItem));
            pop();
        }
    }
    dictSet(spec, OBJ_VAL(copyString("paths", 5)), OBJ_VAL(paths));
    pop();

    return pop();
}

Value createSseEvent(const char* event, const char* data, int id) {
    char buf[1024];
    snprintf(buf, sizeof(buf), "id: %d\nevent: %s\ndata: %s\n\n",
             id, event ? event : "message", data ? data : "{}");
    return OBJ_VAL(copyString(buf, (int)strlen(buf)));
}
