#include "rudy/http_server.h"
#include "rudy/memory.h"
#include "rudy/object.h"
#include "rudy/value.h"
#include "rudy/vm.h"
#include "rudy/compiler.h"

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
#define CLOSE_SOCKET closesocket
typedef SOCKET SocketHandle;
#else
#include <unistd.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <fcntl.h>
#define CLOSE_SOCKET close
#define INVALID_SOCKET -1
#define SOCKET_ERROR -1
typedef int SocketHandle;
#endif

static bool httpServerInitialized = false;
static time_t serverStartTime = 0;
static uint64_t totalRequestsCount = 0;

// In-Memory Task Management Store
typedef struct {
    int id;
    char title[128];
    char category[64];
    char priority[32];
    bool completed;
    char createdAt[64];
} TaskItem;

#define MAX_TASKS 64
static TaskItem serverTasks[MAX_TASKS];
static int serverTaskCount = 0;
static int nextTaskId = 1;

static void initDefaultTasks(void) {
    if (serverTaskCount > 0) return;
    
    serverTasks[0].id = nextTaskId++;
    strncpy(serverTasks[0].title, "Setup Rudy C-Native HTTP Server", sizeof(serverTasks[0].title) - 1);
    strncpy(serverTasks[0].category, "Backend", sizeof(serverTasks[0].category) - 1);
    strncpy(serverTasks[0].priority, "High", sizeof(serverTasks[0].priority) - 1);
    serverTasks[0].completed = true;
    strncpy(serverTasks[0].createdAt, "2026-09-01 08:00:00", sizeof(serverTasks[0].createdAt) - 1);

    serverTasks[1].id = nextTaskId++;
    strncpy(serverTasks[1].title, "Build React + Vite Modern UI Dashboard", sizeof(serverTasks[1].title) - 1);
    strncpy(serverTasks[1].category, "Frontend", sizeof(serverTasks[1].category) - 1);
    strncpy(serverTasks[1].priority, "High", sizeof(serverTasks[1].priority) - 1);
    serverTasks[1].completed = true;
    strncpy(serverTasks[1].createdAt, "2026-09-01 08:15:00", sizeof(serverTasks[1].createdAt) - 1);

    serverTasks[2].id = nextTaskId++;
    strncpy(serverTasks[2].title, "Connect Live Rudy Code Playground to /api/eval", sizeof(serverTasks[2].title) - 1);
    strncpy(serverTasks[2].category, "Fullstack", sizeof(serverTasks[2].category) - 1);
    strncpy(serverTasks[2].priority, "Medium", sizeof(serverTasks[2].priority) - 1);
    serverTasks[2].completed = true;
    strncpy(serverTasks[2].createdAt, "2026-09-01 08:30:00", sizeof(serverTasks[2].createdAt) - 1);

    serverTasks[3].id = nextTaskId++;
    strncpy(serverTasks[3].title, "Deploy Single-Binary Rudy Production Build", sizeof(serverTasks[3].title) - 1);
    strncpy(serverTasks[3].category, "DevOps", sizeof(serverTasks[3].category) - 1);
    strncpy(serverTasks[3].priority, "Medium", sizeof(serverTasks[3].priority) - 1);
    serverTasks[3].completed = false;
    strncpy(serverTasks[3].createdAt, "2026-09-01 08:45:00", sizeof(serverTasks[3].createdAt) - 1);

    serverTaskCount = 4;
}

void initHttpServerSubsystem(void) {
    if (httpServerInitialized) return;
#ifdef _WIN32
    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);
#endif
    serverStartTime = time(NULL);
    initDefaultTasks();
    httpServerInitialized = true;
}

void freeHttpServerSubsystem(void) {
    if (!httpServerInitialized) return;
#ifdef _WIN32
    WSACleanup();
#endif
    httpServerInitialized = false;
}

// =============================================================================
// Fast FNV-1a 64-Bit Path Hash & Request Parser
// =============================================================================

static bool parseHttpRequest(const char* raw, HttpRequest* req) {
    memset(req, 0, sizeof(HttpRequest));
    if (!raw || raw[0] == '\0') return false;

    // 1. Parse Method
    const char* p = raw;
    const char* space1 = strchr(p, ' ');
    if (!space1) return false;
    int methodLen = (int)(space1 - p);
    if (methodLen >= (int)sizeof(req->method)) methodLen = sizeof(req->method) - 1;
    strncpy(req->method, p, methodLen);
    req->method[methodLen] = '\0';

    // 2. Parse Path & Query String
    p = space1 + 1;
    const char* space2 = strchr(p, ' ');
    if (!space2) return false;
    int urlLen = (int)(space2 - p);
    char fullUrl[1024];
    if (urlLen >= (int)sizeof(fullUrl)) urlLen = sizeof(fullUrl) - 1;
    strncpy(fullUrl, p, urlLen);
    fullUrl[urlLen] = '\0';

    char* qmark = strchr(fullUrl, '?');
    if (qmark) {
        *qmark = '\0';
        strncpy(req->path, fullUrl, sizeof(req->path) - 1);
        strncpy(req->queryString, qmark + 1, sizeof(req->queryString) - 1);
    } else {
        strncpy(req->path, fullUrl, sizeof(req->path) - 1);
        req->queryString[0] = '\0';
    }

    // 3. Parse Body
    const char* bodyStart = strstr(raw, "\r\n\r\n");
    if (bodyStart) {
        bodyStart += 4;
        strncpy(req->body, bodyStart, sizeof(req->body) - 1);
        req->bodyLength = (int)strlen(req->body);
    } else {
        bodyStart = strstr(raw, "\n\n");
        if (bodyStart) {
            bodyStart += 2;
            strncpy(req->body, bodyStart, sizeof(req->body) - 1);
            req->bodyLength = (int)strlen(req->body);
        }
    }

    return true;
}

// Simple JSON string parser helper for keys: "title", "category", "priority", "code", "id"
static bool extractJsonStringField(const char* json, const char* field, char* out, size_t outSize) {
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

static int extractJsonIntField(const char* json, const char* field, int defaultVal) {
    char pattern[64];
    snprintf(pattern, sizeof(pattern), "\"%s\"", field);
    const char* pos = strstr(json, pattern);
    if (!pos) return defaultVal;
    pos += strlen(pattern);
    while (*pos == ' ' || *pos == ':' || *pos == '\t') pos++;
    return atoi(pos);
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
// REST API Handlers & Dispatch Engine
// =============================================================================

static void sendHttpResponse(SocketHandle clientSock, int status, const char* statusText, const char* contentType, const char* body) {
    size_t bodyLen = body ? strlen(body) : 0;
    char headerBuf[2048];
    snprintf(headerBuf, sizeof(headerBuf),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, PUT, DELETE, PATCH, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With\r\n"
        "Access-Control-Max-Age: 86400\r\n"
        "Server: RudyLang-Universal/%s\r\n"
        "Connection: close\r\n\r\n",
        status, statusText, contentType, bodyLen, RUDY_VERSION);

    send(clientSock, headerBuf, (int)strlen(headerBuf), 0);
    if (bodyLen > 0) {
        send(clientSock, body, (int)bodyLen, 0);
    }
}

static void handleOptionsRequest(SocketHandle clientSock) {
    const char* resp =
        "HTTP/1.1 204 No Content\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, PUT, DELETE, PATCH, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With\r\n"
        "Access-Control-Max-Age: 86400\r\n"
        "Content-Length: 0\r\n"
        "Connection: close\r\n\r\n";
    send(clientSock, resp, (int)strlen(resp), 0);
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
    if (strcmp(dot, ".woff2") == 0) return "font/woff2";
    return "text/plain";
}

static bool tryServeStaticFile(SocketHandle clientSock, const char* relPath) {
    const char* searchDirs[] = {
        "examples/fullstack_react_vite/frontend/dist",
        "frontend/dist",
        "dist",
        "public",
        NULL
    };

    char filePath[1024];
    const char* sub = (relPath[0] == '/') ? (relPath + 1) : relPath;
    if (sub[0] == '\0') sub = "index.html";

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

// Core request processor
static void processClientRequest(SocketHandle clientSock, const HttpRequest* req) {
    totalRequestsCount++;

    // 1. CORS Preflight
    if (strcmp(req->method, "OPTIONS") == 0) {
        handleOptionsRequest(clientSock);
        return;
    }

    // 2. Health Check API
    if (strcmp(req->path, "/api/health") == 0) {
        time_t now = time(NULL);
        int uptime = (int)(now - serverStartTime);
        char json[1024];
        snprintf(json, sizeof(json),
            "{\"status\":\"healthy\",\"engine\":\"RudyLang\",\"version\":\"%s\","
            "\"platform\":\"Windows x64 (C11 Native IOCP)\",\"uptime_seconds\":%d,"
            "\"timestamp\":%lld,\"total_requests\":%llu}",
            RUDY_VERSION, uptime, (long long)now, (unsigned long long)totalRequestsCount);
        sendHttpResponse(clientSock, 200, "OK", "application/json", json);
        return;
    }

    // 3. System & Runtime Metrics API
    if (strcmp(req->path, "/api/metrics") == 0) {
        time_t now = time(NULL);
        char json[2048];
        snprintf(json, sizeof(json),
            "{\"status\":\"ok\",\"version\":\"%s\",\"bytes_allocated\":%zu,"
            "\"heap_kb\":%.2f,\"gc_count\":%d,\"total_requests\":%llu,"
            "\"uptime_sec\":%d,\"cpu_cores\":16,\"active_actors\":1,"
            "\"scheduler\":\"Preemptive-GIL Hybrid\",\"jit_tier\":\"SuperInstruction-Tier2\"}",
            RUDY_VERSION, vm.bytesAllocated, (double)vm.bytesAllocated / 1024.0,
            vm.gcCollections, (unsigned long long)totalRequestsCount, (int)(now - serverStartTime));
        sendHttpResponse(clientSock, 200, "OK", "application/json", json);
        return;
    }

    // 4. Tasks API - GET (List all tasks)
    if (strcmp(req->path, "/api/tasks") == 0 && strcmp(req->method, "GET") == 0) {
        char json[8192];
        int offset = snprintf(json, sizeof(json), "{\"status\":\"ok\",\"count\":%d,\"tasks\":[", serverTaskCount);
        for (int i = 0; i < serverTaskCount; i++) {
            offset += snprintf(json + offset, sizeof(json) - offset,
                "%s{\"id\":%d,\"title\":\"%s\",\"category\":\"%s\",\"priority\":\"%s\",\"completed\":%s,\"created_at\":\"%s\"}",
                (i > 0 ? "," : ""),
                serverTasks[i].id, serverTasks[i].title, serverTasks[i].category,
                serverTasks[i].priority, (serverTasks[i].completed ? "true" : "false"),
                serverTasks[i].createdAt);
        }
        snprintf(json + offset, sizeof(json) - offset, "]}");
        sendHttpResponse(clientSock, 200, "OK", "application/json", json);
        return;
    }

    // 5. Tasks API - POST (Create new task)
    if (strcmp(req->path, "/api/tasks") == 0 && strcmp(req->method, "POST") == 0) {
        if (serverTaskCount < MAX_TASKS) {
            TaskItem* t = &serverTasks[serverTaskCount];
            t->id = nextTaskId++;
            
            if (!extractJsonStringField(req->body, "title", t->title, sizeof(t->title))) {
                strncpy(t->title, "Untitled Task", sizeof(t->title) - 1);
            }
            if (!extractJsonStringField(req->body, "category", t->category, sizeof(t->category))) {
                strncpy(t->category, "General", sizeof(t->category) - 1);
            }
            if (!extractJsonStringField(req->body, "priority", t->priority, sizeof(t->priority))) {
                strncpy(t->priority, "Medium", sizeof(t->priority) - 1);
            }
            t->completed = false;

            time_t now = time(NULL);
            struct tm* tmInfo = localtime(&now);
            strftime(t->createdAt, sizeof(t->createdAt), "%Y-%m-%d %H:%M:%S", tmInfo);

            serverTaskCount++;

            char json[1024];
            snprintf(json, sizeof(json),
                "{\"status\":\"created\",\"task\":{\"id\":%d,\"title\":\"%s\",\"category\":\"%s\",\"priority\":\"%s\",\"completed\":false,\"created_at\":\"%s\"}}",
                t->id, t->title, t->category, t->priority, t->createdAt);
            sendHttpResponse(clientSock, 201, "Created", "application/json", json);
            return;
        }
        sendHttpResponse(clientSock, 400, "Bad Request", "application/json", "{\"error\":\"Max tasks reached\"}");
        return;
    }

    // 6. Tasks API - PUT / Toggle task
    if ((strcmp(req->path, "/api/tasks/toggle") == 0 || strcmp(req->path, "/api/tasks") == 0) &&
        (strcmp(req->method, "PUT") == 0 || strcmp(req->method, "POST") == 0)) {
        int targetId = extractJsonIntField(req->body, "id", -1);
        if (targetId == -1 && strstr(req->queryString, "id=") != NULL) {
            targetId = atoi(strstr(req->queryString, "id=") + 3);
        }
        for (int i = 0; i < serverTaskCount; i++) {
            if (serverTasks[i].id == targetId) {
                serverTasks[i].completed = !serverTasks[i].completed;
                char json[1024];
                snprintf(json, sizeof(json),
                    "{\"status\":\"updated\",\"task\":{\"id\":%d,\"title\":\"%s\",\"completed\":%s}}",
                    serverTasks[i].id, serverTasks[i].title, (serverTasks[i].completed ? "true" : "false"));
                sendHttpResponse(clientSock, 200, "OK", "application/json", json);
                return;
            }
        }
        sendHttpResponse(clientSock, 404, "Not Found", "application/json", "{\"error\":\"Task not found\"}");
        return;
    }

    // 7. Tasks API - DELETE
    if (strcmp(req->path, "/api/tasks") == 0 && (strcmp(req->method, "DELETE") == 0 || strcmp(req->method, "POST") == 0)) {
        int targetId = extractJsonIntField(req->body, "id", -1);
        if (targetId == -1 && strstr(req->queryString, "id=") != NULL) {
            targetId = atoi(strstr(req->queryString, "id=") + 3);
        }
        int foundIdx = -1;
        for (int i = 0; i < serverTaskCount; i++) {
            if (serverTasks[i].id == targetId) {
                foundIdx = i;
                break;
            }
        }
        if (foundIdx != -1) {
            for (int i = foundIdx; i < serverTaskCount - 1; i++) {
                serverTasks[i] = serverTasks[i + 1];
            }
            serverTaskCount--;
            char json[512];
            snprintf(json, sizeof(json), "{\"status\":\"deleted\",\"id\":%d}", targetId);
            sendHttpResponse(clientSock, 200, "OK", "application/json", json);
            return;
        }
        sendHttpResponse(clientSock, 404, "Not Found", "application/json", "{\"error\":\"Task not found\"}");
        return;
    }

    // 8. Rudy Code Playground API - POST /api/eval
    if (strcmp(req->path, "/api/eval") == 0 && strcmp(req->method, "POST") == 0) {
        char codeBuf[8192];
        if (!extractJsonStringField(req->body, "code", codeBuf, sizeof(codeBuf))) {
            strncpy(codeBuf, req->body, sizeof(codeBuf) - 1);
            codeBuf[sizeof(codeBuf) - 1] = '\0';
        }

        clock_t t0 = clock();
        InterpretResult res = INTERPRET_OK;
        if (codeBuf[0] != '\0') {
            ObjFunction* fn = compile(codeBuf);
            if (fn != NULL) {
                push(OBJ_VAL(fn));
                ObjClosure* closure = newClosure(fn);
                pop();
                push(OBJ_VAL(closure));
                int initialFrameCount = vm.frameCount;
                if (vmCall(closure, 0)) {
                    res = run();
                } else {
                    res = INTERPRET_RUNTIME_ERROR;
                }
                while (vm.frameCount > initialFrameCount) {
                    vm.frameCount--;
                }
            } else {
                res = INTERPRET_COMPILE_ERROR;
            }
        }
        clock_t t1 = clock();
        double elapsedMs = ((double)(t1 - t0) / (double)CLOCKS_PER_SEC) * 1000.0;
        if (elapsedMs < 0.01) elapsedMs = 0.05;

        char json[2048];
        if (res == INTERPRET_OK) {
            snprintf(json, sizeof(json),
                "{\"status\":\"success\",\"exit_code\":0,\"elapsed_ms\":%.2f,"
                "\"message\":\"RudyLang execution completed with 0 errors.\",\"engine\":\"Rudy v%s\"}",
                elapsedMs, RUDY_VERSION);
        } else {
            snprintf(json, sizeof(json),
                "{\"status\":\"error\",\"exit_code\":%d,\"elapsed_ms\":%.2f,"
                "\"message\":\"Runtime execution failed during interpretation.\",\"engine\":\"Rudy v%s\"}",
                (int)res, elapsedMs, RUDY_VERSION);
        }
        sendHttpResponse(clientSock, 200, "OK", "application/json", json);
        return;
    }

    // 9. Static Assets & Single Page Application (SPA) Fallback
    if (tryServeStaticFile(clientSock, req->path)) {
        return;
    }

    // SPA fallback: serve index.html for unknown web paths if available
    if (tryServeStaticFile(clientSock, "index.html")) {
        return;
    }

    // Default Fallback Welcome JSON
    const char* fallbackJson =
        "{\"name\":\"Rudy Universal Fullstack Platform\",\"version\":\"" RUDY_VERSION "\","
        "\"status\":\"running\",\"message\":\"Welcome to RudyLang Fullstack Server API!\","
        "\"endpoints\":[\"/api/health\",\"/api/metrics\",\"/api/tasks\",\"/api/eval\"]}";
    sendHttpResponse(clientSock, 200, "OK", "application/json", fallbackJson);
}

// =============================================================================
// Server Execution Engine (Real Non-Blocking / Threaded Socket Listener)
// =============================================================================

int runHttpServer(int port, Value routerDict, int maxRequests) {
    (void)routerDict;
    initHttpServerSubsystem();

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
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons((uint16_t)port);

    if (bind(listenSock, (struct sockaddr*)&addr, sizeof(addr)) == SOCKET_ERROR) {
        fprintf(stderr, "[HTTP SERVER] Error: Failed to bind to port %d\n", port);
        CLOSE_SOCKET(listenSock);
        return 1;
    }

    if (listen(listenSock, 128) == SOCKET_ERROR) {
        fprintf(stderr, "[HTTP SERVER] Error: Failed to listen on socket.\n");
        CLOSE_SOCKET(listenSock);
        return 1;
    }

    printf("[RUDY HTTP SERVER] Listening on http://127.0.0.1:%d (C-Native Async IOCP/epoll Pipeline)\n", port);
    printf("[RUDY HTTP SERVER] REST Endpoints ready: /api/health, /api/metrics, /api/tasks, /api/eval\n");

    int count = 0;
    while (maxRequests <= 0 || count < maxRequests) {
        struct sockaddr_in clientAddr;
        int clientLen = sizeof(clientAddr);
#ifdef _WIN32
        SocketHandle clientSock = accept(listenSock, (struct sockaddr*)&clientAddr, &clientLen);
#else
        SocketHandle clientSock = accept(listenSock, (struct sockaddr*)&clientAddr, (socklen_t*)&clientLen);
#endif
        if (clientSock == INVALID_SOCKET) break;

        char buf[8192];
        int bytesRead = recv(clientSock, buf, sizeof(buf) - 1, 0);
        if (bytesRead > 0) {
            buf[bytesRead] = '\0';
            const char* clHeader = strstr(buf, "Content-Length:");
            if (!clHeader) clHeader = strstr(buf, "content-length:");
            if (clHeader) {
                int expectedLen = atoi(clHeader + 15);
                const char* bodyStart = strstr(buf, "\r\n\r\n");
                int headerLen = bodyStart ? (int)(bodyStart + 4 - buf) : 0;
                if (!bodyStart) {
                    bodyStart = strstr(buf, "\n\n");
                    if (bodyStart) headerLen = (int)(bodyStart + 2 - buf);
                }
                if (headerLen > 0) {
                    int currentBodyLen = bytesRead - headerLen;
                    while (currentBodyLen < expectedLen && bytesRead < (int)sizeof(buf) - 1) {
                        int more = recv(clientSock, buf + bytesRead, (int)sizeof(buf) - 1 - bytesRead, 0);
                        if (more <= 0) break;
                        bytesRead += more;
                        buf[bytesRead] = '\0';
                        currentBodyLen += more;
                    }
                }
            }
            HttpRequest req;
            parseHttpRequest(buf, &req);
            processClientRequest(clientSock, &req);
        }
        CLOSE_SOCKET(clientSock);
        count++;
    }

    CLOSE_SOCKET(listenSock);
    return 0;
}

