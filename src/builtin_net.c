#ifndef _WINSOCK_DEPRECATED_NO_WARNINGS
#define _WINSOCK_DEPRECATED_NO_WARNINGS
#endif
#include "rudy/builtin_internal.h"
// ==========================================
// 8. Standard Socket & HTTP Networking Modules
// ==========================================

#ifdef _WIN32
static bool winsockInitialized = false;
static void ensureWinsock(void) {
    if (!winsockInitialized) {
        WSADATA wsa;
        WSAStartup(MAKEWORD(2, 2), &wsa);
        winsockInitialized = true;
    }
}
#else
static void ensureWinsock(void) {}
#endif

static Value socketCreateConnection(int argc, Value* args) {
    if (argc < 2 || !IS_STRING(args[0]) || !IS_INT(args[1])) {
        runtimeError("socket.create_connection(host, port) requires host and port.");
        return NONE_VAL;
    }
    ensureWinsock();

    const char* host = AS_CSTRING(args[0]);
    int port = (int)AS_INT(args[1]);

    struct addrinfo hints, *res;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;

    char portStr[16];
    snprintf(portStr, sizeof(portStr), "%d", port);

    if (getaddrinfo(host, portStr, &hints, &res) != 0) {
        runtimeError("socket.create_connection failed to resolve host '%s'.", host);
        return NONE_VAL;
    }

    int sock = (int)socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (sock < 0) {
        freeaddrinfo(res);
        runtimeError("socket creation failed.");
        return NONE_VAL;
    }

    if (connect(sock, res->ai_addr, (int)res->ai_addrlen) < 0) {
        freeaddrinfo(res);
#ifdef _WIN32
        closesocket(sock);
#else
        close(sock);
#endif
        runtimeError("socket connection failed to %s:%d.", host, port);
        return NONE_VAL;
    }

    freeaddrinfo(res);
    return INT_VAL((int64_t)sock);
}

static Value socketSend(int argc, Value* args) {
    if (argc < 2 || !IS_INT(args[0]) || !IS_STRING(args[1])) {
        runtimeError("socket.send(sock, data) requires socket fd and string.");
        return NONE_VAL;
    }
    int sock = (int)AS_INT(args[0]);
    ObjString* str = AS_STRING(args[1]);
    int sent = send(sock, str->chars, str->length, 0);
    return INT_VAL((int64_t)sent);
}

static Value socketRecv(int argc, Value* args) {
    if (argc < 1 || !IS_INT(args[0])) {
        runtimeError("socket.recv(sock[, bufsize]) requires socket fd.");
        return NONE_VAL;
    }
    int sock = (int)AS_INT(args[0]);
    int bufSize = argc > 1 && IS_INT(args[1]) ? (int)AS_INT(args[1]) : 4096;
    if (bufSize < 1) bufSize = 4096;

    char* buffer = ALLOCATE(char, bufSize + 1);
    int received = recv(sock, buffer, bufSize, 0);
    if (received <= 0) {
        FREE_ARRAY(char, buffer, bufSize + 1);
        return OBJ_VAL(copyString("", 0));
    }
    buffer[received] = '\0';
    return OBJ_VAL(takeString(buffer, received));
}

static Value socketClose(int argc, Value* args) {
    if (argc < 1 || !IS_INT(args[0])) {
        runtimeError("socket.close(sock) requires socket fd.");
        return NONE_VAL;
    }
    int sock = (int)AS_INT(args[0]);
#ifdef _WIN32
    closesocket(sock);
#else
    close(sock);
#endif
    return NONE_VAL;
}

static Value httpGet(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("http.get(url) requires a URL string.");
        return NONE_VAL;
    }
    ensureWinsock();

    const char* rawUrl = AS_CSTRING(args[0]);
    const char* hostStart = rawUrl;
    if (strncmp(rawUrl, "http://", 7) == 0) hostStart = rawUrl + 7;
    else if (strncmp(rawUrl, "https://", 8) == 0) hostStart = rawUrl + 8;

    char host[256] = {0};
    char path[1024] = "/";
    const char* slash = strchr(hostStart, '/');
    if (slash != NULL) {
        size_t hostLen = slash - hostStart;
        if (hostLen >= sizeof(host)) hostLen = sizeof(host) - 1;
        strncpy(host, hostStart, hostLen);
        strncpy(path, slash, sizeof(path) - 1);
    } else {
        strncpy(host, hostStart, sizeof(host) - 1);
    }

    char portStr[16] = "80";
    char* colon = strchr(host, ':');
    if (colon != NULL) {
        *colon = '\0';
        strncpy(portStr, colon + 1, sizeof(portStr) - 1);
    }

    struct addrinfo hints, *res;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;

    if (getaddrinfo(host, portStr, &hints, &res) != 0) {
        runtimeError("http.get: Could not resolve host '%s'.", host);
        return NONE_VAL;
    }

    int sock = (int)socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (sock < 0 || connect(sock, res->ai_addr, (int)res->ai_addrlen) < 0) {
        freeaddrinfo(res);
        if (sock >= 0) {
#ifdef _WIN32
            closesocket(sock);
#else
            close(sock);
#endif
        }
        runtimeError("http.get: Failed to connect to '%s'.", host);
        return NONE_VAL;
    }
    freeaddrinfo(res);

    char req[2048];
    snprintf(req, sizeof(req), "GET %s HTTP/1.1\r\nHost: %s\r\nConnection: close\r\nUser-Agent: RudyLang/%s\r\n\r\n", path, host, RUDY_VERSION);
    send(sock, req, (int)strlen(req), 0);

    size_t cap = 8192;
    size_t total = 0;
    char* response = (char*)malloc(cap);

    char chunkBuf[4096];
    int n;
    while ((n = recv(sock, chunkBuf, sizeof(chunkBuf), 0)) > 0) {
        if (total + n + 1 > cap) {
            cap *= 2;
            response = (char*)realloc(response, cap);
        }
        memcpy(response + total, chunkBuf, n);
        total += n;
    }
    response[total] = '\0';

#ifdef _WIN32
    closesocket(sock);
#else
    close(sock);
#endif

    int statusCode = 200;
    if (strncmp(response, "HTTP/", 5) == 0) {
        char* space = strchr(response, ' ');
        if (space) statusCode = atoi(space + 1);
    }

    char* bodyStart = strstr(response, "\r\n\r\n");
    const char* body = bodyStart ? bodyStart + 4 : response;

    ObjDict* resultDict = newDict();
    push(OBJ_VAL(resultDict));
    dictSet(resultDict, OBJ_VAL(copyString("status", 6)), INT_VAL(statusCode));
    dictSet(resultDict, OBJ_VAL(copyString("body", 4)), OBJ_VAL(copyString(body, (int)strlen(body))));
    dictSet(resultDict, OBJ_VAL(copyString("ok", 2)), BOOL_VAL(statusCode >= 200 && statusCode < 300));
    pop();

    free(response);
    return OBJ_VAL(resultDict);
}


static Value socketCreateServer(int argc, Value* args) {
    if (argc < 2 || !IS_STRING(args[0]) || !IS_INT(args[1])) {
        runtimeError("socket.create_server(host, port) requires host and port.");
        return NONE_VAL;
    }
    ensureWinsock();

    const char* host = AS_CSTRING(args[0]);
    int port = (int)AS_INT(args[1]);

    int serverSock = (int)socket(AF_INET, SOCK_STREAM, 0);
    if (serverSock < 0) {
        runtimeError("socket creation failed.");
        return NONE_VAL;
    }

    int opt = 1;
    setsockopt(serverSock, SOL_SOCKET, SO_REUSEADDR, (const char*)&opt, sizeof(opt));

    struct sockaddr_in serverAddr;
    memset(&serverAddr, 0, sizeof(serverAddr));
    serverAddr.sin_family = AF_INET;
    serverAddr.sin_port = htons((uint16_t)port);
    if (strcmp(host, "0.0.0.0") == 0 || strcmp(host, "") == 0) {
        serverAddr.sin_addr.s_addr = INADDR_ANY;
    } else {
        serverAddr.sin_addr.s_addr = inet_addr(host);
    }

    if (bind(serverSock, (struct sockaddr*)&serverAddr, sizeof(serverAddr)) < 0) {
#ifdef _WIN32
        closesocket(serverSock);
#else
        close(serverSock);
#endif
        runtimeError("socket bind failed on %s:%d.", host, port);
        return NONE_VAL;
    }

    if (listen(serverSock, 128) < 0) {
#ifdef _WIN32
        closesocket(serverSock);
#else
        close(serverSock);
#endif
        runtimeError("socket listen failed.");
        return NONE_VAL;
    }

    return INT_VAL((int64_t)serverSock);
}

static Value socketAccept(int argc, Value* args) {
    if (argc < 1 || !IS_INT(args[0])) {
        runtimeError("socket.accept(server_sock) requires server socket fd.");
        return NONE_VAL;
    }
    int serverSock = (int)AS_INT(args[0]);
    struct sockaddr_in clientAddr;
    socklen_t clientLen = sizeof(clientAddr);
    int clientSock = (int)accept(serverSock, (struct sockaddr*)&clientAddr, &clientLen);
    if (clientSock < 0) {
        return NONE_VAL;
    }
    return INT_VAL((int64_t)clientSock);
}

void registerBuiltinNet(void) {
    ObjModule* sockMod = getOrCreateModule("socket");
    defineNativeInTable(&sockMod->globals, "create_connection", socketCreateConnection, 2);
    defineNativeInTable(&sockMod->globals, "create_server", socketCreateServer, 2);
    defineNativeInTable(&sockMod->globals, "accept", socketAccept, 1);
    defineNativeInTable(&sockMod->globals, "send", socketSend, 2);
    defineNativeInTable(&sockMod->globals, "recv", socketRecv, -1);
    defineNativeInTable(&sockMod->globals, "close", socketClose, 1);

    ObjModule* httpMod = getOrCreateModule("http");
    defineNativeInTable(&httpMod->globals, "get", httpGet, -1);
}

