#ifndef _WIN32
#include <strings.h>
#define _stricmp(a, b) strcasecmp((a), (b))
#endif
#ifndef _WINSOCK_DEPRECATED_NO_WARNINGS
#define _WINSOCK_DEPRECATED_NO_WARNINGS
#endif
#include "rudy/stdlib/builtin_internal.h"
#include "rudy/web/http_poller.h"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <winhttp.h>
#pragma comment(lib, "winhttp.lib")
#else
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <netdb.h>
#include <unistd.h>
#endif

// ============================================================================
// Standard Socket & Advanced HTTP Client Engine (RFC 7230 / TLS / WinHTTP)
// ============================================================================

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

// ----------------------------------------------------------------------------
// 1. Raw Socket Primitives
// ----------------------------------------------------------------------------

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

    int nodelay = 1;
    setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, (const char*)&nodelay, sizeof(nodelay));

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

static Value socketSendAll(int argc, Value* args) {
    if (argc < 2 || !IS_INT(args[0]) || !IS_STRING(args[1])) {
        runtimeError("socket.sendall(sock, data) requires socket fd and string.");
        return NONE_VAL;
    }
    int sock = (int)AS_INT(args[0]);
    ObjString* str = AS_STRING(args[1]);
    const char* buf = str->chars;
    int total = str->length;
    int sentTotal = 0;

    while (sentTotal < total) {
        int n = send(sock, buf + sentTotal, total - sentTotal, 0);
        if (n <= 0) {
            return INT_VAL((int64_t)sentTotal);
        }
        sentTotal += n;
    }
    return INT_VAL((int64_t)sentTotal);
}

static Value socketRecv(int argc, Value* args) {
    if (argc < 1 || !IS_INT(args[0])) {
        runtimeError("socket.recv(sock[, bufsize]) requires socket fd.");
        return NONE_VAL;
    }
    int sock = (int)AS_INT(args[0]);
    int bufSize = argc > 1 && IS_INT(args[1]) ? (int)AS_INT(args[1]) : 4096;
    if (bufSize < 1) bufSize = 4096;

    char stackBuf[16384];
    char* buffer = (bufSize < (int)sizeof(stackBuf)) ? stackBuf : ALLOCATE(char, bufSize + 1);

    int received = recv(sock, buffer, bufSize, 0);
    if (received <= 0) {
        if (buffer != stackBuf) {
            FREE_ARRAY(char, buffer, bufSize + 1);
        }
        return OBJ_VAL(copyString("", 0));
    }
    buffer[received] = '\0';
    ObjString* res = copyString(buffer, received);
    if (buffer != stackBuf) {
        FREE_ARRAY(char, buffer, bufSize + 1);
    }
    return OBJ_VAL(res);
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

static Value socketSetBlocking(int argc, Value* args) {
    if (argc < 2 || !IS_INT(args[0]) || !IS_BOOL(args[1])) {
        runtimeError("socket.setblocking(sock, flag) requires socket fd and boolean.");
        return NONE_VAL;
    }
    int sock = (int)AS_INT(args[0]);
    bool blocking = AS_BOOL(args[1]);
    bool ok = rudySetNonBlocking((SocketHandle)sock, !blocking);
    return BOOL_VAL(ok);
}

static Value socketSetTimeout(int argc, Value* args) {
    if (argc < 2 || !IS_INT(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("socket.settimeout(sock, timeout_ms) requires socket fd and number.");
        return NONE_VAL;
    }
    int sock = (int)AS_INT(args[0]);
    int ms = (int)AS_NUMBER(args[1]);
    if (ms < 0) ms = 0;

#ifdef _WIN32
    DWORD timeoutMs = (DWORD)ms;
    int r1 = setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, (const char*)&timeoutMs, sizeof(timeoutMs));
    int r2 = setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, (const char*)&timeoutMs, sizeof(timeoutMs));
    return BOOL_VAL(r1 == 0 && r2 == 0);
#else
    struct timeval tv;
    tv.tv_sec = ms / 1000;
    tv.tv_usec = (ms % 1000) * 1000;
    int r1 = setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, (const void*)&tv, sizeof(tv));
    int r2 = setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, (const void*)&tv, sizeof(tv));
    return BOOL_VAL(r1 == 0 && r2 == 0);
#endif
}

static Value socketSetNoDelay(int argc, Value* args) {
    if (argc < 1 || !IS_INT(args[0])) {
        runtimeError("socket.setnodelay(sock[, flag]) requires socket fd.");
        return NONE_VAL;
    }
    int sock = (int)AS_INT(args[0]);
    int flag = (argc >= 2 && IS_BOOL(args[1])) ? (AS_BOOL(args[1]) ? 1 : 0) : 1;
    int r = setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, (const char*)&flag, sizeof(flag));
    return BOOL_VAL(r == 0);
}

static Value socketGetPeerName(int argc, Value* args) {
    if (argc < 1 || !IS_INT(args[0])) {
        runtimeError("socket.getpeername(sock) requires socket fd.");
        return NONE_VAL;
    }
    int sock = (int)AS_INT(args[0]);
    struct sockaddr_in addr;
    socklen_t len = sizeof(addr);
    if (getpeername(sock, (struct sockaddr*)&addr, &len) != 0) {
        return NONE_VAL;
    }
    char ip[INET_ADDRSTRLEN];
    inet_ntop(AF_INET, &(addr.sin_addr), ip, INET_ADDRSTRLEN);
    int port = ntohs(addr.sin_port);

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("host", 4)), OBJ_VAL(copyString(ip, (int)strlen(ip))));
    dictSet(d, OBJ_VAL(copyString("port", 4)), INT_VAL(port));
    return pop();
}

static Value socketGetSockName(int argc, Value* args) {
    if (argc < 1 || !IS_INT(args[0])) {
        runtimeError("socket.getsockname(sock) requires socket fd.");
        return NONE_VAL;
    }
    int sock = (int)AS_INT(args[0]);
    struct sockaddr_in addr;
    socklen_t len = sizeof(addr);
    if (getsockname(sock, (struct sockaddr*)&addr, &len) != 0) {
        return NONE_VAL;
    }
    char ip[INET_ADDRSTRLEN];
    inet_ntop(AF_INET, &(addr.sin_addr), ip, INET_ADDRSTRLEN);
    int port = ntohs(addr.sin_port);

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("host", 4)), OBJ_VAL(copyString(ip, (int)strlen(ip))));
    dictSet(d, OBJ_VAL(copyString("port", 4)), INT_VAL(port));
    return pop();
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
    setsockopt(serverSock, IPPROTO_TCP, TCP_NODELAY, (const char*)&opt, sizeof(opt));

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

    if (listen(serverSock, SOMAXCONN) < 0) {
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
    int nodelay = 1;
    setsockopt(clientSock, IPPROTO_TCP, TCP_NODELAY, (const char*)&nodelay, sizeof(nodelay));
    return INT_VAL((int64_t)clientSock);
}

static Value socketPoll(int argc, Value* args) {
    if (argc < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) {
        runtimeError("socket.poll(read_socks, write_socks[, timeout_ms]) requires read and write list.");
        return NONE_VAL;
    }
    ObjList* rList = AS_LIST(args[0]);
    ObjList* wList = AS_LIST(args[1]);
    int timeoutMs = (argc >= 3 && IS_NUMBER(args[2])) ? (int)AS_NUMBER(args[2]) : 0;
    if (timeoutMs < 0) timeoutMs = 0;

    int totalSocks = rList->items.count + wList->items.count;
    if (totalSocks == 0) {
        ObjList* outPair = newList();
        push(OBJ_VAL(outPair));
        listAppend(outPair, OBJ_VAL(newList()));
        listAppend(outPair, OBJ_VAL(newList()));
        return pop();
    }

    RudyPoller* poller = rudyPollerCreate(totalSocks + 4);
    if (!poller) {
        runtimeError("Failed to create socket poller.");
        return NONE_VAL;
    }

    for (int i = 0; i < rList->items.count; i++) {
        if (IS_INT(rList->items.values[i])) {
            SocketHandle s = (SocketHandle)AS_INT(rList->items.values[i]);
            rudyPollerAdd(poller, s, RUDY_POLL_READ, NULL);
        }
    }
    for (int i = 0; i < wList->items.count; i++) {
        if (IS_INT(wList->items.values[i])) {
            SocketHandle s = (SocketHandle)AS_INT(wList->items.values[i]);
            rudyPollerAdd(poller, s, RUDY_POLL_WRITE, NULL);
        }
    }

    RudyPollEvent events[128];
    int maxEvents = (totalSocks < 128) ? totalSocks : 128;
    int numActive = rudyPollerWait(poller, events, maxEvents, timeoutMs);

    ObjList* resRead = newList();
    push(OBJ_VAL(resRead));
    ObjList* resWrite = newList();
    push(OBJ_VAL(resWrite));

    for (int i = 0; i < numActive; i++) {
        if (events[i].events & (RUDY_POLL_READ | RUDY_POLL_ERR)) {
            listAppend(resRead, INT_VAL((int64_t)events[i].sock));
        }
        if (events[i].events & RUDY_POLL_WRITE) {
            listAppend(resWrite, INT_VAL((int64_t)events[i].sock));
        }
    }

    rudyPollerDestroy(poller);

    ObjList* outPair = newList();
    push(OBJ_VAL(outPair));
    listAppend(outPair, OBJ_VAL(resRead));
    listAppend(outPair, OBJ_VAL(resWrite));

    pop(); // outPair
    pop(); // resWrite
    pop(); // resRead
    return OBJ_VAL(outPair);
}

// ----------------------------------------------------------------------------
// 2. High-Performance Native HTTP/HTTPS Client Engine
// ----------------------------------------------------------------------------

static void parseHttpHeadersString(const char* headerStr, ObjDict* dict) {
    const char* line = headerStr;
    while (*line) {
        const char* next = strstr(line, "\r\n");
        if (!next) next = line + strlen(line);
        int lineLen = (int)(next - line);
        if (lineLen > 0) {
            const char* colon = memchr(line, ':', lineLen);
            if (colon != NULL) {
                int kLen = (int)(colon - line);
                const char* vStart = colon + 1;
                while (vStart < next && (*vStart == ' ' || *vStart == '\t')) vStart++;
                int vLen = (int)(next - vStart);

                char kBuf[128];
                if (kLen < (int)sizeof(kBuf)) {
                    for (int i = 0; i < kLen; i++) {
                        kBuf[i] = (char)tolower((unsigned char)line[i]);
                    }
                    kBuf[kLen] = '\0';
                    dictSet(dict, OBJ_VAL(copyString(kBuf, kLen)),
                                  OBJ_VAL(copyString(vStart, vLen)));
                }
            }
        }
        if (*next == '\r' && *(next + 1) == '\n') line = next + 2;
        else break;
    }
}

#ifdef _WIN32
static bool httpExecuteWinHttp(const char* method, const char* rawUrl,
                              const char* body, int bodyLen,
                              Value headersVal, int* outStatus,
                              char** outBody, int* outBodyLen,
                              ObjDict* respHeaders, char* outReason, size_t reasonSize) {
    wchar_t wUrl[2048];
    if (MultiByteToWideChar(CP_UTF8, 0, rawUrl, -1, wUrl, 2048) == 0) return false;

    URL_COMPONENTS urlComp;
    memset(&urlComp, 0, sizeof(urlComp));
    urlComp.dwStructSize = sizeof(urlComp);
    urlComp.dwSchemeLength = (DWORD)-1;
    urlComp.dwHostNameLength = (DWORD)-1;
    urlComp.dwUrlPathLength = (DWORD)-1;
    urlComp.dwExtraInfoLength = (DWORD)-1;

    if (!WinHttpCrackUrl(wUrl, 0, 0, &urlComp)) return false;

    wchar_t wHost[256] = {0};
    if (urlComp.dwHostNameLength < 256) {
        wcsncpy(wHost, urlComp.lpszHostName, urlComp.dwHostNameLength);
        wHost[urlComp.dwHostNameLength] = L'\0';
    }

    wchar_t wPath[2048] = L"/";
    if (urlComp.dwUrlPathLength > 0) {
        int pLen = (int)urlComp.dwUrlPathLength + (int)urlComp.dwExtraInfoLength;
        if (pLen < 2048) {
            wcsncpy(wPath, urlComp.lpszUrlPath, pLen);
            wPath[pLen] = L'\0';
        }
    }

    wchar_t wMethod[16];
    MultiByteToWideChar(CP_UTF8, 0, method, -1, wMethod, 16);

    HINTERNET hSession = WinHttpOpen(L"RudyLang/" RUDY_VERSION,
                                     WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                                     WINHTTP_NO_PROXY_NAME,
                                     WINHTTP_NO_PROXY_BYPASS, 0);
    if (!hSession) return false;

    // Set timeouts: 10s resolve, 10s connect, 15s send, 15s receive
    WinHttpSetTimeouts(hSession, 10000, 10000, 15000, 15000);

    HINTERNET hConnect = WinHttpConnect(hSession, wHost, urlComp.nPort, 0);
    if (!hConnect) {
        WinHttpCloseHandle(hSession);
        return false;
    }

    DWORD reqFlags = (urlComp.nScheme == INTERNET_SCHEME_HTTPS) ? WINHTTP_FLAG_SECURE : 0;
    HINTERNET hRequest = WinHttpOpenRequest(hConnect, wMethod, wPath,
                                           NULL, WINHTTP_NO_REFERER,
                                           WINHTTP_DEFAULT_ACCEPT_TYPES, reqFlags);
    if (!hRequest) {
        WinHttpCloseHandle(hConnect);
        WinHttpCloseHandle(hSession);
        return false;
    }

    // Add custom request headers
    if (IS_DICT(headersVal)) {
        ObjDict* hDict = AS_DICT(headersVal);
        for (int i = 0; i < hDict->capacity; i++) {
            if (hDict->entries[i].isOccupied) {
                char* k = valueToStringAlloc(hDict->entries[i].key);
                char* v = valueToStringAlloc(hDict->entries[i].value);
                char lineBuf[512];
                snprintf(lineBuf, sizeof(lineBuf), "%s: %s\r\n", k, v);
                wchar_t wLine[512];
                MultiByteToWideChar(CP_UTF8, 0, lineBuf, -1, wLine, 512);
                WinHttpAddRequestHeaders(hRequest, wLine, (DWORD)-1,
                                         WINHTTP_ADDREQ_FLAG_ADD | WINHTTP_ADDREQ_FLAG_REPLACE);
                free(k);
                free(v);
            }
        }
    }

    // If body is present and no Content-Type was set, default to application/json
    if (bodyLen > 0) {
        wchar_t defCt[] = L"Content-Type: application/json\r\n";
        WinHttpAddRequestHeaders(hRequest, defCt, (DWORD)-1, WINHTTP_ADDREQ_FLAG_ADD_IF_NEW);
    }

    BOOL sent = WinHttpSendRequest(hRequest, WINHTTP_NO_ADDITIONAL_HEADERS, 0,
                                   (LPVOID)body, (DWORD)bodyLen, (DWORD)bodyLen, 0);
    if (!sent || !WinHttpReceiveResponse(hRequest, NULL)) {
        WinHttpCloseHandle(hRequest);
        WinHttpCloseHandle(hConnect);
        WinHttpCloseHandle(hSession);
        return false;
    }

    DWORD statusCode = 0;
    DWORD scSize = sizeof(statusCode);
    WinHttpQueryHeaders(hRequest, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                        WINHTTP_HEADER_NAME_BY_INDEX, &statusCode, &scSize, WINHTTP_NO_HEADER_INDEX);
    *outStatus = (int)statusCode;

    // Status reason phrase
    wchar_t wReason[128] = {0};
    DWORD rSize = sizeof(wReason);
    if (WinHttpQueryHeaders(hRequest, WINHTTP_QUERY_STATUS_TEXT,
                            WINHTTP_HEADER_NAME_BY_INDEX, wReason, &rSize, WINHTTP_NO_HEADER_INDEX)) {
        WideCharToMultiByte(CP_UTF8, 0, wReason, -1, outReason, (int)reasonSize, NULL, NULL);
    } else {
        snprintf(outReason, reasonSize, "OK");
    }

    // Raw response headers
    DWORD hSize = 0;
    WinHttpQueryHeaders(hRequest, WINHTTP_QUERY_RAW_HEADERS_CRLF,
                        WINHTTP_HEADER_NAME_BY_INDEX, NULL, &hSize, WINHTTP_NO_HEADER_INDEX);
    if (GetLastError() == ERROR_INSUFFICIENT_BUFFER && hSize > 0) {
        wchar_t* wRawH = (wchar_t*)malloc(hSize);
        if (wRawH && WinHttpQueryHeaders(hRequest, WINHTTP_QUERY_RAW_HEADERS_CRLF,
                                         WINHTTP_HEADER_NAME_BY_INDEX, wRawH, &hSize, WINHTTP_NO_HEADER_INDEX)) {
            int utf8Len = WideCharToMultiByte(CP_UTF8, 0, wRawH, -1, NULL, 0, NULL, NULL);
            if (utf8Len > 0) {
                char* uH = (char*)malloc(utf8Len + 1);
                if (uH) {
                    WideCharToMultiByte(CP_UTF8, 0, wRawH, -1, uH, utf8Len, NULL, NULL);
                    uH[utf8Len] = '\0';
                    parseHttpHeadersString(uH, respHeaders);
                    free(uH);
                }
            }
            free(wRawH);
        }
    }

    // Read response body
    size_t cap = 8192;
    size_t total = 0;
    char* respBuf = (char*)malloc(cap);

    DWORD bytesRead = 0;
    char chunk[4096];
    while (WinHttpReadData(hRequest, chunk, sizeof(chunk), &bytesRead) && bytesRead > 0) {
        if (total + bytesRead + 1 > cap) {
            cap = (total + bytesRead + 1) * 2;
            respBuf = (char*)realloc(respBuf, cap);
        }
        memcpy(respBuf + total, chunk, bytesRead);
        total += bytesRead;
    }
    respBuf[total] = '\0';

    *outBody = respBuf;
    *outBodyLen = (int)total;

    WinHttpCloseHandle(hRequest);
    WinHttpCloseHandle(hConnect);
    WinHttpCloseHandle(hSession);
    return true;
}
#endif

static bool httpExecuteSocket(const char* method, const char* rawUrl,
                             const char* body, int bodyLen,
                             Value headersVal, int* outStatus,
                             char** outBody, int* outBodyLen,
                             ObjDict* respHeaders, char* outReason, size_t reasonSize) {
    ensureWinsock();

    const char* hostStart = rawUrl;
    bool isHttps = false;
    if (strncmp(rawUrl, "http://", 7) == 0) hostStart = rawUrl + 7;
    else if (strncmp(rawUrl, "https://", 8) == 0) {
        hostStart = rawUrl + 8;
        isHttps = true;
    }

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

    char portStr[16];
    snprintf(portStr, sizeof(portStr), "%d", isHttps ? 443 : 80);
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
        return false;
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
        return false;
    }
    freeaddrinfo(res);

    int optNodelay = 1;
    setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, (const char*)&optNodelay, sizeof(optNodelay));
#ifdef _WIN32
    DWORD sockTimeoutMs = 8000;
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, (const char*)&sockTimeoutMs, sizeof(sockTimeoutMs));
    setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, (const char*)&sockTimeoutMs, sizeof(sockTimeoutMs));
#else
    struct timeval sockTv;
    sockTv.tv_sec = 8;
    sockTv.tv_usec = 0;
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, (const void*)&sockTv, sizeof(sockTv));
    setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, (const void*)&sockTv, sizeof(sockTv));
#endif

    char customHeadersBuf[2048] = {0};
    size_t chPos = 0;
    bool hasContentType = false;
    if (IS_DICT(headersVal)) {
        ObjDict* d = AS_DICT(headersVal);
        for (int i = 0; i < d->capacity; i++) {
            if (d->entries[i].isOccupied) {
                char* k = valueToStringAlloc(d->entries[i].key);
                char* v = valueToStringAlloc(d->entries[i].value);
                if (_stricmp(k, "content-type") == 0) hasContentType = true;
                int n = snprintf(customHeadersBuf + chPos, sizeof(customHeadersBuf) - chPos, "%s: %s\r\n", k, v);
                if (n > 0) chPos += (size_t)n;
                free(k);
                free(v);
            }
        }
    }

    char reqHeader[4096];
    int headLen = 0;
    if (bodyLen > 0) {
        headLen = snprintf(reqHeader, sizeof(reqHeader),
            "%s %s HTTP/1.1\r\n"
            "Host: %s\r\n"
            "Connection: close\r\n"
            "User-Agent: RudyLang/%s\r\n"
            "Content-Length: %d\r\n"
            "%s"
            "%s\r\n",
            method, path, host, RUDY_VERSION, bodyLen,
            (hasContentType ? "" : "Content-Type: application/json\r\n"),
            customHeadersBuf);
    } else {
        headLen = snprintf(reqHeader, sizeof(reqHeader),
            "%s %s HTTP/1.1\r\n"
            "Host: %s\r\n"
            "Connection: close\r\n"
            "User-Agent: RudyLang/%s\r\n"
            "%s\r\n",
            method, path, host, RUDY_VERSION, customHeadersBuf);
    }

    send(sock, reqHeader, headLen, 0);
    if (bodyLen > 0 && body != NULL) {
        send(sock, body, bodyLen, 0);
    }

    size_t cap = 8192;
    size_t total = 0;
    char* response = (char*)malloc(cap);
    char chunkBuf[4096];
    int n;
    while ((n = recv(sock, chunkBuf, sizeof(chunkBuf), 0)) > 0) {
        if (total + n + 1 > cap) {
            cap = (total + n + 1) * 2;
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
        if (space) {
            statusCode = atoi(space + 1);
            char* reasonStart = strchr(space + 1, ' ');
            if (reasonStart) {
                char* lineEnd = strstr(reasonStart, "\r\n");
                if (lineEnd) {
                    int rLen = (int)(lineEnd - (reasonStart + 1));
                    if (rLen < (int)reasonSize) {
                        strncpy(outReason, reasonStart + 1, rLen);
                        outReason[rLen] = '\0';
                    }
                }
            }
        }
    }
    *outStatus = statusCode;

    char* headerEnd = strstr(response, "\r\n\r\n");
    if (headerEnd) {
        *headerEnd = '\0';
        char* firstLineEnd = strstr(response, "\r\n");
        if (firstLineEnd) {
            parseHttpHeadersString(firstLineEnd + 2, respHeaders);
        }
        const char* bodyStart = headerEnd + 4;
        int bLen = (int)(total - (bodyStart - response));
        char* bBuf = (char*)malloc(bLen + 1);
        memcpy(bBuf, bodyStart, bLen);
        bBuf[bLen] = '\0';
        *outBody = bBuf;
        *outBodyLen = bLen;
    } else {
        *outBody = (char*)malloc(1);
        (*outBody)[0] = '\0';
        *outBodyLen = 0;
    }

    free(response);
    return true;
}

static Value executeHttpRequest(const char* method, const char* rawUrl, Value bodyVal, Value headersVal) {
    char* bodyStr = NULL;
    int bodyLen = 0;
    bool freeBody = false;

    if (IS_STRING(bodyVal)) {
        ObjString* s = AS_STRING(bodyVal);
        bodyStr = s->chars;
        bodyLen = s->length;
    } else if (IS_DICT(bodyVal) || IS_LIST(bodyVal)) {
        bodyStr = valueToStringAlloc(bodyVal);
        bodyLen = (int)strlen(bodyStr);
        freeBody = true;
    }

    ObjDict* respHeaders = newDict();
    push(OBJ_VAL(respHeaders));

    int statusCode = 0;
    char* respBody = NULL;
    int respBodyLen = 0;
    char reasonPhrase[64] = "OK";

    bool success = false;

#ifdef _WIN32
    // Primary engine: WinHTTP (supports TLS 1.2/1.3, verified HTTPS, redirects)
    success = httpExecuteWinHttp(method, rawUrl, bodyStr, bodyLen, headersVal,
                                 &statusCode, &respBody, &respBodyLen,
                                 respHeaders, reasonPhrase, sizeof(reasonPhrase));
#endif

    // Fallback: standard socket engine
    if (!success) {
        success = httpExecuteSocket(method, rawUrl, bodyStr, bodyLen, headersVal,
                                    &statusCode, &respBody, &respBodyLen,
                                    respHeaders, reasonPhrase, sizeof(reasonPhrase));
    }

    if (freeBody && bodyStr != NULL) free(bodyStr);

    if (!success) {
        pop(); // respHeaders
        runtimeError("http.%s: Failed to connect to '%s'.", method, rawUrl);
        return NONE_VAL;
    }

    ObjDict* result = newDict();
    push(OBJ_VAL(result));

    ObjString* bodyObj = copyString(respBody ? respBody : "", respBodyLen);
    push(OBJ_VAL(bodyObj));

    dictSet(result, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("Response", 8)));
    dictSet(result, OBJ_VAL(copyString("status", 6)), INT_VAL(statusCode));
    dictSet(result, OBJ_VAL(copyString("status_code", 11)), INT_VAL(statusCode));
    dictSet(result, OBJ_VAL(copyString("ok", 2)), BOOL_VAL(statusCode >= 200 && statusCode < 300));
    dictSet(result, OBJ_VAL(copyString("body", 4)), OBJ_VAL(bodyObj));
    dictSet(result, OBJ_VAL(copyString("text", 4)), OBJ_VAL(bodyObj));
    dictSet(result, OBJ_VAL(copyString("content", 7)), OBJ_VAL(bodyObj));
    if (respBody != NULL) {
        free(respBody);
        respBody = NULL;
    }
    dictSet(result, OBJ_VAL(copyString("headers", 7)), OBJ_VAL(respHeaders));
    dictSet(result, OBJ_VAL(copyString("url", 3)), OBJ_VAL(copyString(rawUrl, (int)strlen(rawUrl))));
    dictSet(result, OBJ_VAL(copyString("reason", 6)), OBJ_VAL(copyString(reasonPhrase, (int)strlen(reasonPhrase))));

    pop(); // bodyObj
    pop(); // result
    pop(); // respHeaders
    return OBJ_VAL(result);
}

bool responseDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    (void)argCount; (void)args;
    if (!IS_DICT(receiver)) return false;
    ObjDict* d = AS_DICT(receiver);

    if (strcmp(methodName, "json") == 0) {
        Value textVal;
        if (!dictGetByCString(d, "text", &textVal) || !IS_STRING(textVal)) {
            *outResult = NONE_VAL;
            return true;
        }
        Value jsonArg[1] = { textVal };
        *outResult = jsonLoads(1, jsonArg);
        return true;
    }
    if (strcmp(methodName, "raise_for_status") == 0) {
        Value okVal, statusVal;
        if (dictGetByCString(d, "ok", &okVal) && !isTruthy(okVal)) {
            int64_t sc = (dictGetByCString(d, "status_code", &statusVal) && IS_INT(statusVal)) ? AS_INT(statusVal) : 0;
            runtimeError("HTTPError: %lld Client/Server Error", (long long)sc);
            *outResult = NONE_VAL;
            return true;
        }
        *outResult = NONE_VAL;
        return true;
    }
    return false;
}

// ----------------------------------------------------------------------------
// 3. Built-in HTTP Module Interface (GET, POST, PUT, DELETE, PATCH, HEAD, REQUEST)
// ----------------------------------------------------------------------------

static Value httpGet(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("http.get(url[, headers]) requires a URL string.");
        return NONE_VAL;
    }
    Value headers = (argc >= 2) ? args[1] : NONE_VAL;
    return executeHttpRequest("GET", AS_CSTRING(args[0]), NONE_VAL, headers);
}

static Value httpPost(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("http.post(url[, data, headers]) requires a URL string.");
        return NONE_VAL;
    }
    Value data = (argc >= 2) ? args[1] : NONE_VAL;
    Value headers = (argc >= 3) ? args[2] : NONE_VAL;
    return executeHttpRequest("POST", AS_CSTRING(args[0]), data, headers);
}

static Value httpPut(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("http.put(url[, data, headers]) requires a URL string.");
        return NONE_VAL;
    }
    Value data = (argc >= 2) ? args[1] : NONE_VAL;
    Value headers = (argc >= 3) ? args[2] : NONE_VAL;
    return executeHttpRequest("PUT", AS_CSTRING(args[0]), data, headers);
}

static Value httpDelete(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("http.delete(url[, headers]) requires a URL string.");
        return NONE_VAL;
    }
    Value headers = (argc >= 2) ? args[1] : NONE_VAL;
    return executeHttpRequest("DELETE", AS_CSTRING(args[0]), NONE_VAL, headers);
}

static Value httpPatch(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("http.patch(url[, data, headers]) requires a URL string.");
        return NONE_VAL;
    }
    Value data = (argc >= 2) ? args[1] : NONE_VAL;
    Value headers = (argc >= 3) ? args[2] : NONE_VAL;
    return executeHttpRequest("PATCH", AS_CSTRING(args[0]), data, headers);
}

static Value httpHead(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("http.head(url[, headers]) requires a URL string.");
        return NONE_VAL;
    }
    Value headers = (argc >= 2) ? args[1] : NONE_VAL;
    return executeHttpRequest("HEAD", AS_CSTRING(args[0]), NONE_VAL, headers);
}

static Value httpRequestNative(int argc, Value* args) {
    if (argc < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("http.request(method, url[, data, headers]) requires method and URL strings.");
        return NONE_VAL;
    }
    Value data = (argc >= 3) ? args[2] : NONE_VAL;
    Value headers = (argc >= 4) ? args[3] : NONE_VAL;
    return executeHttpRequest(AS_CSTRING(args[0]), AS_CSTRING(args[1]), data, headers);
}

void registerBuiltinNet(void) {
    ObjModule* sockMod = getOrCreateModule("socket");
    defineNativeInTable(&sockMod->globals, "create_connection", socketCreateConnection, 2);
    defineNativeInTable(&sockMod->globals, "create_server", socketCreateServer, 2);
    defineNativeInTable(&sockMod->globals, "accept", socketAccept, 1);
    defineNativeInTable(&sockMod->globals, "send", socketSend, 2);
    defineNativeInTable(&sockMod->globals, "sendall", socketSendAll, 2);
    defineNativeInTable(&sockMod->globals, "recv", socketRecv, -1);
    defineNativeInTable(&sockMod->globals, "close", socketClose, 1);
    defineNativeInTable(&sockMod->globals, "setblocking", socketSetBlocking, 2);
    defineNativeInTable(&sockMod->globals, "settimeout", socketSetTimeout, 2);
    defineNativeInTable(&sockMod->globals, "setnodelay", socketSetNoDelay, -1);
    defineNativeInTable(&sockMod->globals, "getpeername", socketGetPeerName, 1);
    defineNativeInTable(&sockMod->globals, "getsockname", socketGetSockName, 1);
    defineNativeInTable(&sockMod->globals, "poll", socketPoll, -1);

    ObjModule* httpMod = getOrCreateModule("http");
    defineNativeInTable(&httpMod->globals, "get", httpGet, -1);
    defineNativeInTable(&httpMod->globals, "post", httpPost, -1);
    defineNativeInTable(&httpMod->globals, "put", httpPut, -1);
    defineNativeInTable(&httpMod->globals, "delete", httpDelete, -1);
    defineNativeInTable(&httpMod->globals, "patch", httpPatch, -1);
    defineNativeInTable(&httpMod->globals, "head", httpHead, -1);
    defineNativeInTable(&httpMod->globals, "request", httpRequestNative, -1);

    ObjModule* reqMod = getOrCreateModule("requests");
    defineNativeInTable(&reqMod->globals, "get", httpGet, -1);
    defineNativeInTable(&reqMod->globals, "post", httpPost, -1);
    defineNativeInTable(&reqMod->globals, "put", httpPut, -1);
    defineNativeInTable(&reqMod->globals, "delete", httpDelete, -1);
    defineNativeInTable(&reqMod->globals, "patch", httpPatch, -1);
    defineNativeInTable(&reqMod->globals, "head", httpHead, -1);
    defineNativeInTable(&reqMod->globals, "request", httpRequestNative, -1);

    ObjDict* codes = newDict();
    push(OBJ_VAL(codes));
    dictSet(codes, OBJ_VAL(copyString("OK", 2)), INT_VAL(200));
    dictSet(codes, OBJ_VAL(copyString("CREATED", 7)), INT_VAL(201));
    dictSet(codes, OBJ_VAL(copyString("ACCEPTED", 8)), INT_VAL(202));
    dictSet(codes, OBJ_VAL(copyString("NO_CONTENT", 10)), INT_VAL(204));
    dictSet(codes, OBJ_VAL(copyString("MOVED_PERMANENTLY", 17)), INT_VAL(301));
    dictSet(codes, OBJ_VAL(copyString("FOUND", 5)), INT_VAL(302));
    dictSet(codes, OBJ_VAL(copyString("BAD_REQUEST", 11)), INT_VAL(400));
    dictSet(codes, OBJ_VAL(copyString("UNAUTHORIZED", 12)), INT_VAL(401));
    dictSet(codes, OBJ_VAL(copyString("FORBIDDEN", 9)), INT_VAL(403));
    dictSet(codes, OBJ_VAL(copyString("NOT_FOUND", 9)), INT_VAL(404));
    dictSet(codes, OBJ_VAL(copyString("INTERNAL_SERVER_ERROR", 21)), INT_VAL(500));
    dictSet(codes, OBJ_VAL(copyString("BAD_GATEWAY", 11)), INT_VAL(502));
    dictSet(codes, OBJ_VAL(copyString("SERVICE_UNAVAILABLE", 19)), INT_VAL(503));
    tableSet(&reqMod->globals, copyString("codes", 5), OBJ_VAL(codes));
    pop();
}
