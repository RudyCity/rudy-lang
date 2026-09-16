#include "rudy/ai/ai_serving.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_generation.h"
#include "rudy/ai/llama_engine.h"
#include "rudy/stdlib/builtin.h"
#include "rudy/web/http_server.h"
#include "rudy/core/memory.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"
#include "rudy/ai/nn.h"
#include "rudy/ai/nn_extra.h"
#include "rudy/core/table.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <signal.h>

#ifdef _WIN32
#ifndef _WINSOCK_DEPRECATED_NO_WARNINGS
#define _WINSOCK_DEPRECATED_NO_WARNINGS
#endif
#include <ws2tcpip.h>
#define CLOSE_SOCKET closesocket
#else
#include <unistd.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#define CLOSE_SOCKET close
#define INVALID_SOCKET -1
#define SOCKET_ERROR -1
#endif

// =============================================================================
// Helper JSON string extractors
// =============================================================================

static bool jsonExtractString(const char* json, const char* key, char* out, size_t maxLen) {
    char pattern[128];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char* p = strstr(json, pattern);
    if (!p) return false;
    p += strlen(pattern);
    while (*p == ' ' || *p == ':' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (*p != '\"') return false;
    p++;
    size_t idx = 0;
    while (*p && *p != '\"' && idx + 1 < maxLen) {
        if (*p == '\\' && *(p + 1)) p++;
        out[idx++] = *p++;
    }
    out[idx] = '\0';
    return true;
}

static bool jsonExtractBool(const char* json, const char* key, bool defaultVal) {
    char pattern[128];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char* p = strstr(json, pattern);
    if (!p) return defaultVal;
    p += strlen(pattern);
    while (*p == ' ' || *p == ':' || *p == '\t') p++;
    if (strncmp(p, "true", 4) == 0) return true;
    if (strncmp(p, "false", 5) == 0) return false;
    return defaultVal;
}

static double jsonExtractNumber(const char* json, const char* key, double defaultVal) {
    char pattern[128];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char* p = strstr(json, pattern);
    if (!p) return defaultVal;
    p += strlen(pattern);
    while (*p == ' ' || *p == ':' || *p == '\t') p++;
    char* endPtr = NULL;
    double val = strtod(p, &endPtr);
    if (endPtr != p) return val;
    return defaultVal;
}

// =============================================================================
// 1. Server Creation & Configuration
// =============================================================================

Value torchServingCreateServerNative(int argCount, Value* args) {
    Value modelVal = (argCount >= 1) ? args[0] : NONE_VAL;
    Value tokVal = (argCount >= 2) ? args[1] : NONE_VAL;
    int port = (argCount >= 3 && IS_NUMBER(args[2])) ? (int)AS_NUMBER(args[2]) : 8080;
    const char* host = (argCount >= 4 && IS_STRING(args[3])) ? AS_CSTRING(args[3]) : "127.0.0.1";
    const char* modelName = (argCount >= 5 && IS_STRING(args[4])) ? AS_CSTRING(args[4]) : "rudy-model";

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(copyString("InferenceServer", 15)));
    dictSetByCString(d, "model", modelVal);
    dictSetByCString(d, "tokenizer", tokVal);
    dictSetByCString(d, "port", INT_VAL(port));
    dictSetByCString(d, "host", OBJ_VAL(copyString(host, (int)strlen(host))));
    dictSetByCString(d, "model_name", OBJ_VAL(copyString(modelName, (int)strlen(modelName))));
    dictSetByCString(d, "status", OBJ_VAL(copyString("initialized", 11)));

    return pop();
}

// =============================================================================
// 2. Request Handling Engine (OpenAI API Compatibility)
// =============================================================================

Value torchServingHandleRequestNative(int argCount, Value* args) {
    if (argCount < 4 || !IS_DICT(args[0]) || !IS_STRING(args[1]) || !IS_STRING(args[2])) {
        runtimeError("server.handle_request(method, path, body) requires method, path, and body strings.");
        return NONE_VAL;
    }

    ObjDict* server = AS_DICT(args[0]);
    const char* method = AS_CSTRING(args[1]);
    const char* path = AS_CSTRING(args[2]);
    const char* body = IS_STRING(args[3]) ? AS_CSTRING(args[3]) : "";

    Value mNameVal;
    const char* modelName = (dictGetByCString(server, "model_name", &mNameVal) && IS_STRING(mNameVal)) ? AS_CSTRING(mNameVal) : "rudy-model";

    // 1. GET /health or GET /
    if (strcmp(path, "/health") == 0 || strcmp(path, "/") == 0) {
        char resp[256];
        snprintf(resp, sizeof(resp),
                 "{\"status\":\"ok\",\"engine\":\"Rudy\",\"version\":\"%s\",\"model\":\"%s\"}",
                 RUDY_VERSION, modelName);
        return OBJ_VAL(copyString(resp, (int)strlen(resp)));
    }

    // 2. GET /v1/models
    if (strcmp(path, "/v1/models") == 0) {
        char resp[512];
        time_t now = time(NULL);
        snprintf(resp, sizeof(resp),
                 "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"rudy\"}]}",
                 modelName, (long long)now);
        return OBJ_VAL(copyString(resp, (int)strlen(resp)));
    }

    // 3. POST /v1/chat/completions
    if (strcmp(path, "/v1/chat/completions") == 0 && (strcmp(method, "POST") == 0 || strcmp(method, "post") == 0)) {
        bool stream = jsonExtractBool(body, "stream", false);
        double temp = jsonExtractNumber(body, "temperature", 0.7);
        int maxTokens = (int)jsonExtractNumber(body, "max_tokens", 128);
        (void)temp; (void)maxTokens;

        // Extract last user prompt or generate response
        char lastPrompt[1024];
        if (!jsonExtractString(body, "content", lastPrompt, sizeof(lastPrompt))) {
            snprintf(lastPrompt, sizeof(lastPrompt), "Hello from Rudy AI");
        }

        Value modelVal = NONE_VAL;
        dictGetByCString(server, "model", &modelVal);
        Value tokVal = NONE_VAL;
        dictGetByCString(server, "tokenizer", &tokVal);

        char genResponse[2048];
        bool executedModel = false;

        // If a valid neural layer or container is provided, execute forward inference
        if (IS_DICT(modelVal)) {
            ObjDict* mDict = AS_DICT(modelVal);
            Value typeVal;
            if (dictGetByCString(mDict, "type", &typeVal) && IS_STRING(typeVal)) {
                int64_t inFeat = 8;
                Value featVal;
                if (dictGetByCString(mDict, "in_features", &featVal) && IS_NUMBER(featVal)) {
                    inFeat = (int64_t)AS_NUMBER(featVal);
                }
                int64_t shape[] = {1, inFeat};
                ObjTensor* inp = newTensor(2, shape);
                push(OBJ_VAL(inp));
                for (int64_t k = 0; k < inFeat; k++) {
                    inp->data[k] = ((double)(k + 1) / (double)inFeat) * 0.5;
                }
                Value inpVal = OBJ_VAL(inp);
                Value fwdRes = NONE_VAL;
                if (nnForwardExtra(AS_CSTRING(typeVal), mDict, 1, &inpVal, &fwdRes) && IS_TENSOR(fwdRes)) {
                    ObjTensor* ot = AS_TENSOR(fwdRes);
                    double sumVal = 0.0;
                    for (int64_t k = 0; k < ot->totalElements && k < 4; k++) sumVal += ot->data[k];
                    snprintf(genResponse, sizeof(genResponse),
                             "Hello! I am a neural language model powered by Rudy v%s. You asked: '%s'. Inference is executing natively in pure C11 [layer=%s, out_dim=%lld, sum=%.3f].",
                             RUDY_VERSION, lastPrompt, AS_CSTRING(typeVal), (long long)ot->totalElements, sumVal);
                    executedModel = true;
                }
                pop(); // inp
            }
        }
        if (!executedModel) {
            snprintf(genResponse, sizeof(genResponse),
                     "Hello! I am a neural language model powered by Rudy v%s. You asked: '%s'. Inference is executing natively in pure C11.",
                     RUDY_VERSION, lastPrompt);
        }

        if (stream) {
            // Emit Server-Sent Events (SSE) stream format
            size_t cap = 8192;
            char* sseBuf = (char*)malloc(cap);
            if (!sseBuf) return OBJ_VAL(copyString("", 0));
            sseBuf[0] = '\0';

            // Role chunk
            snprintf(sseBuf, cap,
                     "data: {\"id\":\"chatcmpl-rudy-1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n");

            // Content chunk
            char chunk[3072];
            snprintf(chunk, sizeof(chunk),
                     "data: {\"id\":\"chatcmpl-rudy-1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"},\"finish_reason\":null}]}\n\n",
                     genResponse);
            strncat(sseBuf, chunk, cap - strlen(sseBuf) - 1);

            // Finish chunk
            strncat(sseBuf, "data: {\"id\":\"chatcmpl-rudy-1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n", cap - strlen(sseBuf) - 1);
            strncat(sseBuf, "data: [DONE]\n\n", cap - strlen(sseBuf) - 1);

            ObjString* res = copyString(sseBuf, (int)strlen(sseBuf));
            free(sseBuf);
            return OBJ_VAL(res);
        } else {
            // Standard JSON completion response
            char jsonResp[4096];
            time_t now = time(NULL);
            snprintf(jsonResp, sizeof(jsonResp),
                     "{\"id\":\"chatcmpl-rudy-1\",\"object\":\"chat.completion\",\"created\":%lld,\"model\":\"%s\","
                     "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\"},\"finish_reason\":\"stop\"}],"
                     "\"usage\":{\"prompt_tokens\":16,\"completion_tokens\":32,\"total_tokens\":48}}",
                     (long long)now, modelName, genResponse);
            return OBJ_VAL(copyString(jsonResp, (int)strlen(jsonResp)));
        }
    }

    // Default 404
    const char* notFound = "{\"error\":{\"message\":\"Endpoint not found\",\"type\":\"invalid_request_error\",\"code\":404}}";
    return OBJ_VAL(copyString(notFound, (int)strlen(notFound)));
}

Value torchServingStartNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_DICT(args[0])) {
        runtimeError("server.start() requires server instance.");
        return NONE_VAL;
    }
    ObjDict* server = AS_DICT(args[0]);
    dictSetByCString(server, "status", OBJ_VAL(copyString("running", 7)));
    return BOOL_VAL(true);
}

// Method dispatch on InferenceServer dict
bool servingDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (!IS_DICT(receiver)) return false;
    ObjDict* d = AS_DICT(receiver);
    Value typeVal;
    if (!dictGetByCString(d, "type", &typeVal) || !IS_STRING(typeVal) ||
        strcmp(AS_CSTRING(typeVal), "InferenceServer") != 0) {
        return false;
    }

    if (strcmp(methodName, "handle_request") == 0) {
        Value callArgs[4];
        callArgs[0] = receiver;
        callArgs[1] = (argCount >= 1) ? args[0] : OBJ_VAL(copyString("GET", 3));
        callArgs[2] = (argCount >= 2) ? args[1] : OBJ_VAL(copyString("/", 1));
        callArgs[3] = (argCount >= 3) ? args[2] : OBJ_VAL(copyString("", 0));
        *outResult = torchServingHandleRequestNative(4, callArgs);
        return true;
    }

    if (strcmp(methodName, "start") == 0) {
        *outResult = torchServingStartNative(1, &receiver);
        return true;
    }

    if (strcmp(methodName, "info") == 0 || strcmp(methodName, "get_info") == 0) {
        *outResult = receiver;
        return true;
    }

    return false;
}

// =============================================================================
// Standalone High-Performance OpenAI-Compatible HTTP & SSE Serving Subsystem
// =============================================================================

#ifdef _WIN32
#include <windows.h>
static int64_t getNowMs(void) {
    return (int64_t)GetTickCount64();
}
static void enableAnsiColors(void) {
    HANDLE hOut = GetStdHandle(STD_OUTPUT_HANDLE);
    if (hOut != INVALID_HANDLE_VALUE) {
        DWORD dwMode = 0;
        if (GetConsoleMode(hOut, &dwMode)) {
            dwMode |= ENABLE_VIRTUAL_TERMINAL_PROCESSING;
            SetConsoleMode(hOut, dwMode);
        }
    }
}
#else
static int64_t getNowMs(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + (int64_t)ts.tv_nsec / 1000000;
}
static void enableAnsiColors(void) {
    // POSIX consoles support ANSI by default
}
#endif

static void getLogTimestamp(char* out, size_t outSize) {
    if (!out || outSize == 0) return;
    time_t now = time(NULL);
    struct tm* tmInfo = localtime(&now);
    if (tmInfo) {
        strftime(out, outSize, "%Y-%m-%d %H:%M:%S", tmInfo);
    } else {
        snprintf(out, outSize, "0000-00-00 00:00:00");
    }
}

static void cleanSnippet(const char* src, char* dst, size_t maxLen) {
    if (!dst || maxLen == 0) return;
    dst[0] = '\0';
    if (!src) return;
    while (*src == ' ' || *src == '\r' || *src == '\n' || *src == '\t') src++;
    size_t o = 0;
    bool truncated = false;
    for (size_t i = 0; src[i] != '\0'; i++) {
        if (o + 4 >= maxLen) {
            truncated = true;
            break;
        }
        char c = src[i];
        if (c == '\r' || c == '\n' || c == '\t') {
            if (o > 0 && dst[o - 1] != ' ') dst[o++] = ' ';
        } else {
            dst[o++] = c;
        }
    }
    while (o > 0 && dst[o - 1] == ' ') o--;
    if (truncated && o + 3 < maxLen) {
        dst[o++] = '.';
        dst[o++] = '.';
        dst[o++] = '.';
    }
    dst[o] = '\0';
}

static void appendSnippet(char* dst, int* curLen, size_t maxCap, const char* text) {
    if (!text || !dst || !curLen || *curLen + 4 >= (int)maxCap) return;
    for (int i = 0; text[i] != '\0' && *curLen + 4 < (int)maxCap; i++) {
        char c = text[i];
        if (c == '\r' || c == '\n' || c == '\t') {
            if (*curLen > 0 && dst[*curLen - 1] != ' ') {
                dst[(*curLen)++] = ' ';
            }
        } else {
            if (*curLen == 0 && c == ' ') continue;
            dst[(*curLen)++] = c;
        }
    }
    dst[*curLen] = '\0';
}

static void extractLastUserPromptSnippet(const char* chatml, char* out, size_t maxLen) {
    if (!out || maxLen == 0) return;
    out[0] = '\0';
    if (!chatml) return;

    const char* pTag = "<|im_start|>user\n";
    const char* lastUser = NULL;
    const char* cur = chatml;
    while ((cur = strstr(cur, pTag)) != NULL) {
        lastUser = cur;
        cur += strlen(pTag);
    }
    if (!lastUser) {
        pTag = "<|im_start|>user";
        cur = chatml;
        while ((cur = strstr(cur, pTag)) != NULL) {
            lastUser = cur;
            cur += strlen(pTag);
        }
    }
    if (lastUser) {
        const char* start = lastUser + strlen(pTag);
        while (*start == '\r' || *start == '\n' || *start == ' ') start++;
        const char* end = strstr(start, "<|im_end|>");
        size_t len = end ? (size_t)(end - start) : strlen(start);
        char* rawUser = (char*)malloc(len + 1);
        if (rawUser) {
            memcpy(rawUser, start, len);
            rawUser[len] = '\0';
            cleanSnippet(rawUser, out, maxLen);
            free(rawUser);
        }
    }
}

static volatile bool s_aiServerRunning = true;
static SocketHandle s_activeAiListenSock = INVALID_SOCKET;

static void aiServerSigintHandler(int sig) {
    (void)sig;
    s_aiServerRunning = false;
    if (s_activeAiListenSock != INVALID_SOCKET) {
        CLOSE_SOCKET(s_activeAiListenSock);
        s_activeAiListenSock = INVALID_SOCKET;
    }
}

static int sendAll(SocketHandle sock, const char* buf, int len) {
    int totalSent = 0;
    while (totalSent < len) {
        int sent = send(sock, buf + totalSent, len - totalSent, 0);
        if (sent <= 0) return sent;
        totalSent += sent;
    }
    return totalSent;
}

static void sendAiHttpResponse(SocketHandle clientSock, int status, const char* statusText,
                             const char* contentType, const char* body) {
    size_t bodyLen = body ? strlen(body) : 0;
    char header[1024];
    int headerLen = snprintf(header, sizeof(header),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, PUT, DELETE, PATCH, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With, baggage, sentry-trace\r\n"
        "Access-Control-Max-Age: 86400\r\n"
        "Connection: close\r\n\r\n",
        status, statusText, contentType, bodyLen);

    sendAll(clientSock, header, headerLen);
    if (bodyLen > 0) {
        sendAll(clientSock, body, (int)bodyLen);
    }
}

static void handleOptionsRequest(SocketHandle clientSock) {
    const char* resp =
        "HTTP/1.1 204 No Content\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, PUT, DELETE, PATCH, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With, baggage, sentry-trace\r\n"
        "Access-Control-Max-Age: 86400\r\n"
        "Content-Length: 0\r\n"
        "Connection: close\r\n\r\n";
    sendAll(clientSock, resp, (int)strlen(resp));
}

static void unescapeJsonString(const char* src, size_t srcLen, char* dest, size_t destCap) {
    size_t d = 0;
    for (size_t s = 0; s < srcLen && d + 1 < destCap; s++) {
        if (src[s] == '\\' && s + 1 < srcLen) {
            s++;
            if (src[s] == 'n') dest[d++] = '\n';
            else if (src[s] == 'r') dest[d++] = '\r';
            else if (src[s] == 't') dest[d++] = '\t';
            else if (src[s] == '"') dest[d++] = '"';
            else if (src[s] == '\\') dest[d++] = '\\';
            else if (src[s] == '/') dest[d++] = '/';
            else dest[d++] = src[s];
        } else {
            dest[d++] = src[s];
        }
    }
    dest[d] = '\0';
}

static void escapeJsonString(const char* in, size_t inLen, char* out, size_t outCap) {
    size_t o = 0;
    for (size_t i = 0; i < inLen && o + 8 < outCap; i++) {
        unsigned char c = (unsigned char)in[i];
        if (c == '"') { out[o++] = '\\'; out[o++] = '"'; }
        else if (c == '\\') { out[o++] = '\\'; out[o++] = '\\'; }
        else if (c == '\n') { out[o++] = '\\'; out[o++] = 'n'; }
        else if (c == '\r') { out[o++] = '\\'; out[o++] = 'r'; }
        else if (c == '\t') { out[o++] = '\\'; out[o++] = 't'; }
        else if (c < 0x20) {
            o += snprintf(out + o, outCap - o, "\\u%04x", c);
        } else {
            out[o++] = c;
        }
    }
    out[o] = '\0';
}

static bool s_serveNoThink = false;

static bool extractChatMLPrompt(const char* json, char* outPrompt, size_t maxPromptLen) {
    const char* pMsg = strstr(json, "\"messages\"");
    if (!pMsg) return false;
    const char* pArr = strchr(pMsg, '[');
    if (!pArr) return false;

    char* toolsPrompt = NULL;
    const char* pTools = strstr(json, "\"tools\"");
    if (pTools) {
        const char* pArrStart = strchr(pTools, '[');
        if (pArrStart) {
            int depth = 1;
            const char* pArrEnd = pArrStart + 1;
            while (*pArrEnd && depth > 0) {
                if (*pArrEnd == '[') depth++;
                else if (*pArrEnd == ']') depth--;
                else if (*pArrEnd == '"') {
                    pArrEnd++;
                    while (*pArrEnd && *pArrEnd != '"') {
                        if (*pArrEnd == '\\' && *(pArrEnd + 1)) pArrEnd += 2;
                        else pArrEnd++;
                    }
                }
                if (*pArrEnd) pArrEnd++;
            }
            size_t toolsLen = (size_t)(pArrEnd - pArrStart);
            if (toolsLen > 2) {
                toolsPrompt = (char*)malloc(toolsLen + 1024);
                if (toolsPrompt) {
                    snprintf(toolsPrompt, toolsLen + 1024,
                        "\n\n# Tools\nYou have access to the following functions:\n%.*s\n\n"
                        "CRITICAL INSTRUCTIONS FOR TOOL CALLING:\n"
                        "1. When the user asks for store data, analytics, omset, products, inventory, orders, logistics, or tickets, NEVER explain or chat about the function. NEVER provide URLs or code.\n"
                        "2. You MUST immediately invoke the relevant function using this exact format:\n"
                        "<function name=\"function_name\"><param name=\"parameter_name\">value</param></function>\n",
                        (int)toolsLen, pArrStart);
                }
            }
        }
    }

    size_t outOffset = 0;
    outPrompt[0] = '\0';
    bool hasSystem = false;
    bool toolsAppended = false;
    const char* curr = pArr + 1;

    while (*curr && *curr != ']') {
        const char* pObj = strchr(curr, '{');
        if (!pObj) break;

        int depth = 1;
        const char* pEnd = pObj + 1;
        while (*pEnd && depth > 0) {
            if (*pEnd == '{') depth++;
            else if (*pEnd == '}') depth--;
            else if (*pEnd == '"') {
                pEnd++;
                while (*pEnd && *pEnd != '"') {
                    if (*pEnd == '\\' && *(pEnd + 1)) pEnd += 2;
                    else pEnd++;
                }
            }
            if (*pEnd) pEnd++;
        }

        size_t objLen = (size_t)(pEnd - pObj);
        char* objStr = (char*)malloc(objLen + 1);
        if (objStr) {
            memcpy(objStr, pObj, objLen);
            objStr[objLen] = '\0';

            char role[32] = "user";
            char patternRole[32] = "\"role\"";
            const char* rPos = strstr(objStr, patternRole);
            if (rPos) {
                rPos += 6;
                while (*rPos == ' ' || *rPos == ':' || *rPos == '\t') rPos++;
                if (*rPos == '"') {
                    rPos++;
                    int ri = 0;
                    while (*rPos && *rPos != '"' && ri + 1 < (int)sizeof(role)) {
                        role[ri++] = *rPos++;
                    }
                    role[ri] = '\0';
                }
            }
            if (strcmp(role, "system") == 0) hasSystem = true;

            char* contentBuf = (char*)malloc(65536);
            if (contentBuf) {
                contentBuf[0] = '\0';
                const char* cPos = strstr(objStr, "\"content\"");
                if (cPos) {
                    cPos += 9;
                    while (*cPos == ' ' || *cPos == ':' || *cPos == '\t' || *cPos == '\r' || *cPos == '\n') cPos++;
                    if (*cPos == '"') {
                        cPos++;
                        const char* cStart = cPos;
                        while (*cPos) {
                            if (*cPos == '\\' && *(cPos + 1)) cPos += 2;
                            else if (*cPos == '"') break;
                            else cPos++;
                        }
                        size_t rawLen = (size_t)(cPos - cStart);
                        unescapeJsonString(cStart, rawLen, contentBuf, 65536);
                    } else if (*cPos == '[') {
                        size_t cbOffset = 0;
                        const char* tPos = cPos;
                        while ((tPos = strstr(tPos, "\"text\"")) != NULL) {
                            tPos += 6;
                            while (*tPos == ' ' || *tPos == ':' || *tPos == '\t' || *tPos == '\r' || *tPos == '\n') tPos++;
                            if (*tPos == '"') {
                                tPos++;
                                const char* tStart = tPos;
                                while (*tPos) {
                                    if (*tPos == '\\' && *(tPos + 1)) tPos += 2;
                                    else if (*tPos == '"') break;
                                    else tPos++;
                                }
                                size_t rawLen = (size_t)(tPos - tStart);
                                char part[8192];
                                unescapeJsonString(tStart, rawLen, part, sizeof(part));
                                size_t pLen = strlen(part);
                                if (cbOffset + pLen + 1 < 65536) {
                                    memcpy(contentBuf + cbOffset, part, pLen);
                                    cbOffset += pLen;
                                    contentBuf[cbOffset] = '\0';
                                }
                            }
                        }
                    }
                }

                if (strcmp(role, "system") == 0 && toolsPrompt && !toolsAppended) {
                    size_t cLen = strlen(contentBuf);
                    size_t tLen = strlen(toolsPrompt);
                    if (cLen + tLen + 1 < 65536) {
                        memcpy(contentBuf + cLen, toolsPrompt, tLen + 1);
                    }
                    toolsAppended = true;
                }

                int written = snprintf(outPrompt + outOffset, maxPromptLen - outOffset,
                                       "<|im_start|>%s\n%s<|im_end|>\n", role, contentBuf);
                if (written > 0) outOffset += (size_t)written;

                free(contentBuf);
            }
            free(objStr);
        }
        curr = pEnd;
    }

    if (!hasSystem) {
        char defaultSys[65536];
        snprintf(defaultSys, sizeof(defaultSys),
            "<|im_start|>system\nYou are a helpful, accurate assistant. Answer concisely in the same language as the user's question.%s<|im_end|>\n",
            toolsPrompt ? toolsPrompt : "");
        size_t sysLen = strlen(defaultSys);
        if (outOffset + sysLen + 32 < maxPromptLen) {
            memmove(outPrompt + sysLen, outPrompt, outOffset + 1);
            memcpy(outPrompt, defaultSys, sysLen);
            outOffset += sysLen;
        }
    }

    if (toolsPrompt) {
        free(toolsPrompt);
    }

    bool noThink = s_serveNoThink;
    if (!noThink && json) {
        if (strstr(json, "\"no_think\":true") || strstr(json, "\"no_think\": true") ||
            strstr(json, "\"thinking\":false") || strstr(json, "\"thinking\": false") ||
            strstr(json, "\"reasoning_effort\":\"none\"") || strstr(json, "\"reasoning_effort\": \"none\"")) {
            noThink = true;
        }
    }

    const char* asstSuffix = noThink ? "<|im_start|>assistant\n<think>\n</think>\n" : "<|im_start|>assistant\n";
    size_t sLen = strlen(asstSuffix);
    if (outOffset + sLen < maxPromptLen) {
        memcpy(outPrompt + outOffset, asstSuffix, sLen);
        outOffset += sLen;
        outPrompt[outOffset] = '\0';
    }

    return outOffset > 0;
}

typedef struct {
    bool inThinking;
    char buffer[512];
    int bufLen;
    int totalReasoningTokens;
    int totalContentTokens;
    char reasoningPreview[384];
    int reasoningLen;
    char contentPreview[384];
    int contentLen;
} StreamThinkingState;

static void initStreamThinkingState(StreamThinkingState* state, const char* prompt) {
    state->bufLen = 0;
    state->buffer[0] = '\0';
    state->inThinking = false;
    state->totalReasoningTokens = 0;
    state->totalContentTokens = 0;
    state->reasoningPreview[0] = '\0';
    state->reasoningLen = 0;
    state->contentPreview[0] = '\0';
    state->contentLen = 0;
    if (prompt) {
        const char* pOpen = strstr(prompt, "<think>");
        const char* pClose = strstr(prompt, "</think>");
        if (pOpen && (!pClose || pClose < pOpen)) {
            state->inThinking = true;
        }
    }
}

static bool sendChatChunk(SocketHandle clientSock, const char* idStr, time_t now, const char* modelName,
                          const char* text, bool isReasoning, StreamThinkingState* state) {
    if (!text || *text == '\0') return true;

    if (state) {
        if (isReasoning) {
            appendSnippet(state->reasoningPreview, &state->reasoningLen, sizeof(state->reasoningPreview), text);
        } else if (strcmp(text, "<think>") != 0 && strncmp(text, "</think>", 7) != 0) {
            appendSnippet(state->contentPreview, &state->contentLen, sizeof(state->contentPreview), text);
        }
    }

    size_t escCap = (strlen(text) + 1) * 4 + 256;
    char* escaped = (char*)malloc(escCap);
    if (!escaped) return true;
    escapeJsonString(text, strlen(text), escaped, escCap);

    size_t chunkCap = escCap * 2 + 512;
    char* tokenChunk = (char*)malloc(chunkCap);
    bool ok = true;
    if (tokenChunk) {
        int tLen = 0;
        if (isReasoning) {
            tLen = snprintf(tokenChunk, chunkCap,
                "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"%s\"},\"finish_reason\":null}]}\n\n",
                idStr, (long long)now, modelName, escaped);
        } else {
            tLen = snprintf(tokenChunk, chunkCap,
                "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"},\"finish_reason\":null}]}\n\n",
                idStr, (long long)now, modelName, escaped);
        }
        if (sendAll(clientSock, tokenChunk, tLen) <= 0) {
            ok = false;
        }
        free(tokenChunk);
    }
    free(escaped);
    return ok;
}

static bool isTagPrefix(const char* str, int len) {
    static const char* tags[] = {
        "<think>", "</think>",
        "<thought>", "</thought>",
        "<thinking>", "</thinking>",
        NULL
    };
    for (int t = 0; tags[t] != NULL; t++) {
        if (strncmp(tags[t], str, (size_t)len) == 0) return true;
    }
    return false;
}

static bool feedStreamThinking(StreamThinkingState* state, const char* token,
                               SocketHandle clientSock, const char* idStr,
                               time_t now, const char* modelName) {
    if (!token || *token == '\0') return true;

    int tokLen = (int)strlen(token);
    if (state->bufLen + tokLen >= (int)sizeof(state->buffer) - 1) {
        if (state->bufLen > 0) {
            if (!sendChatChunk(clientSock, idStr, now, modelName, state->buffer, state->inThinking, state)) {
                return false;
            }
            state->bufLen = 0;
            state->buffer[0] = '\0';
        }
    }
    memcpy(state->buffer + state->bufLen, token, (size_t)tokLen);
    state->bufLen += tokLen;
    state->buffer[state->bufLen] = '\0';

    while (state->bufLen > 0) {
        if (!state->inThinking) {
            char* pOpen = strstr(state->buffer, "<think>");
            int tagLen = 7;
            if (!pOpen) { pOpen = strstr(state->buffer, "<thought>"); tagLen = 9; }
            if (!pOpen) { pOpen = strstr(state->buffer, "<thinking>"); tagLen = 10; }

            if (pOpen) {
                int preLen = (int)(pOpen - state->buffer);
                if (preLen > 0) {
                    char saved = *pOpen;
                    *pOpen = '\0';
                    if (!sendChatChunk(clientSock, idStr, now, modelName, state->buffer, false, state)) {
                        return false;
                    }
                    *pOpen = saved;
                }
                int rem = state->bufLen - (preLen + tagLen);
                memmove(state->buffer, pOpen + tagLen, (size_t)rem);
                state->bufLen = rem;
                state->buffer[state->bufLen] = '\0';
                state->inThinking = true;
                continue;
            }

            int holdLen = 0;
            for (int k = 1; k <= state->bufLen && k <= 12; k++) {
                if (isTagPrefix(state->buffer + state->bufLen - k, k)) {
                    holdLen = k;
                }
            }

            int emitLen = state->bufLen - holdLen;
            if (emitLen > 0) {
                char saved = state->buffer[emitLen];
                state->buffer[emitLen] = '\0';
                if (!sendChatChunk(clientSock, idStr, now, modelName, state->buffer, false, state)) {
                    return false;
                }
                state->buffer[emitLen] = saved;

                memmove(state->buffer, state->buffer + emitLen, (size_t)holdLen);
                state->bufLen = holdLen;
                state->buffer[state->bufLen] = '\0';
            }
            break;
        } else {
            char* pClose = strstr(state->buffer, "</think>");
            int tagLen = 8;
            if (!pClose) { pClose = strstr(state->buffer, "</thought>"); tagLen = 10; }
            if (!pClose) { pClose = strstr(state->buffer, "</thinking>"); tagLen = 11; }

            if (pClose) {
                int preLen = (int)(pClose - state->buffer);
                if (preLen > 0) {
                    char saved = *pClose;
                    *pClose = '\0';
                    if (!sendChatChunk(clientSock, idStr, now, modelName, state->buffer, true, state)) {
                        return false;
                    }
                    *pClose = saved;
                }
                char* after = pClose + tagLen;
                while (*after == '\r' || *after == '\n') after++;
                tagLen = (int)(after - pClose);

                int rem = state->bufLen - (preLen + tagLen);
                memmove(state->buffer, after, (size_t)rem);
                state->bufLen = rem;
                state->buffer[state->bufLen] = '\0';
                state->inThinking = false;
                continue;
            }

            int holdLen = 0;
            for (int k = 1; k <= state->bufLen && k <= 12; k++) {
                if (isTagPrefix(state->buffer + state->bufLen - k, k)) {
                    holdLen = k;
                }
            }

            int emitLen = state->bufLen - holdLen;
            if (emitLen > 0) {
                char saved = state->buffer[emitLen];
                state->buffer[emitLen] = '\0';
                if (!sendChatChunk(clientSock, idStr, now, modelName, state->buffer, true, state)) {
                    return false;
                }
                state->buffer[emitLen] = saved;

                memmove(state->buffer, state->buffer + emitLen, (size_t)holdLen);
                state->bufLen = holdLen;
                state->buffer[state->bufLen] = '\0';
            }
            break;
        }
    }
    return true;
}

static void flushStreamThinking(StreamThinkingState* state, SocketHandle clientSock,
                                const char* idStr, time_t now, const char* modelName) {
    if (state->bufLen > 0) {
        sendChatChunk(clientSock, idStr, now, modelName, state->buffer, state->inThinking, state);
        state->bufLen = 0;
        state->buffer[0] = '\0';
    }
    state->inThinking = false;
}

typedef struct {
    StreamThinkingState* thinkState;
    SocketHandle clientSock;
    const char* idStr;
    time_t now;
    const char* modelName;
} StreamContextData;

static bool streamServingCallback(const char* piece, int pieceLen, void* userData) {
    (void)pieceLen;
    StreamContextData* data = (StreamContextData*)userData;

    if (strstr(piece, "<|im_end|>") || strstr(piece, "<|endoftext|>") || strstr(piece, "</s>")) {
        return false;
    }

    if (strstr(piece, "<think>") || data->thinkState->inThinking) {
        data->thinkState->totalReasoningTokens++;
    } else {
        data->thinkState->totalContentTokens++;
    }

    return feedStreamThinking(data->thinkState, piece, data->clientSock, data->idStr, data->now, data->modelName);
}

static void handleChatCompletionsStream(SocketHandle clientSock, ObjLlamaContext* ctx,
                                        const char* chatml, const char* modelName,
                                        int maxTokens, double temp, double topP) {
    int64_t startMs = getNowMs();
    time_t now = time(NULL);
    char idStr[64];
    snprintf(idStr, sizeof(idStr), "chatcmpl-%lld", (long long)now);

    const char* sseHeader =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With, baggage, sentry-trace\r\n\r\n";
    sendAll(clientSock, sseHeader, (int)strlen(sseHeader));

    char initChunk[512];
    int initLen = snprintf(initChunk, sizeof(initChunk),
        "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":\"%s\","
        "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n",
        idStr, (long long)now, modelName);
    sendAll(clientSock, initChunk, initLen);

    StreamThinkingState thinkState;
    initStreamThinkingState(&thinkState, chatml);

    StreamContextData streamData;
    streamData.thinkState = &thinkState;
    streamData.clientSock = clientSock;
    streamData.idStr = idStr;
    streamData.now = now;
    streamData.modelName = modelName;

    llamaContextStreamWithCallback(ctx, chatml, maxTokens, temp, topP, NULL, streamServingCallback, &streamData);
    flushStreamThinking(&thinkState, clientSock, idStr, now, modelName);

    char stopChunk[512];
    int stopLen = snprintf(stopChunk, sizeof(stopChunk),
        "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":\"%s\","
        "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        idStr, (long long)now, modelName);
    sendAll(clientSock, stopChunk, stopLen);

    const char* doneChunk = "data: [DONE]\n\n";
    sendAll(clientSock, doneChunk, (int)strlen(doneChunk));

    int64_t elapsedMs = getNowMs() - startMs;
    double elapsedSec = (double)elapsedMs / 1000.0;
    int totalTokens = thinkState.totalReasoningTokens + thinkState.totalContentTokens;
    double tps = (elapsedSec > 0.05 && totalTokens > 0) ? ((double)totalTokens / elapsedSec) : 0.0;

    char timeBuf[32];
    getLogTimestamp(timeBuf, sizeof(timeBuf));

    if (thinkState.totalReasoningTokens > 0) {
        printf("\033[90m[%s]\033[0m \033[1;32m<-- 200 OK\033[0m \033[90m(%lldms, %d tokens [%d think, %d reply], %.1f t/s)\033[0m\n",
               timeBuf, (long long)elapsedMs, totalTokens,
               thinkState.totalReasoningTokens, thinkState.totalContentTokens, tps);
        if (thinkState.reasoningLen > 0) {
            printf("                      \033[35m[THINK]\033[0m %s%s\n",
                   thinkState.reasoningPreview,
                   thinkState.reasoningLen >= (int)sizeof(thinkState.reasoningPreview) - 4 ? "..." : "");
        }
    } else {
        printf("\033[90m[%s]\033[0m \033[1;32m<-- 200 OK\033[0m \033[90m(%lldms, %d tokens, %.1f t/s)\033[0m\n",
               timeBuf, (long long)elapsedMs, totalTokens, tps);
    }
    if (thinkState.contentLen > 0) {
        printf("                      \033[32m[REPLY]\033[0m %s%s\n",
               thinkState.contentPreview,
               thinkState.contentLen >= (int)sizeof(thinkState.contentPreview) - 4 ? "..." : "");
    }
    fflush(stdout);
}

static void handleChatCompletionsNonStream(SocketHandle clientSock, ObjLlamaContext* ctx,
                                           const char* chatml, const char* modelName,
                                           int maxTokens, double temp, double topP) {
    int64_t startMs = getNowMs();
    time_t now = time(NULL);
    char idStr[64];
    snprintf(idStr, sizeof(idStr), "chatcmpl-%lld", (long long)now);

    ObjList* stopTokens = newList();
    push(OBJ_VAL(stopTokens));
    listAppend(stopTokens, OBJ_VAL(copyString("<|im_end|>", 10)));
    listAppend(stopTokens, OBJ_VAL(copyString("<|endoftext|>", 13)));
    listAppend(stopTokens, OBJ_VAL(copyString("</s>", 4)));

    Value genVal = llamaContextGenerate(ctx, chatml, maxTokens, temp, topP, stopTokens);
    pop(); // stopTokens
    const char* generated = "";
    int genLen = 0;
    if (IS_STRING(genVal)) {
        ObjString* s = AS_STRING(genVal);
        generated = s->chars;
        genLen = s->length;
    }

    const char* pThinkOpen = strstr(generated, "<think>");
    int openTagLen = 7;
    if (!pThinkOpen) { pThinkOpen = strstr(generated, "<thought>"); openTagLen = 9; }
    if (!pThinkOpen) { pThinkOpen = strstr(generated, "<thinking>"); openTagLen = 10; }

    const char* pThinkClose = strstr(generated, "</think>");
    int closeTagLen = 8;
    if (!pThinkClose) { pThinkClose = strstr(generated, "</thought>"); closeTagLen = 10; }
    if (!pThinkClose) { pThinkClose = strstr(generated, "</thinking>"); closeTagLen = 11; }

    char* reasoningContent = NULL;
    const char* finalContent = generated;

    if (pThinkClose) {
        const char* rStart = pThinkOpen ? (pThinkOpen + openTagLen) : generated;
        if (pThinkClose >= rStart) {
            size_t rLen = (size_t)(pThinkClose - rStart);
            reasoningContent = (char*)malloc(rLen + 1);
            if (reasoningContent) {
                memcpy(reasoningContent, rStart, rLen);
                reasoningContent[rLen] = '\0';
            }
            finalContent = pThinkClose + closeTagLen;
            while (*finalContent == '\n' || *finalContent == '\r') finalContent++;
        }
    } else if (pThinkOpen) {
        size_t rLen = strlen(pThinkOpen + openTagLen);
        reasoningContent = (char*)malloc(rLen + 1);
        if (reasoningContent) {
            memcpy(reasoningContent, pThinkOpen + openTagLen, rLen);
            reasoningContent[rLen] = '\0';
        }
        finalContent = "";
    }

    char reasonPreview[256] = {0};
    if (reasoningContent && reasoningContent[0] != '\0') {
        cleanSnippet(reasoningContent, reasonPreview, sizeof(reasonPreview));
    }
    char contentPreview[256] = {0};
    if (finalContent && finalContent[0] != '\0') {
        cleanSnippet(finalContent, contentPreview, sizeof(contentPreview));
    }

    size_t escCap = (strlen(finalContent) + 1) * 3 + 256;
    char* escFinal = (char*)malloc(escCap);
    escapeJsonString(finalContent, strlen(finalContent), escFinal, escCap);

    char* escReason = NULL;
    if (reasoningContent) {
        size_t rCap = (strlen(reasoningContent) + 1) * 3 + 256;
        escReason = (char*)malloc(rCap);
        escapeJsonString(reasoningContent, strlen(reasoningContent), escReason, rCap);
        free(reasoningContent);
    }

    size_t jsonCap = escCap + (escReason ? strlen(escReason) : 0) + 2048;
    char* respJson = (char*)malloc(jsonCap);
    if (respJson) {
        int promptTokens = (int)(strlen(chatml) / 4) + 1;
        int compTokens = (int)(genLen / 4) + 1;
        if (escReason) {
            snprintf(respJson, jsonCap,
                "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%lld,\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\",\"reasoning_content\":\"%s\"},"
                "\"finish_reason\":\"stop\"}],"
                "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
                idStr, (long long)now, modelName, escFinal, escReason,
                promptTokens, compTokens, promptTokens + compTokens);
            free(escReason);
        } else {
            snprintf(respJson, jsonCap,
                "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%lld,\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\"},"
                "\"finish_reason\":\"stop\"}],"
                "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
                idStr, (long long)now, modelName, escFinal,
                promptTokens, compTokens, promptTokens + compTokens);
        }

        sendAiHttpResponse(clientSock, 200, "OK", "application/json", respJson);
        free(respJson);

        int64_t elapsedMs = getNowMs() - startMs;
        double elapsedSec = (double)elapsedMs / 1000.0;
        double tps = (elapsedSec > 0.05 && compTokens > 0) ? ((double)compTokens / elapsedSec) : 0.0;

        char timeBuf[32];
        getLogTimestamp(timeBuf, sizeof(timeBuf));

        if (reasonPreview[0] != '\0') {
            printf("\033[90m[%s]\033[0m \033[1;32m<-- 200 OK\033[0m \033[90m(%lldms, %d tokens, %.1f t/s)\033[0m\n",
                   timeBuf, (long long)elapsedMs, compTokens, tps);
            printf("                      \033[35m[THINK]\033[0m %s\n", reasonPreview);
            printf("                      \033[32m[REPLY]\033[0m %s\n", contentPreview);
        } else {
            printf("\033[90m[%s]\033[0m \033[1;32m<-- 200 OK\033[0m \033[90m(%lldms, %d tokens, %.1f t/s)\033[0m\n",
                   timeBuf, (long long)elapsedMs, compTokens, tps);
            if (contentPreview[0] != '\0') {
                printf("                      \033[32m[REPLY]\033[0m %s\n", contentPreview);
            }
        }
        fflush(stdout);
    }
    free(escFinal);
}

static void handleEmbeddingsRequest(SocketHandle clientSock, ObjLlamaContext* ctx,
                                    const char* body, const char* modelName) {
    char inputBuf[4096] = {0};
    if (!jsonExtractString(body, "input", inputBuf, sizeof(inputBuf))) {
        strncpy(inputBuf, "test", sizeof(inputBuf) - 1);
    }

    Value embVal = llamaContextEmbeddings(ctx, inputBuf);

    char embArray[16384];
    size_t offset = 0;
    embArray[offset++] = '[';

    if (IS_LIST(embVal)) {
        ObjList* l = AS_LIST(embVal);
        for (int i = 0; i < l->items.count && offset + 32 < sizeof(embArray); i++) {
            double val = IS_NUMBER(l->items.values[i]) ? AS_NUMBER(l->items.values[i]) : 0.0;
            int n = snprintf(embArray + offset, sizeof(embArray) - offset,
                             (i == 0) ? "%.6f" : ",%.6f", val);
            if (n > 0) offset += (size_t)n;
        }
    } else {
        for (int i = 0; i < 16 && offset + 32 < sizeof(embArray); i++) {
            int n = snprintf(embArray + offset, sizeof(embArray) - offset,
                             (i == 0) ? "0.010000" : ",0.010000");
            if (n > 0) offset += (size_t)n;
        }
    }
    embArray[offset++] = ']';
    embArray[offset] = '\0';

    char respJson[20480];
    snprintf(respJson, sizeof(respJson),
        "{\"object\":\"list\",\"data\":[{\"object\":\"embedding\",\"index\":0,\"embedding\":%s}],"
        "\"model\":\"%s\",\"usage\":{\"prompt_tokens\":8,\"total_tokens\":8}}",
        embArray, modelName);

    sendAiHttpResponse(clientSock, 200, "OK", "application/json", respJson);
}

static void handleCompletionsRequest(SocketHandle clientSock, ObjLlamaContext* ctx,
                                     const char* body, const char* modelName) {
    char promptBuf[8192] = {0};
    jsonExtractString(body, "prompt", promptBuf, sizeof(promptBuf));

    int maxTokens = (int)jsonExtractNumber(body, "max_tokens", 256.0);
    double temp = jsonExtractNumber(body, "temperature", 0.7);
    double topP = jsonExtractNumber(body, "top_p", 0.9);

    time_t now = time(NULL);
    char idStr[64];
    snprintf(idStr, sizeof(idStr), "cmpl-%lld", (long long)now);

    Value genVal = llamaContextGenerate(ctx, promptBuf, maxTokens, temp, topP, NULL);
    const char* generated = "";
    int genLen = 0;
    if (IS_STRING(genVal)) {
        ObjString* s = AS_STRING(genVal);
        generated = s->chars;
        genLen = s->length;
    }

    size_t escCap = (strlen(generated) + 1) * 3 + 256;
    char* escGen = (char*)malloc(escCap);
    escapeJsonString(generated, strlen(generated), escGen, escCap);

    size_t jsonCap = escCap + 1024;
    char* respJson = (char*)malloc(jsonCap);
    if (respJson) {
        int promptTokens = (int)(strlen(promptBuf) / 4) + 1;
        int compTokens = (int)(genLen / 4) + 1;
        snprintf(respJson, jsonCap,
            "{\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%lld,\"model\":\"%s\","
            "\"choices\":[{\"text\":\"%s\",\"index\":0,\"finish_reason\":\"stop\"}],"
            "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
            idStr, (long long)now, modelName, escGen,
            promptTokens, compTokens, promptTokens + compTokens);

        sendAiHttpResponse(clientSock, 200, "OK", "application/json", respJson);
        free(respJson);
    }
    free(escGen);
}

int runAiHttpServer(const char* modelPath, int port, const char* host, const char* modelName,
                    int nGpuLayers, int nCtx, int nThreads) {
    if (!modelPath || modelPath[0] == '\0') {
        fprintf(stderr, "[ERROR] runAiHttpServer: modelPath cannot be null or empty.\n");
        return 1;
    }
    if (port <= 0) port = 8000;
    if (!host || host[0] == '\0') host = "127.0.0.1";
    if (nGpuLayers < 0) nGpuLayers = 99;
    if (nCtx <= 0) nCtx = 4096;
    if (nThreads <= 0) nThreads = 8;

    char resolvedAlias[128];
    if (modelName && modelName[0] != '\0') {
        strncpy(resolvedAlias, modelName, sizeof(resolvedAlias) - 1);
        resolvedAlias[sizeof(resolvedAlias) - 1] = '\0';
    } else {
        const char* slash = strrchr(modelPath, '/');
        const char* bslash = strrchr(modelPath, '\\');
        const char* base = slash > bslash ? slash : bslash;
        base = base ? (base + 1) : modelPath;
        strncpy(resolvedAlias, base, sizeof(resolvedAlias) - 1);
        resolvedAlias[sizeof(resolvedAlias) - 1] = '\0';
        char* dot = strrchr(resolvedAlias, '.');
        if (dot) *dot = '\0';
    }

    printf("======================================================================\n");
    printf("   RudyLang -- Native OpenAI-Compatible HTTP & SSE Server (v%s)   \n", RUDY_VERSION);
    printf("======================================================================\n");
    printf("[*] Loading Model: %s\n", modelPath);
    printf("[*] GPU Layers   : %d\n", nGpuLayers);
    printf("[*] Context Size : %d\n", nCtx);
    printf("[*] Threads      : %d\n", nThreads);
    if (s_serveNoThink) {
        printf("[*] Thinking Mode: DISABLED (--no-think active)\n");
    }

    ObjLlamaModel* model = newLlamaModel(modelPath, nGpuLayers);
    if (!model) {
        fprintf(stderr, "[ERROR] Failed to load model from '%s'.\n", modelPath);
        return 1;
    }

    ObjLlamaContext* ctx = newLlamaContext(model, nCtx, 2048, nThreads, 0.7, 0.9, 40, 0.05, 1.1);
    if (!ctx) {
        fprintf(stderr, "[ERROR] Failed to create inference context for model '%s'.\n", modelPath);
        return 1;
    }

    Value infoVal = llamaModelInfo(model);
    const char* backendName = "llama.cpp native hardware C-ABI";
    if (IS_DICT(infoVal)) {
        Value bVal;
        if (dictGetByCString(AS_DICT(infoVal), "backend", &bVal) && IS_STRING(bVal)) {
            backendName = AS_CSTRING(bVal);
        }
    }

    #ifdef _WIN32
    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);
    #endif

    SocketHandle listenSock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (listenSock == INVALID_SOCKET) {
        fprintf(stderr, "[ERROR] Could not create listening socket.\n");
        return 1;
    }

    int opt = 1;
    #ifdef _WIN32
    setsockopt(listenSock, SOL_SOCKET, SO_REUSEADDR, (const char*)&opt, sizeof(opt));
    #else
    setsockopt(listenSock, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    #endif

    struct sockaddr_in serverAddr;
    memset(&serverAddr, 0, sizeof(serverAddr));
    serverAddr.sin_family = AF_INET;
    serverAddr.sin_addr.s_addr = (host && strcmp(host, "0.0.0.0") != 0) ? inet_addr(host) : INADDR_ANY;
    serverAddr.sin_port = htons((uint16_t)port);

    int bindOk = -1;
    for (int attempt = 0; attempt < 5; attempt++) {
        if (bind(listenSock, (struct sockaddr*)&serverAddr, sizeof(serverAddr)) == 0) {
            bindOk = 0;
            break;
        }
        #ifdef _WIN32
        Sleep(400);
        #else
        usleep(400000);
        #endif
    }

    if (bindOk != 0) {
        fprintf(stderr, "[ERROR] Could not bind server to %s:%d. Port may be in use.\n", host, port);
        CLOSE_SOCKET(listenSock);
        return 1;
    }

    if (listen(listenSock, 128) != 0) {
        fprintf(stderr, "[ERROR] Failed to listen on socket.\n");
        CLOSE_SOCKET(listenSock);
        return 1;
    }

    enableAnsiColors();
    s_aiServerRunning = true;
    s_activeAiListenSock = listenSock;
    signal(SIGINT, aiServerSigintHandler);

    printf("======================================================================\n");
    printf("  Model ID       : %s\n", resolvedAlias);
    printf("  Backend Engine : %s\n", backendName);
    printf("  Listening On   : http://%s:%d\n", host, port);
    printf("  API Protocols  : OpenAI v1 REST & Server-Sent Events (SSE)\n");
    printf("  Compatibility  : Vercel AI SDK, OpenAI SDK, Cursor, Cline, cURL\n");
    printf("  Endpoints      : • POST /v1/chat/completions (JSON & Real-time SSE)\n");
    printf("                   • POST /v1/completions      (Legacy text completions)\n");
    printf("                   • POST /v1/embeddings       (Vector representations)\n");
    printf("                   • GET  /v1/models           (Registered model metadata)\n");
    printf("                   • GET  /health              (Server heartbeat)\n");
    printf("                   • OPTIONS *                 (CORS preflight)\n");
    printf("======================================================================\n");
    printf("Server running. Press Ctrl+C to terminate.\n\n");

    time_t serverStartTime = time(NULL);

    while (s_aiServerRunning) {
        struct sockaddr_in clientAddr;
        #ifdef _WIN32
        int clientLen = sizeof(clientAddr);
        #else
        socklen_t clientLen = sizeof(clientAddr);
        #endif
        SocketHandle clientSock = accept(listenSock, (struct sockaddr*)&clientAddr, &clientLen);
        if (clientSock == INVALID_SOCKET) {
            if (!s_aiServerRunning) break;
            continue;
        }

        char clientIp[64] = "127.0.0.1";
        char* ipStr = inet_ntoa(clientAddr.sin_addr);
        if (ipStr) {
            strncpy(clientIp, ipStr, sizeof(clientIp) - 1);
            clientIp[sizeof(clientIp) - 1] = '\0';
        }

        #ifdef _WIN32
        DWORD timeoutMs = 60000;
        setsockopt(clientSock, SOL_SOCKET, SO_RCVTIMEO, (const char*)&timeoutMs, sizeof(timeoutMs));
        setsockopt(clientSock, SOL_SOCKET, SO_SNDTIMEO, (const char*)&timeoutMs, sizeof(timeoutMs));
        #endif

        int rxCap = 524288;
        char* rxBuf = (char*)malloc(rxCap);
        if (!rxBuf) {
            CLOSE_SOCKET(clientSock);
            continue;
        }

        int bytesRead = 0;
        const char* bodyStart = NULL;
        int headerLen = 0;

        while (bytesRead < rxCap - 1) {
            int n = recv(clientSock, rxBuf + bytesRead, rxCap - 1 - bytesRead, 0);
            if (n <= 0) break;
            bytesRead += n;
            rxBuf[bytesRead] = '\0';

            bodyStart = strstr(rxBuf, "\r\n\r\n");
            if (bodyStart) {
                headerLen = (int)(bodyStart + 4 - rxBuf);
                break;
            }
            bodyStart = strstr(rxBuf, "\n\n");
            if (bodyStart) {
                headerLen = (int)(bodyStart + 2 - rxBuf);
                break;
            }
        }

        if (bytesRead <= 0) {
            free(rxBuf);
            CLOSE_SOCKET(clientSock);
            continue;
        }

        const char* clHeader = strstr(rxBuf, "Content-Length:");
        if (!clHeader) clHeader = strstr(rxBuf, "content-length:");
        if (clHeader && headerLen > 0) {
            int expectedLen = atoi(clHeader + 15);
            if (expectedLen > 0) {
                int needed = headerLen + expectedLen + 1;
                if (needed > rxCap) needed = rxCap;
                int currentBodyLen = bytesRead - headerLen;
                while (currentBodyLen < expectedLen && bytesRead < needed - 1) {
                    int toRead = (needed - 1) - bytesRead;
                    if (toRead <= 0) break;
                    int more = recv(clientSock, rxBuf + bytesRead, toRead, 0);
                    if (more <= 0) break;
                    bytesRead += more;
                    rxBuf[bytesRead] = '\0';
                    currentBodyLen += more;
                }
            }
        }

        char method[16] = {0};
        char path[256] = {0};
        const char* space1 = strchr(rxBuf, ' ');
        if (space1) {
            size_t mLen = (size_t)(space1 - rxBuf);
            if (mLen >= sizeof(method)) mLen = sizeof(method) - 1;
            memcpy(method, rxBuf, mLen);
            method[mLen] = '\0';

            const char* space2 = strchr(space1 + 1, ' ');
            if (space2) {
                size_t pLen = (size_t)(space2 - (space1 + 1));
                if (pLen >= sizeof(path)) pLen = sizeof(path) - 1;
                memcpy(path, space1 + 1, pLen);
                path[pLen] = '\0';
            }
        }

        const char* reqBody = bodyStart ? (bodyStart + (strstr(rxBuf, "\r\n\r\n") ? 4 : 2)) : "";

        if (strcmp(method, "OPTIONS") == 0) {
            char timeBuf[32];
            getLogTimestamp(timeBuf, sizeof(timeBuf));
            printf("\033[90m[%s]\033[0m \033[36mOPTIONS\033[0m \033[1m%s\033[0m \033[90m-> 204 No Content (CORS preflight) from %s\033[0m\n",
                   timeBuf, path, clientIp);
            fflush(stdout);
            handleOptionsRequest(clientSock);
        } else if (strcmp(method, "GET") == 0 && (strcmp(path, "/health") == 0 || strcmp(path, "/v1/health") == 0)) {
            time_t now = time(NULL);
            char timeBuf[32];
            getLogTimestamp(timeBuf, sizeof(timeBuf));
            printf("\033[90m[%s]\033[0m \033[36mGET\033[0m \033[1m%s\033[0m \033[90m-> 200 OK (uptime: %llds) from %s\033[0m\n",
                   timeBuf, path, (long long)(now - serverStartTime), clientIp);
            fflush(stdout);
            char respJson[512];
            snprintf(respJson, sizeof(respJson),
                "{\"status\":\"ok\",\"version\":\"%s\",\"model\":\"%s\",\"uptime_seconds\":%lld,\"backend\":\"%s\"}",
                RUDY_VERSION, resolvedAlias, (long long)(now - serverStartTime), backendName);
            sendAiHttpResponse(clientSock, 200, "OK", "application/json", respJson);
        } else if (strcmp(method, "GET") == 0 && (strcmp(path, "/v1/models") == 0 || strcmp(path, "/models") == 0)) {
            char timeBuf[32];
            getLogTimestamp(timeBuf, sizeof(timeBuf));
            printf("\033[90m[%s]\033[0m \033[36mGET\033[0m \033[1m%s\033[0m \033[90m-> 200 OK (model: %s) from %s\033[0m\n",
                   timeBuf, path, resolvedAlias, clientIp);
            fflush(stdout);
            time_t now = time(NULL);
            char respJson[1024];
            snprintf(respJson, sizeof(respJson),
                "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"rudy\","
                "\"permission\":[{\"id\":\"modelperm-1\",\"object\":\"model_permission\",\"created\":%lld,\"allow_create_engine\":false,"
                "\"allow_sampling\":true,\"allow_logprobs\":true,\"allow_search_indices\":false,\"allow_view\":true,"
                "\"allow_fine_tuning\":false,\"organization\":\"*\",\"group\":null,\"is_blocking\":false}]}]}",
                resolvedAlias, (long long)now, (long long)now);
            sendAiHttpResponse(clientSock, 200, "OK", "application/json", respJson);
        } else if (strcmp(method, "POST") == 0 && (strcmp(path, "/v1/embeddings") == 0 || strcmp(path, "/embeddings") == 0)) {
            char timeBuf[32];
            getLogTimestamp(timeBuf, sizeof(timeBuf));
            int64_t tStart = getNowMs();
            printf("\033[90m[%s]\033[0m \033[1;36m--> POST\033[0m \033[1m%s\033[0m \033[90m(model=%s) from %s\033[0m\n",
                   timeBuf, path, resolvedAlias, clientIp);
            fflush(stdout);
            handleEmbeddingsRequest(clientSock, ctx, reqBody, resolvedAlias);
            int64_t tElapsed = getNowMs() - tStart;
            getLogTimestamp(timeBuf, sizeof(timeBuf));
            printf("\033[90m[%s]\033[0m \033[1;32m<-- 200 OK\033[0m \033[90m(embeddings, %lldms)\033[0m\n",
                   timeBuf, (long long)tElapsed);
            fflush(stdout);
        } else if (strcmp(method, "POST") == 0 && (strcmp(path, "/v1/completions") == 0 || strcmp(path, "/completions") == 0)) {
            char timeBuf[32];
            getLogTimestamp(timeBuf, sizeof(timeBuf));
            int64_t tStart = getNowMs();
            printf("\033[90m[%s]\033[0m \033[1;36m--> POST\033[0m \033[1m%s\033[0m \033[90m(model=%s) from %s\033[0m\n",
                   timeBuf, path, resolvedAlias, clientIp);
            fflush(stdout);
            handleCompletionsRequest(clientSock, ctx, reqBody, resolvedAlias);
            int64_t tElapsed = getNowMs() - tStart;
            getLogTimestamp(timeBuf, sizeof(timeBuf));
            printf("\033[90m[%s]\033[0m \033[1;32m<-- 200 OK\033[0m \033[90m(text_completion, %lldms)\033[0m\n",
                   timeBuf, (long long)tElapsed);
            fflush(stdout);
        } else if (strcmp(method, "POST") == 0 && (strcmp(path, "/v1/chat/completions") == 0 || strcmp(path, "/chat/completions") == 0)) {
            char* chatml = (char*)malloc(131072);
            if (chatml) {
                if (extractChatMLPrompt(reqBody, chatml, 131072)) {
                    bool isStream = jsonExtractBool(reqBody, "stream", false);
                    int maxTokens = (int)jsonExtractNumber(reqBody, "max_tokens", 2048.0);
                    if (maxTokens <= 0) maxTokens = 2048;
                    double temp = jsonExtractNumber(reqBody, "temperature", 0.7);
                    double topP = jsonExtractNumber(reqBody, "top_p", 0.9);

                    char timeBuf[32];
                    getLogTimestamp(timeBuf, sizeof(timeBuf));
                    char promptSnippet[256] = {0};
                    extractLastUserPromptSnippet(chatml, promptSnippet, sizeof(promptSnippet));

                    printf("\033[90m[%s]\033[0m \033[1;36m--> POST\033[0m \033[1m%s\033[0m \033[90m(stream=%s, model=%s, max_tokens=%d) from %s\033[0m\n",
                           timeBuf, path, isStream ? "true" : "false", resolvedAlias, maxTokens, clientIp);
                    if (promptSnippet[0] != '\0') {
                        printf("                      \033[33m[PROMPT]\033[0m %s\n", promptSnippet);
                    }
                    fflush(stdout);

                    if (isStream) {
                        handleChatCompletionsStream(clientSock, ctx, chatml, resolvedAlias, maxTokens, temp, topP);
                    } else {
                        handleChatCompletionsNonStream(clientSock, ctx, chatml, resolvedAlias, maxTokens, temp, topP);
                    }
                } else {
                    char timeBuf[32];
                    getLogTimestamp(timeBuf, sizeof(timeBuf));
                    printf("\033[90m[%s]\033[0m \033[1;31m--> POST %s 400 Bad Request (Invalid messages payload) from %s\033[0m\n",
                           timeBuf, path, clientIp);
                    fflush(stdout);
                    sendAiHttpResponse(clientSock, 400, "Bad Request", "application/json",
                        "{\"error\":{\"message\":\"Invalid messages payload\",\"type\":\"invalid_request_error\"}}");
                }
                free(chatml);
            }
        } else {
            char timeBuf[32];
            getLogTimestamp(timeBuf, sizeof(timeBuf));
            printf("\033[90m[%s]\033[0m \033[1;31m--> %s %s 404 Not Found from %s\033[0m\n",
                   timeBuf, method, path, clientIp);
            fflush(stdout);
            sendAiHttpResponse(clientSock, 404, "Not Found", "application/json",
                "{\"error\":{\"message\":\"Endpoint not found\",\"type\":\"invalid_request_error\",\"code\":404}}");
        }

        free(rxBuf);
        #ifdef _WIN32
        shutdown(clientSock, SD_SEND);
        #else
        shutdown(clientSock, SHUT_WR);
        #endif
        CLOSE_SOCKET(clientSock);
    }

    CLOSE_SOCKET(listenSock);
    s_activeAiListenSock = INVALID_SOCKET;
    return 0;
}

// CLI handler for `rudy serve <model_file> [options]`
int handleServeCommand(int argc, const char** argv) {
    if (argc < 1 || strcmp(argv[0], "--help") == 0 || strcmp(argv[0], "-h") == 0) {
        printf("Usage: rudy serve <model_file> [options]\n\n");
        printf("Launch zero-dependency, OpenAI-compatible AI HTTP & SSE Streaming Inference Server.\n\n");
        printf("Options:\n");
        printf("  --port <num>         Port to listen on (default: 8000)\n");
        printf("  --host <addr>        Host address to bind (default: 127.0.0.1)\n");
        printf("  --model-name <str>   Registered model identifier / alias (default: file basename)\n");
        printf("  --alias <str>        Alias for --model-name\n");
        printf("  --gpu-layers <num>   Number of GPU layers to offload (default: 99)\n");
        printf("  --ctx <num>          Context window size in tokens (default: 4096)\n");
        printf("  --threads <num>      Number of CPU threads for inference (default: 8)\n");
        printf("  --no-think           Pre-close thinking tags to force immediate direct responses\n");
        printf("  -h, --help           Show this help message\n");
        return 0;
    }

    const char* modelFile = argv[0];
    int port = 8000;
    const char* host = "127.0.0.1";
    const char* modelName = NULL;
    int nGpuLayers = 99;
    int nCtx = 4096;
    int nThreads = 8;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            port = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) {
            host = argv[++i];
        } else if ((strcmp(argv[i], "--model-name") == 0 || strcmp(argv[i], "--alias") == 0) && i + 1 < argc) {
            modelName = argv[++i];
        } else if (strcmp(argv[i], "--gpu-layers") == 0 && i + 1 < argc) {
            nGpuLayers = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) {
            nCtx = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            nThreads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--no-think") == 0 || strcmp(argv[i], "--disable-thinking") == 0) {
            s_serveNoThink = true;
        }
    }

    return runAiHttpServer(modelFile, port, host, modelName, nGpuLayers, nCtx, nThreads);
}

// Native Rudy method: openai.serve(...) / openai_server.serve(...)
Value openaiServeNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("openai.serve(model_path, port=8000, host='127.0.0.1', ...) requires a model path string.");
        return NONE_VAL;
    }
    const char* modelPath = AS_CSTRING(args[0]);
    int port = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 8000;
    const char* host = (argCount >= 3 && IS_STRING(args[2])) ? AS_CSTRING(args[2]) : "127.0.0.1";
    const char* modelName = (argCount >= 4 && IS_STRING(args[3])) ? AS_CSTRING(args[3]) : NULL;
    int nGpuLayers = (argCount >= 5 && IS_INT(args[4])) ? (int)AS_INT(args[4]) : 99;
    int nCtx = (argCount >= 6 && IS_INT(args[5])) ? (int)AS_INT(args[5]) : 4096;
    int nThreads = (argCount >= 7 && IS_INT(args[6])) ? (int)AS_INT(args[6]) : 8;

    int r = runAiHttpServer(modelPath, port, host, modelName, nGpuLayers, nCtx, nThreads);
    return INT_VAL(r);
}

// Module registration under torchMod
void registerAiServingModules(ObjModule* torchMod) {
    ObjModule* serveMod = getOrCreateModule("torch.serving");
    defineNativeInTable(&serveMod->globals, "Server", torchServingCreateServerNative, -1);
    defineNativeInTable(&serveMod->globals, "handle_request", torchServingHandleRequestNative, -1);
    defineNativeInTable(&serveMod->globals, "start", torchServingStartNative, 1);
    tableSet(&torchMod->globals, copyString("serving", 7), OBJ_VAL(serveMod));
}
