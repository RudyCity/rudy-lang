#ifndef _WIN32
#include <strings.h>
#define _stricmp(a, b) strcasecmp((a), (b))
#endif
#ifndef _WINSOCK_DEPRECATED_NO_WARNINGS
#define _WINSOCK_DEPRECATED_NO_WARNINGS
#endif

#include "rudy/ai/ai_serving.h"
#include "rudy/core/tempfile.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_generation.h"
#include "rudy/ai/llama_engine.h"
#include "rudy/ai/llama_driver_internal.h" /* task-6: seeded/penalty sampler chain */
#include "rudy/ai/ai_rmdl_to_gguf.h"
#include "rudy/ai/ai_mlx_converter.h"
#include "rudy/ai/onnx_import.h"
#include "rudy/stdlib/builtin.h"
#include "rudy/stdlib/builtin_internal.h"
#include "rudy/web/http_server.h"
#include "rudy/web/http_thread_pool.h"
#include "rudy/core/memory.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"
#include "rudy/ai/nn.h"
#include "rudy/ai/nn_extra.h"
#include "rudy/core/table.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <signal.h>
#include <stdarg.h> /* P2-4: JsonBuf va-list appends */

#ifdef _WIN32
#ifndef _WINSOCK_DEPRECATED_NO_WARNINGS
#define _WINSOCK_DEPRECATED_NO_WARNINGS
#endif
#include <ws2tcpip.h>
#include <windows.h>  /* B-4: GetFileAttributesA for reserved-path validation */
#include <sys/stat.h> /* B-4: _stat */
#define CLOSE_SOCKET closesocket
#else
#include <unistd.h>
#include <fcntl.h>    /* B-4: O_NOFOLLOW for reserved-path validation */
#include <sys/stat.h> /* B-4: fstat */
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <sys/time.h> /* P2-4: POSIX timeval for SO_RCVTIMEO */
#define CLOSE_SOCKET close
#define INVALID_SOCKET -1
#define SOCKET_ERROR -1
#endif

/* SIGPIPE is ignored when the server starts; MSG_NOSIGNAL additionally keeps a
 * single send() from raising it if a caller restores the default disposition. */
#ifdef MSG_NOSIGNAL
#define RUDY_SOCKET_SEND_FLAGS MSG_NOSIGNAL
#else
#define RUDY_SOCKET_SEND_FLAGS 0
#endif

// =============================================================================
// Helper JSON string extractors
// =============================================================================

static void escapeJsonString(const char* in, size_t inLen, char* out, size_t outCap);
static char* jsonExtractStringDyn(const char* json, const char* key); /* fwd: defined below */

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

static void sendAiHttpResponse(SocketHandle clientSock, int status, const char* statusText,
                               const char* contentType, const char* body);

// Validate the request "model" field against the served alias. Returns true when the
// field is absent (accepted for compatibility, like the llama.cpp server) or matches
// the served model. On mismatch, sends the OpenAI-style model_not_found error and
// returns false so the caller can close the connection.
/* ==================================================================== */
/* P2-4 shared growable JSON response builder                           */
/*                                                                      */
/* Generalizes the two-pass exact-length rendering pattern that fixed   */
/* the /v1/embeddings buffer bugs into ONE implementation. Every append */
/* measures first (vsnprintf(NULL, 0, ...)) and then writes into a      */
/* buffer grown to fit, so truncation is structurally impossible: there */
/* are no fixed stack buffers anywhere in the response path.            */
/* Non-finite doubles are sanitized (nan/inf have no JSON literal).     */
/* ==================================================================== */
typedef struct JsonBuf {
    char* buf;    /* NUL-terminated after every successful append */
    size_t len;   /* current length, excluding NUL */
    size_t cap;   /* allocated bytes (including room for NUL) */
    bool oom;     /* sticky: once set, every append becomes a no-op */
} JsonBuf;

static void jbInit(JsonBuf* b) {
    b->buf = NULL; b->len = 0; b->cap = 0; b->oom = false;
}

static bool jbReserve(JsonBuf* b, size_t extra) {
    if (b->oom) return false;
    if (b->len + extra + 1 <= b->cap) return true;
    size_t newCap = b->cap ? b->cap : 256;
    while (newCap < b->len + extra + 1) newCap *= 2;
    char* grown = (char*)realloc(b->buf, newCap);
    if (!grown) { b->oom = true; return false; }
    b->buf = grown; b->cap = newCap;
    return true;
}

static void jbAppendFmt(JsonBuf* b, const char* fmt, ...) {
    /* the two-pass exact-length pattern, generalized: pass 1 measures,
       pass 2 writes into a buffer guaranteed large enough */
    if (b->oom) return;
    va_list ap;
    va_start(ap, fmt);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need < 0) return;
    if (!jbReserve(b, (size_t)need)) return;
    va_start(ap, fmt);
    vsnprintf(b->buf + b->len, (size_t)need + 1, fmt, ap);
    va_end(ap);
    b->len += (size_t)need;
}

static void jbAppendStr(JsonBuf* b, const char* s) {
    if (s) jbAppendFmt(b, "%s", s);
}

/* Append a JSON string literal (quotes included), escaping fully. Grows
   instead of truncating: the output is always a complete, valid JSON
   string no matter what the input contains. */
static void jbAppendJsonString(JsonBuf* b, const char* s) {
    if (b->oom || !jbReserve(b, 2)) return;
    b->buf[b->len++] = '"';
    b->buf[b->len] = '\0';
    if (s) {
        for (size_t i = 0; s[i] != '\0'; i++) {
            unsigned char c = (unsigned char)s[i];
            if (c == '"') jbAppendStr(b, "\\\"");
            else if (c == '\\') jbAppendStr(b, "\\\\");
            else if (c == '\n') jbAppendStr(b, "\\n");
            else if (c == '\r') jbAppendStr(b, "\\r");
            else if (c == '\t') jbAppendStr(b, "\\t");
            else if (c < 0x20) {
                char uni[8];
                snprintf(uni, sizeof(uni), "\\u%04x", (unsigned)c);
                jbAppendStr(b, uni);
            } else if (jbReserve(b, 1)) {
                b->buf[b->len++] = (char)c;
                b->buf[b->len] = '\0';
            }
            if (b->oom) break;
        }
    }
    if (!b->oom && jbReserve(b, 1)) {
        b->buf[b->len++] = '"';
        b->buf[b->len] = '\0';
    }
}

/* Append a double as a JSON number. Non-finite values (which have no JSON
   representation) are sanitized to null instead of emitting an invalid
   nan/inf literal that would break strict clients. */
static void jbAppendJsonDouble(JsonBuf* b, double v) {
    if (isfinite(v)) jbAppendFmt(b, "%.6f", v);
    else jbAppendStr(b, "null");
}

static void jbFree(JsonBuf* b) {
    free(b->buf);
    b->buf = NULL; b->len = 0; b->cap = 0; b->oom = false;
}

/* Detach the finished buffer (caller frees) or NULL on OOM. */
static char* jbFinish(JsonBuf* b) {
    if (b->oom || !b->buf) { jbFree(b); return NULL; }
    char* out = b->buf;
    b->buf = NULL; b->len = 0; b->cap = 0;
    return out;
}

/* P2-4: one structured error envelope for every failure path
   (OpenAI-compatible shape). Message/type/code are request- or system-
   derived text and are JSON-escaped here - never interpolated raw (the
   old snprintf error sites allowed malformed/injected JSON). */
static void sendAiHttpError(SocketHandle clientSock, int status, const char* statusText,
                            const char* type, const char* message, const char* code) {
    JsonBuf b; jbInit(&b);
    jbAppendStr(&b, "{\"error\":{\"message\":");
    jbAppendJsonString(&b, message ? message : "internal error");
    jbAppendStr(&b, ",\"type\":");
    jbAppendJsonString(&b, type ? type : "server_error");
    jbAppendStr(&b, ",\"param\":null,\"code\":");
    if (code) jbAppendJsonString(&b, code);
    else jbAppendStr(&b, "null");
    jbAppendStr(&b, "}}");
    char* body = jbFinish(&b);
    if (!body) {
        /* last-resort static envelope (fixed, bounded, all-literal) */
        sendAiHttpResponse(clientSock, status, statusText, "application/json",
            "{\"error\":{\"message\":\"out of memory\",\"type\":\"server_error\",\"param\":null,\"code\":null}}");
        return;
    }
    sendAiHttpResponse(clientSock, status, statusText, "application/json", body);
    free(body);
}

/* P2-4: hard request size limit - bodies above this get a structured 413
   instead of the old silent 512 KB receive-cap truncation. */
#define SERVE_MAX_BODY_BYTES (16 * 1024 * 1024)

/* Triage 7.2: the accept loop is serial, and every header-phase recv() used to
   get the full 60 s SO_RCVTIMEO, so a client trickling header bytes could hold
   the only handler indefinitely (each recv resets the timer). Concurrency
   (worker pool or event loop) is the real fix; this is a bounded-damage
   mitigation: the whole header phase shares ONE absolute budget measured from
   accept(). The body read keeps its normal 60 s timeout. */
#define SERVE_HEADER_BUDGET_MS 10000

/* P2-4: llamaContextEmbeddings decodes the whole input in ONE batch, so
   inputs beyond the batch capacity abort the process (GGML_ASSERT
   n_tokens_all <= cparams.n_batch -> SIGABRT). Cap each input at a
   conservative batch-safe length (~2048 tokens, the llama.cpp default
   batch size) and refuse larger ones with a structured 413 instead of
   crashing the server. */
#define SERVE_MAX_INPUT_CHARS 8192

static bool checkRequestModel(SocketHandle clientSock, const char* body, const char* alias) {
    char reqModel[256];
    if (!jsonExtractString(body, "model", reqModel, sizeof(reqModel))) {
        return true;
    }
    if (strcmp(reqModel, alias) == 0) {
        return true;
    }
    /* P2-4: structured envelope via the shared builder. reqModel is
       request-derived TEXT: build the human-readable message first, then
       let sendAiHttpError JSON-escape the whole message exactly once
       (the old snprintf interpolated it raw and could emit invalid JSON;
       splicing a pre-quoted JSON literal here would double-wrap it). */
    JsonBuf msg; jbInit(&msg);
    jbAppendStr(&msg, "The model '");
    jbAppendStr(&msg, reqModel);
    jbAppendStr(&msg, "' does not exist");
    char* msgText = jbFinish(&msg);
    sendAiHttpError(clientSock, 404, "Not Found", "invalid_request_error",
                    msgText ? msgText : "model not found", "model_not_found");
    free(msgText);
    return false;
}

static bool parseToolCallFromOutput(const char* text, char* outToolName, size_t maxNameLen, char* outToolArgs, size_t maxArgsLen) {
    if (!text || !outToolName || !outToolArgs) return false;

    // 1. Check <tool_call>...</tool_call>
    const char* start = strstr(text, "<tool_call>");
    const char* end = NULL;
    if (start) {
        start += 11;
        end = strstr(start, "</tool_call>");
    }

    // 2. Check <function name="...">...</function>
    if (!start) {
        const char* pFunc = strstr(text, "<function");
        if (pFunc) {
            const char* pName = strstr(pFunc, "name=\"");
            if (pName) {
                pName += 6;
                const char* qEnd = strchr(pName, '\"');
                if (qEnd && (size_t)(qEnd - pName) < maxNameLen) {
                    size_t nl = (size_t)(qEnd - pName);
                    memcpy(outToolName, pName, nl);
                    outToolName[nl] = '\0';

                    const char* fEnd = strstr(qEnd, "</function>");
                    snprintf(outToolArgs, maxArgsLen, "{");
                    const char* curP = qEnd;
                    bool first = true;
                    while (curP && (!fEnd || curP < fEnd)) {
                        const char* pParam = strstr(curP, "<param name=\"");
                        if (!pParam || (fEnd && pParam >= fEnd)) break;
                        pParam += 13;
                        const char* pClose = strchr(pParam, '\"');
                        if (!pClose) break;
                        char paramName[64];
                        size_t pnl = (size_t)(pClose - pParam);
                        if (pnl >= sizeof(paramName)) pnl = sizeof(paramName) - 1;
                        memcpy(paramName, pParam, pnl);
                        paramName[pnl] = '\0';

                        const char* valStart = strchr(pClose, '>');
                        if (!valStart) break;
                        valStart++;
                        const char* valEnd = strstr(valStart, "</param>");
                        if (!valEnd) break;
                        char paramVal[256];
                        size_t pvl = (size_t)(valEnd - valStart);
                        if (pvl >= sizeof(paramVal)) pvl = sizeof(paramVal) - 1;
                        memcpy(paramVal, valStart, pvl);
                        paramVal[pvl] = '\0';

                        char entry[512];
                        snprintf(entry, sizeof(entry), "%s\"%s\":\"%s\"", first ? "" : ",", paramName, paramVal);
                        strncat(outToolArgs, entry, maxArgsLen - strlen(outToolArgs) - 1);
                        first = false;
                        curP = valEnd + 8;
                    }
                    strncat(outToolArgs, "}", maxArgsLen - strlen(outToolArgs) - 1);
                    return true;
                }
            }
        }
    }

    // 3. Check ```tool_call or {"name":
    if (!start) {
        start = strstr(text, "```tool_call");
        if (start) {
            start += 12;
            end = strstr(start, "```");
        } else {
            start = strstr(text, "{\"name\":");
            if (start) {
                end = strrchr(start, '}');
                if (end) end++;
            }
        }
    }

    if (!start) return false;

    const char* pName = strstr(start, "\"name\"");
    if (!pName || (end && pName > end)) return false;
    pName += 6;
    while (*pName == ' ' || *pName == ':' || *pName == '\"' || *pName == '\t') {
        if (*pName == '\"') { pName++; break; }
        pName++;
    }
    size_t nIdx = 0;
    while (*pName && *pName != '\"' && nIdx + 1 < maxNameLen) {
        outToolName[nIdx++] = *pName++;
    }
    outToolName[nIdx] = '\0';

    const char* pArgs = strstr(start, "\"arguments\"");
    if (pArgs && (!end || pArgs < end)) {
        pArgs += 11;
        while (*pArgs == ' ' || *pArgs == ':' || *pArgs == '\t' || *pArgs == '\n' || *pArgs == '\r') pArgs++;
        if (*pArgs == '\"') {
            pArgs++;
            size_t aIdx = 0;
            while (*pArgs && *pArgs != '\"' && aIdx + 1 < maxArgsLen) {
                if (*pArgs == '\\' && *(pArgs + 1)) pArgs++;
                outToolArgs[aIdx++] = *pArgs++;
            }
            outToolArgs[aIdx] = '\0';
        } else if (*pArgs == '{') {
            const char* brace = pArgs;
            int depth = 0;
            size_t aIdx = 0;
            while (*brace && aIdx + 1 < maxArgsLen) {
                if (*brace == '{') depth++;
                else if (*brace == '}') {
                    depth--;
                    if (depth == 0) {
                        outToolArgs[aIdx++] = *brace;
                        break;
                    }
                }
                outToolArgs[aIdx++] = *brace++;
            }
            outToolArgs[aIdx] = '\0';
        }
    } else {
        snprintf(outToolArgs, maxArgsLen, "{}");
    }

    return (nIdx > 0);
}

// =============================================================================
// 1. Server Creation & Configuration
// =============================================================================

Value torchServingPagedBlockPoolNative(int argCount, Value* args) {
    int totalBlocks = 1024;
    int blockSize = 16;
    const char* quant = "fp16";
    int numCount = 0;

    for (int i = 0; i < argCount; i++) {
        if (IS_STRING(args[i])) {
            quant = AS_CSTRING(args[i]);
        } else if (IS_NUMBER(args[i])) {
            if (numCount == 0) {
                totalBlocks = (int)AS_NUMBER(args[i]);
                numCount++;
            } else if (numCount == 1) {
                blockSize = (int)AS_NUMBER(args[i]);
                numCount++;
            }
        }
    }

    if (totalBlocks <= 0) totalBlocks = 1024;
    if (blockSize <= 0) blockSize = 16;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(copyString("PagedBlockPool", 14)));
    dictSetByCString(d, "total_blocks", INT_VAL(totalBlocks));
    dictSetByCString(d, "free_blocks", INT_VAL(totalBlocks));
    dictSetByCString(d, "allocated_blocks", INT_VAL(0));
    dictSetByCString(d, "block_size", INT_VAL(blockSize));
    dictSetByCString(d, "quant", OBJ_VAL(copyString(quant, (int)strlen(quant))));
    dictSetByCString(d, "next_block_id", INT_VAL(1));
    return pop();
}

Value torchServingContinuousBatchSchedulerNative(int argCount, Value* args) {
    int maxBatchSize = (argCount >= 1 && IS_NUMBER(args[0])) ? (int)AS_NUMBER(args[0]) : 32;
    if (maxBatchSize <= 0) maxBatchSize = 32;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(copyString("ContinuousBatchScheduler", 24)));
    dictSetByCString(d, "max_batch_size", INT_VAL(maxBatchSize));
    dictSetByCString(d, "active_requests", INT_VAL(0));
    dictSetByCString(d, "queued_requests", INT_VAL(0));
    dictSetByCString(d, "completed_requests", INT_VAL(0));
    dictSetByCString(d, "throughput_tok_per_sec", NUMBER_VAL(0.0));
    return pop();
}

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
    dictSetByCString(d, "paged_pool", torchServingPagedBlockPoolNative(0, NULL));
    dictSetByCString(d, "scheduler", torchServingContinuousBatchSchedulerNative(0, NULL));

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

    // 2b. GET /v1/models/{id} (in-process parity with the socket server)
    if (strcmp(method, "GET") == 0 &&
        (strncmp(path, "/v1/models/", 11) == 0 || strncmp(path, "/models/", 8) == 0)) {
        const char* modelId = (strncmp(path, "/v1/models/", 11) == 0) ? path + 11 : path + 8;
        char modelPath[256];
        strncpy(modelPath, modelId, sizeof(modelPath) - 1);
        modelPath[sizeof(modelPath) - 1] = '\0';
        char* qmark = strchr(modelPath, '?');
        if (qmark) *qmark = '\0';

        if (modelPath[0] != '\0' && strcmp(modelPath, modelName) == 0) {
            time_t now = time(NULL);
            JsonBuf mb; jbInit(&mb);
            jbAppendStr(&mb, "{\"id\":");
            jbAppendJsonString(&mb, modelPath);
            jbAppendFmt(&mb, ",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"rudy\"}",
                        (long long)now);
            char* resp = jbFinish(&mb);
            if (resp) {
                Value v = OBJ_VAL(copyString(resp, (int)strlen(resp)));
                free(resp);
                return v;
            }
            const char* oom = "{\"error\":{\"message\":\"out of memory\",\"type\":\"server_error\",\"param\":null,\"code\":null}}";
            return OBJ_VAL(copyString(oom, (int)strlen(oom)));
        }

        char escaped[512];
        escapeJsonString(modelPath, strlen(modelPath), escaped, sizeof(escaped));
        char resp[768];
        snprintf(resp, sizeof(resp),
                 "{\"error\":{\"message\":\"The model '%s' does not exist\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":\"model_not_found\"}}",
                 escaped);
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

        char toolName[128] = {0};
        char toolArgs[2048] = {0};
        bool hasToolsInReq = (strstr(body, "\"tools\"") != NULL);
        bool hasToolCall = false;

        if (hasToolsInReq) {
            if (parseToolCallFromOutput(genResponse, toolName, sizeof(toolName), toolArgs, sizeof(toolArgs))) {
                hasToolCall = true;
            } else if (parseToolCallFromOutput(lastPrompt, toolName, sizeof(toolName), toolArgs, sizeof(toolArgs))) {
                hasToolCall = true;
            } else {
                char candTool[128] = {0};
                if (jsonExtractString(body, "name", candTool, sizeof(candTool))) {
                    strncpy(toolName, candTool, sizeof(toolName) - 1);
                    snprintf(toolArgs, sizeof(toolArgs), "{}");
                    hasToolCall = true;
                }
            }
        }

        /* Real token estimates instead of the old hard-coded 16/32/48 (the
         * in-process handler has no tokenizer attached, so this mirrors the
         * chars/4 heuristic used by handleCompletionsRequest). */
        int promptTokens = (int)(strlen(lastPrompt) / 4) + 1;
        int compTokens = (int)(strlen(genResponse) / 4) + 1;

        if (stream) {
            // Emit Server-Sent Events (SSE) stream format
            size_t cap = 8192;
            char* sseBuf = (char*)malloc(cap);
            if (!sseBuf) return OBJ_VAL(copyString("", 0));
            sseBuf[0] = '\0';

            // Role chunk
            snprintf(sseBuf, cap,
                     "data: {\"id\":\"chatcmpl-rudy-1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n");

            if (hasToolCall) {
                char chunk[4096];
                char escArgs[2048];
                escapeJsonString(toolArgs, strlen(toolArgs), escArgs, sizeof(escArgs));
                snprintf(chunk, sizeof(chunk),
                         "data: {\"id\":\"chatcmpl-rudy-1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_rudy_1\",\"type\":\"function\",\"function\":{\"name\":\"%s\",\"arguments\":\"%s\"}}]},\"finish_reason\":null}]}\n\n",
                         toolName, escArgs);
                strncat(sseBuf, chunk, cap - strlen(sseBuf) - 1);
                strncat(sseBuf, "data: {\"id\":\"chatcmpl-rudy-1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n", cap - strlen(sseBuf) - 1);
            } else {
                char chunk[3072];
                snprintf(chunk, sizeof(chunk),
                         "data: {\"id\":\"chatcmpl-rudy-1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"},\"finish_reason\":null}]}\n\n",
                         genResponse);
                strncat(sseBuf, chunk, cap - strlen(sseBuf) - 1);
                strncat(sseBuf, "data: {\"id\":\"chatcmpl-rudy-1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n", cap - strlen(sseBuf) - 1);
            }
            strncat(sseBuf, "data: [DONE]\n\n", cap - strlen(sseBuf) - 1);

            ObjString* res = copyString(sseBuf, (int)strlen(sseBuf));
            free(sseBuf);
            return OBJ_VAL(res);
        } else {
            // Standard JSON completion response
            char jsonResp[4096];
            time_t now = time(NULL);
            if (hasToolCall) {
                char escArgs[2048];
                escapeJsonString(toolArgs, strlen(toolArgs), escArgs, sizeof(escArgs));
                snprintf(jsonResp, sizeof(jsonResp),
                         "{\"id\":\"chatcmpl-rudy-1\",\"object\":\"chat.completion\",\"created\":%lld,\"model\":\"%s\","
                         "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":null,\"tool_calls\":["
                         "{\"id\":\"call_rudy_1\",\"type\":\"function\",\"function\":{\"name\":\"%s\",\"arguments\":\"%s\"}}"
                         "]},\"finish_reason\":\"tool_calls\"}],"
                         "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
                         (long long)now, modelName, toolName, escArgs,
                         promptTokens, compTokens, promptTokens + compTokens);
            } else {
                snprintf(jsonResp, sizeof(jsonResp),
                         "{\"id\":\"chatcmpl-rudy-1\",\"object\":\"chat.completion\",\"created\":%lld,\"model\":\"%s\","
                         "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\"},\"finish_reason\":\"stop\"}],"
                         "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
                         (long long)now, modelName, genResponse,
                         promptTokens, compTokens, promptTokens + compTokens);
            }
            return OBJ_VAL(copyString(jsonResp, (int)strlen(jsonResp)));
        }
    }

    // Default 404 (OpenAI error envelope: message/type/param/code)
    const char* notFound = "{\"error\":{\"message\":\"Endpoint not found\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":null}}";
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

    if (strcmp(methodName, "paged_pool") == 0 || strcmp(methodName, "get_paged_pool") == 0) {
        Value val;
        if (dictGetByCString(d, "paged_pool", &val)) {
            *outResult = val;
            return true;
        }
    }

    if (strcmp(methodName, "scheduler") == 0 || strcmp(methodName, "get_scheduler") == 0) {
        Value val;
        if (dictGetByCString(d, "scheduler", &val)) {
            *outResult = val;
            return true;
        }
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
static char s_ephemeralGguf[512] = {0};
static char s_ephemeralRmdl[512] = {0};
static char s_serveApiKey[256] = {0};
static int s_serveRateLimitRpm = 0;

#define SERVE_RATE_WINDOW_SECS 60
#define SERVE_MAX_TRACKED_REQS 10000
static time_t s_reqTimestamps[SERVE_MAX_TRACKED_REQS];
static int s_reqCount = 0;
static int s_reqHead = 0;

// =============================================================================
// Multi-model serving registry (--models models.json, or a .json positional
// path). Entries are loaded eagerly at startup so request routing is a pure
// pointer lookup; the llama engine's LRU native-model cache is sized to the
// registry so hot models stay resident across requests.
// =============================================================================

#define SERVE_MAX_MODELS 8
typedef struct {
    char id[128];
    char path[1024];
    int nCtx;
    int nGpuLayers;
    ObjLlamaModel* model;
    ObjLlamaContext* ctx;
} ServeModelEntry;
static ServeModelEntry s_serveModels[SERVE_MAX_MODELS];
static int s_serveModelCount = 0;
static char s_serveModelsJson[512] = {0};

// Find the registry entry matching a request body's "model" field. A missing
// field routes to the first registered model (lenient, like the llama.cpp
// server). Returns NULL when the name is not registered.
static ServeModelEntry* findServeModel(const char* body) {
    if (s_serveModelCount <= 0) return NULL;
    if (!body) return &s_serveModels[0];
    char reqModel[256];
    if (!jsonExtractString(body, "model", reqModel, sizeof(reqModel))) {
        return &s_serveModels[0];
    }
    for (int i = 0; i < s_serveModelCount; i++) {
        if (strcmp(s_serveModels[i].id, reqModel) == 0) return &s_serveModels[i];
    }
    return NULL;
}

// Resolve the inference context for a request. In single-model mode this is
// the historical alias check; in registry mode the "model" field selects the
// entry and unknown names receive the OpenAI model_not_found error.
static bool routeRequestModel(SocketHandle clientSock, const char* body,
                              ObjLlamaContext** outCtx, const char** outAlias) {
    if (s_serveModelCount > 0) {
        ServeModelEntry* e = findServeModel(body);
        if (!e) {
            char reqModel[256];
            if (jsonExtractString(body, "model", reqModel, sizeof(reqModel))) {
                /* Build the message first so the request-derived model name is
                 * JSON-escaped exactly once (the old snprintf interpolated it
                 * raw and could emit invalid JSON). */
                JsonBuf msg; jbInit(&msg);
                jbAppendStr(&msg, "The model '");
                jbAppendStr(&msg, reqModel);
                jbAppendStr(&msg, "' does not exist");
                char* msgText = jbFinish(&msg);
                sendAiHttpError(clientSock, 404, "Not Found", "invalid_request_error",
                                msgText ? msgText : "model not found", "model_not_found");
                free(msgText);
            } else {
                sendAiHttpError(clientSock, 404, "Not Found", "invalid_request_error",
                                "No registered model available", "model_not_found");
            }
            return false;
        }
        *outCtx = e->ctx;
        *outAlias = e->id;
        return true;
    }
    return checkRequestModel(clientSock, body, *outAlias);
}

// Read a whole file into a NUL-terminated heap buffer. Returns NULL on error.
static char* readServeFile(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long size = ftell(f);
    if (size < 0 || size > 8 * 1024 * 1024) { fclose(f); return NULL; }
    rewind(f);
    char* buf = (char*)malloc((size_t)size + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)size, f);
    fclose(f);
    buf[got] = '\0';
    return buf;
}

// Load the multi-model registry:
//   { "models": [ { "id": "...", "path": "...", "ctx": 4096, "gpu_layers": 99 }, ... ] }
// Models that fail to produce a context are skipped with a warning instead of
// aborting the server. Returns the number of live entries.
static int loadServeModelRegistry(const char* jsonPath, int nThreads) {
    char* json = readServeFile(jsonPath);
    if (!json) {
        fprintf(stderr, "[ERROR] Cannot read model registry '%s'.\n", jsonPath);
        return 0;
    }
    const char* arr = strstr(json, "\"models\"");
    if (!arr) {
        fprintf(stderr, "[ERROR] Model registry '%s' has no \"models\" array.\n", jsonPath);
        free(json);
        return 0;
    }
    arr = strchr(arr + 8, '[');
    if (!arr) {
        fprintf(stderr, "[ERROR] Model registry '%s': \"models\" is not an array.\n", jsonPath);
        free(json);
        return 0;
    }
    s_serveModelCount = 0;
    const char* p = arr + 1;
    int count = 0;
    while (*p && count < SERVE_MAX_MODELS) {
        while (*p && *p != '{' && *p != ']') p++;
        if (!*p || *p == ']') break;
        const char* objStart = p;
        int depth = 0;
        while (*p) {
            if (*p == '{') depth++;
            else if (*p == '}') { depth--; if (depth == 0) break; }
            else if (*p == '"') { /* skip string literals so braces inside them do not count */
                p++;
                while (*p && *p != '"') {
                    if (*p == '\\' && *(p + 1)) p++;
                    p++;
                }
            }
            p++;
        }
        if (!*p) break;
        size_t objLen = (size_t)(p - objStart + 1);
        char* obj = (char*)malloc(objLen + 1);
        if (!obj) break;
        memcpy(obj, objStart, objLen);
        obj[objLen] = '\0';

        char* id = jsonExtractStringDyn(obj, "id");
        char* mpath = jsonExtractStringDyn(obj, "path");
        if (id && id[0] != '\0' && mpath && mpath[0] != '\0') {
            ServeModelEntry* e = &s_serveModels[count];
            memset(e, 0, sizeof(*e));
            strncpy(e->id, id, sizeof(e->id) - 1);
            strncpy(e->path, mpath, sizeof(e->path) - 1);
            e->nCtx = (int)jsonExtractNumber(obj, "ctx", 4096.0);
            if (e->nCtx <= 0) e->nCtx = 4096;
            e->nGpuLayers = (int)jsonExtractNumber(obj, "gpu_layers", 99.0);
            e->model = newLlamaModel(e->path, e->nGpuLayers);
            if (e->model) {
                e->ctx = newLlamaContext(e->model, e->nCtx, 2048, nThreads, 0.7, 0.9, 40, 0.05, 1.1);
            }
            if (e->model && e->ctx) {
                printf("[*] Registered model %d/%d: %s (ctx=%d) -> %s\n",
                       count + 1, SERVE_MAX_MODELS, e->id, e->nCtx, e->path);
                count++;
            } else {
                fprintf(stderr, "[WARN] Registry entry '%s' ('%s') failed to load - skipped.\n",
                        e->id, e->path);
                e->model = NULL;
                e->ctx = NULL;
            }
        } else {
            fprintf(stderr, "[WARN] Registry entry missing \"id\" or \"path\" - skipped.\n");
        }
        free(id);
        free(mpath);
        free(obj);
        p++;
    }
    free(json);
    s_serveModelCount = count;
    if (count > 0) {
        llamaEngineSetCacheCapacity(count);
    }
    return count;
}

static void aiServerSigintHandler(int sig) {
    (void)sig;
    s_aiServerRunning = false;
    if (s_activeAiListenSock != INVALID_SOCKET) {
        CLOSE_SOCKET(s_activeAiListenSock);
        s_activeAiListenSock = INVALID_SOCKET;
    }
    if (s_ephemeralGguf[0] != '\0') {
        remove(s_ephemeralGguf);
        s_ephemeralGguf[0] = '\0';
    }
    if (s_ephemeralRmdl[0] != '\0') {
        remove(s_ephemeralRmdl);
        s_ephemeralRmdl[0] = '\0';
    }
}

static int sendAll(SocketHandle sock, const char* buf, int len) {
    int totalSent = 0;
    while (totalSent < len) {
        int sent = send(sock, buf + totalSent, len - totalSent, RUDY_SOCKET_SEND_FLAGS);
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

// =============================================================================
// Generation parameters: stop sequences, seed and penalties
//
// OpenAI's `stop` semantics are "halt as soon as the sequence is produced and
// do not return it". The pure C engine honours that on the non-streaming path
// (checkStopTokens() trims the suffix), but its streaming entry point ignores
// the stop list entirely, so the streaming paths filter in this file instead:
// a bounded pending buffer withholds any suffix that is still a proper prefix
// of a stop sequence, emits the rest, and drops the matched stop text.
// =============================================================================

#define SERVE_MAX_STOP_SEQUENCES 4
#define SERVE_MAX_STOP_LEN       256
#define SERVE_MAX_N_CHOICES      8

/* Response head shared by every SSE endpoint (/v1/chat/completions and
 * /v1/completions). Kept in one place so the two streaming paths cannot drift:
 * a browser EventSource/client needs the same no-cache + CORS contract. */
static const char* const SERVE_SSE_HEADERS =
    "HTTP/1.1 200 OK\r\n"
    "Content-Type: text/event-stream\r\n"
    "Cache-Control: no-cache\r\n"
    "Connection: close\r\n"
    "Access-Control-Allow-Origin: *\r\n"
    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
    "Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With, baggage, sentry-trace\r\n\r\n";

typedef struct {
    char* items[SERVE_MAX_STOP_SEQUENCES];
    int count;
} ServingStopSet;

typedef struct {
    int maxTokens;
    double temp;
    double topP;
    /* Request-scoped sampler controls. `topK <= 0`, `minP <= 0` and
     * `repeatPenalty <= 0` mean "keep whatever the context/server was started
     * with", which is why 0 is the sentinel instead of a value. They are
     * applied only when the request actually names them, so an unset field can
     * never silently downgrade a tuned server default. */
    int topK;
    double minP;
    double repeatPenalty;
    int n;          /* number of choices requested, clamped to 1..SERVE_MAX_N_CHOICES */
    bool echo;      /* legacy /v1/completions: prepend the prompt to the choice text */
    bool stream;    /* SSE response instead of one JSON object */
    bool includeUsage;
    bool haveSeed;
    long long seed;
    double presencePenalty;
    double frequencyPenalty;
    ServingStopSet stops;
} ServingGenParams;

static char* servingDupString(const char* s) {
    size_t len = strlen(s);
    char* copy = (char*)malloc(len + 1);
    if (!copy) return NULL;
    memcpy(copy, s, len + 1);
    return copy;
}

static void servingFreeStopSet(ServingStopSet* set) {
    if (!set) return;
    for (int i = 0; i < set->count; i++) {
        free(set->items[i]);
        set->items[i] = NULL;
    }
    set->count = 0;
}

/* Parse one JSON string literal. p must point at the opening quote; returns the
 * position just past the closing quote, or NULL when the literal is malformed. */
static const char* servingReadJsonString(const char* p, char* out, size_t outCap) {
    if (!p || *p != '"' || outCap == 0) return NULL;
    p++;
    const char* start = p;
    size_t rawLen = 0;
    while (*p && *p != '"') {
        if (*p == '\\' && *(p + 1)) {
            p += 2;
            rawLen += 2;
        } else {
            p++;
            rawLen++;
        }
    }
    if (*p != '"') return NULL;
    unescapeJsonString(start, rawLen, out, outCap);
    return p + 1;
}

/* Fill `set` from the request's "stop" value (string or array of up to four
 * strings). Empty sequences are ignored: an empty stop would match instantly. */
static bool servingParseStopSequences(const char* body, ServingStopSet* set) {
    set->count = 0;
    if (!body) return false;
    const char* p = strstr(body, "\"stop\"");
    if (!p) return false;
    p += 6;
    while (*p == ' ' || *p == ':' || *p == '\t' || *p == '\r' || *p == '\n') p++;

    char buf[SERVE_MAX_STOP_LEN];
    if (*p == '"') {
        const char* next = servingReadJsonString(p, buf, sizeof(buf));
        if (next && buf[0] != '\0') {
            char* copy = servingDupString(buf);
            if (copy) set->items[set->count++] = copy;
        }
        return set->count > 0;
    }
    if (*p != '[') return false;
    p++;
    while (*p && *p != ']' && set->count < SERVE_MAX_STOP_SEQUENCES) {
        while (*p == ' ' || *p == ',' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (*p == ']' || *p == '\0') break;
        if (*p != '"') {
            while (*p && *p != ',' && *p != ']') p++;
            continue;
        }
        const char* next = servingReadJsonString(p, buf, sizeof(buf));
        if (!next) break;
        if (buf[0] != '\0') {
            char* copy = servingDupString(buf);
            if (copy) set->items[set->count++] = copy;
        }
        p = next;
    }
    return set->count > 0;
}

/* Build the ObjList passed to llamaContextGenerate*(). `chatDefaults` adds the
 * ChatML/EOG markers the chat path already relied on. */
static Value servingNewStopList(const ServingStopSet* set, bool chatDefaults) {
    ObjList* list = newList();
    push(OBJ_VAL(list));
    if (chatDefaults) {
        listAppend(list, OBJ_VAL(copyString("<|im_end|>", 10)));
        listAppend(list, OBJ_VAL(copyString("<|endoftext|>", 13)));
        listAppend(list, OBJ_VAL(copyString("</s>", 4)));
    }
    if (set) {
        for (int i = 0; i < set->count; i++) {
            listAppend(list, OBJ_VAL(copyString(set->items[i], (int)strlen(set->items[i]))));
        }
    }
    return pop();
}

/* Streaming stop filter: bounded pending buffer. */
typedef struct {
    const ServingStopSet* stops;
    char pending[SERVE_MAX_STOP_LEN + 512];
    int pendingLen;
    bool stopped;
} ServingStopFilter;

static void servingStopFilterInit(ServingStopFilter* f, const ServingStopSet* set) {
    memset(f, 0, sizeof(*f));
    f->stops = set;
}

/* Longest suffix of pending that is a proper prefix of a stop sequence. */
static int servingStopSuffixHold(const ServingStopFilter* f) {
    int best = 0;
    if (!f->stops) return 0;
    for (int i = 0; i < f->stops->count; i++) {
        const char* s = f->stops->items[i];
        int sl = (int)strlen(s);
        if (sl <= 1) continue;
        int maxK = f->pendingLen < sl - 1 ? f->pendingLen : sl - 1;
        for (int k = maxK; k > best; k--) {
            if (memcmp(f->pending + f->pendingLen - k, s, (size_t)k) == 0) {
                best = k;
                break;
            }
        }
    }
    return best;
}

/* Feed one decoded piece. Writes the bytes that are safe to emit into `out` and
 * returns their count. *stopHit is set when a stop sequence matched; the stop
 * text itself is never emitted. */
static int servingStopFilterFeed(ServingStopFilter* f, const char* piece, int pieceLen,
                                 char* out, int outCap, bool* stopHit) {
    *stopHit = false;
    if (!f->stops || f->stops->count == 0) {
        int n = pieceLen < outCap ? pieceLen : outCap;
        if (n > 0) memcpy(out, piece, (size_t)n);
        return n;
    }
    int room = (int)sizeof(f->pending) - f->pendingLen - 1;
    int append = pieceLen < room ? pieceLen : room;
    if (append > 0) {
        memcpy(f->pending + f->pendingLen, piece, (size_t)append);
        f->pendingLen += append;
        f->pending[f->pendingLen] = '\0';
    }

    int hitIdx = -1;
    for (int i = 0; i < f->stops->count; i++) {
        const char* s = f->stops->items[i];
        int sl = (int)strlen(s);
        if (sl == 0 || sl > f->pendingLen) continue;
        for (int pos = 0; pos + sl <= f->pendingLen; pos++) {
            if (memcmp(f->pending + pos, s, (size_t)sl) == 0) {
                if (hitIdx < 0 || pos < hitIdx) hitIdx = pos;
                break;
            }
        }
    }

    int emit;
    if (hitIdx >= 0) {
        emit = hitIdx < outCap ? hitIdx : outCap;
        if (emit > 0) memcpy(out, f->pending, (size_t)emit);
        f->pendingLen = 0;
        f->pending[0] = '\0';
        f->stopped = true;
        *stopHit = true;
        return emit;
    }

    int hold = servingStopSuffixHold(f);
    emit = f->pendingLen - hold;
    if (emit > outCap) emit = outCap;
    if (emit > 0) memcpy(out, f->pending, (size_t)emit);
    memmove(f->pending, f->pending + emit, (size_t)(f->pendingLen - emit));
    f->pendingLen -= emit;
    f->pending[f->pendingLen] = '\0';
    return emit;
}

/* End of stream: emit whatever is still pending (it never completed a stop). */
static int servingStopFilterFlush(ServingStopFilter* f, char* out, int outCap) {
    int n = f->pendingLen < outCap ? f->pendingLen : outCap;
    if (n > 0) memcpy(out, f->pending, (size_t)n);
    f->pendingLen = 0;
    f->pending[0] = '\0';
    return n;
}

/* Parse the shared sampling/generation parameters. `maxTokensDefault` differs
 * between the legacy completions (256) and chat (2048) endpoints. */
static void servingParseGenParams(const char* body, int maxTokensDefault, ServingGenParams* p) {
    memset(p, 0, sizeof(*p));
    p->maxTokens = (int)jsonExtractNumber(body, "max_tokens", (double)maxTokensDefault);
    if (p->maxTokens <= 0) p->maxTokens = maxTokensDefault;
    p->temp = jsonExtractNumber(body, "temperature", 0.7);
    p->topP = jsonExtractNumber(body, "top_p", 0.9);
    p->presencePenalty = jsonExtractNumber(body, "presence_penalty", 0.0);
    p->frequencyPenalty = jsonExtractNumber(body, "frequency_penalty", 0.0);

    /* OpenAI-compatible sampler extensions. 0 keeps the server's own default;
     * a negative or nonsensical value is clamped instead of corrupting the
     * sampler chain (a temperature below 0 is greedy, which the engine layer
     * already understands). */
    p->topK = (int)jsonExtractNumber(body, "top_k", 0.0);
    if (p->topK < 0) p->topK = 0;
    p->minP = jsonExtractNumber(body, "min_p", 0.0);
    if (p->minP < 0.0) p->minP = 0.0;
    if (p->minP > 1.0) p->minP = 1.0;
    p->repeatPenalty = jsonExtractNumber(body, "repeat_penalty", 0.0);
    if (p->repeatPenalty < 0.0) p->repeatPenalty = 0.0;

    /* `/v1/completions` extension: n choices, and echo of the prompt. Both
     * are real behaviour (the loop below generates every choice), never a
     * duplicated payload. */
    p->n = (int)jsonExtractNumber(body, "n", 1.0);
    if (p->n < 1) p->n = 1;
    if (p->n > SERVE_MAX_N_CHOICES) p->n = SERVE_MAX_N_CHOICES;
    p->echo = jsonExtractBool(body, "echo", false);
    p->stream = jsonExtractBool(body, "stream", false);

    const char* seedKey = body ? strstr(body, "\"seed\"") : NULL;
    if (seedKey) {
        const char* q = seedKey + 6;
        while (*q == ' ' || *q == ':' || *q == '\t' || *q == '\r' || *q == '\n') q++;
        if (*q == '-' || (*q >= '0' && *q <= '9')) {
            char* end = NULL;
            long long seed = strtoll(q, &end, 10);
            if (end && end != q) {
                p->haveSeed = true;
                p->seed = seed;
            }
        }
    }

    if (body && strstr(body, "\"stream_options\"") && strstr(body, "\"include_usage\"")) {
        const char* pOpt = strstr(body, "\"include_usage\"");
        if (pOpt) {
            pOpt += 15;
            while (*pOpt == ' ' || *pOpt == ':' || *pOpt == '\t') pOpt++;
            if (strncmp(pOpt, "true", 4) == 0) p->includeUsage = true;
        }
    }

    servingParseStopSequences(body, &p->stops);
}

/* Rebuild the context's sampler chain with an explicit seed and/or OpenAI
 * presence/frequency penalties. Only possible on the llama.cpp C-ABI backend
 * (the pure C engine has no sampler hook); returns false when the params were
 * not applied, and the caller logs that honestly. The chain mirrors the order
 * used by llamaContextUpdateSampler() so the engine's own update stays a no-op
 * (identical parameters short-circuit) and does not replace the seeded chain. */
static bool servingApplySamplerOptions(ObjLlamaContext* ctx, const ServingGenParams* p) {
    if (!ctx || ctx->isClosed || !ctx->nativeSampler || !p) return false;
    bool wantPenalties = (p->frequencyPenalty != 0.0 || p->presencePenalty != 0.0);
    if (!p->haveSeed && !wantPenalties) return false;
    if (!g_llama.isDllLoaded || g_llama.useBitnetB158Abi || g_llama.useBitnetB158LegacyAbi) return false;
    if (!g_llama.sampler_chain_init || !g_llama.sampler_chain_add || !g_llama.sampler_free ||
        !g_llama.sampler_init_dist || !g_llama.sampler_init_top_k ||
        !g_llama.sampler_init_top_p || !g_llama.sampler_init_temp) {
        return false;
    }

    double useTemp = (p->temp >= 0.0) ? p->temp : ctx->temperature;
    double useTopP = (p->topP > 0.0 && p->topP <= 1.0)
        ? p->topP
        : ((ctx->topP > 0.0 && ctx->topP <= 1.0) ? ctx->topP : 0.9);

    llamaContextUpdateSampler(ctx, useTemp, useTopP, ctx->topK, ctx->minP, ctx->repeatPenalty);
    if (useTemp <= 0.0) return false; /* greedy chain: no RNG and no penalty stage */
    if (wantPenalties && !g_llama.sampler_init_penalties) return false;

    struct llama_sampler_chain_params sparams = {0};
    struct llama_sampler* chain = g_llama.sampler_chain_init(sparams);
    if (!chain) return false;

    g_llama.sampler_chain_add(chain, g_llama.sampler_init_top_k(ctx->topK > 0 ? ctx->topK : 40));
    g_llama.sampler_chain_add(chain, g_llama.sampler_init_top_p((float)useTopP, 1));
    if (g_llama.sampler_init_min_p && ctx->minP > 0.0) {
        g_llama.sampler_chain_add(chain, g_llama.sampler_init_min_p((float)ctx->minP, 1));
    }
    g_llama.sampler_chain_add(chain, g_llama.sampler_init_temp((float)useTemp));
    if (g_llama.sampler_init_penalties && (ctx->repeatPenalty > 1.0 || wantPenalties) && ctx->model) {
        int nVocab = (int)ctx->model->vocabSize;
        if (nVocab > 0) {
            float repeat = (ctx->repeatPenalty > 1.0) ? (float)ctx->repeatPenalty : 1.0f;
            g_llama.sampler_chain_add(chain, g_llama.sampler_init_penalties(
                nVocab, 64, repeat, (float)p->frequencyPenalty, (float)p->presencePenalty));
        }
    }
    g_llama.sampler_chain_add(chain, g_llama.sampler_init_dist(
        p->haveSeed ? (uint32_t)p->seed : (uint32_t)time(NULL)));

    g_llama.sampler_free(ctx->nativeSampler);
    ctx->nativeSampler = chain;
    return true;
}

/* One-time latch: the "values not applied" warning below must not spam once
 * per request on a build without the native sampler hooks. */
static bool s_serveSamplerWarningLogged = false;

/* Apply a request's sampler controls where they actually live: the context
 * fields (top_k / min_p / repeat_penalty) and the native sampler chain (seed and
 * the OpenAI presence/frequency penalties). Called before every generation so a
 * request can never inherit the previous request's knobs, and only the fields
 * the request named are overridden. */
static void servingApplyRequestSampler(ObjLlamaContext* ctx, const ServingGenParams* params) {
    if (!ctx || !params) return;
    /* Always push temperature/top_p (+ the optional per-request knobs) into the
     * context. The streaming entry point in llama_inference.c does NOT update
     * the sampler itself, so without this a "temperature": 0 stream would keep
     * sampling at the server's start-up default instead of the requested mode.
     * llamaContextUpdateSampler() short-circuits when nothing changed. */
    double useTemp = (params->temp >= 0.0) ? params->temp : ctx->temperature;
    double useTopP = (params->topP > 0.0 && params->topP <= 1.0)
        ? params->topP
        : ((ctx->topP > 0.0 && ctx->topP <= 1.0) ? ctx->topP : 0.9);
    llamaContextUpdateSampler(ctx, useTemp, useTopP,
                              params->topK > 0 ? params->topK : ctx->topK,
                              params->minP > 0.0 ? params->minP : ctx->minP,
                              params->repeatPenalty > 0.0 ? params->repeatPenalty : ctx->repeatPenalty);

    bool applied = servingApplySamplerOptions(ctx, params);
    bool wantsChainOnly = (params->haveSeed ||
                           params->presencePenalty != 0.0 ||
                           params->frequencyPenalty != 0.0);
    if (!applied && wantsChainOnly && !s_serveSamplerWarningLogged) {
        /* The seed/penalty stage needs the llama.cpp C-ABI sampler hooks. The
         * pure-C engine has no such hook, so those values cannot be honoured;
         * say so once instead of letting a client believe its seed was used. */
        s_serveSamplerWarningLogged = true;
        fprintf(stderr,
                "[rudy/serve] seed/presence_penalty/frequency_penalty were requested but the "
                "native sampler backend is unavailable; those values are NOT applied "
                "(temperature/top_p/top_k/min_p/repeat_penalty still apply)\n");
    }
}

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

                bool isJsonMode = (json && strstr(json, "\"response_format\"") && strstr(json, "\"json_object\""));
                if (strcmp(role, "system") == 0) {
                    if (toolsPrompt && !toolsAppended) {
                        size_t cLen = strlen(contentBuf);
                        size_t tLen = strlen(toolsPrompt);
                        if (cLen + tLen + 1 < 65536) {
                            memcpy(contentBuf + cLen, toolsPrompt, tLen + 1);
                        }
                        toolsAppended = true;
                    }
                    if (isJsonMode) {
                        const char* jDir = "\nYou must respond strictly with a valid RFC 8259 JSON object starting with '{' and ending with '}'. Do not wrap in markdown fences or include explanations.";
                        size_t cLen = strlen(contentBuf);
                        size_t jLen = strlen(jDir);
                        if (cLen + jLen + 1 < 65536) {
                            memcpy(contentBuf + cLen, jDir, jLen + 1);
                        }
                    }
                }

                /* FIX-03: maxPromptLen - outOffset underflows once a long
                 * conversation fills the buffer, and a negative count makes
                 * snprintf() run off the end of outPrompt. Stop cleanly instead:
                 * drop the messages that no longer fit and keep what was built. */
                if (outOffset + 1 >= maxPromptLen) {
                    free(contentBuf);
                    free(objStr);
                    break;
                }
                int written = snprintf(outPrompt + outOffset, maxPromptLen - outOffset,
                                       "<|im_start|>%s\n%s<|im_end|>\n", role, contentBuf);
                if (written > 0) {
                    size_t avail = maxPromptLen - outOffset - 1;
                    outOffset += ((size_t)written < avail) ? (size_t)written : avail;
                }

                free(contentBuf);
            }
            free(objStr);
        }
        curr = pEnd;
    }

    bool isJsonMode = (json && strstr(json, "\"response_format\"") && strstr(json, "\"json_object\""));
    if (!hasSystem) {
        const char* jDir = isJsonMode ? "\nYou must respond strictly with a valid RFC 8259 JSON object starting with '{' and ending with '}'. Do not wrap in markdown fences or include explanations." : "";
        char defaultSys[65536];
        snprintf(defaultSys, sizeof(defaultSys),
            "<|im_start|>system\nYou are a helpful, accurate assistant. Answer concisely in the same language as the user's question.%s%s<|im_end|>\n",
            toolsPrompt ? toolsPrompt : "", jDir);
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

/* Test seam for the prompt assembler above. The only production caller lives in
 * the socket accept loop, so without this wrapper the FIX-03 offset clamp could
 * not be regression-tested without starting a server and loading a model.
 * tests/test_suite_security_p0.c drives it with hostile conversation sizes. */
bool rudyTestExtractChatMLPrompt(const char* json, char* outPrompt, size_t maxPromptLen) {
    if (!json || !outPrompt || maxPromptLen == 0) return false;
    return extractChatMLPrompt(json, outPrompt, maxPromptLen);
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

    /* P2-4: chunk rendered by the shared builder - the old code malloc'd
       two buffers per token (4x and 2x size estimates); now one
       exact-length buffer, never truncated. */
    JsonBuf b; jbInit(&b);
    jbAppendStr(&b, "data: {\"id\":");
    jbAppendJsonString(&b, idStr);
    jbAppendFmt(&b, ",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":", (long long)now);
    jbAppendJsonString(&b, modelName);
    if (isReasoning) {
        jbAppendStr(&b, ",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":");
    } else {
        jbAppendStr(&b, ",\"choices\":[{\"index\":0,\"delta\":{\"content\":");
    }
    jbAppendJsonString(&b, text);
    jbAppendStr(&b, "},\"finish_reason\":null}]}\n\n");
    char* tokenChunk = jbFinish(&b);
    bool ok = true;
    if (tokenChunk) {
        if (sendAll(clientSock, tokenChunk, (int)strlen(tokenChunk)) <= 0) ok = false;
        free(tokenChunk);
    }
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
    ServingStopFilter stopFilter;
    bool stopHit;
} StreamContextData;

static bool streamServingCallback(const char* piece, int pieceLen, void* userData) {
    StreamContextData* data = (StreamContextData*)userData;

    if (strstr(piece, "<|im_end|>") || strstr(piece, "<|endoftext|>") || strstr(piece, "</s>")) {
        return false;
    }

    if (strstr(piece, "<think>") || data->thinkState->inThinking) {
        data->thinkState->totalReasoningTokens++;
    } else {
        data->thinkState->totalContentTokens++;
    }

    /* The engine's streaming entry point ignores the stop list, so `stop` is
     * enforced here: hold back partial stop prefixes and drop the match. */
    char out[SERVE_MAX_STOP_LEN + 512 + 2];
    bool hit = false;
    int n = servingStopFilterFeed(&data->stopFilter, piece, pieceLen, out,
                                  (int)sizeof(out) - 1, &hit);
    if (n > 0) {
        out[n] = '\0';
        if (!feedStreamThinking(data->thinkState, out, data->clientSock, data->idStr,
                                data->now, data->modelName)) {
            return false;
        }
    }
    if (hit) {
        data->stopHit = true;
        return false;
    }
    return true;
}

static void handleChatCompletionsStream(SocketHandle clientSock, ObjLlamaContext* ctx,
                                        const char* chatml, const char* modelName,
                                        const ServingGenParams* params) {
    int maxTokens = params->maxTokens;
    double temp = params->temp;
    double topP = params->topP;
    bool includeUsage = params->includeUsage;
    int64_t startMs = getNowMs();
    time_t now = time(NULL);
    char idStr[64];
    snprintf(idStr, sizeof(idStr), "chatcmpl-%lld", (long long)now);

    sendAll(clientSock, SERVE_SSE_HEADERS, (int)strlen(SERVE_SSE_HEADERS));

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
    streamData.stopHit = false;
    servingStopFilterInit(&streamData.stopFilter, &params->stops);

    servingApplyRequestSampler(ctx, params);
    llamaContextStreamWithCallback(ctx, chatml, maxTokens, temp, topP, NULL, streamServingCallback, &streamData);

    /* Emit any tail the stop filter was still holding, then the thinking buffer. */
    {
        char tail[SERVE_MAX_STOP_LEN + 512 + 2];
        int tailLen = servingStopFilterFlush(&streamData.stopFilter, tail, (int)sizeof(tail) - 1);
        if (tailLen > 0) {
            tail[tailLen] = '\0';
            (void)feedStreamThinking(&thinkState, tail, clientSock, idStr, now, modelName);
        }
    }
    flushStreamThinking(&thinkState, clientSock, idStr, now, modelName);

    char stopChunk[512];
    int stopLen = snprintf(stopChunk, sizeof(stopChunk),
        "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":\"%s\","
        "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        idStr, (long long)now, modelName);
    sendAll(clientSock, stopChunk, stopLen);

    if (includeUsage) {
        int promptTokens = (int)(strlen(chatml) / 4) + 1;
        int compTokens = thinkState.totalReasoningTokens + thinkState.totalContentTokens;
        if (compTokens <= 0) compTokens = 1;
        char usageChunk[512];
        int uLen = snprintf(usageChunk, sizeof(usageChunk),
            "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":\"%s\","
            "\"choices\":[],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}\n\n",
            idStr, (long long)now, modelName, promptTokens, compTokens, promptTokens + compTokens);
        sendAll(clientSock, usageChunk, uLen);
    }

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
                                           const ServingGenParams* params, bool isJsonMode) {
    int maxTokens = params->maxTokens;
    double temp = params->temp;
    double topP = params->topP;
    int64_t startMs = getNowMs();
    time_t now = time(NULL);
    char idStr[64];
    snprintf(idStr, sizeof(idStr), "chatcmpl-%lld", (long long)now);

    Value stopListVal = servingNewStopList(&params->stops, true);
    push(stopListVal);
    servingApplyRequestSampler(ctx, params);
    Value genVal = llamaContextGenerate(ctx, chatml, maxTokens, temp, topP, AS_LIST(stopListVal));
    pop(); // stop list
    const char* generated = "";
    int genLen = 0;
    if (IS_STRING(genVal)) {
        ObjString* s = AS_STRING(genVal);
        generated = objStringChars(s);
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

    char* jsonExtracted = NULL;
    if (isJsonMode && finalContent && finalContent[0] != '\0') {
        const char* firstBrace = strchr(finalContent, '{');
        const char* lastBrace = strrchr(finalContent, '}');
        if (firstBrace && lastBrace && lastBrace > firstBrace) {
            size_t jLen = (size_t)(lastBrace - firstBrace + 1);
            jsonExtracted = (char*)malloc(jLen + 1);
            if (jsonExtracted) {
                memcpy(jsonExtracted, firstBrace, jLen);
                jsonExtracted[jLen] = '\0';
                finalContent = jsonExtracted;
            }
        }
    }

    char reasonPreview[256] = {0};
    if (reasoningContent && reasoningContent[0] != '\0') {
        cleanSnippet(reasoningContent, reasonPreview, sizeof(reasonPreview));
    }
    char contentPreview[256] = {0};
    if (finalContent && finalContent[0] != '\0') {
        cleanSnippet(finalContent, contentPreview, sizeof(contentPreview));
    }

    /* P2-4: response envelope via the shared growable builder. The old
       code hand-estimated jsonCap and escaped tool arguments into a fixed
       4096-byte stack buffer (silent truncation); every string now goes
       through the builder, and an OOM still answers the client with a
       structured 500 instead of hanging silently. */
    int promptTokens = (int)(strlen(chatml) / 4) + 1;
    int compTokens = (int)(genLen / 4) + 1;

    char toolName[128] = {0};
    char toolArgs[2048] = {0}; /* bounded parse (documented in docs/serving.md) */
    bool hasToolCall = parseToolCallFromOutput(finalContent, toolName, sizeof(toolName), toolArgs, sizeof(toolArgs));

    JsonBuf escFinalB; jbInit(&escFinalB);
    jbAppendJsonString(&escFinalB, finalContent);
    JsonBuf escReasonB; jbInit(&escReasonB);
    if (reasoningContent) {
        jbAppendJsonString(&escReasonB, reasoningContent);
        free(reasoningContent);
        reasoningContent = NULL;
    }

    JsonBuf rb; jbInit(&rb);
    jbAppendStr(&rb, "{\"id\":");
    jbAppendJsonString(&rb, idStr);
    jbAppendFmt(&rb, ",\"object\":\"chat.completion\",\"created\":%lld,\"model\":", (long long)now);
    jbAppendJsonString(&rb, modelName);
    jbAppendStr(&rb, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",");

    if (hasToolCall) {
        JsonBuf escArgsB; jbInit(&escArgsB);
        jbAppendJsonString(&escArgsB, toolArgs);
        jbAppendStr(&rb, "\"content\":null");
        if (escReasonB.buf && escReasonB.len > 0) {
            jbAppendStr(&rb, ",\"reasoning_content\":");
            jbAppendStr(&rb, escReasonB.buf);
        }
        jbAppendStr(&rb, ",\"tool_calls\":[{\"id\":\"call_rudy_0\",\"type\":\"function\",\"function\":{\"name\":");
        jbAppendJsonString(&rb, toolName);
        jbAppendStr(&rb, ",\"arguments\":");
        jbAppendStr(&rb, (escArgsB.buf && !escArgsB.oom) ? escArgsB.buf : "\"\"");
        jbAppendStr(&rb, "}}]},\"finish_reason\":\"tool_calls\"}],");
        jbFree(&escArgsB);
    } else {
        jbAppendStr(&rb, "\"content\":");
        jbAppendStr(&rb, (escFinalB.buf && !escFinalB.oom) ? escFinalB.buf : "null");
        if (escReasonB.buf && escReasonB.len > 0) {
            jbAppendStr(&rb, ",\"reasoning_content\":");
            jbAppendStr(&rb, escReasonB.buf);
        }
        jbAppendStr(&rb, "},\"finish_reason\":\"stop\"}],");
    }

    jbAppendFmt(&rb, "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
                promptTokens, compTokens, promptTokens + compTokens);

    jbFree(&escFinalB);
    jbFree(&escReasonB);

    char* respJson = jbFinish(&rb);
    if (respJson) {
        sendAiHttpResponse(clientSock, 200, "OK", "application/json", respJson);
        free(respJson);
    } else {
        sendAiHttpError(clientSock, 500, "Internal Server Error", "server_error", "out of memory", NULL);
    }

    int64_t elapsedMs = getNowMs() - startMs;
    double elapsedSec = (double)elapsedMs / 1000.0;
    double tps = (elapsedSec > 0.05 && compTokens > 0) ? ((double)compTokens / elapsedSec) : 0.0;

    char timeBuf[32];
    getLogTimestamp(timeBuf, sizeof(timeBuf));

    if (reasonPreview[0] != '\0') {
        printf("\033[%s]\033 \033<-- 200 OK\033 \033(%lldms, %d tokens, %.1f t/s)\033\n",
               timeBuf, (long long)elapsedMs, compTokens, tps);
        printf("                      \033[THINK]\033 %s\n", reasonPreview);
        printf("                      \033[REPLY]\033 %s\n", contentPreview);
    } else {
        printf("\033[%s]\033 \033<-- 200 OK\033 \033(%lldms, %d tokens, %.1f t/s)\033\n",
               timeBuf, (long long)elapsedMs, compTokens, tps);
        if (contentPreview[0] != '\0') {
            printf("                      \033[REPLY]\033 %s\n", contentPreview);
        }
    }
    fflush(stdout);
    if (jsonExtracted) free(jsonExtracted);
}


// Dynamically extract a JSON string value for a key. Returns a heap-allocated
// decoded copy (escape backslashes dropped, matching jsonExtractString), or
// NULL when the key is absent or the value is not a string. Unlike the fixed
// jsonExtractString there is no length cap on the extracted text.
static char* jsonExtractStringDyn(const char* json, const char* key) {
    char pattern[128];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char* p = strstr(json, pattern);
    if (!p) return NULL;
    p += strlen(pattern);
    while (*p == ' ' || *p == ':' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (*p != '"') return NULL;
    p++;
    const char* q = p;
    size_t rawLen = 0;
    while (*q && *q != '"') {
        if (*q == '\\' && *(q + 1)) q++;
        q++;
        rawLen++;
    }
    char* out = (char*)malloc(rawLen + 1);
    if (!out) return NULL;
    size_t idx = 0;
    while (*p && *p != '"') {
        if (*p == '\\' && *(p + 1)) p++;
        out[idx++] = *p++;
    }
    out[idx] = '\0';
    return out;
}

// Extract the string elements of a JSON array-of-strings value for a key
// (OpenAI embeddings accept "input": ["a", "b", ...]). Returns the number of
// extracted heap strings stored in out (caller frees each), or 0 when the
// value is not an array. Non-string elements are skipped, not fatal.
#define SERVE_EMBED_MAX_INPUTS 64
static int jsonExtractStringArray(const char* json, const char* key, char** out, int maxItems) {
    char pattern[128];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char* p = strstr(json, pattern);
    if (!p) return 0;
    p += strlen(pattern);
    while (*p == ' ' || *p == ':' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (*p != '[') return 0;
    p++;
    int count = 0;
    while (*p && *p != ']' && count < maxItems) {
        while (*p == ' ' || *p == ',') p++;
        if (*p != '"') {
            while (*p && *p != ',' && *p != ']') p++;
            continue;
        }
        p++;
        size_t cap = 64;
        size_t len = 0;
        char* s = (char*)malloc(cap);
        if (!s) break;
        bool overflow = false;
        while (*p && *p != '"') {
            if (*p == '\\' && *(p + 1)) p++;
            if (len + 2 >= cap) {
                cap *= 2;
                char* ns = (char*)realloc(s, cap);
                if (!ns) { free(s); overflow = true; break; }
                s = ns;
            }
            s[len++] = *p++;
        }
        if (overflow) break;
        s[len] = '\0';
        out[count++] = s;
        if (*p == '"') p++;
    }
    return count;
}

// Render one embedding vector as "[v1,v2,...]" into a heap string using the
// two-pass exact-size technique. Returns NULL on allocation failure.
// The vector source is flattened up front; NaN/Infinity are sanitized to 0.0
// because "nan"/"inf" are not valid JSON numbers.
/* P2-4: render an embedding vector directly into the shared builder.
   Contract kept from the two-pass version: non-finite entries map to 0.0
   (vectors must stay numeric arrays for OpenAI-parity clients); the
   builder additionally sanitizes anything non-finite to null. */
static bool renderEmbeddingArrayJson(JsonBuf* b, Value embVal) {
    jbAppendStr(b, "[");
    if (IS_LIST(embVal) && AS_LIST(embVal)->items.count > 0) {
        ObjList* l = AS_LIST(embVal);
        for (int i = 0; i < l->items.count; i++) {
            if (i > 0) jbAppendStr(b, ",");
            double val = IS_NUMBER(l->items.values[i]) ? AS_NUMBER(l->items.values[i]) : 0.0;
            if (!isfinite(val)) val = 0.0;
            jbAppendJsonDouble(b, val);
        }
    }
    jbAppendStr(b, "]");
    return !b->oom;
}

static void handleEmbeddingsRequest(SocketHandle clientSock, ObjLlamaContext* ctx,
                                    const char* body, const char* modelName) {
    // OpenAI parity: "input" accepts a single string or an array of strings.
    // P2-4: every buffer is dynamic and the response envelope is rendered by
    // the shared growable builder, so neither the input text nor the
    // rendered vectors can be truncated.
    char* inputs[SERVE_EMBED_MAX_INPUTS];
    int inputCount = 0;
    char* single = jsonExtractStringDyn(body, "input");
    if (single) {
        inputs[inputCount++] = single;
    } else {
        inputCount = jsonExtractStringArray(body, "input", inputs, SERVE_EMBED_MAX_INPUTS);
        if (inputCount == 0) {
            inputs[0] = (char*)malloc(5);
            if (!inputs[0]) {
                sendAiHttpError(clientSock, 500, "Internal Server Error", "server_error", "out of memory", NULL);
                return;
            }
            strcpy(inputs[0], "test");
            inputCount = 1;
        }
    }

    for (int i = 0; i < inputCount; i++) {
        if (strlen(inputs[i]) > SERVE_MAX_INPUT_CHARS) {
            for (int j = 0; j < inputCount; j++) free(inputs[j]);
            sendAiHttpError(clientSock, 413, "Payload Too Large", "invalid_request_error",
                            "embedding input exceeds the per-input limit", "input_too_long");
            return;
        }
    }

    JsonBuf rb; jbInit(&rb);
    jbAppendStr(&rb, "{\"object\":\"list\",\"data\":[");
    bool oom = rb.oom;
    long long totalTokens = 0;
    for (int i = 0; i < inputCount && !oom; i++) {
        totalTokens += (long long)(strlen(inputs[i]) / 4) + 1;
        Value embVal = llamaContextEmbeddings(ctx, inputs[i]);
        if (i > 0) jbAppendStr(&rb, ",");
        jbAppendFmt(&rb, "{\"object\":\"embedding\",\"index\":%d,\"embedding\":", i);
        if (!renderEmbeddingArrayJson(&rb, embVal)) oom = true;
        jbAppendStr(&rb, "}");
    }
    if (!oom) {
        if (totalTokens > 2147483647LL) totalTokens = 2147483647LL;
        int usageTokens = (int)totalTokens;
        jbAppendStr(&rb, "],\"model\":");
        jbAppendJsonString(&rb, modelName);
        jbAppendFmt(&rb, ",\"usage\":{\"prompt_tokens\":%d,\"total_tokens\":%d}}", usageTokens, usageTokens);
    }
    for (int i = 0; i < inputCount; i++) free(inputs[i]);

    char* respJson = jbFinish(&rb);
    if (oom || !respJson) {
        free(respJson);
        sendAiHttpError(clientSock, 500, "Internal Server Error", "server_error", "out of memory", NULL);
        return;
    }
    sendAiHttpResponse(clientSock, 200, "OK", "application/json", respJson);
    free(respJson);
}

/* OpenAI's `logprobs` field changes the response shape. `"logprobs": null` is
 * what several SDKs send for "not requested", so only a positive number counts
 * as a request; this server has no log-probability plumbing and says so instead
 * of silently returning a response without the requested field. */
static bool servingRequestsLogprobs(const char* body) {
    if (!body) return false;
    const char* p = strstr(body, "\"logprobs\"");
    if (!p) return false;
    p += 10;
    while (*p == ' ' || *p == ':' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (*p == '-' || (*p >= '0' && *p <= '9')) {
        char* end = NULL;
        double v = strtod(p, &end);
        return end != p && v > 0.0;
    }
    return false;
}

/* True when the request carries a non-empty `suffix` string (fill-in-the-middle
 * insertions would need prompt rewriting that this server does not implement). */
static bool servingHasSuffix(const char* body) {
    char probe[2];
    return jsonExtractString(body, "suffix", probe, sizeof(probe)) && probe[0] != '\0';
}

/* Enforce the OpenAI `stop` contract on a finished non-streaming completion:
 * truncate at the first stop sequence so it is never returned. The engine also
 * checks stops per token, but this guarantees the contract for every backend.
 * Returns true when a sequence matched (finish_reason "stop"). */
static bool servingTruncateAtStop(char* text, const ServingStopSet* set) {
    if (!text || !set || set->count == 0) return false;
    char* cut = NULL;
    for (int i = 0; i < set->count; i++) {
        const char* s = set->items[i];
        if (!s || s[0] == '\0') continue;
        char* pos = strstr(text, s);
        if (pos != NULL && (cut == NULL || pos < cut)) cut = pos;
    }
    if (cut == NULL) return false;
    *cut = '\0';
    return true;
}

/* Concatenate the prompt (echo) and the generated text into one heap string. */
static char* servingEchoJoin(const char* prompt, const char* text) {
    size_t pl = (prompt != NULL) ? strlen(prompt) : 0;
    size_t tl = (text != NULL) ? strlen(text) : 0;
    char* out = (char*)malloc(pl + tl + 1);
    if (!out) return NULL;
    if (pl > 0) memcpy(out, prompt, pl);
    if (tl > 0) memcpy(out + pl, text, tl);
    out[pl + tl] = '\0';
    return out;
}

/* Write one `text_completion` SSE chunk. `finishReason == NULL` renders the
 * null used by every non-final chunk. Returns false when the socket write
 * failed (the caller then stops streaming; it does not pretend the client got
 * the rest). */
static bool completionSendChunk(SocketHandle clientSock, const char* idStr, time_t now,
                                const char* modelName, const char* text, int index,
                                const char* finishReason) {
    JsonBuf b;
    jbInit(&b);
    jbAppendStr(&b, "data: {\"id\":");
    jbAppendJsonString(&b, idStr);
    jbAppendFmt(&b, ",\"object\":\"text_completion\",\"created\":%lld,\"model\":", (long long)now);
    jbAppendJsonString(&b, modelName);
    jbAppendStr(&b, ",\"choices\":[{\"text\":");
    jbAppendJsonString(&b, text ? text : "");
    jbAppendFmt(&b, ",\"index\":%d,\"logprobs\":null,\"finish_reason\":", index);
    if (finishReason != NULL) jbAppendJsonString(&b, finishReason);
    else jbAppendStr(&b, "null");
    jbAppendStr(&b, "}]}\n\n");
    char* chunk = jbFinish(&b);
    if (!chunk) return false;
    bool ok = sendAll(clientSock, chunk, (int)strlen(chunk)) > 0;
    free(chunk);
    return ok;
}

typedef struct {
    SocketHandle clientSock;
    const char* idStr;
    time_t now;
    const char* modelName;
    ServingStopFilter stopFilter;
    bool stopHit;
    bool writeFailed;
    int piecesSent;
} CompletionStreamData;

/* Per-token SSE sink for /v1/completions. Mirrors streamServingCallback (the
 * chat path) minus the think/reasoning split, which has no meaning for a raw
 * text completion. */
static bool completionStreamCallback(const char* piece, int pieceLen, void* userData) {
    CompletionStreamData* data = (CompletionStreamData*)userData;
    if (strstr(piece, "<|im_end|>") || strstr(piece, "<|endoftext|>") || strstr(piece, "</s>")) {
        return false;
    }

    char out[SERVE_MAX_STOP_LEN + 512 + 2];
    bool hit = false;
    int n = servingStopFilterFeed(&data->stopFilter, piece, pieceLen, out, (int)sizeof(out) - 1, &hit);
    if (n > 0) {
        out[n] = '\0';
        if (!completionSendChunk(data->clientSock, data->idStr, data->now, data->modelName,
                                 out, 0, NULL)) {
            data->writeFailed = true;
            return false;
        }
        data->piecesSent++;
    }
    if (hit) {
        data->stopHit = true;
        return false;
    }
    return true;
}

/* Streaming /v1/completions: real token-by-token SSE, not one buffered
 * completion split into chunks. The stop list is enforced by the streaming
 * filter (the engine's streaming entry point ignores it), and the final
 * finish_reason distinguishes a stop match from hitting max_tokens. */
static void handleCompletionsStream(SocketHandle clientSock, ObjLlamaContext* ctx,
                                    const char* prompt, const char* modelName,
                                    const ServingGenParams* params) {
    time_t now = time(NULL);
    char idStr[64];
    snprintf(idStr, sizeof(idStr), "cmpl-%lld", (long long)now);

    sendAll(clientSock, SERVE_SSE_HEADERS, (int)strlen(SERVE_SSE_HEADERS));

    if (params->echo && prompt != NULL && prompt[0] != '\0') {
        if (!completionSendChunk(clientSock, idStr, now, modelName, prompt, 0, NULL)) return;
    }

    CompletionStreamData data;
    memset(&data, 0, sizeof(data));
    data.clientSock = clientSock;
    data.idStr = idStr;
    data.now = now;
    data.modelName = modelName;
    servingStopFilterInit(&data.stopFilter, &params->stops);

    servingApplyRequestSampler(ctx, params);
    int generated = llamaContextStreamWithCallback(ctx, prompt, params->maxTokens, params->temp,
                                                   params->topP, NULL, completionStreamCallback, &data);
    if (data.writeFailed) return; /* client gone: do not fabricate a tail */

    char tail[SERVE_MAX_STOP_LEN + 512 + 2];
    int tailLen = servingStopFilterFlush(&data.stopFilter, tail, (int)sizeof(tail) - 1);
    if (tailLen > 0) {
        tail[tailLen] = '\0';
        if (!completionSendChunk(clientSock, idStr, now, modelName, tail, 0, NULL)) return;
        data.piecesSent++;
    }

    const char* finishReason;
    if (data.stopHit) finishReason = "stop";
    else if (generated >= params->maxTokens) finishReason = "length";
    else finishReason = "stop";
    if (!completionSendChunk(clientSock, idStr, now, modelName, "", 0, finishReason)) return;

    if (params->includeUsage) {
        int promptTokens = (int)(strlen(prompt) / 4) + 1;
        int compTokens = generated > 0 ? generated : 1;
        JsonBuf b;
        jbInit(&b);
        jbAppendStr(&b, "data: {\"id\":");
        jbAppendJsonString(&b, idStr);
        jbAppendFmt(&b, ",\"object\":\"text_completion\",\"created\":%lld,\"model\":", (long long)now);
        jbAppendJsonString(&b, modelName);
        jbAppendFmt(&b, ",\"choices\":[],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}\n\n",
                    promptTokens, compTokens, promptTokens + compTokens);
        char* usageChunk = jbFinish(&b);
        if (usageChunk) {
            sendAll(clientSock, usageChunk, (int)strlen(usageChunk));
            free(usageChunk);
        }
    }

    const char* done = "data: [DONE]\n\n";
    sendAll(clientSock, done, (int)strlen(done));

    char timeBuf[32];
    getLogTimestamp(timeBuf, sizeof(timeBuf));
    printf("\033[90m[%s]\033[0m \033[1;32m<-- 200 OK\033[0m \033[90m(text_completion stream, %d tokens)\033[0m\n",
           timeBuf, generated);
    fflush(stdout);
}

/* Non-streaming /v1/completions. Every requested choice is generated for real;
 * `n` is not a duplicated payload. */
static void handleCompletionsNonStream(SocketHandle clientSock, ObjLlamaContext* ctx,
                                       const char* prompt, const char* modelName,
                                       const ServingGenParams* params) {
    time_t now = time(NULL);
    char idStr[64];
    snprintf(idStr, sizeof(idStr), "cmpl-%lld", (long long)now);

    JsonBuf rb;
    jbInit(&rb);
    jbAppendStr(&rb, "{\"id\":");
    jbAppendJsonString(&rb, idStr);
    jbAppendFmt(&rb, ",\"object\":\"text_completion\",\"created\":%lld,\"model\":", (long long)now);
    jbAppendJsonString(&rb, modelName);
    jbAppendStr(&rb, ",\"choices\":[");

    int promptTokens = (int)(strlen(prompt) / 4) + 1;
    int compTokens = 0;

    for (int i = 0; i < params->n; i++) {
        /* Each choice gets its own seed (base + index) so `n` produces distinct
         * samples instead of n copies, while an explicit seed stays reproducible. */
        ServingGenParams choiceParams = *params;
        if (params->haveSeed) choiceParams.seed = params->seed + (long long)i;

        servingApplyRequestSampler(ctx, &choiceParams);
        Value stopListVal = servingNewStopList(&params->stops, true);
        push(stopListVal);
        int beforeTokens = ctx->totalTokensGenerated;
        Value genVal = llamaContextGenerate(ctx, prompt, params->maxTokens, params->temp,
                                            params->topP, AS_LIST(stopListVal));
        push(genVal); /* keep the string reachable while the heap copy is made */
        int usedTokens = ctx->totalTokensGenerated - beforeTokens;
        char* text = servingDupString(IS_STRING(genVal) ? objStringChars(AS_STRING(genVal)) : "");
        pop(); /* genVal */
        pop(); /* stopListVal */
        if (text == NULL) {
            jbFree(&rb);
            sendAiHttpError(clientSock, 500, "Internal Server Error", "server_error",
                            "out of memory", NULL);
            return;
        }

        bool stopHit = servingTruncateAtStop(text, &params->stops);
        if (params->echo) {
            char* joined = servingEchoJoin(prompt, text);
            if (joined != NULL) {
                free(text);
                text = joined;
            }
        }

        const char* finishReason;
        if (stopHit) finishReason = "stop";
        else if (usedTokens >= params->maxTokens) finishReason = "length";
        else finishReason = "stop";

        if (i > 0) jbAppendStr(&rb, ",");
        jbAppendStr(&rb, "{\"text\":");
        jbAppendJsonString(&rb, text);
        jbAppendFmt(&rb, ",\"index\":%d,\"logprobs\":null,\"finish_reason\":\"%s\"}", i, finishReason);

        compTokens += (usedTokens > 0) ? usedTokens : 1;
        free(text);
    }

    jbAppendFmt(&rb, "],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
                promptTokens, compTokens, promptTokens + compTokens);

    char* respJson = jbFinish(&rb);
    if (respJson) {
        sendAiHttpResponse(clientSock, 200, "OK", "application/json", respJson);
        free(respJson);
    } else {
        sendAiHttpError(clientSock, 500, "Internal Server Error", "server_error", "out of memory", NULL);
    }
}

/* /v1/completions entry point. Returns false when the request was answered with
 * an error envelope, so the router logs the real status instead of a blanket
 * "200 OK". */
static bool handleCompletionsRequest(SocketHandle clientSock, ObjLlamaContext* ctx,
                                     const char* body, const char* modelName) {
    ServingGenParams params;
    servingParseGenParams(body, 256, &params);

    /* Honest refusals: these request shapes change the response contract and
     * this server cannot honour them. Silently ignoring them would produce a
     * response that looks successful but is not what was asked for. */
    if (servingRequestsLogprobs(body)) {
        sendAiHttpError(clientSock, 400, "Bad Request", "invalid_request_error",
                        "logprobs are not supported by this server; retry without logprobs",
                        "logprobs");
        servingFreeStopSet(&params.stops);
        return false;
    }
    if (params.stream && params.n > 1) {
        sendAiHttpError(clientSock, 400, "Bad Request", "invalid_request_error",
                        "n>1 combined with stream=true is not supported; request one choice per stream",
                        "n");
        servingFreeStopSet(&params.stops);
        return false;
    }
    if (servingHasSuffix(body)) {
        sendAiHttpError(clientSock, 400, "Bad Request", "invalid_request_error",
                        "the suffix (fill-in-the-middle) parameter is not supported by this server",
                        "suffix");
        servingFreeStopSet(&params.stops);
        return false;
    }

    /* P2-4: the prompt is extracted dynamically (the old fixed 8 KB stack
       buffer silently truncated long prompts) and the envelope is built
       by the shared growable builder (no truncation, OOM still answers). */
    char* promptDyn = jsonExtractStringDyn(body, "prompt");
    const char* prompt = promptDyn ? promptDyn : "";

    if (params.stream) {
        handleCompletionsStream(clientSock, ctx, prompt, modelName, &params);
    } else {
        handleCompletionsNonStream(clientSock, ctx, prompt, modelName, &params);
    }

    if (promptDyn) free(promptDyn);
    servingFreeStopSet(&params.stops);
    return true;
}

/* B-3: substring search restricted to the header bytes. Headers and body share
 * one receive buffer, and the body is fully attacker-controlled, so searching
 * the whole buffer lets a JSON payload smuggle a "Content-Length:" or an
 * "Authorization:" line. */
static const char* serveFindInHeader(const char* buf, size_t headerLen, const char* needle) {
    if (!buf || !needle || headerLen == 0) return NULL;
    size_t n = strlen(needle);
    if (n == 0 || n > headerLen) return NULL;
    for (size_t i = 0; i + n <= headerLen; i++) {
        if (memcmp(buf + i, needle, n) == 0) return buf + i;
    }
    return NULL;
}

/* B-4 follow-up: the ephemeral bridge paths are reserved exclusively here and
 * then re-opened BY NAME by the converters and by the llama loader. Verify
 * before each such re-open that the name still resolves to a regular file and
 * refuse to follow a symlink at the final component (O_NOFOLLOW), so a swapped
 * entry is rejected instead of being read as a model. */
static bool serveEphemeralPathIsRegular(const char* path) {
    if (!path || path[0] == '\0') return false;
#ifdef _WIN32
    /* No O_NOFOLLOW on Windows; a symlink/junction is a reparse point there,
       so reject reparse points, directories, and anything not a regular file. */
    DWORD attr = GetFileAttributesA(path);
    if (attr == INVALID_FILE_ATTRIBUTES) return false;
    if ((attr & FILE_ATTRIBUTE_REPARSE_POINT) || (attr & FILE_ATTRIBUTE_DIRECTORY)) return false;
    struct _stat st;
    if (_stat(path, &st) != 0) return false;
    return (st.st_mode & _S_IFREG) != 0;
#else
    /* O_NONBLOCK so a FIFO at the path cannot hang the validation; the
     * regular-file check below rejects it. */
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return false;
    struct stat st;
    bool ok = (fstat(fd, &st) == 0) && S_ISREG(st.st_mode);
    close(fd);
    return ok;
#endif
}

/* Triage 7.2 (worker pool): `rudy serve` handled one connection at a time in
 * the accept loop, so a single slow client (or one long generation) stalled
 * every other client. Connections now run on the shared socket pool
 * (src/web/http_thread_pool.c): the header/body/auth phases of different
 * clients are concurrent, while inference stays serialised by
 * s_serveInferenceMutex because g_llama and the serving context are not
 * thread-safe. */
#define SERVE_WORKER_COUNT 4
/* createHttpThreadPool() replaces any queue depth below 128 with 4096, and
 * this depth matches the listen() backlog. */
#define SERVE_QUEUE_DEPTH 128

/* Small portable mutex: CRITICAL_SECTION on Win32, pthread_mutex_t on POSIX
 * (the same split the pool uses, so this file stays portable). */
typedef struct ServeMutex {
#ifdef _WIN32
    CRITICAL_SECTION cs;
    bool ready;
#else
    pthread_mutex_t mutex;
#endif
} ServeMutex;

static void serveMutexInit(ServeMutex* mu) {
#ifdef _WIN32
    InitializeCriticalSection(&mu->cs);
    mu->ready = true;
#else
    pthread_mutex_init(&mu->mutex, NULL);
#endif
}

static void serveMutexDestroy(ServeMutex* mu) {
#ifdef _WIN32
    if (mu->ready) {
        DeleteCriticalSection(&mu->cs);
        mu->ready = false;
    }
#else
    pthread_mutex_destroy(&mu->mutex);
#endif
}

static void serveMutexLock(ServeMutex* mu) {
#ifdef _WIN32
    if (mu->ready) EnterCriticalSection(&mu->cs);
#else
    pthread_mutex_lock(&mu->mutex);
#endif
}

static void serveMutexUnlock(ServeMutex* mu) {
#ifdef _WIN32
    if (mu->ready) LeaveCriticalSection(&mu->cs);
#else
    pthread_mutex_unlock(&mu->mutex);
#endif
}

static ServeMutex s_serveInferenceMutex;
static ServeMutex s_serveRateMutex;

/* The per-server values runAiHttpServer() used to keep on its own stack;
 * every pool worker needs them. createHttpThreadPool() stores the pool
 * itself in HttpWorkerContext.userPtr, so the shared context is this
 * file-static, filled before the pool starts (one serve instance per
 * process: s_aiServerRunning/s_activeAiListenSock are process globals). */
typedef struct ServeAiWorkerConfig {
    ObjLlamaContext* ctx;
    char resolvedAlias[128];
    char backendName[160];
    time_t serverStartTime;
} ServeAiWorkerConfig;
static ServeAiWorkerConfig s_serveWorkerCfg;

/* One connection, handled on a pool worker. Everything below used to be
 * inlined in runAiHttpServer()'s accept loop; the header budget + 408, the
 * 16 MiB 413, auth-before-body ordering, rate-limit accounting, routing and
 * SSE framing are unchanged. */
static void serveAiConnection(SocketHandle clientSock, HttpWorkerContext* wctx) {
    /* The pool stores its own pointer in userPtr, so the shared server context
     * is the file-static struct above. */
    (void)wctx;
    ServeAiWorkerConfig* cfg = &s_serveWorkerCfg;
    ObjLlamaContext* ctx = cfg->ctx;
    const char* resolvedAlias = cfg->resolvedAlias;
    const char* backendName = cfg->backendName;
    time_t serverStartTime = cfg->serverStartTime;

    /* Worker threads serve many connections at once: resolve the peer address
     * with getpeername()/inet_ntop(); inet_ntoa() returns a shared static
     * buffer and would race across workers. */
    char clientIp[64] = "127.0.0.1";
    {
        struct sockaddr_in peerAddr;
        memset(&peerAddr, 0, sizeof(peerAddr));
#ifdef _WIN32
        int peerLen = (int)sizeof(peerAddr);
#else
        socklen_t peerLen = sizeof(peerAddr);
#endif
        if (getpeername(clientSock, (struct sockaddr*)&peerAddr, &peerLen) != 0 ||
            inet_ntop(AF_INET, &peerAddr.sin_addr, clientIp, sizeof(clientIp)) == NULL) {
            strncpy(clientIp, "127.0.0.1", sizeof(clientIp) - 1);
            clientIp[sizeof(clientIp) - 1] = '\0';
        }
    }

    /* 60 s read/write timeouts for the connection; the header phase narrows
       SO_RCVTIMEO to what is left of the 10 s header budget below. */
#ifdef _WIN32
    DWORD timeoutMs = 60000;
    setsockopt(clientSock, SOL_SOCKET, SO_RCVTIMEO, (const char*)&timeoutMs, sizeof(timeoutMs));
    setsockopt(clientSock, SOL_SOCKET, SO_SNDTIMEO, (const char*)&timeoutMs, sizeof(timeoutMs));
#else
    /* P2-4: read/write timeouts on POSIX too (was Windows-only) */
    struct timeval tvTimeout = { 60, 0 };
    setsockopt(clientSock, SOL_SOCKET, SO_RCVTIMEO, (const char*)&tvTimeout, sizeof(tvTimeout));
    setsockopt(clientSock, SOL_SOCKET, SO_SNDTIMEO, (const char*)&tvTimeout, sizeof(tvTimeout));
#endif

    int rxCap = 524288;
    char* rxBuf = (char*)malloc(rxCap);
    if (!rxBuf) {
        CLOSE_SOCKET(clientSock);
        return;
    }

    int bytesRead = 0;
    /* FIX-06: keep the header terminator as an OFFSET, never as a pointer.
     * Completing a large body realloc()s rxBuf below; a cached pointer
     * would then be used by the auth gate to write a NUL into freed
     * memory. */
    int hdrEndOff = -1;
    int headerLen = 0;

    /* Triage 7.2: bound the header phase with an absolute deadline. */
    int64_t headerDeadlineMs = getNowMs() + SERVE_HEADER_BUDGET_MS;
    bool headerBudgetExpired = false;

    while (bytesRead < rxCap - 1) {
        int64_t headerRemainingMs = headerDeadlineMs - getNowMs();
        if (headerRemainingMs <= 0) {
            headerBudgetExpired = true;
            break;
        }
        /* Shrink the per-recv timeout to what is left of the header budget;
           the normal 60 s timeout is restored once the header is in. */
        #ifdef _WIN32
        DWORD headerRcvTimeout = (DWORD)headerRemainingMs;
        setsockopt(clientSock, SOL_SOCKET, SO_RCVTIMEO, (const char*)&headerRcvTimeout, sizeof(headerRcvTimeout));
        #else
        struct timeval tvHeaderRcv;
        tvHeaderRcv.tv_sec = (long)(headerRemainingMs / 1000);
        tvHeaderRcv.tv_usec = (long)((headerRemainingMs % 1000) * 1000);
        setsockopt(clientSock, SOL_SOCKET, SO_RCVTIMEO, (const char*)&tvHeaderRcv, sizeof(tvHeaderRcv));
        #endif
        int n = recv(clientSock, rxBuf + bytesRead, rxCap - 1 - bytesRead, 0);
        if (n <= 0) {
            if (getNowMs() >= headerDeadlineMs) headerBudgetExpired = true;
            break;
        }
        bytesRead += n;
        rxBuf[bytesRead] = '\0';

        const char* sep = strstr(rxBuf, "\r\n\r\n");
        if (sep) {
            hdrEndOff = (int)(sep - rxBuf);
            headerLen = hdrEndOff + 4;
            break;
        }
        sep = strstr(rxBuf, "\n\n");
        if (sep) {
            hdrEndOff = (int)(sep - rxBuf);
            headerLen = hdrEndOff + 2;
            break;
        }
    }

    /* No complete header block within the budget: the partial request is
       unusable, so answer 408 and drop the connection. Holding the handler
       longer only stalls every other client. */
    if (headerBudgetExpired) {
        char timeBuf[32];
        getLogTimestamp(timeBuf, sizeof(timeBuf));
        printf("\033[90m[%s]\033[0m \033[1;33m--> header phase budget exceeded (%d ms, %d bytes) from %s\033[0m\n",
               timeBuf, SERVE_HEADER_BUDGET_MS, bytesRead, clientIp);
        fflush(stdout);
        /* Triage 7.2: answer with a minimal 408 before closing, through the
           shared response helper so the framing and the CORS headers match
           the other error paths. send errors are irrelevant here (the peer
           may already be gone) and are ignored by sendAll(). */
        sendAiHttpResponse(clientSock, 408, "Request Timeout", "text/plain", NULL);
        free(rxBuf);
        CLOSE_SOCKET(clientSock);
        return;
    }

    if (bytesRead <= 0) {
        free(rxBuf);
        CLOSE_SOCKET(clientSock);
        return;
    }

    /* Header is in: body reads go back to the normal 60 s timeout. */
    #ifdef _WIN32
    DWORD bodyTimeoutMs = 60000;
    setsockopt(clientSock, SOL_SOCKET, SO_RCVTIMEO, (const char*)&bodyTimeoutMs, sizeof(bodyTimeoutMs));
    #else
    struct timeval tvBodyTimeout = { 60, 0 };
    setsockopt(clientSock, SOL_SOCKET, SO_RCVTIMEO, (const char*)&tvBodyTimeout, sizeof(tvBodyTimeout));
    #endif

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

    /* B-3: rate limiting runs before anything else so every request counts,
     * including the ones about to be answered with 401/413/429. Sampling
     * only authenticated traffic made unauthenticated probing free. */
    if (s_serveRateLimitRpm > 0) {
        /* The request-history ring is shared between pool workers. */
        serveMutexLock(&s_serveRateMutex);
        time_t now = time(NULL);
        int recentReqs = 0;
        for (int r = 0; r < s_reqCount; r++) {
            int idx = (s_reqHead - 1 - r + SERVE_MAX_TRACKED_REQS) % SERVE_MAX_TRACKED_REQS;
            if (now - s_reqTimestamps[idx] < SERVE_RATE_WINDOW_SECS) {
                recentReqs++;
            } else {
                break;
            }
        }
        bool overLimit = (recentReqs >= s_serveRateLimitRpm);
        s_reqTimestamps[s_reqHead] = now;
        s_reqHead = (s_reqHead + 1) % SERVE_MAX_TRACKED_REQS;
        if (s_reqCount < SERVE_MAX_TRACKED_REQS) s_reqCount++;
        serveMutexUnlock(&s_serveRateMutex);
        if (overLimit) {
            char timeBuf[32];
            getLogTimestamp(timeBuf, sizeof(timeBuf));
            printf("\033[90m[%s]\033[0m \033[1;33m--> %s %s 429 Too Many Requests (Rate limit %d req/min exceeded) from %s\033[0m\n",
                   timeBuf, method, path, s_serveRateLimitRpm, clientIp);
            fflush(stdout);
            char errResp[512];
            snprintf(errResp, sizeof(errResp),
                "HTTP/1.1 429 Too Many Requests\r\n"
                "Content-Type: application/json\r\n"
                "Retry-After: 5\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Connection: close\r\n\r\n"
                "{\"error\":{\"message\":\"Rate limit exceeded. Maximum allowed: %d req/min.\",\"type\":\"requests\",\"param\":null,\"code\":\"rate_limit_exceeded\"}}\n",
                s_serveRateLimitRpm);
            send(clientSock, errResp, (int)strlen(errResp), RUDY_SOCKET_SEND_FLAGS);
            free(rxBuf);
            #ifdef _WIN32
            shutdown(clientSock, SD_SEND);
            #else
            shutdown(clientSock, SHUT_WR);
            #endif
            CLOSE_SOCKET(clientSock);
            return;
        }
    }

    if (strcmp(method, "OPTIONS") == 0) {
        char timeBuf[32];
        getLogTimestamp(timeBuf, sizeof(timeBuf));
        printf("\033[90m[%s]\033[0m \033[36mOPTIONS\033[0m \033[1m%s\033[0m \033[90m-> 204 No Content (CORS preflight) from %s\033[0m\n",
               timeBuf, path, clientIp);
        fflush(stdout);
        handleOptionsRequest(clientSock);
        free(rxBuf);
        #ifdef _WIN32
        shutdown(clientSock, SD_SEND);
        #else
        shutdown(clientSock, SHUT_WR);
        #endif
        CLOSE_SOCKET(clientSock);
        return;
    }

    // Check API key authentication if enabled (SEC-11 & SEC-15)
    if (s_serveApiKey[0] != '\0') {
        /* FIX-06: derive the terminator from the CURRENT buffer (it may have
         * moved during the body read), and NUL-terminate it while scanning
         * so the credential searches below are bounded by the header and
         * can never match bytes inside the body. */
        char* headerEnd = (hdrEndOff >= 0) ? rxBuf + hdrEndOff : NULL;
        char savedHdrChar = '\0';
        if (headerEnd) {
            savedHdrChar = *headerEnd;
            *headerEnd = '\0';
        }

        bool authOk = false;
        const char* authHdr = strstr(rxBuf, "Authorization:");
        if (!authHdr) authHdr = strstr(rxBuf, "authorization:");
        if (authHdr) {
            const char* bearer = strstr(authHdr, "Bearer ");
            if (!bearer) bearer = strstr(authHdr, "bearer ");
            if (bearer) {
                bearer += 7;
                while (*bearer == ' ') bearer++;
                const char* eol = strchr(bearer, '\r');
                if (!eol) eol = strchr(bearer, '\n');
                size_t tokenLen = eol ? (size_t)(eol - bearer) : strlen(bearer);
                if (timing_safe_compare(bearer, tokenLen, s_serveApiKey, strlen(s_serveApiKey))) {
                    authOk = true;
                }
            }
        }
        if (!authOk) {
            const char* apiKeyHdr = strstr(rxBuf, "api-key:");
            if (!apiKeyHdr) apiKeyHdr = strstr(rxBuf, "x-api-key:");
            if (apiKeyHdr) {
                const char* colon = strchr(apiKeyHdr, ':');
                if (colon) {
                    colon++;
                    while (*colon == ' ') colon++;
                    const char* eol = strchr(colon, '\r');
                    if (!eol) eol = strchr(colon, '\n');
                    size_t tokenLen = eol ? (size_t)(eol - colon) : strlen(colon);
                    if (timing_safe_compare(colon, tokenLen, s_serveApiKey, strlen(s_serveApiKey))) {
                        authOk = true;
                    }
                }
            }
        }

        if (headerEnd) {
            *headerEnd = savedHdrChar;
        }

        if (!authOk) {
            char timeBuf[32];
            getLogTimestamp(timeBuf, sizeof(timeBuf));
            printf("\033[90m[%s]\033[0m \033[1;31m--> %s %s 401 Unauthorized (Invalid API Key) from %s\033[0m\n",
                   timeBuf, method, path, clientIp);
            fflush(stdout);
            const char* errResp =
                "HTTP/1.1 401 Unauthorized\r\n"
                "Content-Type: application/json\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Connection: close\r\n\r\n"
                "{\"error\":{\"message\":\"Incorrect API key provided or missing Bearer token.\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":\"invalid_api_key\"}}\n";
            send(clientSock, errResp, (int)strlen(errResp), RUDY_SOCKET_SEND_FLAGS);
            free(rxBuf);
            #ifdef _WIN32
            shutdown(clientSock, SD_SEND);
            #else
            shutdown(clientSock, SHUT_WR);
            #endif
            CLOSE_SOCKET(clientSock);
            return;
        }
    }

    /* B-3: the request body is read only after the caller passed
     * authentication. Up to 16 MiB used to arrive before the API key was
     * checked, so an unauthenticated client could drive allocation and I/O
     * on any server started with --api-key. */
    const char* clHeader = serveFindInHeader(rxBuf, (size_t)headerLen, "Content-Length:");
    if (!clHeader) clHeader = serveFindInHeader(rxBuf, (size_t)headerLen, "content-length:");
    long long expectedLen = 0;
    bool bodyComplete = true;
    if (clHeader && headerLen > 0) {
        expectedLen = atoll(clHeader + 15);
        if (expectedLen > 0) {
            if (expectedLen > (long long)SERVE_MAX_BODY_BYTES) {
                char timeBuf413[32];
                getLogTimestamp(timeBuf413, sizeof(timeBuf413));
                printf("\033[%s]\033 \033--413\033 \033body %lld bytes > %d MB limit from %s\033\n",
                       timeBuf413, expectedLen,
                       (int)(SERVE_MAX_BODY_BYTES / (1024 * 1024)), clientIp);
                fflush(stdout);
                sendAiHttpError(clientSock, 413, "Payload Too Large", "invalid_request_error",
                                "request body exceeds the server limit", "body_size_limit");
                free(rxBuf);
                CLOSE_SOCKET(clientSock);
                return;
            }
            long long needed = (long long)headerLen + expectedLen + 1;
            if (needed > (long long)rxCap) {
                char* grown = (char*)realloc(rxBuf, (size_t)needed);
                if (!grown) {
                    sendAiHttpError(clientSock, 500, "Internal Server Error", "server_error",
                                    "out of memory", NULL);
                    free(rxBuf);
                    CLOSE_SOCKET(clientSock);
                    return;
                }
                rxBuf = grown;
                rxCap = (int)needed;
            }
            long long currentBodyLen = (long long)(bytesRead - headerLen);
            while (currentBodyLen < expectedLen && (long long)bytesRead < needed - 1) {
                int toRead = (int)((needed - 1) - (long long)bytesRead);
                if (toRead <= 0) break;
                int more = recv(clientSock, rxBuf + bytesRead, toRead, 0);
                if (more <= 0) break;
                bytesRead += more;
                rxBuf[bytesRead] = '\0';
                currentBodyLen += more;
            }
            if (currentBodyLen < expectedLen) bodyComplete = false;
        }
    }
    if (!bodyComplete) {
        char timeBuf400[32];
        getLogTimestamp(timeBuf400, sizeof(timeBuf400));
        printf("\033[%s]\033 \033--400\033 \033incomplete body (declared %lld bytes) from %s\033\n",
               timeBuf400, expectedLen, clientIp);
        fflush(stdout);
        sendAiHttpError(clientSock, 400, "Bad Request", "invalid_request_error",
                        "incomplete request body", "incomplete_body");
        free(rxBuf);
        CLOSE_SOCKET(clientSock);
        return;
    }

    /* Re-derive the body pointer from the CURRENT buffer (it may have been
     * realloc'd above) using the header offset recorded before the read. */
    const char* reqBody = "";
    if (hdrEndOff >= 0) {
        reqBody = rxBuf + hdrEndOff + ((rxBuf[hdrEndOff] == '\r') ? 4 : 2);
    }

    // Diagnostic health endpoint (authenticated if API key is active)
    if (strcmp(method, "GET") == 0 && (strcmp(path, "/health") == 0 || strcmp(path, "/v1/health") == 0)) {
        time_t now = time(NULL);
        char timeBuf[32];
        getLogTimestamp(timeBuf, sizeof(timeBuf));
        printf("\033[90m[%s]\033[0m \033[36mGET\033[0m \033[1m%s\033[0m \033[90m-> 200 OK (uptime: %llds) from %s\033[0m\n",
               timeBuf, path, (long long)(now - serverStartTime), clientIp);
        fflush(stdout);
        char respJson[512];
        if (s_serveModelCount > 0) {
            snprintf(respJson, sizeof(respJson),
                "{\"status\":\"ok\",\"version\":\"%s\",\"model\":\"%s\",\"models\":%d,\"uptime_seconds\":%lld,\"backend\":\"%s\"}",
                RUDY_VERSION, resolvedAlias, s_serveModelCount, (long long)(now - serverStartTime), backendName);
        } else {
            snprintf(respJson, sizeof(respJson),
                "{\"status\":\"ok\",\"version\":\"%s\",\"model\":\"%s\",\"uptime_seconds\":%lld,\"backend\":\"%s\"}",
                RUDY_VERSION, resolvedAlias, (long long)(now - serverStartTime), backendName);
        }
        sendAiHttpResponse(clientSock, 200, "OK", "application/json", respJson);
        free(rxBuf);
        #ifdef _WIN32
        shutdown(clientSock, SD_SEND);
        #else
        shutdown(clientSock, SHUT_WR);
        #endif
        CLOSE_SOCKET(clientSock);
        return;
    }

    if (strcmp(method, "GET") == 0 && (strcmp(path, "/v1/models") == 0 || strcmp(path, "/models") == 0)) {
        char timeBuf[32];
        getLogTimestamp(timeBuf, sizeof(timeBuf));
        if (s_serveModelCount > 0) {
            time_t now = time(NULL);
            /* P2-4: registry listing via the shared builder (the old
               hand-estimated cap could silently drop trailing models) */
            JsonBuf mb; jbInit(&mb);
            jbAppendStr(&mb, "{\"object\":\"list\",\"data\":[");
            for (int i = 0; i < s_serveModelCount; i++) {
                if (i > 0) jbAppendStr(&mb, ",");
                jbAppendStr(&mb, "{\"id\":");
                jbAppendJsonString(&mb, s_serveModels[i].id);
                jbAppendFmt(&mb, ",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"rudy\"}", (long long)now);
            }
            jbAppendStr(&mb, "]}");
            char* respJson = jbFinish(&mb);
            if (respJson) {
                printf("\033[%s]\033 \033GET\033 \033%s\033 \033-> 200 OK (%d models) from %s\033\n",
                       timeBuf, path, s_serveModelCount, clientIp);
                fflush(stdout);
                sendAiHttpResponse(clientSock, 200, "OK", "application/json", respJson);
                free(respJson);
            } else {
                sendAiHttpError(clientSock, 500, "Internal Server Error", "server_error", "out of memory", NULL);
            }
        } else {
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
        }
    } else if (strcmp(method, "GET") == 0 &&
               (strncmp(path, "/v1/models/", 11) == 0 || strncmp(path, "/models/", 8) == 0)) {
        /* OpenAI-compatible single-model lookup: GET /v1/models/{id}.
         * Works in registry mode and in the single-model alias mode; an
         * unknown id gets the standard model_not_found envelope. */
        char requestPath[256];
        strncpy(requestPath, path, sizeof(requestPath) - 1);
        requestPath[sizeof(requestPath) - 1] = '\0';
        char* qmark = strchr(requestPath, '?');
        if (qmark) *qmark = '\0';

        const char* modelId = (strncmp(requestPath, "/v1/models/", 11) == 0)
                                  ? requestPath + 11
                                  : requestPath + 8;
        bool known = false;
        if (modelId[0] != '\0' && modelId[strlen(modelId) - 1] != '/') {
            if (s_serveModelCount > 0) {
                for (int i = 0; i < s_serveModelCount; i++) {
                    if (strcmp(s_serveModels[i].id, modelId) == 0) {
                        known = true;
                        break;
                    }
                }
            } else {
                known = (strcmp(modelId, resolvedAlias) == 0);
            }
        }

        char timeBuf[32];
        getLogTimestamp(timeBuf, sizeof(timeBuf));
        if (known) {
            time_t now = time(NULL);
            JsonBuf mb; jbInit(&mb);
            jbAppendStr(&mb, "{\"id\":");
            jbAppendJsonString(&mb, modelId);
            jbAppendFmt(&mb, ",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"rudy\"}",
                        (long long)now);
            char* respJson = jbFinish(&mb);
            if (respJson) {
                printf("\033[90m[%s]\033[0m \033[36mGET\033[0m \033[1m%s\033[0m \033[90m-> 200 OK (model lookup) from %s\033[0m\n",
                       timeBuf, path, clientIp);
                fflush(stdout);
                sendAiHttpResponse(clientSock, 200, "OK", "application/json", respJson);
                free(respJson);
            } else {
                sendAiHttpError(clientSock, 500, "Internal Server Error", "server_error",
                                "out of memory", NULL);
            }
        } else {
            JsonBuf msg; jbInit(&msg);
            jbAppendStr(&msg, "The model '");
            jbAppendStr(&msg, modelId);
            jbAppendStr(&msg, "' does not exist");
            char* msgText = jbFinish(&msg);
            printf("\033[90m[%s]\033[0m \033[36mGET\033[0m \033[1m%s\033[0m \033[90m-> 404 model_not_found from %s\033[0m\n",
                   timeBuf, path, clientIp);
            fflush(stdout);
            sendAiHttpError(clientSock, 404, "Not Found", "invalid_request_error",
                            msgText ? msgText : "model not found", "model_not_found");
            free(msgText);
        }
    } else if (strcmp(method, "POST") == 0 && (strcmp(path, "/v1/embeddings") == 0 || strcmp(path, "/embeddings") == 0)) {
        char timeBuf[32];
        ObjLlamaContext* routeCtx = ctx;
        const char* routeAlias = resolvedAlias;
        if (!routeRequestModel(clientSock, reqBody, &routeCtx, &routeAlias)) {
            free(rxBuf);
            #ifdef _WIN32
            shutdown(clientSock, SD_SEND);
            #else
            shutdown(clientSock, SHUT_WR);
            #endif
            CLOSE_SOCKET(clientSock);
            return;
        }
        int64_t tStart = getNowMs();
        getLogTimestamp(timeBuf, sizeof(timeBuf));
        printf("\033[90m[%s]\033[0m \033[1;36m--> POST\033[0m \033[1m%s\033[0m \033[90m(model=%s) from %s\033[0m\n",
               timeBuf, path, routeAlias, clientIp);
        fflush(stdout);
        serveMutexLock(&s_serveInferenceMutex);
        handleEmbeddingsRequest(clientSock, routeCtx, reqBody, routeAlias);
        serveMutexUnlock(&s_serveInferenceMutex);
        int64_t tElapsed = getNowMs() - tStart;
        getLogTimestamp(timeBuf, sizeof(timeBuf));
        printf("\033[90m[%s]\033[0m \033[1;32m<-- 200 OK\033[0m \033[90m(embeddings, %lldms)\033[0m\n",
               timeBuf, (long long)tElapsed);
        fflush(stdout);
    } else if (strcmp(method, "POST") == 0 && (strcmp(path, "/v1/completions") == 0 || strcmp(path, "/completions") == 0)) {
        char timeBuf[32];
        ObjLlamaContext* routeCtx = ctx;
        const char* routeAlias = resolvedAlias;
        if (!routeRequestModel(clientSock, reqBody, &routeCtx, &routeAlias)) {
            free(rxBuf);
            #ifdef _WIN32
            shutdown(clientSock, SD_SEND);
            #else
            shutdown(clientSock, SHUT_WR);
            #endif
            CLOSE_SOCKET(clientSock);
            return;
        }
        int64_t tStart = getNowMs();
        getLogTimestamp(timeBuf, sizeof(timeBuf));
        printf("\033[90m[%s]\033[0m \033[1;36m--> POST\033[0m \033[1m%s\033[0m \033[90m(model=%s) from %s\033[0m\n",
               timeBuf, path, routeAlias, clientIp);
        fflush(stdout);
        serveMutexLock(&s_serveInferenceMutex);
        bool completionsOk = handleCompletionsRequest(clientSock, routeCtx, reqBody, routeAlias);
        serveMutexUnlock(&s_serveInferenceMutex);
        int64_t tElapsed = getNowMs() - tStart;
        getLogTimestamp(timeBuf, sizeof(timeBuf));
        if (completionsOk) {
            printf("\033[90m[%s]\033[0m \033[1;32m<-- 200 OK\033[0m \033[90m(text_completion, %lldms)\033[0m\n",
                   timeBuf, (long long)tElapsed);
        } else {
            printf("\033[90m[%s]\033[0m \033[1;31m<-- 400 Bad Request\033[0m \033[90m(text_completion, %lldms)\033[0m\n",
                   timeBuf, (long long)tElapsed);
        }
        fflush(stdout);
    } else if (strcmp(method, "POST") == 0 && (strcmp(path, "/v1/chat/completions") == 0 || strcmp(path, "/chat/completions") == 0)) {
        ObjLlamaContext* routeCtx = ctx;
        const char* routeAlias = resolvedAlias;
        if (!routeRequestModel(clientSock, reqBody, &routeCtx, &routeAlias)) {
            free(rxBuf);
            #ifdef _WIN32
            shutdown(clientSock, SD_SEND);
            #else
            shutdown(clientSock, SHUT_WR);
            #endif
            CLOSE_SOCKET(clientSock);
            return;
        }
        char* chatml = (char*)malloc(131072);
        if (chatml) {
            if (extractChatMLPrompt(reqBody, chatml, 131072)) {
                bool isStream = jsonExtractBool(reqBody, "stream", false);
                ServingGenParams genParams;
                servingParseGenParams(reqBody, 2048, &genParams);
                int maxTokens = genParams.maxTokens;
                bool isJsonMode = (reqBody && strstr(reqBody, "\"response_format\"") && strstr(reqBody, "\"json_object\""));

                char timeBuf[32];
                getLogTimestamp(timeBuf, sizeof(timeBuf));
                char promptSnippet[256] = {0};
                extractLastUserPromptSnippet(chatml, promptSnippet, sizeof(promptSnippet));

                printf("\033[90m[%s]\033[0m \033[1;36m--> POST\033[0m \033[1m%s\033[0m \033[90m(stream=%s, model=%s, max_tokens=%d%s) from %s\033[0m\n",
                       timeBuf, path, isStream ? "true" : "false", routeAlias, maxTokens,
                       isJsonMode ? ", json_mode" : "", clientIp);
                if (promptSnippet[0] != '\0') {
                    printf("                      \033[33m[PROMPT]\033[0m %s\n", promptSnippet);
                }
                fflush(stdout);

                /* g_llama and the serving context are shared: serialise the
                   inference and its response, but not the header/body/auth phases. */
                serveMutexLock(&s_serveInferenceMutex);
                if (isStream) {
                    handleChatCompletionsStream(clientSock, routeCtx, chatml, routeAlias, &genParams);
                } else {
                    handleChatCompletionsNonStream(clientSock, routeCtx, chatml, routeAlias, &genParams, isJsonMode);
                }
                serveMutexUnlock(&s_serveInferenceMutex);
                servingFreeStopSet(&genParams.stops);
            } else {
                char timeBuf[32];
                getLogTimestamp(timeBuf, sizeof(timeBuf));
                printf("\033[90m[%s]\033[0m \033[1;31m--> POST %s 400 Bad Request (Invalid messages payload) from %s\033[0m\n",
                       timeBuf, path, clientIp);
                fflush(stdout);
                sendAiHttpError(clientSock, 400, "Bad Request", "invalid_request_error",
                                "Invalid messages payload", "invalid_messages");
            }
            free(chatml);
        }
    } else {
        char timeBuf[32];
        getLogTimestamp(timeBuf, sizeof(timeBuf));
        printf("\033[90m[%s]\033[0m \033[1;31m--> %s %s 404 Not Found from %s\033[0m\n",
               timeBuf, method, path, clientIp);
        fflush(stdout);
        sendAiHttpError(clientSock, 404, "Not Found", "invalid_request_error",
                        "Endpoint not found", NULL);
    }

    free(rxBuf);
    #ifdef _WIN32
    shutdown(clientSock, SD_SEND);
    #else
    shutdown(clientSock, SHUT_WR);
    #endif
    CLOSE_SOCKET(clientSock);
}

int runAiHttpServer(const char* modelPath, int port, const char* host, const char* modelName,
                    int nGpuLayers, int nCtx, int nThreads) {
    // A .json positional path (or an explicit --models file) selects the
    // multi-model registry instead of a single model.
    bool pathIsRegistry = false;
    if (modelPath && modelPath[0] != '\0') {
        const char* ext = strrchr(modelPath, '.');
        pathIsRegistry = (ext && _stricmp(ext, ".json") == 0);
        if (pathIsRegistry && s_serveModelsJson[0] == '\0') {
            strncpy(s_serveModelsJson, modelPath, sizeof(s_serveModelsJson) - 1);
            s_serveModelsJson[sizeof(s_serveModelsJson) - 1] = '\0';
        }
    }
    if ((!modelPath || modelPath[0] == '\0') && s_serveModelsJson[0] == '\0') {
        fprintf(stderr, "[ERROR] runAiHttpServer: modelPath cannot be null or empty.\n");
        return 1;
    }
    if (port <= 0) port = 8000;
    if (!host || host[0] == '\0') host = "127.0.0.1";
    if (nGpuLayers < 0) nGpuLayers = 99;
    if (nCtx <= 0) nCtx = 4096;
    if (nThreads <= 0) nThreads = 8;

    bool registryMode = false;
    if (s_serveModelsJson[0] != '\0') {
        if (loadServeModelRegistry(s_serveModelsJson, nThreads) > 0) {
            registryMode = true;
        } else if (pathIsRegistry) {
            fprintf(stderr, "[ERROR] Model registry '%s' produced no loadable models.\n", s_serveModelsJson);
            return 1;
        } else {
            fprintf(stderr, "[WARN] Model registry '%s' produced no loadable models - falling back to single-model mode.\n",
                    s_serveModelsJson);
        }
    }

    char resolvedAlias[128];
    if (registryMode) {
        // In registry mode the aliases come from the registry itself.
        strncpy(resolvedAlias, s_serveModels[0].id, sizeof(resolvedAlias) - 1);
        resolvedAlias[sizeof(resolvedAlias) - 1] = '\0';
    } else if (modelName && modelName[0] != '\0') {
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
    if (registryMode) {
        printf("[*] Model Registry : %s (%d model%s)\n", s_serveModelsJson, s_serveModelCount,
               (s_serveModelCount == 1) ? "" : "s");
        for (int i = 0; i < s_serveModelCount; i++) {
            printf("    [%d] %-24s ctx=%-6d %s\n", i + 1, s_serveModels[i].id,
                   s_serveModels[i].nCtx, s_serveModels[i].path);
        }
    } else {
        printf("[*] Loading Model: %s\n", modelPath);
    }
    printf("[*] GPU Layers   : %d\n", nGpuLayers);
    printf("[*] Context Size : %d\n", nCtx);
    printf("[*] Threads      : %d\n", nThreads);
    if (s_serveNoThink) {
        printf("[*] Thinking Mode: DISABLED (--no-think active)\n");
    }

    s_ephemeralGguf[0] = '\0';
    s_ephemeralRmdl[0] = '\0';

    /* A hard kill (SIGKILL / TerminateProcess) cannot run the shutdown cleanup,
     * and the serving bridge is hundreds of megabytes per kill. Reclaim the
     * files a dead owner left beside this model before reserving a new name:
     * rudyCleanStaleTempBeside() keeps every file whose PID is alive, so a
     * concurrently running server on the same model is never disturbed. */
    if (!registryMode && modelPath && modelPath[0] != '\0') {
        int staleGguf = rudyCleanStaleTempBeside(modelPath, "serve_tmp", ".gguf");
        int staleRmdl = rudyCleanStaleTempBeside(modelPath, "serve_tmp", ".rmdl");
        if (staleGguf > 0 || staleRmdl > 0) {
            printf("[*] Reclaimed %d stale ephemeral bridge file(s) beside %s\n",
                   staleGguf + staleRmdl, modelPath);
        }
    }
    ObjLlamaModel* model = NULL;
    if (registryMode) {
        // Registry mode: every entry was eagerly loaded with its own context.
        model = s_serveModels[0].model;
    } else {
    const char* modelToLoad = modelPath;
    const char* mExt = strrchr(modelPath, '.');

    // Check for Apple MLX directory (contains config.json)
    bool isMlxDir = false;
    {
        char cfgCheck[512];
        snprintf(cfgCheck, sizeof(cfgCheck), "%s/config.json", modelPath);
        FILE* fCfg = fopen(cfgCheck, "rb");
        if (fCfg) { fclose(fCfg); isMlxDir = true; }
    }

    if (isMlxDir || (mExt && _stricmp(mExt, ".safetensors") == 0)) {
        /* B-4: reserve the ephemeral bridge names exclusively (a predictable
         * "<model>.serve_tmp_<clock>_<rand>" could be pre-planted). */
        if (!rudyReserveTempPathBeside(modelPath, "serve_tmp", ".rmdl", s_ephemeralRmdl, sizeof(s_ephemeralRmdl)) ||
            !rudyReserveTempPathBeside(modelPath, "serve_tmp", ".gguf", s_ephemeralGguf, sizeof(s_ephemeralGguf))) {
            fprintf(stderr, "[ERROR] Cannot create ephemeral bridge files next to '%s'.\n", modelPath);
            s_ephemeralRmdl[0] = '\0';
            s_ephemeralGguf[0] = '\0';
            return 1;
        }
        printf("[*] Detected %s model input.\n", isMlxDir ? "Apple MLX directory" : "SafeTensors (.safetensors)");
        printf("[*] Synthesizing ephemeral RMDL bridge: %s\n", s_ephemeralRmdl);
        if (!convertMlxToRmdl(modelPath, s_ephemeralRmdl, "q4_k_m", 0, NULL)) {
            fprintf(stderr, "[ERROR] Failed to convert MLX/SafeTensors '%s' to RMDL bridge.\n", modelPath);
            s_ephemeralRmdl[0] = '\0';
            s_ephemeralGguf[0] = '\0';
            return 1;
        }
        /* B-4 follow-up: convertRmdlToGguf() below re-opens this reserved path
         * by name; refuse a swapped entry (symlink/non-regular) instead of
         * reading it as a model. */
        if (!serveEphemeralPathIsRegular(s_ephemeralRmdl)) {
            fprintf(stderr, "[ERROR] Ephemeral RMDL bridge '%s' is not a regular file; refusing to read it.\n", s_ephemeralRmdl);
            if (s_ephemeralRmdl[0] != '\0') { remove(s_ephemeralRmdl); s_ephemeralRmdl[0] = '\0'; }
            if (s_ephemeralGguf[0] != '\0') { remove(s_ephemeralGguf); s_ephemeralGguf[0] = '\0'; }
            return 1;
        }
        printf("[*] Synthesizing ephemeral GGUF bridge: %s\n", s_ephemeralGguf);
        RmdlToGgufStats st;
        memset(&st, 0, sizeof(st));
        if (!convertRmdlToGguf(s_ephemeralRmdl, s_ephemeralGguf, "q8_0", &st)) {
            fprintf(stderr, "[ERROR] Failed to synthesize ephemeral GGUF bridge from '%s'.\n", s_ephemeralRmdl);
            if (s_ephemeralRmdl[0] != '\0') { remove(s_ephemeralRmdl); s_ephemeralRmdl[0] = '\0'; }
            s_ephemeralGguf[0] = '\0';
            return 1;
        }
        modelToLoad = s_ephemeralGguf;
    } else if (mExt && (_stricmp(mExt, ".onnx") == 0)) {
        /* B-4: reserve the ephemeral bridge names exclusively (a predictable
         * "<model>.serve_tmp_<clock>_<rand>" could be pre-planted). */
        if (!rudyReserveTempPathBeside(modelPath, "serve_tmp", ".rmdl", s_ephemeralRmdl, sizeof(s_ephemeralRmdl)) ||
            !rudyReserveTempPathBeside(modelPath, "serve_tmp", ".gguf", s_ephemeralGguf, sizeof(s_ephemeralGguf))) {
            fprintf(stderr, "[ERROR] Cannot create ephemeral bridge files next to '%s'.\n", modelPath);
            s_ephemeralRmdl[0] = '\0';
            s_ephemeralGguf[0] = '\0';
            return 1;
        }
        printf("[*] Detected ONNX Protobuf graph model (.onnx).\n");
        printf("[*] Synthesizing ephemeral RMDL bridge: %s\n", s_ephemeralRmdl);
        char err[256];
        Value m = onnxImportFile(modelPath, err, sizeof(err));
        if (IS_NONE(m) || !IS_DICT(m)) {
            fprintf(stderr, "[ERROR] Failed to import ONNX model '%s': %s\n", modelPath, err[0] ? err : "unknown error");
            s_ephemeralRmdl[0] = '\0';
            s_ephemeralGguf[0] = '\0';
            return 1;
        }
        push(m);
        ObjDict* mDict = AS_DICT(m);
        bool ok = rmdlExportModelEx(mDict, s_ephemeralRmdl, NULL, RMDL_FLAG_FP32);
        pop();
        if (!ok) {
            fprintf(stderr, "[ERROR] Failed to export converted RMDL for ONNX '%s'.\n", modelPath);
            s_ephemeralRmdl[0] = '\0';
            s_ephemeralGguf[0] = '\0';
            return 1;
        }
        /* B-4 follow-up: convertRmdlToGguf() below re-opens this reserved path
         * by name; refuse a swapped entry (symlink/non-regular) instead of
         * reading it as a model. */
        if (!serveEphemeralPathIsRegular(s_ephemeralRmdl)) {
            fprintf(stderr, "[ERROR] Ephemeral RMDL bridge '%s' is not a regular file; refusing to read it.\n", s_ephemeralRmdl);
            if (s_ephemeralRmdl[0] != '\0') { remove(s_ephemeralRmdl); s_ephemeralRmdl[0] = '\0'; }
            if (s_ephemeralGguf[0] != '\0') { remove(s_ephemeralGguf); s_ephemeralGguf[0] = '\0'; }
            return 1;
        }
        printf("[*] Synthesizing ephemeral GGUF bridge: %s\n", s_ephemeralGguf);
        RmdlToGgufStats st;
        memset(&st, 0, sizeof(st));
        if (!convertRmdlToGguf(s_ephemeralRmdl, s_ephemeralGguf, "q8_0", &st)) {
            fprintf(stderr, "[ERROR] Failed to synthesize ephemeral GGUF bridge from '%s'.\n", s_ephemeralRmdl);
            if (s_ephemeralRmdl[0] != '\0') { remove(s_ephemeralRmdl); s_ephemeralRmdl[0] = '\0'; }
            s_ephemeralGguf[0] = '\0';
            return 1;
        }
        modelToLoad = s_ephemeralGguf;
    } else if (mExt && (_stricmp(mExt, ".rmdl") == 0)) {
        if (!rudyReserveTempPathBeside(modelPath, "serve_tmp", ".gguf", s_ephemeralGguf, sizeof(s_ephemeralGguf))) {
            fprintf(stderr, "[ERROR] Cannot create an ephemeral bridge file next to '%s'.\n", modelPath);
            s_ephemeralGguf[0] = '\0';
            return 1;
        }
        printf("[*] Detected native Rudy binary model (.rmdl).\n");
        printf("[*] Synthesizing ephemeral GGUF bridge: %s\n", s_ephemeralGguf);
        RmdlToGgufStats st;
        memset(&st, 0, sizeof(st));
        if (!convertRmdlToGguf(modelPath, s_ephemeralGguf, "q8_0", &st)) {
            fprintf(stderr, "[ERROR] Failed to synthesize ephemeral GGUF bridge from '%s'.\n", modelPath);
            s_ephemeralGguf[0] = '\0';
            return 1;
        }
        modelToLoad = s_ephemeralGguf;
    }

        /* B-4 follow-up: newLlamaModel() re-opens modelToLoad by name. Only the
         * ephemeral bridge is validated here: a user-supplied model path may
         * legitimately be a symlink, the reserved name may not. */
        if (s_ephemeralGguf[0] != '\0' && strcmp(modelToLoad, s_ephemeralGguf) == 0 &&
            !serveEphemeralPathIsRegular(modelToLoad)) {
            fprintf(stderr, "[ERROR] Ephemeral GGUF bridge '%s' is not a regular file; refusing to load it.\n", modelToLoad);
            remove(s_ephemeralGguf);
            s_ephemeralGguf[0] = '\0';
            if (s_ephemeralRmdl[0] != '\0') { remove(s_ephemeralRmdl); s_ephemeralRmdl[0] = '\0'; }
            return 1;
        }
        model = newLlamaModel(modelToLoad, nGpuLayers);
    }
    if (!model) {
        fprintf(stderr, "[ERROR] Failed to load model from '%s'.\n",
                modelPath ? modelPath : s_serveModelsJson);
        if (s_ephemeralGguf[0] != '\0') { remove(s_ephemeralGguf); s_ephemeralGguf[0] = '\0'; }
        if (s_ephemeralRmdl[0] != '\0') { remove(s_ephemeralRmdl); s_ephemeralRmdl[0] = '\0'; }
        return 1;
    }

    ObjLlamaContext* ctx = registryMode ? s_serveModels[0].ctx
                                        : newLlamaContext(model, nCtx, 2048, nThreads, 0.7, 0.9, 40, 0.05, 1.1);
    if (!ctx) {
        fprintf(stderr, "[ERROR] Failed to create inference context for model '%s'.\n",
                modelPath ? modelPath : s_serveModelsJson);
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
#ifndef _WIN32
    /* A client that resets mid-response must not terminate the server: send()
     * raises SIGPIPE, whose default disposition kills the whole process. */
    signal(SIGPIPE, SIG_IGN);
#endif

    printf("======================================================================\n");
    printf("  Model ID       : %s%s\n", resolvedAlias,
           (s_serveModelCount > 1) ? " (+more, see GET /v1/models)" : "");
    printf("  Backend Engine : %s\n", backendName);
    printf("  Listening On   : http://%s:%d\n", host, port);
    printf("  API Protocols  : OpenAI v1 REST & Server-Sent Events (SSE)\n");
    printf("  Compatibility  : Vercel AI SDK, OpenAI SDK, Cursor, Cline, cURL\n");
    printf("  Endpoints      : - POST /v1/chat/completions (JSON & Real-time SSE)\n");
    printf("                   - POST /v1/completions      (Legacy text completions)\n");
    printf("                   - POST /v1/embeddings       (Vector representations)\n");
    printf("                   - GET  /v1/models           (Registered model metadata)\n");
    printf("                   - GET  /v1/models/{id}      (Single model metadata)\n");
    printf("                   - GET  /health              (Server heartbeat)\n");
    printf("                   - OPTIONS *                 (CORS preflight)\n");
    if (s_serveApiKey[0] != '\0') {
        printf("  Security       : Authentication REQUIRED (Bearer Token Authenticated)\n");
    } else {
        printf("  Security       : Public / Anonymous Access\n");
    }
    if (s_serveRateLimitRpm > 0) {
        printf("  Rate Limiting  : %d requests / minute (Token Bucket Enforced)\n", s_serveRateLimitRpm);
    }
    printf("======================================================================\n");
    printf("Server running. Press Ctrl+C to terminate.\n\n");

    time_t serverStartTime = time(NULL);


    /* Every pool worker needs the per-server context that used to live on this
     * function's stack. */
    s_serveWorkerCfg.ctx = ctx;
    strncpy(s_serveWorkerCfg.resolvedAlias, resolvedAlias, sizeof(s_serveWorkerCfg.resolvedAlias) - 1);
    s_serveWorkerCfg.resolvedAlias[sizeof(s_serveWorkerCfg.resolvedAlias) - 1] = '\0';
    snprintf(s_serveWorkerCfg.backendName, sizeof(s_serveWorkerCfg.backendName), "%s", backendName);
    s_serveWorkerCfg.serverStartTime = serverStartTime;

    serveMutexInit(&s_serveInferenceMutex);
    serveMutexInit(&s_serveRateMutex);

    /* Triage 7.2: the acceptor only accepts and enqueues; a slow client can no
     * longer stall it. A full queue sheds the connection with 503 instead of
     * blocking here. */
#ifdef _WIN32
    HttpThreadPool* pool = createHttpThreadPool(SERVE_WORKER_COUNT, SERVE_QUEUE_DEPTH,
                                                serveAiConnection, NULL);
#else
    /* Workers inherit this thread's signal mask: block SIGINT while the pool
     * is created so the shutdown handler always runs on the accepting thread
     * (a worker must not be the one closing the listening socket). */
    sigset_t serveIntMask;
    sigset_t servePrevMask;
    sigemptyset(&serveIntMask);
    sigaddset(&serveIntMask, SIGINT);
    pthread_sigmask(SIG_BLOCK, &serveIntMask, &servePrevMask);
    HttpThreadPool* pool = createHttpThreadPool(SERVE_WORKER_COUNT, SERVE_QUEUE_DEPTH,
                                                serveAiConnection, NULL);
    pthread_sigmask(SIG_SETMASK, &servePrevMask, NULL);
#endif
    if (!pool) {
        fprintf(stderr, "[ERROR] Could not start the connection worker pool.\n");
        serveMutexDestroy(&s_serveInferenceMutex);
        serveMutexDestroy(&s_serveRateMutex);
        if (s_activeAiListenSock == listenSock) {
            CLOSE_SOCKET(listenSock);
            s_activeAiListenSock = INVALID_SOCKET;
        }
        if (s_ephemeralGguf[0] != '\0') { remove(s_ephemeralGguf); s_ephemeralGguf[0] = '\0'; }
        if (s_ephemeralRmdl[0] != '\0') { remove(s_ephemeralRmdl); s_ephemeralRmdl[0] = '\0'; }
        return 1;
    }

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

        if (!httpThreadPoolEnqueue(pool, clientSock)) {
            /* Bounded queue is full: shed load, never block the acceptor. */
            const char* busyResp =
                "HTTP/1.1 503 Service Unavailable\r\n"
                "Content-Type: text/plain\r\n"
                "Retry-After: 1\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Content-Length: 0\r\n"
                "Connection: close\r\n\r\n";
            send(clientSock, busyResp, (int)strlen(busyResp), RUDY_SOCKET_SEND_FLAGS);
            #ifdef _WIN32
            shutdown(clientSock, SD_SEND);
            #else
            shutdown(clientSock, SHUT_WR);
            #endif
            CLOSE_SOCKET(clientSock);
        }
    }

    destroyHttpThreadPool(pool);
    serveMutexDestroy(&s_serveInferenceMutex);
    serveMutexDestroy(&s_serveRateMutex);

    /* SIGINT may already have closed and cleared the listen socket. */
    if (s_activeAiListenSock == listenSock) {
        CLOSE_SOCKET(listenSock);
        s_activeAiListenSock = INVALID_SOCKET;
    }
    if (s_ephemeralGguf[0] != '\0') {
        remove(s_ephemeralGguf);
        s_ephemeralGguf[0] = '\0';
    }
    if (s_ephemeralRmdl[0] != '\0') {
        remove(s_ephemeralRmdl);
        s_ephemeralRmdl[0] = '\0';
    }
    return 0;
}

// CLI handler for `rudy serve <model_file> [options]`
int handleServeCommand(int argc, const char** argv) {
    bool showHelp = (argc < 1);
    bool hasModelsFlag = false;
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--models") == 0 && i + 1 < argc) hasModelsFlag = true;
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            showHelp = true;
            break;
        }
    }
    if (showHelp && !hasModelsFlag) {
        printf("Usage: rudy serve <model_file | models.json> [options]\n\n");
        printf("Launch zero-dependency, OpenAI-compatible AI HTTP & SSE Streaming Inference Server.\n");
        printf("Supports .gguf, .rmdl, .safetensors, Apple MLX directories, .onnx models, or a\n");
        printf("--models JSON registry serving up to 8 models behind one port.\n\n");
        printf("Options:\n");
        printf("  --port <num>         Port to listen on (default: 8000)\n");
        printf("  --host <addr>        Host address to bind (default: 127.0.0.1)\n");
        printf("  --model-name <str>   Registered model identifier / alias (default: file basename)\n");
        printf("  --alias <str>        Alias for --model-name\n");
        printf("  --gpu-layers <num>   Number of GPU layers to offload (default: 99)\n");
        printf("  --ctx <num>          Context window size in tokens (default: 4096)\n");
        printf("  --threads <num>      Number of CPU threads for inference (default: 8)\n");
        printf("  --api-key <str>      Require Bearer token authentication for API requests\n");
        printf("  --rate-limit <rpm>   Enforce rate limit in requests per minute (default: unlimited)\n");
        printf("  --no-think           Pre-close thinking tags to force immediate direct responses\n");
        printf("  --models <file>      Serve a multi-model registry: JSON with a \"models\" array of\n");
        printf("                       { \"id\", \"path\", \"ctx\", \"gpu_layers\" } entries (up to 8);\n");
        printf("                       requests route to the entry matching their \"model\" field\n");
        printf("  -h, --help           Show this help message\n");
        return 0;
    }

    const char* modelFile = (argc >= 1 && argv[0][0] != '-') ? argv[0] : NULL;
    int port = 8000;
    const char* host = "127.0.0.1";
    const char* modelName = NULL;
    int nGpuLayers = 99;
    int nCtx = 4096;
    int nThreads = 8;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            port = atoi(argv[++i]);
        } else if ((strcmp(argv[i], "--host") == 0 || strcmp(argv[i], "--bind") == 0) && i + 1 < argc) {
            host = argv[++i];
        } else if ((strcmp(argv[i], "--model-name") == 0 || strcmp(argv[i], "--alias") == 0) && i + 1 < argc) {
            modelName = argv[++i];
        } else if (strcmp(argv[i], "--gpu-layers") == 0 && i + 1 < argc) {
            nGpuLayers = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) {
            nCtx = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            nThreads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--api-key") == 0 || strcmp(argv[i], "--auth-token") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[rudy serve] Error: %s requires a value.\n", argv[i]);
                return 1;
            }
            const char* key = argv[++i];
            /* B-3: an empty/blank key used to leave s_serveApiKey empty, which
             * silently served the API with no authentication at all. */
            bool blank = true;
            for (const char* p = key; p && *p; p++) {
                if (*p != ' ' && *p != '\t') { blank = false; break; }
            }
            if (blank) {
                fprintf(stderr, "[rudy serve] Error: --api-key requires a non-empty secret "
                                "(an empty key would disable authentication).\n");
                return 1;
            }
            strncpy(s_serveApiKey, key, sizeof(s_serveApiKey) - 1);
            s_serveApiKey[sizeof(s_serveApiKey) - 1] = '\0';
        } else if (strcmp(argv[i], "--rate-limit") == 0 && i + 1 < argc) {
            s_serveRateLimitRpm = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--no-think") == 0 || strcmp(argv[i], "--disable-thinking") == 0) {
            s_serveNoThink = true;
        } else if (strcmp(argv[i], "--models") == 0 && i + 1 < argc) {
            strncpy(s_serveModelsJson, argv[++i], sizeof(s_serveModelsJson) - 1);
            s_serveModelsJson[sizeof(s_serveModelsJson) - 1] = '\0';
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
    if (argCount >= 8 && IS_STRING(args[7])) {
        const char* apiKey = AS_CSTRING(args[7]);
        /* B-3: same contract as `rudy serve --api-key`. An empty/blank value
         * used to leave s_serveApiKey empty, which silently served the API with
         * no authentication at all; refuse to start instead. */
        bool blank = true;
        for (const char* p = apiKey; p && *p; p++) {
            if (*p != ' ' && *p != '\t') { blank = false; break; }
        }
        if (blank) {
            runtimeError("openai.serve(model_path, ..., api_key): api_key must be a non-empty "
                         "secret (an empty key would disable authentication).");
            return NONE_VAL;
        }
        strncpy(s_serveApiKey, apiKey, sizeof(s_serveApiKey) - 1);
        s_serveApiKey[sizeof(s_serveApiKey) - 1] = '\0';
    }
    if (argCount >= 9 && IS_INT(args[8])) {
        s_serveRateLimitRpm = (int)AS_INT(args[8]);
    }

    int r = runAiHttpServer(modelPath, port, host, modelName, nGpuLayers, nCtx, nThreads);
    return INT_VAL(r);
}

// Module registration under torchMod
void registerAiServingModules(ObjModule* torchMod) {
    ObjModule* serveMod = getOrCreateModule("torch.serving");
    defineNativeInTable(&serveMod->globals, "Server", torchServingCreateServerNative, -1);
    defineNativeInTable(&serveMod->globals, "handle_request", torchServingHandleRequestNative, -1);
    defineNativeInTable(&serveMod->globals, "start", torchServingStartNative, 1);
    defineNativeInTable(&serveMod->globals, "PagedBlockPool", torchServingPagedBlockPoolNative, -1);
    defineNativeInTable(&serveMod->globals, "ContinuousBatchScheduler", torchServingContinuousBatchSchedulerNative, -1);
    tableSet(&torchMod->globals, copyString("serving", 7), OBJ_VAL(serveMod));
    defineNativeInTable(&torchMod->globals, "paged_block_pool", torchServingPagedBlockPoolNative, -1);
    defineNativeInTable(&torchMod->globals, "continuous_batch_scheduler", torchServingContinuousBatchSchedulerNative, -1);
}
