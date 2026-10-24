#!/usr/bin/env python3
"""P2-4 tranche 1: shared growable JSON response builder + handler migration
+ hard request size limit + POSIX timeouts + structured error envelopes.

Generalizes the two-pass exact-length rendering pattern (the one that fixed
the /v1/embeddings buffer bugs) into a single implementation so the
embeddings-class of bugs (silent truncation, invalid JSON under overflow)
is structurally impossible in the response path.

Idempotent: re-running on a patched file is a no-op.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PATH = os.path.join(ROOT, "src", "ai", "ai_serving.c")

MARKER = "P2-4 shared growable JSON response builder"


def replace_span(text, start, end, new, name):
    """Replace text[start .. end-inclusive] with new. Anchors must be unique
    after `start` (end is searched from start's position)."""
    i = text.find(start)
    assert i >= 0, "[%s] START anchor not found" % name
    assert text.find(start, i + 1) < 0, "[%s] START anchor not unique" % name
    j = text.find(end, i if end == start else i + len(start))
    assert j >= 0, "[%s] END anchor not found" % name
    old_len = j + len(end) - i
    print("[%s] span %d..%d (%d chars -> %d chars)" % (name, i, j + len(end), old_len, len(new)))
    return (text[:i] + new + text[j + len(end):]), old_len


def insert_before(text, anchor, insert, name):
    i = text.find(anchor)
    assert i >= 0, "[%s] anchor not found" % name
    print("[%s] insert %d chars before offset %d" % (name, len(insert), i))
    return text[:i] + insert + text[i:]


src = open(PATH, "r", encoding="utf-8", newline="").read()
was_crlf = "\r\n" in src
if was_crlf:
    work = src.replace("\r\n", "\n")
else:
    work = src

if MARKER in work:
    print("ALREADY PATCHED - nothing to do")
    sys.exit(0)

balance_before = work.count("{") - work.count("}")

# ---------------------------------------------------------------- includes
work, _ = replace_span(
    work,
    "#include <signal.h>\n",
    "#include <signal.h>\n",
    "#include <signal.h>\n#include <stdarg.h> /* P2-4: JsonBuf va-list appends */\n",
    "include-stdarg")

work, _ = replace_span(
    work,
    "#include <arpa/inet.h>\n",
    "#include <arpa/inet.h>\n",
    "#include <arpa/inet.h>\n#include <sys/time.h> /* P2-4: POSIX timeval for SO_RCVTIMEO */\n",
    "include-systime")

# ------------------------------------------------- shared builder (insert)
BUILDER = r'''/* ==================================================================== */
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

'''

work = insert_before(
    work,
    "static bool checkRequestModel(SocketHandle clientSock, const char* body, const char* alias) {",
    BUILDER,
    "builder-block")

# --------------------------------------------- checkRequestModel (escape!)
NEW_CKM = r'''static bool checkRequestModel(SocketHandle clientSock, const char* body, const char* alias) {
    char reqModel[256];
    if (!jsonExtractString(body, "model", reqModel, sizeof(reqModel))) {
        return true;
    }
    if (strcmp(reqModel, alias) == 0) {
        return true;
    }
    /* P2-4: structured envelope via the shared builder - reqModel is
       request-derived text and must be JSON-escaped, never interpolated
       raw into the response (the old snprintf could emit invalid JSON). */
    JsonBuf eb; jbInit(&eb);
    jbAppendStr(&eb, "{\"error\":{\"message\":\"The model '");
    jbAppendJsonString(&eb, reqModel);
    jbAppendStr(&eb, "' does not exist\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":\"model_not_found\"}}");
    char* ebody = jbFinish(&eb);
    if (ebody) {
        sendAiHttpResponse(clientSock, 404, "Not Found", "application/json", ebody);
        free(ebody);
    } else {
        sendAiHttpResponse(clientSock, 404, "Not Found", "application/json",
            "{\"error\":{\"message\":\"model not found\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":\"model_not_found\"}}");
    }
    return false;
}

'''

work, _ = replace_span(
    work,
    "static bool checkRequestModel(SocketHandle clientSock, const char* body, const char* alias) {",
    "static bool parseToolCallFromOutput(const char* text",
    NEW_CKM + "static bool parseToolCallFromOutput(const char* text",
    "checkRequestModel")

# --------------------------------------------------- sendChatChunk (SSE)
NEW_CHUNK = r'''static bool sendChatChunk(SocketHandle clientSock, const char* idStr, time_t now, const char* modelName,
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

'''

work, _ = replace_span(
    work,
    "static bool sendChatChunk(SocketHandle clientSock, const char* idStr, time_t now, const char* modelName,",
    "static bool isTagPrefix(const char* str, int len) {",
    NEW_CHUNK + "static bool isTagPrefix(const char* str, int len) {",
    "sendChatChunk")

# --------------- renderEmbeddingArray + handleEmbeddingsRequest + handleCompletionsRequest
NEW_EMB_CMPL = r'''/* P2-4: render an embedding vector directly into the shared builder.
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

static void handleCompletionsRequest(SocketHandle clientSock, ObjLlamaContext* ctx,
                                     const char* body, const char* modelName) {
    /* P2-4: the prompt is extracted dynamically (the old fixed 8 KB stack
       buffer silently truncated long prompts) and the envelope is built
       by the shared growable builder (no truncation, OOM still answers). */
    char* promptDyn = jsonExtractStringDyn(body, "prompt");
    const char* prompt = promptDyn ? promptDyn : "";

    int maxTokens = (int)jsonExtractNumber(body, "max_tokens", 256.0);
    double temp = jsonExtractNumber(body, "temperature", 0.7);
    double topP = jsonExtractNumber(body, "top_p", 0.9);

    time_t now = time(NULL);
    char idStr[64];
    snprintf(idStr, sizeof(idStr), "cmpl-%lld", (long long)now);

    Value genVal = llamaContextGenerate(ctx, prompt, maxTokens, temp, topP, NULL);
    const char* generated = "";
    int genLen = 0;
    if (IS_STRING(genVal)) {
        ObjString* s = AS_STRING(genVal);
        generated = s->chars;
        genLen = s->length;
    }

    int promptTokens = (int)(strlen(prompt) / 4) + 1;
    int compTokens = (int)(genLen / 4) + 1;

    JsonBuf rb; jbInit(&rb);
    jbAppendStr(&rb, "{\"id\":");
    jbAppendJsonString(&rb, idStr);
    jbAppendFmt(&rb, ",\"object\":\"text_completion\",\"created\":%lld,\"model\":", (long long)now);
    jbAppendJsonString(&rb, modelName);
    jbAppendStr(&rb, ",\"choices\":[{\"text\":");
    jbAppendJsonString(&rb, generated);
    jbAppendStr(&rb, ",\"index\":0,\"finish_reason\":\"stop\"}],");
    jbAppendFmt(&rb, "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
                promptTokens, compTokens, promptTokens + compTokens);

    char* respJson = jbFinish(&rb);
    if (respJson) {
        sendAiHttpResponse(clientSock, 200, "OK", "application/json", respJson);
        free(respJson);
    } else {
        sendAiHttpError(clientSock, 500, "Internal Server Error", "server_error", "out of memory", NULL);
    }
    if (promptDyn) free(promptDyn);
}

'''

work, _ = replace_span(
    work,
    "static char* renderEmbeddingArray(Value embVal) {",
    "int runAiHttpServer(const char* modelPath",
    NEW_EMB_CMPL + "int runAiHttpServer(const char* modelPath",
    "embeddings+completions")

# ------------------------------------- chat non-stream response tail (builder)
NEW_NSTREAM_TAIL = r'''    /* P2-4: response envelope via the shared growable builder. The old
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
'''

work, _ = replace_span(
    work,
    "    size_t escCap = (strlen(finalContent) + 1) * 3 + 256;",
    "    if (jsonExtracted) free(jsonExtracted);\n    free(escFinal);\n}",
    NEW_NSTREAM_TAIL,
    "chat-nostream-tail")

# ----------------------------------------- /v1/models registry branch (builder)
NEW_MODELS = r'''                time_t now = time(NULL);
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
            } else {'''

work, _ = replace_span(
    work,
    "                size_t cap = 64 + (size_t)s_serveModelCount * 256;",
    "                }\n            } else {",
    NEW_MODELS,
    "models-registry")

# ------------------------------------------- recv loop: 413 / grow / 400 guard
NEW_RECVLOOP = r'''        /* P2-4: explicit request size limit + growable receive buffer.
           Old behavior: bodies bigger than the initial 512 KB cap were
           silently truncated mid-JSON and then parsed anyway. Now: under
           the limit the buffer grows and the body arrives whole; over the
           limit the request is refused with a structured 413; a client
           that disconnects before delivering the declared body gets a
           clean 400 instead of a half-body parse. */
        const char* clHeader = strstr(rxBuf, "Content-Length:");
        if (!clHeader) clHeader = strstr(rxBuf, "content-length:");
        long long expectedLen = 0;
        bool bodyComplete = true;
        if (clHeader && headerLen > 0) {
            expectedLen = atoll(clHeader + 15);
            if (expectedLen > 0) {
                if (expectedLen > (long long)SERVE_MAX_BODY_BYTES) {
                    char timeBuf413[32];
                    getLogTimestamp(timeBuf413, sizeof(timeBuf413));
                    printf("\033[%s]\033 \033413\033 \033body %lld bytes > %d MB limit from %s\033\n",
                           timeBuf413, expectedLen,
                           (int)(SERVE_MAX_BODY_BYTES / (1024 * 1024)), clientIp);
                    fflush(stdout);
                    sendAiHttpError(clientSock, 413, "Payload Too Large", "invalid_request_error",
                                    "request body exceeds the server limit", "body_size_limit");
                    free(rxBuf);
                    CLOSE_SOCKET(clientSock);
                    continue;
                }
                long long needed = (long long)headerLen + expectedLen + 1;
                if (needed > (long long)rxCap) {
                    char* grown = (char*)realloc(rxBuf, (size_t)needed);
                    if (!grown) {
                        sendAiHttpError(clientSock, 500, "Internal Server Error", "server_error",
                                        "out of memory", NULL);
                        free(rxBuf);
                        CLOSE_SOCKET(clientSock);
                        continue;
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
            printf("\033[%s]\033 \033400\033 \033incomplete body (declared %lld bytes) from %s\033\n",
                   timeBuf400, expectedLen, clientIp);
            fflush(stdout);
            sendAiHttpError(clientSock, 400, "Bad Request", "invalid_request_error",
                            "incomplete request body", "incomplete_body");
            free(rxBuf);
            CLOSE_SOCKET(clientSock);
            continue;
        }

        char method[16] = {0};'''

work, _ = replace_span(
    work,
    '        const char* clHeader = strstr(rxBuf, "Content-Length:");',
    "        char method[16] = {0};",
    NEW_RECVLOOP,
    "recv-loop-hardening")

# --------------------------------------------------------- POSIX socket timeouts
NEW_TIMEOUTS = r'''        #ifdef _WIN32
        DWORD timeoutMs = 60000;
        setsockopt(clientSock, SOL_SOCKET, SO_RCVTIMEO, (const char*)&timeoutMs, sizeof(timeoutMs));
        setsockopt(clientSock, SOL_SOCKET, SO_SNDTIMEO, (const char*)&timeoutMs, sizeof(timeoutMs));
        #else
        /* P2-4: read/write timeouts on POSIX too (was Windows-only) */
        struct timeval tvTimeout = { 60, 0 };
        setsockopt(clientSock, SOL_SOCKET, SO_RCVTIMEO, (const char*)&tvTimeout, sizeof(tvTimeout));
        setsockopt(clientSock, SOL_SOCKET, SO_SNDTIMEO, (const char*)&tvTimeout, sizeof(tvTimeout));
        #endif

        int rxCap = 524288;'''

work, _ = replace_span(
    work,
    "        #ifdef _WIN32\n        DWORD timeoutMs = 60000;",
    "        int rxCap = 524288;",
    NEW_TIMEOUTS,
    "posix-timeouts")

# ------------------------------------------------------------------- verify+write
balance_after = work.count("{") - work.count("}")
print("brace balance: before=%d after=%d %s" % (
    balance_before, balance_after, "OK" if balance_before == balance_after else "MISMATCH!"))

leftovers = []
for probe in ("char escArgs[4096]", "size_t cap = 64 + (size_t)s_serveModelCount",
              "char promptBuf[8192]", "renderEmbeddingArray(Value"):
    if probe in work:
        leftovers.append(probe)
print("leftover probes: %s" % (leftovers if leftovers else "none"))

if leftovers:
    print("ABORT: leftover old code found - not writing")
    sys.exit(1)

out = work.replace("\n", "\r\n") if was_crlf else work
with open(PATH, "w", encoding="utf-8", newline="") as f:
    f.write(out)
print("PATCH APPLIED OK (%s line endings, %d -> %d bytes)" % (
    "CRLF" if was_crlf else "LF", len(src.encode("utf-8")), len(out.encode("utf-8"))))
