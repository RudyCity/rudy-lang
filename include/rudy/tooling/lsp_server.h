#ifndef RUDY_LSP_SERVER_H
#define RUDY_LSP_SERVER_H

#include "rudy/common.h"
#include "rudy/core/value.h"

int runLspServer(void);
int handleLspCommand(int argc, const char* argv[]);

Value createLspModule(void);

/* ---- P3-3 (Task 36): shared tooling-server infrastructure ---------------
 * The LSP daemon (`rudy lsp`) and the DAP adapter (`rudy dap`) speak the
 * same wire format: LSP/DAP base protocol framing (Content-Length headers
 * over binary stdio) carrying JSON-RPC 2.0 payloads. The framing writer and
 * a small self-contained JSON parser live here so both servers share one
 * tested implementation. */

typedef struct LspJson LspJson;

/* Parse a complete JSON document (UTF-8). Returns NULL on malformed input. */
LspJson* lspJsonParse(const char* text);
void lspJsonFree(LspJson* v);

/* Accessors: all tolerate NULL and type mismatches. */
const LspJson* lspJsonGet(const LspJson* obj, const char* key);
const LspJson* lspJsonArrAt(const LspJson* arr, int index);
int lspJsonArrLen(const LspJson* arr);
const char* lspJsonStr(const LspJson* v);   /* "" when not a string */
double lspJsonNum(const LspJson* v);        /* 0.0 when not a number */
bool lspJsonBool(const LspJson* v);         /* false when not a bool */
bool lspJsonIsStr(const LspJson* v);
bool lspJsonIsObj(const LspJson* v);
bool lspJsonIsArr(const LspJson* v);
bool lspJsonIsNum(const LspJson* v);
bool lspJsonIsBool(const LspJson* v);
bool lspJsonIsNull(const LspJson* v);

/* Returns a malloc'd JSON string literal (quotes + escapes included). */
char* lspJsonEscape(const char* raw);

/* Framed write to stdout: "Content-Length: N\r\n\r\n<body>", then flush.
 * When a protocol handle has been installed (DAP debuggee mode), frames go
 * there instead, leaving the process stdout to the debuggee program. */
void lspSendFrame(const char* json);
void lspSetProtocolHandle(int fd); /* -1 = back to stdout */

/* Read one Content-Length framed message from stdin (binary mode, malloc'd
 * body, NULL on EOF). Shared by both tooling servers. */
char* lspReadFrame(void);

/* Dynamic string buffer shared by both tooling servers. */
typedef struct {
    char* s;
    size_t len;
    size_t cap;
} LspStrBuf;

void lspSbInit(LspStrBuf* sb);
void lspSbFree(LspStrBuf* sb);
void lspSbAppendN(LspStrBuf* sb, const char* src, size_t n);
void lspSbAppend(LspStrBuf* sb, const char* src);
void lspSbPrintf(LspStrBuf* sb, const char* fmt, ...);

/* file:/// URI <-> platform path (malloc'd). Percent-decoding included. */
char* lspUriToPath(const char* uri);
char* lspPathToUri(const char* path);

#endif /* RUDY_LSP_SERVER_H */
