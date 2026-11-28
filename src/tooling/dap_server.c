/* rudy dap — Debug Adapter Protocol server over stdio (P3-3, Task 36).
 *
 * Wire: DAP base protocol = Content-Length framing + JSON-RPC-ish payloads,
 * shared with the LSP (lspSendFrame / lspJsonParse — see lsp_server.h).
 *
 * VM integration: while the adapter is attached, `vm.isDebugging` is true
 * and the interpreter's dispatch loop calls vmDebugHook(frame) once per
 * instruction. The hook:
 *   - computes the current source line from the frame's chunk line map,
 *   - stops on breakpoints or pending step requests,
 *   - serves DAP requests while suspended (stackTrace/scopes/variables/
 *     continue/next/stepIn/stepOut/setBreakpoints), then resumes.
 *
 * Breakpoints are stored as 1-based compiler lines; a breakpoint hits when
 * any executing chunk's current line matches (v1: single launched source —
 * imported modules share the line space and are documented as a limitation).
 *
 * Locals are the suspended frame's value slots between the frame base and
 * the next frame base (the compiler does not persist local names, so slots
 * are presented as slot N plus the value; named variables are available in
 * the Globals scope). This is the v1 introspection contract recorded in
 * docs/debugger.md.
 *
 * Self-test: `rudy dap --selftest` drives the hook in-process (no stdio). */

#include "rudy/tooling/dap_server.h"
#include "rudy/tooling/lsp_server.h"
#include "rudy/frontend/compiler.h"
#include "rudy/core/diagnostic.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>

#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#else
#include <unistd.h>
#endif

#define DAP_MAX_BREAKPOINTS 64
#define DAP_MAX_VARS 128
#define DAP_LOCALS_REF_BASE 1000
#define DAP_GLOBALS_REF_BASE 2000

typedef struct {
    int bpLines[DAP_MAX_BREAKPOINTS];
    int bpCount;

    DapStepMode stepMode;
    int stepStartFrame;
    int lastLine;             /* line of the last stop (-1 = none yet) */

    bool selftest;            /* in-process mode: record instead of stdio */
    int stStopCount;          /* selftest: number of stops */
    int stStopLines[64];      /* selftest: recorded stop lines */
    int stStopFrames[64];     /* selftest: frameCount at each stop */
    bool stKeepStepping;      /* selftest: keep the step mode armed across stops */
    int stArmStepOutAtLine;   /* selftest: arm STEP_OUT at this bp line (-1 off) */
    bool stArmed;             /* selftest: STEP_OUT armed */
    bool stWantLocals;        /* selftest: snapshot locals at each stop */
    char stLocalsSnapshot[4096];

    const char* scriptPath;
    char* scriptPathOwned;    /* owns scriptPath when it did not come from argv */
    char* scriptSource;

    bool attached;
    bool terminatedSent;
} DapState;

static DapState g_dap;

/* Forward decls (mutual recursion between hook and suspend loop). */
static void dapSuspendedServe(void);
static void dapSendEvent(const char* event, const char* paramsJson);
static int dapSelftest(void);
static void dapCaptureBegin(void);
static void dapCapturePump(void);
static void dapCaptureEnd(void);

/* ====================================================================
 * Small helpers
 * ==================================================================== */

static void dapLog(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "[RUDY DAP] ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
}

static bool dapBpContains(int line) {
    for (int i = 0; i < g_dap.bpCount; i++) {
        if (g_dap.bpLines[i] == line) return true;
    }
    return false;
}

static void dapSetBreakpoints(const int* lines, int count) {
    if (count > DAP_MAX_BREAKPOINTS) count = DAP_MAX_BREAKPOINTS;
    for (int i = 0; i < count; i++) g_dap.bpLines[i] = lines[i];
    g_dap.bpCount = count;
}

/* Current 1-based compiler line of a frame (0 when unknown). */
static int dapFrameLine(CallFrame* frame) {
    ObjFunction* fn = frame->closure->function;
    size_t off = (size_t)(frame->ip - fn->chunk.code);
    if (off >= (size_t)fn->chunk.count) return 0;
    int line = fn->chunk.lines[off];
    return line > 0 ? line : 0;
}

static const char* dapFrameName(CallFrame* frame) {
    ObjFunction* fn = frame->closure->function;
    return (fn->name != NULL) ? fn->name->chars : "<module>";
}

/* Value repr for the variables view; malloc'd (caller frees). */
static char* dapValueRepr(Value v) {
    char* s = valueToStringAlloc(v);
    if (s == NULL) return NULL;
    size_t len = strlen(s);
    if (len > 200) {
        char* cut = (char*)malloc(204);
        if (cut != NULL) {
            memcpy(cut, s, 200);
            memcpy(cut + 200, "...", 4);
        }
        free(s);
        return cut;
    }
    return s;
}

/* ====================================================================
 * Variables / scopes
 * ==================================================================== */

static void dapAppendVar(LspStrBuf* sb, int* n, const char* name, Value v,
                         bool named) {
    char* repr = dapValueRepr(v);
    if (repr == NULL) return;
    char* nesc = lspJsonEscape(name);
    char* resc = lspJsonEscape(repr);
    const char* type = IS_INT(v) ? "int" : IS_FLOAT(v) ? "float"
                     : IS_BOOL(v) ? "bool" : IS_NONE(v) ? "NoneType"
                     : IS_STRING(v) ? "str" : "object";
    lspSbPrintf(sb, "%s{\"name\":%s,\"value\":%s,\"type\":\"%s\","
                 "\"variablesReference\":0,\"namedVariable\":%s}",
             *n > 0 ? "," : "", nesc, resc, type, named ? "true" : "false");
    free(nesc);
    free(resc);
    free(repr);
    (*n)++;
}

static void dapLocalsJson(LspStrBuf* sb, int frameIndex) {
    if (frameIndex < 0 || frameIndex >= vm.frameCount) {
        lspSbAppend(sb, "[]");
        return;
    }
    CallFrame* frame = &vm.frames[frameIndex];
    Value* end = (frameIndex + 1 < vm.frameCount)
                     ? vm.frames[frameIndex + 1].slots
                     : vm.stackTop;
    if (end < frame->slots) end = frame->slots;
    int slots = (int)(end - frame->slots);
    if (slots > DAP_MAX_VARS) slots = DAP_MAX_VARS;

    LspStrBuf vars;
    lspSbInit(&vars);
    int n = 0;
    for (int i = 0; i < slots; i++) {
        char name[32];
        if (i == 0 && frame->closure->function->name != NULL) {
            snprintf(name, sizeof(name), "%s",
                     frame->closure->function->name->chars);
        } else {
            snprintf(name, sizeof(name), "slot %d", i);
        }
        dapAppendVar(&vars, &n, name, frame->slots[i], false);
    }
    lspSbPrintf(sb, "[%s]", vars.s ? vars.s : "");
    lspSbFree(&vars);
}

static void dapGlobalsJson(LspStrBuf* sb, int frameIndex) {
    Table* globals = (frameIndex >= 0 && frameIndex < vm.frameCount)
                         ? vm.frames[frameIndex].globals
                         : &vm.globals;
    if (globals == NULL) globals = &vm.globals;

    LspStrBuf vars;
    lspSbInit(&vars);
    int n = 0;
    for (int i = 0; i < globals->capacity && n < DAP_MAX_VARS; i++) {
        Entry* e = &globals->entries[i];
        if (e->key == NULL || e->key->obj.type != OBJ_STRING) continue;
        dapAppendVar(&vars, &n, e->key->chars, e->value, true);
    }
    lspSbPrintf(sb, "[%s]", vars.s ? vars.s : "");
    lspSbFree(&vars);
}

/* ====================================================================
 * Suspended request serving (the debug loop)
 * ==================================================================== */

static void dapRespond(int id, const char* command, const char* resultJson) {
    LspStrBuf sb;
    lspSbInit(&sb);
    lspSbPrintf(&sb, "{\"seq\":0,\"type\":\"response\",\"request_seq\":%d,"
                  "\"success\":true,\"command\":\"%s\",\"body\":%s}",
             id, command, resultJson);
    lspSendFrame(sb.s);
    lspSbFree(&sb);
}

static void dapRespondError(int id, const char* command, const char* message) {
    char* mesc = lspJsonEscape(message);
    LspStrBuf sb;
    lspSbInit(&sb);
    lspSbPrintf(&sb, "{\"seq\":0,\"type\":\"response\",\"request_seq\":%d,"
                  "\"success\":false,\"command\":\"%s\",\"message\":%s}",
             id, command, mesc);
    lspSendFrame(sb.s);
    lspSbFree(&sb);
    free(mesc);
}

static void dapSendEvent(const char* event, const char* paramsJson) {
    LspStrBuf sb;
    lspSbInit(&sb);
    char* pesc = lspJsonEscape(event);
    lspSbPrintf(&sb, "{\"seq\":0,\"type\":\"event\",\"event\":%s,\"body\":%s}",
             pesc, paramsJson ? paramsJson : "null");
    lspSendFrame(sb.s);
    lspSbFree(&sb);
    free(pesc);
}

static void dapHandleRequest(const char* command, int id, const LspJson* args) {
    if (strcmp(command, "stackTrace") == 0) {
        LspStrBuf frames;
        lspSbInit(&frames);
        int n = 0;
        int total = vm.frameCount;
        for (int i = vm.frameCount - 1; i >= 0 && n < DAP_MAX_VARS; i--) {
            CallFrame* fr = &vm.frames[i];
            int line = dapFrameLine(fr);
            char* nesc = lspJsonEscape(dapFrameName(fr));
            lspSbPrintf(&frames, "%s{\"id\":%d,\"name\":%s,\"line\":%d,\"column\":1,"
                              "\"endLine\":%d,\"endColumn\":1}",
                     n > 0 ? "," : "", i, nesc, line, line);
            free(nesc);
            n++;
        }
        char* fres = NULL;
        {
            LspStrBuf sb2;
            lspSbInit(&sb2);
            lspSbPrintf(&sb2, "{\"stackFrames\":[%s],\"totalFrames\":%d}",
                     frames.s ? frames.s : "", total);
            fres = sb2.s; /* ownership; do NOT lspSbFree */
        }
        dapRespond(id, command, fres ? fres : "{\"stackFrames\":[],\"totalFrames\":0}");
        free(fres);
        lspSbFree(&frames);
        return;
    }
    if (strcmp(command, "threads") == 0) {
        dapRespond(id, command, "{\"threads\":[{\"id\":1,\"name\":\"main\"}]}");
        return;
    }
    if (strcmp(command, "scopes") == 0) {
        int frameId = (int)lspJsonNum(lspJsonGet(args, "frameId"));
        LspStrBuf sb;
        lspSbInit(&sb);
        lspSbPrintf(&sb, "{\"scopes\":["
                      "{\"name\":\"Locals\",\"presentationHint\":\"locals\","
                      "\"variablesReference\":%d,\"expensive\":false},"
                      "{\"name\":\"Globals\",\"variablesReference\":%d,"
                      "\"expensive\":false}]}",
                 DAP_LOCALS_REF_BASE + frameId, DAP_GLOBALS_REF_BASE + frameId);
        dapRespond(id, command, sb.s);
        lspSbFree(&sb);
        return;
    }
    if (strcmp(command, "variables") == 0) {
        int ref = (int)lspJsonNum(lspJsonGet(args, "variablesReference"));
        LspStrBuf sb;
        lspSbInit(&sb);
        if (ref >= DAP_LOCALS_REF_BASE && ref < DAP_GLOBALS_REF_BASE) {
            dapLocalsJson(&sb, ref - DAP_LOCALS_REF_BASE);
        } else if (ref >= DAP_GLOBALS_REF_BASE && ref < DAP_GLOBALS_REF_BASE + FRAMES_MAX) {
            dapGlobalsJson(&sb, ref - DAP_GLOBALS_REF_BASE);
        } else {
            lspSbAppend(&sb, "[]");
        }
        dapRespond(id, command, sb.s ? sb.s : "[]");
        lspSbFree(&sb);
        return;
    }
    if (strcmp(command, "continue") == 0) {
        g_dap.stepMode = DAP_STEP_NONE;
        dapRespond(id, command, "{\"allThreadsContinued\":true}");
        return;
    }
    if (strcmp(command, "next") == 0) {
        g_dap.stepMode = DAP_STEP_NEXT;
        g_dap.stepStartFrame = vm.frameCount;
        dapRespond(id, command, "{}");
        return;
    }
    if (strcmp(command, "stepIn") == 0) {
        g_dap.stepMode = DAP_STEP_IN;
        g_dap.stepStartFrame = vm.frameCount;
        dapRespond(id, command, "{}");
        return;
    }
    if (strcmp(command, "stepOut") == 0) {
        g_dap.stepMode = DAP_STEP_OUT;
        g_dap.stepStartFrame = vm.frameCount;
        dapRespond(id, command, "{}");
        return;
    }
    if (strcmp(command, "setBreakpoints") == 0) {
        const LspJson* bps = lspJsonGet(args, "breakpoints");
        int lines[DAP_MAX_BREAKPOINTS];
        int count = lspJsonArrLen(bps);
        if (count > DAP_MAX_BREAKPOINTS) count = DAP_MAX_BREAKPOINTS;
        for (int i = 0; i < count; i++) {
            lines[i] = (int)lspJsonNum(lspJsonGet(lspJsonArrAt(bps, i), "line"));
        }
        dapSetBreakpoints(lines, count);
        LspStrBuf sb;
        lspSbInit(&sb);
        lspSbAppend(&sb, "{\"breakpoints\":[");
        for (int i = 0; i < count; i++) {
            lspSbPrintf(&sb, "%s{\"verified\":true,\"line\":%d}", i > 0 ? "," : "", lines[i]);
        }
        lspSbAppend(&sb, "]}");
        dapRespond(id, command, sb.s);
        lspSbFree(&sb);
        return;
    }
    if (strcmp(command, "evaluate") == 0) {
        const char* expr = lspJsonStr(lspJsonGet(args, "expression"));
        /* v1: evaluate resolves globals by exact name (rdb `p` parity). */
        Table* globals = (vm.frameCount > 0) ? vm.frames[vm.frameCount - 1].globals
                                             : &vm.globals;
        if (globals != NULL && expr[0] != '\0') {
            ObjString* key = copyString(expr, (int)strlen(expr));
            push(OBJ_VAL(key)); /* root across tableGet allocations */
            Value out;
            bool found = tableGet(globals, key, &out);
            pop();
            if (found) {
                char* repr = dapValueRepr(out);
                if (repr != NULL) {
                    char* resc = lspJsonEscape(repr);
                    LspStrBuf sb;
                    lspSbInit(&sb);
                    lspSbPrintf(&sb, "{\"result\":%s,\"variablesReference\":0}", resc);
                    dapRespond(id, command, sb.s);
                    lspSbFree(&sb);
                    free(resc);
                    free(repr);
                    return;
                }
            }
        }
        dapRespondError(id, command,
                        "evaluate: name not found (v1 resolves globals only)");
        return;
    }
    if (strcmp(command, "disconnect") == 0 || strcmp(command, "terminate") == 0) {
        dapRespond(id, command, "{}");
        exit(0);
    }
    if (strcmp(command, "pause") == 0) {
        dapRespondError(id, command, "pause not supported in v1");
        return;
    }
    dapRespondError(id, command, "unknown or unsupported command");
}

/* Read requests while suspended until one of continue/next/stepIn/stepOut
 * resumes execution (then return to the VM loop). EOF terminates. */
static void dapSuspendedServe(void) {
    for (;;) {
        char* body = lspReadFrame();
        if (body == NULL) {
            exit(0); /* client vanished */
        }
        LspJson* msg = lspJsonParse(body);
        free(body);
        if (msg == NULL) continue;
        const char* type = lspJsonStr(lspJsonGet(msg, "type"));
        if (strcmp(type, "request") == 0) {
            const char* command = lspJsonStr(lspJsonGet(msg, "command"));
            /* DAP requests carry their id in "seq" (responses echo it as
             * "request_seq"). Fall back to "id" for LSP-style clients. */
            const LspJson* seqj = lspJsonGet(msg, "seq");
            int id = seqj ? (int)lspJsonNum(seqj)
                          : (int)lspJsonNum(lspJsonGet(msg, "id"));
            const LspJson* args = lspJsonGet(msg, "arguments");
            if (strcmp(command, "continue") == 0 || strcmp(command, "next") == 0 ||
                strcmp(command, "stepIn") == 0 || strcmp(command, "stepOut") == 0) {
                dapHandleRequest(command, id, args);
                lspJsonFree(msg);
                return; /* resume the VM */
            }
            dapHandleRequest(command, id, args);
        }
        lspJsonFree(msg);
    }
}

/* ====================================================================
 * The VM hook
 * ==================================================================== */

static void dapRecordStop(int line) {
    if (g_dap.stStopCount < 64) {
        g_dap.stStopLines[g_dap.stStopCount] = line;
        g_dap.stStopFrames[g_dap.stStopCount] = vm.frameCount;
    }
    g_dap.stStopCount++;
}

void vmDebugHook(CallFrame* frame) {
    int line = dapFrameLine(frame);
    if (line <= 0) return;

    /* Arrival semantics: the current line is tracked continuously (every
     * instruction) so a breakpoint or step stops on the FIRST instruction
     * of each new-line arrival - including loop-body re-entries and
     * returns from nested calls to the same statement line. */
    int prevLine = g_dap.lastLine;
    g_dap.lastLine = line;
    bool hitBp = dapBpContains(line) && line != prevLine;
    bool stepHit = false;
    if (!hitBp && g_dap.stepMode != DAP_STEP_NONE) {
        if (line != prevLine) {
            if (g_dap.stepMode == DAP_STEP_IN) stepHit = true;
            else if (g_dap.stepMode == DAP_STEP_NEXT &&
                     vm.frameCount <= g_dap.stepStartFrame) stepHit = true;
            else if (g_dap.stepMode == DAP_STEP_OUT &&
                     vm.frameCount < g_dap.stepStartFrame) stepHit = true;
        }
    }
    if (!hitBp && !stepHit) return;

    if (g_dap.selftest) {
        /* Selftest hooks: arm a STEP_OUT at a given breakpoint line (test 7),
         * snapshot locals (test 8), and optionally keep step modes armed
         * across stops to trace whole step sequences. */
        if (g_dap.stArmStepOutAtLine > 0 && hitBp &&
            line == g_dap.stArmStepOutAtLine && !g_dap.stArmed) {
            g_dap.stArmed = true;
            g_dap.stepMode = DAP_STEP_OUT;
            g_dap.stepStartFrame = vm.frameCount;
            g_dap.lastLine = line;
            dapRecordStop(line);
            return;
        }
        dapRecordStop(line);
        if (g_dap.stWantLocals) {
            LspStrBuf sb;
            lspSbInit(&sb);
            dapLocalsJson(&sb, vm.frameCount - 1);
            if (sb.s != NULL) {
                snprintf(g_dap.stLocalsSnapshot, sizeof(g_dap.stLocalsSnapshot),
                         "%s", sb.s);
            }
            lspSbFree(&sb);
        }
        if (!g_dap.stKeepStepping) g_dap.stepMode = DAP_STEP_NONE;
        return; /* auto-continue in selftest */
    }

    g_dap.stepMode = DAP_STEP_NONE;
    dapCapturePump(); /* forward debuggee output ahead of the stop event */

    char body[160];
    snprintf(body, sizeof(body),
             "{\"reason\":\"%s\",\"threadId\":1,\"allThreadsStopped\":true}",
             hitBp ? "breakpoint" : "step");
    dapSendEvent("stopped", body);
    dapSuspendedServe();
}

/* ====================================================================
 * Session bootstrap (stdio)
 * ==================================================================== */

static char* dapReadFile(const char* path) {
    FILE* f = fopen(path, "rb");
    if (f == NULL) return NULL;
    fseek(f, 0L, SEEK_END);
    long sz = ftell(f);
    rewind(f);
    if (sz < 0) { fclose(f); return NULL; }
    char* buf = (char*)malloc((size_t)sz + 1);
    if (buf == NULL) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[got] = '\0';
    return buf;
}

/* ---- debuggee stdout capture (DAP output events) ------------------- */
/* The debuggee's printf output must not corrupt the DAP framing: after the
 * bootstrap phase the protocol moves to a duplicated handle and fd 1 is
 * redirected into a capture file. Captured chunks are forwarded as `output`
 * events (category stdout) whenever the debuggee is suspended or exits. */
static int g_protocolFdSaved = -1;
static void* g_dbgCapture = NULL; /* FILE* */

static void dapCaptureBegin(void) {
    fflush(stdout);
#ifdef _WIN32
    g_protocolFdSaved = _dup(1);
    g_dbgCapture = tmpfile();
    if (g_dbgCapture != NULL) {
        _dup2(_fileno((FILE*)g_dbgCapture), 1);
    }
#else
    g_protocolFdSaved = dup(1);
    g_dbgCapture = tmpfile();
    if (g_dbgCapture != NULL) {
        dup2(fileno((FILE*)g_dbgCapture), 1);
    }
#endif
    lspSetProtocolHandle(g_protocolFdSaved);
}

static void dapCaptureEnd(void) {
    if (g_dbgCapture != NULL) {
        fclose((FILE*)g_dbgCapture);
        g_dbgCapture = NULL;
    }
    if (g_protocolFdSaved >= 0) {
        fflush(stdout);
#ifdef _WIN32
        _dup2(g_protocolFdSaved, 1);
        _close(g_protocolFdSaved);
#else
        dup2(g_protocolFdSaved, 1);
        close(g_protocolFdSaved);
#endif
        g_protocolFdSaved = -1;
    }
    lspSetProtocolHandle(-1);
}

static void dapCapturePump(void) {
    FILE* cap = (FILE*)g_dbgCapture;
    if (cap == NULL) return;
    fflush(stdout); /* push the debuggee's buffered output into the file */
    long sz = ftell(cap);
    if (sz <= 0) return;
    rewind(cap);
    char* buf = (char*)malloc((size_t)sz + 1);
    if (buf == NULL) { rewind(cap); return; }
    size_t got = fread(buf, 1, (size_t)sz, cap);
    buf[got] = '\0';
    /* truncate + rewind so the next pump only sees new output */
#ifdef _WIN32
    _chsize(_fileno(cap), 0);
#else
    ftruncate(fileno(cap), 0);
#endif
    rewind(cap);
    if (got == 0) { free(buf); return; }
    char* esc = lspJsonEscape(buf);
    size_t cap2 = strlen(esc) + 64;
    char* body = (char*)malloc(cap2);
    if (body != NULL) {
        snprintf(body, cap2,
                 "{\"category\":\"stdout\",\"output\":%s}", esc);
        dapSendEvent("output", body);
        free(body);
    }
    free(esc);
    free(buf);
}

static int dapRunDebuggee(void) {
    diagnosticSetCurrentFile(g_dap.scriptPath);
    diagnosticSetCurrentSource(g_dap.scriptSource);
    vm.isDebugging = true;
    vm.dbgState = (void*)&g_dap;
    dapCaptureBegin();
    InterpretResult r = interpret(g_dap.scriptSource);
    vm.isDebugging = false;
    vm.dbgState = NULL;
    diagnosticSetCurrentSource(NULL);
    dapCapturePump(); /* final debuggee output before the exit event */
    dapCaptureEnd();

    if (!g_dap.terminatedSent) {
        g_dap.terminatedSent = true;
        char body[64];
        snprintf(body, sizeof(body), "{\"exitCode\":%d}",
                 r == INTERPRET_OK ? 0 : 1);
        dapSendEvent("exited", body);
        dapSendEvent("terminated", NULL);
    }
    return r == INTERPRET_OK ? 0 : 1;
}

/* Serve bootstrap requests until configurationDone, then run. */
static int dapMainLoop(void) {
    bool configured = false;
    while (!configured) {
        char* body = lspReadFrame();
        if (body == NULL) return 0;
        LspJson* msg = lspJsonParse(body);
        free(body);
        if (msg == NULL) continue;
        const char* type = lspJsonStr(lspJsonGet(msg, "type"));
        if (strcmp(type, "request") != 0) { lspJsonFree(msg); continue; }
        const char* command = lspJsonStr(lspJsonGet(msg, "command"));
        const LspJson* seqj2 = lspJsonGet(msg, "seq");
        int id = seqj2 ? (int)lspJsonNum(seqj2)
                       : (int)lspJsonNum(lspJsonGet(msg, "id"));
        const LspJson* args = lspJsonGet(msg, "arguments");

        if (strcmp(command, "initialize") == 0) {
            dapRespond(id, command,
                "{\"supportsConfigurationDoneRequest\":true,"
                "\"supportsConditionalBreakpoints\":false,"
                "\"supportsEvaluateForHovers\":false,"
                "\"supportTerminateDebuggee\":true,"
                "\"supportsSetVariable\":false,"
                "\"exceptionBreakpointFilters\":[]}");
        } else if (strcmp(command, "launch") == 0 || strcmp(command, "attach") == 0) {
            const char* program = lspJsonStr(lspJsonGet(args, "program"));
            if (program[0] != '\0') {
                char* src = dapReadFile(program);
                if (src != NULL) {
                    /* `program` points into the request JSON, which is freed by
                     * lspJsonFree() below; dapRunDebuggee() later reads
                     * g_dap.scriptPath, so keep an owned copy (triage 10.1). */
                    char* pathCopy = (char*)malloc(strlen(program) + 1);
                    if (pathCopy != NULL) {
                        memcpy(pathCopy, program, strlen(program) + 1);
                        free(g_dap.scriptPathOwned);
                        g_dap.scriptPathOwned = pathCopy;
                        g_dap.scriptPath = pathCopy;
                    }
                    free(g_dap.scriptSource);
                    g_dap.scriptSource = src;
                }
            }
            g_dap.attached = true;
            dapRespond(id, command, "{}");
            dapSendEvent("process",
                         "{\"name\":\"rudy\",\"systemProcessId\":0,\"isLocalProcess\":true,"
                         "\"startMethod\":\"launch\"}");
        } else if (strcmp(command, "setBreakpoints") == 0) {
            dapHandleRequest(command, id, args);
        } else if (strcmp(command, "configurationDone") == 0) {
            dapRespond(id, command, "{}");
            configured = true;
        } else if (strcmp(command, "disconnect") == 0) {
            dapRespond(id, command, "{}");
            exit(0);
        } else {
            dapHandleRequest(command, id, args);
        }
        lspJsonFree(msg);
    }

    int code = dapRunDebuggee();

    /* Post-run: serve disconnect/terminate until the client goes away. */
    for (;;) {
        char* body = lspReadFrame();
        if (body == NULL) break;
        LspJson* msg = lspJsonParse(body);
        free(body);
        if (msg == NULL) continue;
        const char* type = lspJsonStr(lspJsonGet(msg, "type"));
        if (strcmp(type, "request") == 0) {
            const char* command = lspJsonStr(lspJsonGet(msg, "command"));
            const LspJson* seqj3 = lspJsonGet(msg, "seq");
            int id = seqj3 ? (int)lspJsonNum(seqj3)
                           : (int)lspJsonNum(lspJsonGet(msg, "id"));
            if (strcmp(command, "disconnect") == 0 || strcmp(command, "terminate") == 0) {
                dapRespond(id, command, "{}");
                lspJsonFree(msg);
                break;
            }
            dapRespondError(id, command, "debuggee has exited");
        }
        lspJsonFree(msg);
    }
    return code;
}

int handleDapCommand(int argc, const char* argv[]) {
    if (argc >= 3 && strcmp(argv[2], "--selftest") == 0) {
        return dapSelftest();
    }
    if (argc >= 3) {
        char* src = dapReadFile(argv[2]);
        if (src == NULL) {
            fprintf(stderr, "Could not open source file: %s\n", argv[2]);
            return 1;
        }
        g_dap.scriptPath = argv[2];
        g_dap.scriptSource = src;
        return dapMainLoop();
    }
    fprintf(stderr, "usage: rudy dap <script.rdy>\n       rudy dap --selftest\n");
    return 2;
}

/* ====================================================================
 * Self-test (in-process; drives vmDebugHook without stdio)
 * ==================================================================== */

static int g_dapTests;
static int g_dapFails;

#define DAP_CHECK(cond, name)                                              \
    do {                                                                   \
        g_dapTests++;                                                      \
        bool okd_ = (cond);                                                \
        if (!okd_) g_dapFails++;                                           \
        fprintf(stderr, "[t36-dap] %d. %s ... %s\n", g_dapTests, name,     \
                okd_ ? "OK" : "FAIL");                                     \
    } while (0)

static void dapSelftestReset(void) {
    g_dap.bpCount = 0;
    g_dap.stepMode = DAP_STEP_NONE;
    g_dap.lastLine = -1;
    g_dap.stStopCount = 0;
    g_dap.stKeepStepping = false;
    g_dap.stArmStepOutAtLine = -1;
    g_dap.stArmed = false;
    g_dap.stWantLocals = false;
    g_dap.stLocalsSnapshot[0] = '\0';
}

static bool dapStopsAre(const int* expected, int count) {
    if (g_dap.stStopCount != count) return false;
    for (int i = 0; i < count; i++) {
        if (g_dap.stStopLines[i] != expected[i]) return false;
    }
    return true;
}

static bool dapStopsContain(int line) {
    for (int i = 0; i < g_dap.stStopCount; i++) {
        if (g_dap.stStopLines[i] == line) return true;
    }
    return false;
}

static void dapDumpStops(const char* tag) {
    fprintf(stderr, "[t36-dap]    stops[%s] n=%d:", tag, g_dap.stStopCount);
    for (int i = 0; i < g_dap.stStopCount && i < 12; i++) {
        fprintf(stderr, " %d(f%d)", g_dap.stStopLines[i], g_dap.stStopFrames[i]);
    }
    fprintf(stderr, "\n");
}

static int dapSelftest(void) {
    fprintf(stderr, "[t36-dap] selftest start\n");
    g_dap.selftest = true;
    vm.isDebugging = true;
    vm.dbgState = (void*)&g_dap;

    static const char* SRC_FN =
        "def f():\n"     /* 1 */
        "    return 5\n" /* 2 */
        "x = f()\n"      /* 3 */
        "print(x)\n";    /* 4 */

    static const char* SRC_LOOP =
        "total = 0\n"               /* 1 */
        "for i in range(3):\n"      /* 2 */
        "    total = total + i\n"   /* 3 */
        "print(total)\n";           /* 4 */

    static const char* SRC_LOCAL =
        "def g():\n"       /* 1 */
        "    v = 7\n"      /* 2 */
        "    return v\n"   /* 3 */
        "y = g()\n";       /* 4 */

    /* 1. breakpoint mechanics: set/contains */
    int lines2[2];
    lines2[0] = 2; lines2[1] = 4;
    dapSetBreakpoints(lines2, 2);
    DAP_CHECK(dapBpContains(2) && dapBpContains(4) && !dapBpContains(3),
              "breakpoint set/contains");
    dapSetBreakpoints(NULL, 0);

    /* 2. breakpoint inside a function body (line 2) fires exactly once */
    dapSelftestReset();
    int bp2[1]; bp2[0] = 2;
    dapSetBreakpoints(bp2, 1);
    interpret(SRC_FN);
    dapDumpStops("t2");
    DAP_CHECK(dapStopsAre(bp2, 1), "bp in function body fires once");
    dapSetBreakpoints(NULL, 0);

    /* 3. breakpoint at module line 3 */
    dapSelftestReset();
    int bp3[1]; bp3[0] = 3;
    dapSetBreakpoints(bp3, 1);
    interpret(SRC_FN);
    dapDumpStops("t3");
    int exp3[2]; exp3[0] = 3; exp3[1] = 3;
    /* two arrivals on line 3: the module-level OP_DEFINE_GLOBAL that
     * completes the def statement, and the post-return continuation of
     * `x = f()` after the call comes back (arrival semantics). */
    DAP_CHECK(dapStopsAre(exp3, 2), "bp at module line fires per arrival");
    dapSetBreakpoints(NULL, 0);

    /* 4. breakpoint in a loop body fires once per iteration */
    dapSelftestReset();
    int bpL[1]; bpL[0] = 3;
    dapSetBreakpoints(bpL, 1);
    interpret(SRC_LOOP);
    dapDumpStops("t4");
    DAP_CHECK(g_dap.stStopCount == 3, "bp in loop body fires 3x");
    dapSetBreakpoints(NULL, 0);

    /* 5. STEP_IN enters the call (first stop is line 1, callee line 2 hit) */
    dapSelftestReset();
    g_dap.stKeepStepping = true;
    g_dap.stepMode = DAP_STEP_IN;
    interpret(SRC_FN);
    dapDumpStops("t5");
    /* KI-28 (Task 37) fixed: the def statement's OP_CLOSURE is now stamped
     * with the def line itself, so the first stop is line 1. */
    DAP_CHECK(g_dap.stStopCount >= 4 && g_dap.stStopLines[0] == 1 &&
              dapStopsContain(2),
              "step-in reaches callee line");
    g_dap.stepMode = DAP_STEP_NONE;
    g_dap.stKeepStepping = false;

    /* 6. NEXT from line 1 lands on lines after 1 but never inside f (line 2) */
    dapSelftestReset();
    g_dap.stKeepStepping = true;
    g_dap.stepMode = DAP_STEP_NEXT;
    g_dap.stepStartFrame = 1;
    g_dap.lastLine = 1;
    interpret(SRC_FN);
    dapDumpStops("t6");
    DAP_CHECK(dapStopsContain(3) && !dapStopsContain(2),
              "next skips call body");
    g_dap.stepMode = DAP_STEP_NONE;
    g_dap.stKeepStepping = false;

    /* 7. STEP_OUT armed at the bp stop inside f returns to the caller */
    dapSelftestReset();
    int bpS[1]; bpS[0] = 2;
    dapSetBreakpoints(bpS, 1);
    g_dap.stArmStepOutAtLine = 2;
    interpret(SRC_FN);
    dapDumpStops("t7");
    DAP_CHECK(g_dap.stStopCount == 2 && g_dap.stStopLines[0] == 2 &&
              g_dap.stStopLines[1] == 3,
              "step-out returns to caller");
    dapSetBreakpoints(NULL, 0);
    g_dap.stArmStepOutAtLine = -1;
    g_dap.stArmed = false;

    /* 8. locals of the suspended frame expose slot values */
    dapSelftestReset();
    int bpG[1]; bpG[0] = 3;
    dapSetBreakpoints(bpG, 1);
    g_dap.stWantLocals = true;
    interpret(SRC_LOCAL);
    DAP_CHECK(strstr(g_dap.stLocalsSnapshot, "7") != NULL,
              "locals expose slot values");
    dapSetBreakpoints(NULL, 0);
    g_dap.stWantLocals = false;

    /* 9. globals scope exposes named variables */
    {
        LspStrBuf sb;
        lspSbInit(&sb);
        dapGlobalsJson(&sb, 0);
        DAP_CHECK(sb.s != NULL && strstr(sb.s, "\"x\"") != NULL,
                  "globals expose named variables");
        lspSbFree(&sb);
    }

    /* 10. value repr: int formatting via valueToStringAlloc */
    {
        char* repr = dapValueRepr(INT_VAL(42));
        DAP_CHECK(repr != NULL && strcmp(repr, "42") == 0, "value repr int");
        free(repr);
    }

    vm.isDebugging = false;
    vm.dbgState = NULL;
    g_dap.selftest = false;

    fprintf(stderr, "[t36-dap] selftest %s (%d/%d passed)\n",
            g_dapFails == 0 ? "PASS" : "FAIL", g_dapTests - g_dapFails, g_dapTests);
    return g_dapFails == 0 ? 0 : 1;
}
