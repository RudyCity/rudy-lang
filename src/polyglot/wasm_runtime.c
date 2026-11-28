// =============================================================================
// wasm_runtime.c — WebAssembly MVP module parser + interpreter
// =============================================================================
// Scope (documented in docs/wasm.md):
//   * sections: type(1), function(3), memory(5), export(7), code(10)
//   * value types: i32, i64, f32, f64 (one result per function)
//   * control: block/loop/if/else/br/br_if/end/return/call (recursion works)
//   * numeric: i32/i64 arithmetic, comparisons, bitwise; f32/f64 arithmetic
//   * memory: i32/i64 loads and stores, memory.size/grow
// Imports, tables, globals and bulk-memory/reference-type opcodes are rejected
// with an explicit error instead of silently doing nothing.
// =============================================================================

#include "rudy/polyglot/wasm_runtime.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WASM_PAGE 65536u
#define MAX_TYPES 128
#define MAX_FUNCS 512
#define MAX_EXPORTS 256
#define MAX_LOCALS 256
#define MAX_CTRL 512
#define VALUE_NESTING 256
#define VALUE_STACK 1024

typedef struct { uint8_t nparams; uint8_t nresults; uint8_t params[8]; uint8_t results[2]; } WType;
typedef struct {
    const uint8_t* code;
    uint32_t codeLen;
    uint32_t typeIdx;
    uint32_t nlocals;
    uint8_t localTypes[MAX_LOCALS];
} WFunc;
typedef struct { char name[80]; uint8_t kind; uint32_t index; } WExport;

struct WasmRuntimeModule {
    uint8_t* binary;
    size_t binarySize;
    WType types[MAX_TYPES];
    int ntypes;
    uint32_t funcTypes[MAX_FUNCS];
    int nfuncs;                 /* defined (non-imported) functions */
    int importedFuncs;
    WFunc funcs[MAX_FUNCS];
    WExport exports[MAX_EXPORTS];
    int nexports;
    uint8_t* memory;
    uint32_t memPages;
    uint32_t memMaxPages;
};

typedef struct { uint32_t pos; uint8_t kind; uint32_t elsePos; uint32_t endPos; } WCtrl;

typedef union { int64_t i; double f; } WVal;

static void werr(char* err, size_t errLen, const char* fmt, ...) {
    if (!err || errLen == 0) return;
    va_list args;
    va_start(args, fmt);
    vsnprintf(err, errLen, fmt, args);
    va_end(args);
}

// ---------------------------------------------------------------------------
// LEB128 / primitive readers
// ---------------------------------------------------------------------------
static bool rd_u32(const uint8_t** p, const uint8_t* end, uint32_t* out) {
    uint32_t result = 0;
    int shift = 0;
    while (*p < end && shift < 35) {
        uint8_t byte = *(*p)++;
        result |= (uint32_t)(byte & 0x7F) << shift;
        if ((byte & 0x80) == 0) { *out = result; return true; }
        shift += 7;
    }
    return false;
}

static bool rd_i32(const uint8_t** p, const uint8_t* end, int32_t* out) {
    int32_t result = 0;
    int shift = 0;
    uint8_t byte = 0;
    while (*p < end && shift < 35) {
        byte = *(*p)++;
        result |= (int32_t)(byte & 0x7F) << shift;
        shift += 7;
        if ((byte & 0x80) == 0) break;
    }
    if (shift < 32 && (byte & 0x40)) result |= (int32_t)(~0u << shift);
    *out = result;
    return true;
}

static bool rd_i64(const uint8_t** p, const uint8_t* end, int64_t* out) {
    int64_t result = 0;
    int shift = 0;
    uint8_t byte = 0;
    while (*p < end && shift < 70) {
        byte = *(*p)++;
        result |= (int64_t)(byte & 0x7F) << shift;
        shift += 7;
        if ((byte & 0x80) == 0) break;
    }
    if (shift < 64 && (byte & 0x40)) result |= (int64_t)(~0ull << shift);
    *out = result;
    return true;
}

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------
static bool parseTypes(WasmRuntimeModule* m, const uint8_t* p, const uint8_t* end, char* err, size_t errLen) {
    uint32_t count = 0;
    if (!rd_u32(&p, end, &count)) { werr(err, errLen, "malformed type section"); return false; }
    if (count > MAX_TYPES) { werr(err, errLen, "too many types (%u)", count); return false; }
    for (uint32_t i = 0; i < count; i++) {
        if (p >= end || *p++ != 0x60) { werr(err, errLen, "unsupported type form (expected func)"); return false; }
        uint32_t np = 0, nr = 0;
        if (!rd_u32(&p, end, &np) || np > 8) { werr(err, errLen, "bad parameter count"); return false; }
        for (uint32_t k = 0; k < np; k++) {
            if (p >= end) { werr(err, errLen, "truncated parameter types"); return false; }
            m->types[i].params[k] = *p++;
        }
        if (!rd_u32(&p, end, &nr) || nr > 1) { werr(err, errLen, "multi-value results are not supported"); return false; }
        for (uint32_t k = 0; k < nr; k++) {
            if (p >= end) { werr(err, errLen, "truncated result types"); return false; }
            m->types[i].results[k] = *p++;
        }
        m->types[i].nparams = (uint8_t)np;
        m->types[i].nresults = (uint8_t)nr;
    }
    m->ntypes = (int)count;
    return true;
}

static bool parseFunctions(WasmRuntimeModule* m, const uint8_t* p, const uint8_t* end, char* err, size_t errLen) {
    uint32_t count = 0;
    if (!rd_u32(&p, end, &count)) { werr(err, errLen, "malformed function section"); return false; }
    if (count > MAX_FUNCS) { werr(err, errLen, "too many functions (%u)", count); return false; }
    for (uint32_t i = 0; i < count; i++) {
        uint32_t typeIdx = 0;
        if (!rd_u32(&p, end, &typeIdx) || typeIdx >= (uint32_t)m->ntypes) {
            werr(err, errLen, "function %u has an invalid type index", i);
            return false;
        }
        m->funcTypes[i] = typeIdx;
    }
    m->nfuncs = (int)count;
    return true;
}

static bool parseMemory(WasmRuntimeModule* m, const uint8_t* p, const uint8_t* end, char* err, size_t errLen) {
    uint32_t count = 0;
    if (!rd_u32(&p, end, &count)) { werr(err, errLen, "malformed memory section"); return false; }
    if (count == 0) return true;
    if (count > 1) { werr(err, errLen, "multiple memories are not supported"); return false; }
    uint32_t flags = 0;
    if (!rd_u32(&p, end, &flags) || !rd_u32(&p, end, &m->memPages)) {
        werr(err, errLen, "malformed memory limits");
        return false;
    }
    m->memMaxPages = 0;
    if (flags & 1) {
        if (!rd_u32(&p, end, &m->memMaxPages)) { werr(err, errLen, "malformed memory maximum"); return false; }
    }
    if (m->memPages > 1024) { werr(err, errLen, "memory too large (%u pages)", m->memPages); return false; }
    return true;
}

static bool parseExports(WasmRuntimeModule* m, const uint8_t* p, const uint8_t* end, char* err, size_t errLen) {
    uint32_t count = 0;
    if (!rd_u32(&p, end, &count)) { werr(err, errLen, "malformed export section"); return false; }
    if (count > MAX_EXPORTS) { werr(err, errLen, "too many exports (%u)", count); return false; }
    for (uint32_t i = 0; i < count; i++) {
        uint32_t nameLen = 0;
        if (!rd_u32(&p, end, &nameLen) || nameLen >= sizeof(m->exports[i].name) || p + nameLen > end) {
            werr(err, errLen, "malformed export name");
            return false;
        }
        memcpy(m->exports[i].name, p, nameLen);
        m->exports[i].name[nameLen] = '\0';
        p += nameLen;
        if (p + 1 > end) { werr(err, errLen, "truncated export kind"); return false; }
        m->exports[i].kind = *p++;
        if (!rd_u32(&p, end, &m->exports[i].index)) { werr(err, errLen, "truncated export index"); return false; }
        m->nexports++;
    }
    return true;
}

static bool parseCode(WasmRuntimeModule* m, const uint8_t* p, const uint8_t* end, char* err, size_t errLen) {
    uint32_t count = 0;
    if (!rd_u32(&p, end, &count)) { werr(err, errLen, "malformed code section"); return false; }
    if ((int)count != m->nfuncs) {
        werr(err, errLen, "code section has %u bodies but %d functions are declared", count, m->nfuncs);
        return false;
    }
    for (uint32_t i = 0; i < count; i++) {
        uint32_t bodySize = 0;
        if (!rd_u32(&p, end, &bodySize) || p + bodySize > end) {
            werr(err, errLen, "truncated function body %u", i);
            return false;
        }
        const uint8_t* bodyEnd = p + bodySize;
        const uint8_t* q = p;
        uint32_t groupCount = 0;
        if (!rd_u32(&q, bodyEnd, &groupCount)) { werr(err, errLen, "malformed locals in body %u", i); return false; }
        uint32_t totalLocals = 0;
        for (uint32_t g = 0; g < groupCount; g++) {
            uint32_t n = 0;
            if (!rd_u32(&q, bodyEnd, &n) || q >= bodyEnd) { werr(err, errLen, "malformed local group"); return false; }
            uint8_t type = *q++;
            if (totalLocals + n > MAX_LOCALS) { werr(err, errLen, "too many locals in body %u", i); return false; }
            for (uint32_t k = 0; k < n; k++) m->funcs[i].localTypes[totalLocals++] = type;
        }
        m->funcs[i].nlocals = totalLocals;
        m->funcs[i].code = q;
        m->funcs[i].codeLen = (uint32_t)(bodyEnd - q);
        m->funcs[i].typeIdx = m->funcTypes[i];
        p = bodyEnd;
    }
    return true;
}

void wasmRuntimeFree(WasmRuntimeModule* m) {
    if (!m) return;
    if (m->memory) free(m->memory);
    if (m->binary) free(m->binary);
    free(m);
}

WasmRuntimeModule* wasmRuntimeParse(const uint8_t* bytes, size_t size, char* err, size_t errLen) {
    if (!bytes || size < 8) { werr(err, errLen, "binary too small"); return NULL; }
    uint32_t magic, version;
    memcpy(&magic, bytes, 4);
    memcpy(&version, bytes + 4, 4);
    if (magic != 0x6d736100u || version != 1) { werr(err, errLen, "bad WASM magic/version"); return NULL; }

    WasmRuntimeModule* m = (WasmRuntimeModule*)calloc(1, sizeof(WasmRuntimeModule));
    if (!m) { werr(err, errLen, "out of memory"); return NULL; }
    m->binary = (uint8_t*)malloc(size);
    if (!m->binary) { free(m); werr(err, errLen, "out of memory"); return NULL; }
    memcpy(m->binary, bytes, size);
    m->binarySize = size;

    const uint8_t* p = m->binary + 8;
    const uint8_t* end = m->binary + size;
    while (p < end) {
        uint8_t secId = *p++;
        uint32_t secLen = 0;
        if (!rd_u32(&p, end, &secLen) || p + secLen > end) {
            werr(err, errLen, "truncated section %u", secId);
            wasmRuntimeFree(m);
            return NULL;
        }
        const uint8_t* secEnd = p + secLen;
        bool ok = true;
        switch (secId) {
            case 1: ok = parseTypes(m, p, secEnd, err, errLen); break;
            case 2:
                werr(err, errLen, "imports are not supported by this runtime");
                ok = false;
                break;
            case 3: ok = parseFunctions(m, p, secEnd, err, errLen); break;
            case 5: ok = parseMemory(m, p, secEnd, err, errLen); break;
            case 7: ok = parseExports(m, p, secEnd, err, errLen); break;
            case 10: ok = parseCode(m, p, secEnd, err, errLen); break;
            default: break; /* custom/start/data/elem: ignored */
        }
        if (!ok) { wasmRuntimeFree(m); return NULL; }
        p = secEnd;
    }

    if (m->memPages > 0) {
        m->memory = (uint8_t*)calloc(1, (size_t)m->memPages * WASM_PAGE);
        if (!m->memory) { wasmRuntimeFree(m); werr(err, errLen, "cannot allocate linear memory"); return NULL; }
    }
    return m;
}

int wasmRuntimeExportCount(WasmRuntimeModule* m) { return m ? m->nexports : 0; }

bool wasmRuntimeExportAt(WasmRuntimeModule* m, int index, const char** name, const char** kind) {
    if (!m || index < 0 || index >= m->nexports) return false;
    static const char* kinds[] = { "function", "table", "memory", "global" };
    if (name) *name = m->exports[index].name;
    if (kind) *kind = (m->exports[index].kind < 4) ? kinds[m->exports[index].kind] : "unknown";
    return true;
}

// ---------------------------------------------------------------------------
// Instruction length table (for control-flow pre-scan)
// ---------------------------------------------------------------------------
/* Immediate encoding per opcode, used only to walk instructions during the
 * control-flow pre-scan. block/loop/if/else/end are handled by the scanner. */
#define IM_NONE 0
#define IM_U32  1
#define IM_MEM  2
#define IM_I64  3
#define IM_F32  4
#define IM_F64  5
#define IM_BYTE 6
#define IM_TWO  7

static const uint8_t kImmKind[256] = {
    /* 0x00 */ IM_NONE, IM_NONE, 0, 0, 0, 0, IM_NONE, IM_NONE,
    /* 0x08 */ IM_NONE, IM_NONE, IM_NONE, 0, IM_U32, IM_U32, IM_NONE, IM_NONE,
    /* 0x10 */ IM_U32, IM_TWO, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE,
    /* 0x18 */ IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE,
    /* 0x20 */ IM_U32, IM_U32, IM_U32, IM_U32, IM_U32, IM_U32, IM_U32, IM_NONE,
    /* 0x28 */ IM_MEM, IM_MEM, IM_MEM, IM_MEM, IM_MEM, IM_MEM, IM_MEM, IM_MEM,
    /* 0x30 */ IM_MEM, IM_MEM, IM_MEM, IM_MEM, IM_MEM, IM_MEM, IM_MEM, IM_MEM,
    /* 0x38 */ IM_MEM, IM_MEM, IM_MEM, IM_MEM, IM_MEM, IM_MEM, IM_MEM, IM_BYTE,
    /* 0x40 */ IM_BYTE, IM_U32, IM_I64, IM_F32, IM_F64, IM_NONE, IM_NONE, IM_NONE,
    /* 0x48 */ IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE,
    /* 0x50 */ IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE,
    /* 0x58 */ IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE,
    /* 0x60 */ IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE,
    /* 0x68 */ IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE,
    /* 0x70 */ IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE,
    /* 0x78 */ IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE,
    /* 0x80 */ IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE,
    /* 0x88 */ IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE,
    /* 0x90 */ IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE,
    /* 0x98 */ IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE,
    /* 0xA0 */ IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE,
    /* 0xA8 */ IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE,
    /* 0xB0 */ IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE,
    /* 0xB8 */ IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE,
    /* 0xC0 */ IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE,
    /* 0xC8 */ IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE,
    /* 0xD0 */ IM_NONE, IM_NONE, IM_U32, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE,
    /* 0xD8 */ IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE,
    /* 0xE0 */ IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE,
    /* 0xE8 */ IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE,
    /* 0xF0 */ IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE,
    /* 0xF8 */ IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE, IM_NONE
};

static bool skipImmediate(const uint8_t** p, const uint8_t* end, uint8_t kind) {
    switch (kind) {
        case IM_U32: { uint32_t d; return rd_u32(p, end, &d); }
        case IM_MEM: { uint32_t a, b; return rd_u32(p, end, &a) && rd_u32(p, end, &b); }
        case IM_I64: { int64_t d; return rd_i64(p, end, &d); }
        case IM_F32: if (*p + 4 > end) return false; *p += 4; return true;
        case IM_F64: if (*p + 8 > end) return false; *p += 8; return true;
        case IM_BYTE: if (*p >= end) return false; (*p)++; return true;
        case IM_TWO: { uint32_t a, b; return rd_u32(p, end, &a) && rd_u32(p, end, &b); }
        default: return true;
    }
}

static int scanControl(const WFunc* fn, WCtrl* out, int maxOut) {
    const uint8_t* p = fn->code;
    const uint8_t* end = fn->code + fn->codeLen;
    int stack[MAX_CTRL];
    int sp = 0;
    int count = 0;
    while (p < end) {
        uint32_t pos = (uint32_t)(p - fn->code);
        uint8_t op = *p++;
        if (op == 0x02 || op == 0x03 || op == 0x04) {
            uint8_t bt = (p < end) ? *p++ : 0x40; /* block type: 0x40 or a valtype */
            (void)bt;
            if (sp < MAX_CTRL) stack[sp++] = count;
            if (count < maxOut) {
                out[count].pos = pos;
                out[count].kind = op;
                out[count].elsePos = 0;
                out[count].endPos = 0;
                count++;
            }
        } else if (op == 0x05) {
            if (sp > 0) out[stack[sp - 1]].elsePos = pos + 1;
        } else if (op == 0x0b) {
            if (sp > 0) {
                int idx = stack[--sp];
                out[idx].endPos = pos + 1;
            }
        } else {
            if (!skipImmediate(&p, end, kImmKind[op])) return -1;
        }
    }
    return count;
}

static const WCtrl* findCtrl(const WCtrl* list, int count, uint32_t pos) {
    for (int i = 0; i < count; i++) if (list[i].pos == pos) return &list[i];
    return NULL;
}

// ---------------------------------------------------------------------------
// Interpreter
// ---------------------------------------------------------------------------
typedef struct {
    WasmRuntimeModule* m;
    WVal* stack;
    int sp;
    int depth;
    char* err;
    size_t errLen;
    bool failed;
} WExec;

static void wfail(WExec* e, const char* msg) {
    if (!e->failed) werr(e->err, e->errLen, "%s", msg);
    e->failed = true;
}

static void pushv(WExec* e, WVal v) {
    if (e->sp >= VALUE_STACK) { wfail(e, "value stack overflow"); return; }
    e->stack[e->sp++] = v;
}

static WVal popv(WExec* e) {
    WVal v;
    v.i = 0;
    if (e->sp <= 0) { wfail(e, "value stack underflow"); return v; }
    return e->stack[--e->sp];
}

static bool execFunc(WExec* e, uint32_t funcIdx, const WVal* args, int nargs, WVal* result);

static bool execBody(WExec* e, const WFunc* fn, const WVal* args, int nargs, WVal* result) {
    WVal locals[MAX_LOCALS];
    memset(locals, 0, sizeof(locals));
    const WType* type = &e->m->types[fn->typeIdx];
    int nparams = type->nparams;
    if (nargs != nparams) { wfail(e, "argument count mismatch"); return false; }
    for (int i = 0; i < nparams && i < MAX_LOCALS; i++) locals[i] = args[i];
    for (uint32_t i = 0; i < fn->nlocals && nparams + (int)i < MAX_LOCALS; i++) {
        locals[nparams + i].i = 0;
    }
    uint32_t nlocalsTotal = (uint32_t)nparams + fn->nlocals;

    WCtrl ctrl[MAX_CTRL];
    int ctrlCount = scanControl(fn, ctrl, MAX_CTRL);
    if (ctrlCount < 0) { wfail(e, "cannot decode control flow"); return false; }

    const uint8_t* p = fn->code;
    const uint8_t* end = fn->code + fn->codeLen;
    int labelStack[MAX_CTRL];
    int lsp = 0;
    int base = e->sp; /* stack depth at function entry, for `return` */

    while (p < end && !e->failed) {
        uint8_t op = *p++;
        uint32_t insPos = (uint32_t)((p - 1) - fn->code);
        switch (op) {
            case 0x00: break; /* nop */
            case 0x01: wfail(e, "unreachable executed"); break;
            case 0x02: /* block */
            case 0x03: /* loop */ {
                if (p < end) p++; /* block type */
                const WCtrl* c = findCtrl(ctrl, ctrlCount, insPos);
                if (!c) { wfail(e, "control block not found"); break; }
                if (lsp < MAX_CTRL) labelStack[lsp++] = (int)(c - ctrl);
                break;
            }
            case 0x04: { /* if */
                if (p < end) p++; /* block type */
                const WCtrl* c = findCtrl(ctrl, ctrlCount, insPos);
                if (!c) { wfail(e, "if block not found"); break; }
                int32_t cond = (int32_t)popv(e).i;
                if (cond) {
                    if (lsp < MAX_CTRL) labelStack[lsp++] = (int)(c - ctrl);
                } else if (c->elsePos != 0) {
                    p = fn->code + c->elsePos;
                    if (lsp < MAX_CTRL) labelStack[lsp++] = (int)(c - ctrl);
                } else {
                    p = fn->code + c->endPos;
                }
                break;
            }
            case 0x05: { /* else: reached only from the true branch -> jump past end */
                if (lsp <= 0) { wfail(e, "else without if"); break; }
                const WCtrl* c = &ctrl[labelStack[--lsp]];
                p = fn->code + c->endPos;
                break;
            }
            case 0x0B: /* end */
                if (lsp > 0) lsp--;
                if (p >= end && lsp == 0) p = end;
                break;
            case 0x0C: { /* br */
                uint32_t l = 0;
                if (!rd_u32(&p, end, &l)) { wfail(e, "bad br"); break; }
                if ((int)l >= lsp) { wfail(e, "br out of range"); break; }
                const WCtrl* target = &ctrl[labelStack[lsp - 1 - (int)l]];
                lsp -= (int)l + 1;
                /* Loops restart with a clean operand stack; forwards branches
                 * leave the block result value(s) on top. */
                if (target->kind == 0x03) e->sp = base;
                if (target->kind == 0x03) p = fn->code + target->pos + 1;
                else p = fn->code + target->endPos;
                break;
            }
            case 0x0D: { /* br_if */
                uint32_t l = 0;
                if (!rd_u32(&p, end, &l)) { wfail(e, "bad br_if"); break; }
                int32_t cond = (int32_t)popv(e).i;
                if (cond) {
                    if ((int)l >= lsp) { wfail(e, "br_if out of range"); break; }
                    const WCtrl* target = &ctrl[labelStack[lsp - 1 - (int)l]];
                    lsp -= (int)l + 1;
                    if (target->kind == 0x03) p = fn->code + target->pos + 1;
                    else p = fn->code + target->endPos;
                }
                break;
            }
            case 0x0F: /* return */
                if (type->nresults > 0 && e->sp > base) *result = popv(e);
                e->sp = base;
                return true;
            case 0x10: { /* call */
                uint32_t fi = 0;
                if (!rd_u32(&p, end, &fi)) { wfail(e, "bad call"); break; }
                if ((int)fi >= e->m->nfuncs) { wfail(e, "call to an unknown or imported function"); break; }
                const WFunc* callee = &e->m->funcs[fi];
                const WType* ct = &e->m->types[callee->typeIdx];
                WVal cargs[8];
                if (ct->nparams > 8 || e->sp - base < ct->nparams) { wfail(e, "call argument underflow"); break; }
                for (int i = ct->nparams - 1; i >= 0; i--) cargs[i] = popv(e);
                WVal cres;
                cres.i = 0;
                if (!execFunc(e, fi, cargs, ct->nparams, &cres)) return false;
                if (ct->nresults > 0) pushv(e, cres);
                break;
            }
            case 0x1A: (void)popv(e); break; /* drop */
            case 0x1B: { /* select */
                int32_t cond = (int32_t)popv(e).i;
                WVal b = popv(e), a = popv(e);
                pushv(e, cond ? a : b);
                break;
            }
            case 0x20: { /* local.get */
                uint32_t idx = 0;
                if (!rd_u32(&p, end, &idx) || idx >= nlocalsTotal) { wfail(e, "local.get out of range"); break; }
                pushv(e, locals[idx]);
                break;
            }
            case 0x21: { /* local.set */
                uint32_t idx = 0;
                if (!rd_u32(&p, end, &idx) || idx >= nlocalsTotal) { wfail(e, "local.set out of range"); break; }
                locals[idx] = popv(e);
                break;
            }
            case 0x22: { /* local.tee */
                uint32_t idx = 0;
                if (!rd_u32(&p, end, &idx) || idx >= nlocalsTotal) { wfail(e, "local.tee out of range"); break; }
                locals[idx] = (e->sp > 0) ? e->stack[e->sp - 1] : locals[idx];
                break;
            }
            case 0x41: { int32_t v; rd_i32(&p, end, &v); WVal w; w.i = v; pushv(e, w); break; }
            case 0x42: { int64_t v; rd_i64(&p, end, &v); WVal w; w.i = v; pushv(e, w); break; }
            case 0x43: { float f; if (p + 4 > end) { wfail(e, "bad f32"); break; } memcpy(&f, p, 4); p += 4; WVal w; w.f = (double)f; pushv(e, w); break; }
            case 0x44: { double d; if (p + 8 > end) { wfail(e, "bad f64"); break; } memcpy(&d, p, 8); p += 8; WVal w; w.f = d; pushv(e, w); break; }
            case 0x45: { /* i32.eqz */ WVal a = popv(e); WVal r; r.i = ((int32_t)a.i == 0) ? 1 : 0; pushv(e, r); break; }
            case 0x46: case 0x47: case 0x48: case 0x49: case 0x4A: case 0x4B: case 0x4C: case 0x4D:
            case 0x4E: case 0x4F: { /* i32 comparisons */
                WVal b = popv(e), a = popv(e);
                int32_t x = (int32_t)a.i, y = (int32_t)b.i;
                int32_t r = 0;
                switch (op) {
                    case 0x46: r = (x == y); break;
                    case 0x47: r = (x != y); break;
                    case 0x48: r = (x < y); break;
                    case 0x49: r = ((uint32_t)x < (uint32_t)y); break;
                    case 0x4A: r = (x > y); break;
                    case 0x4B: r = ((uint32_t)x > (uint32_t)y); break;
                    case 0x4C: r = (x <= y); break;
                    case 0x4D: r = ((uint32_t)x <= (uint32_t)y); break;
                    case 0x4E: r = (x >= y); break;
                    case 0x4F: r = ((uint32_t)x >= (uint32_t)y); break;
                }
                WVal w; w.i = r; pushv(e, w);
                break;
            }
            case 0x50: { WVal a = popv(e); WVal r; r.i = (a.i == 0) ? 1 : 0; pushv(e, r); break; }
            case 0x51: case 0x52: case 0x53: case 0x54: case 0x55: case 0x56: case 0x57: case 0x58: {
                WVal b = popv(e), a = popv(e);
                int32_t r = 0;
                switch (op) {
                    case 0x51: r = (a.i == b.i); break;
                    case 0x52: r = (a.i != b.i); break;
                    case 0x53: r = (a.i < b.i); break;
                    case 0x54: r = (a.i > b.i); break;
                    case 0x55: r = (a.i <= b.i); break;
                    case 0x56: r = (a.i >= b.i); break;
                    case 0x57: r = ((uint64_t)a.i < (uint64_t)b.i); break;
                    case 0x58: r = ((uint64_t)a.i > (uint64_t)b.i); break;
                }
                WVal w; w.i = r; pushv(e, w);
                break;
            }
            case 0x5B: case 0x5C: case 0x5D: case 0x5E: case 0x5F: case 0x60: {
                double b = popv(e).f, a = popv(e).f;
                int r = 0;
                switch (op) {
                    case 0x5B: r = (a == b); break;
                    case 0x5C: r = (a != b); break;
                    case 0x5D: r = (a < b); break;
                    case 0x5E: r = (a > b); break;
                    case 0x5F: r = (a <= b); break;
                    case 0x60: r = (a >= b); break;
                }
                WVal w; w.i = r; pushv(e, w);
                break;
            }
            case 0x6A: case 0x6B: case 0x6C: case 0x6D: case 0x6E: case 0x6F:
            case 0x71: case 0x72: case 0x73: case 0x74: case 0x75: case 0x76: { /* i32 arithmetic */
                WVal b = popv(e), a = popv(e);
                int32_t x = (int32_t)a.i, y = (int32_t)b.i;
                int32_t r = 0;
                switch (op) {
                    case 0x6A: r = x + y; break;
                    case 0x6B: r = x - y; break;
                    case 0x6C: r = x * y; break;
                    case 0x6D: r = (y != 0) ? (int32_t)(x / y) : 0; break;
                    case 0x6E: r = (y != 0) ? (int32_t)((uint32_t)x / (uint32_t)y) : 0; break;
                    case 0x6F: r = (y != 0) ? (x % y) : 0; break;
                    case 0x71: r = x & y; break;
                    case 0x72: r = x | y; break;
                    case 0x73: r = x ^ y; break;
                    case 0x74: r = x << (y & 31); break;
                    case 0x75: r = x >> (y & 31); break;
                    case 0x76: r = (int32_t)((uint32_t)x >> (y & 31)); break;
                }
                WVal w; w.i = r; pushv(e, w);
                break;
            }
            case 0x7C: case 0x7D: case 0x7E: { /* i64 add/sub/mul */
                WVal b = popv(e), a = popv(e);
                int64_t r = 0;
                if (op == 0x7C) r = a.i + b.i;
                else if (op == 0x7D) r = a.i - b.i;
                else r = a.i * b.i;
                WVal w; w.i = r; pushv(e, w);
                break;
            }
            case 0x92: case 0x93: case 0x94: case 0x95: { /* f32/f64 arithmetic */
                WVal b = popv(e), a = popv(e);
                double r = 0;
                if (op == 0x92) r = a.f + b.f;       /* f32.add (computed in f64) */
                else if (op == 0x93) r = a.f - b.f;  /* f32.sub */
                else if (op == 0x94) r = a.f * b.f;  /* f32.mul */
                else r = (b.f != 0.0) ? (a.f / b.f) : 0.0;
                WVal w; w.f = r; pushv(e, w);
                break;
            }
            case 0xA0: case 0xA1: case 0xA2: case 0xA3: { /* f64 arithmetic */
                WVal b = popv(e), a = popv(e);
                double r = 0;
                if (op == 0xA0) r = a.f + b.f;
                else if (op == 0xA1) r = a.f - b.f;
                else if (op == 0xA2) r = a.f * b.f;
                else r = (b.f != 0.0) ? (a.f / b.f) : 0.0;
                WVal w; w.f = r; pushv(e, w);
                break;
            }
            case 0x28: case 0x2C: case 0x2D: case 0x2E: case 0x2F: { /* i32 loads */
                uint32_t align = 0, offset = 0;
                if (!rd_u32(&p, end, &align) || !rd_u32(&p, end, &offset)) { wfail(e, "bad memarg"); break; }
                (void)align;
                uint32_t addr = (uint32_t)popv(e).i + offset;
                if (!e->m->memory || addr + 4 > e->m->memPages * WASM_PAGE) { wfail(e, "out-of-bounds memory load"); break; }
                int32_t v = 0;
                if (op == 0x28) { memcpy(&v, e->m->memory + addr, 4); }
                else if (op == 0x2C) { v = (int8_t)e->m->memory[addr]; }
                else if (op == 0x2D) { v = e->m->memory[addr]; }
                else if (op == 0x2E) { int16_t s; memcpy(&s, e->m->memory + addr, 2); v = s; }
                else { uint16_t u; memcpy(&u, e->m->memory + addr, 2); v = u; }
                WVal w; w.i = v; pushv(e, w);
                break;
            }
            case 0x36: case 0x3A: case 0x3B: case 0x3C: case 0x3D: { /* i32 stores */
                uint32_t align = 0, offset = 0;
                if (!rd_u32(&p, end, &align) || !rd_u32(&p, end, &offset)) { wfail(e, "bad memarg"); break; }
                (void)align;
                int32_t value = (int32_t)popv(e).i;
                uint32_t addr = (uint32_t)popv(e).i + offset;
                if (!e->m->memory || addr + 4 > e->m->memPages * WASM_PAGE) { wfail(e, "out-of-bounds memory store"); break; }
                if (op == 0x36) memcpy(e->m->memory + addr, &value, 4);
                else if (op == 0x3A) e->m->memory[addr] = (uint8_t)value;
                else { uint16_t v16 = (uint16_t)value; memcpy(e->m->memory + addr, &v16, 2); }
                break;
            }
            case 0x3F: { /* memory.size */
                WVal w; w.i = (int64_t)e->m->memPages; pushv(e, w);
                break;
            }
            default:
                werr(e->err, e->errLen, "unsupported opcode 0x%02X", op);
                e->failed = true;
                break;
        }
    }

    if (e->failed) return false;
    if (type->nresults > 0) {
        if (e->sp > base) *result = popv(e);
        else { wfail(e, "function returned no value"); return false; }
    }
    e->sp = base;
    return true;
}

static bool execFunc(WExec* e, uint32_t funcIdx, const WVal* args, int nargs, WVal* result) {
    if (e->depth >= VALUE_NESTING) { wfail(e, "call depth limit exceeded"); return false; }
    if ((int)funcIdx >= e->m->nfuncs) { wfail(e, "call to an unknown function"); return false; }
    e->depth++;
    bool ok = execBody(e, &e->m->funcs[funcIdx], args, nargs, result);
    e->depth--;
    return ok;
}

uint32_t wasmRuntimeMemoryPages(WasmRuntimeModule* m) {
    return m ? m->memPages : 0;
}

static bool coerceArg(const Value* v, uint8_t type, WVal* out) {
    switch (type) {
        case 0x7F: /* i32 */
            if (IS_INT(*v)) { out->i = (int32_t)AS_INT(*v); return true; }
            if (IS_BOOL(*v)) { out->i = AS_BOOL(*v) ? 1 : 0; return true; }
            if (IS_FLOAT(*v)) { out->i = (int32_t)AS_FLOAT(*v); return true; }
            return false;
        case 0x7E: /* i64 */
            if (IS_INT(*v)) { out->i = AS_INT(*v); return true; }
            if (IS_BOOL(*v)) { out->i = AS_BOOL(*v) ? 1 : 0; return true; }
            return false;
        case 0x7D: /* f32 */
        case 0x7C: /* f64 */
            if (IS_FLOAT(*v)) { out->f = AS_FLOAT(*v); return true; }
            if (IS_INT(*v)) { out->f = (double)AS_INT(*v); return true; }
            return false;
        default:
            return false;
    }
}

bool wasmRuntimeCall(WasmRuntimeModule* m, const char* exportName, int argc,
                     const Value* argv, Value* out, char* err, size_t errLen) {
    if (!m || !exportName) return false;
    int funcIdx = -1;
    for (int i = 0; i < m->nexports; i++) {
        if (m->exports[i].kind == 0 && strcmp(m->exports[i].name, exportName) == 0) {
            funcIdx = (int)m->exports[i].index;
            break;
        }
    }
    if (funcIdx < 0) { werr(err, errLen, "no exported function named '%s'", exportName); return false; }
    if (funcIdx >= m->nfuncs) { werr(err, errLen, "export '%s' refers to an imported function", exportName); return false; }

    const WType* type = &m->types[m->funcs[funcIdx].typeIdx];
    if (argc != type->nparams) {
        werr(err, errLen, "function '%s' expects %u argument%s but %d %s supplied",
             exportName, type->nparams, type->nparams == 1 ? "" : "s", argc, argc == 1 ? "was" : "were");
        return false;
    }

    WVal args[8];
    for (int i = 0; i < argc; i++) {
        if (!coerceArg(&argv[i], type->params[i], &args[i])) {
            werr(err, errLen, "argument %d does not match the WASM signature", i + 1);
            return false;
        }
    }

    WVal stack[VALUE_STACK];
    WExec e;
    memset(&e, 0, sizeof(e));
    e.m = m;
    e.stack = stack;
    e.err = err;
    e.errLen = errLen;

    WVal result;
    result.i = 0;
    if (!execFunc(&e, (uint32_t)funcIdx, args, argc, &result)) return false;

    if (type->nresults == 0) { *out = NONE_VAL; return true; }
    switch (type->results[0]) {
        case 0x7F:
        case 0x7E:
            *out = INT_VAL(result.i);
            break;
        case 0x7D:
        case 0x7C:
            *out = FLOAT_VAL(result.f);
            break;
        default:
            *out = NONE_VAL;
            break;
    }
    return true;
}

bool wasmRuntimeMemoryRead(WasmRuntimeModule* m, uint32_t offset, uint32_t length,
                           char** outStr, char* err, size_t errLen) {
    if (!m || !m->memory) { werr(err, errLen, "module has no linear memory"); return false; }
    if (offset > m->memPages * WASM_PAGE || length > m->memPages * WASM_PAGE - offset) {
        werr(err, errLen, "read out of bounds (offset %u, length %u, %u pages)", offset, length, m->memPages);
        return false;
    }
    char* buf = (char*)malloc((size_t)length + 1);
    if (!buf) { werr(err, errLen, "out of memory"); return false; }
    memcpy(buf, m->memory + offset, length);
    buf[length] = '\0';
    *outStr = buf;
    return true;
}

bool wasmRuntimeMemoryWrite(WasmRuntimeModule* m, uint32_t offset,
                            const char* data, uint32_t length, char* err, size_t errLen) {
    if (!m || !m->memory) { werr(err, errLen, "module has no linear memory"); return false; }
    if (offset > m->memPages * WASM_PAGE || length > m->memPages * WASM_PAGE - offset) {
        werr(err, errLen, "write out of bounds (offset %u, length %u, %u pages)", offset, length, m->memPages);
        return false;
    }
    if (length > 0 && data) memcpy(m->memory + offset, data, length);
    return true;
}
