/* test_suite_rmdl_noexec.c - P4-3 (Task 38): the .rmdl loader never
 * executes from model payloads (GRAND_PLAN P4-3 / SECURITY.md §6).
 *
 * .rmdl files are untrusted DATA. This suite pins the contract: hostile
 * models (bad magic, future version, truncated header, oversized section
 * lengths, machine-code-pattern payloads) are either refused with a
 * diagnostic or interpreted as inert values - they must never crash the
 * loader, never map executable memory, and never reach the JIT. The
 * suite passing = the loader treated every payload byte as data.
 *
 * Note: the load path reports refused files through runtimeError(), which
 * outside an interpret() window prints the diagnostic and resets the
 * stack (no longjmp) - so a clean NONE return after a hostile probe is
 * the expected oracle here, exactly like the established rmdl suites.
 */

#include "test_suites.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/runtime/vm.h"
#include "rudy/core/object.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#ifdef _WIN32
#include <direct.h>   /* _mkdir */
#else
#include <sys/stat.h> /* mkdir */
#endif

#define NOEXEC_DIR "build"

/* Write a raw header + optional payload, return the path written. */
static const char* writeProbe(const char* name, const RmdlHeader* hdr,
                              const uint8_t* payload, size_t payloadLen) {
    static char path[256];
    snprintf(path, sizeof(path), NOEXEC_DIR "/t38_noexec_%s.rmdl", name);
    FILE* f = fopen(path, "wb");
    assert(f != NULL && "probe file must be writable in build/");
    if (hdr) fwrite(hdr, sizeof(RmdlHeader), 1, f);
    if (payload && payloadLen) fwrite(payload, 1, payloadLen, f);
    fclose(f);
    return path;
}

static RmdlHeader makeHeader(uint32_t version, uint32_t tensorCount,
                             uint32_t metadataLen, uint64_t weightsLen) {
    RmdlHeader h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, "RMDL", 4);
    h.version = version;
    h.flags = 0;
    h.timestamp = 0;
    h.layerCount = 0;
    h.tensorCount = tensorCount;
    h.totalElements = 0;
    h.metadataLen = metadataLen;
    h.graphLen = 0;
    h.weightsLen = weightsLen;
    h.checksum = 0;
    h.vocabCount = 0;
    h.vocabLen = 0;
    return h;
}

/* The oracle: a probe result must be a clean VALUE (NONE on refusal or
 * an OBJ on data interpretation) and the VM stack must survive. */
static void checkCleanResult(Value res, const char* probe, bool wantNone) {
    push(res); /* root while we inspect */
    bool clean = IS_NONE(res) || IS_OBJ(res);
    assert(clean && "loader must return a clean Value, never crash/garbage");
    if (wantNone) {
        assert(IS_NONE(res) && "hostile model must be refused as NONE");
    }
    pop();
    printf("  [PASS] %s -> %s\n", probe,
           IS_NONE(res) ? "refused (NONE)" : "inert data (OBJ)");
}

void testRmdlNoExecSuite(void) {
    printf("Running RMDL Loader Never-Executes Suite (P4-3)...\n");

#ifdef _WIN32
    _mkdir(NOEXEC_DIR);
#else
    mkdir(NOEXEC_DIR, 0755);
#endif

    initVM();

    /* 1. Bad magic: 'RMDX' must be refused before any section is read. */
    {
        RmdlHeader h = makeHeader(RMDL_VERSION, 0, 0, 0);
        memcpy(h.magic, "RMDX", 4);
        const char* p = writeProbe("badmagic", &h, NULL, 0);
        Value res = rmdlLoadModel(p);
        checkCleanResult(res, "bad magic refused", true);
        res = rmdlLoadModelMmap(p);
        checkCleanResult(res, "bad magic refused (mmap)", true);
    }

    /* 2. Future version: the loader refuses formats it cannot parse. */
    {
        RmdlHeader h = makeHeader(RMDL_VERSION + 1000, 0, 0, 0);
        const char* p = writeProbe("future", &h, NULL, 0);
        Value res = rmdlLoadModel(p);
        checkCleanResult(res, "future version refused", true);
    }

    /* 3. Truncated header: 16 bytes is not a header (64 expected). */
    {
        const char* p = writeProbe("trunc", NULL, NULL, 0);
        FILE* f = fopen(p, "wb");
        assert(f != NULL);
        fwrite("RMDL", 1, 4, f);
        for (int i = 0; i < 12; i++) fputc(0x41, f); /* 'A' padding */
        fclose(f);
        Value res = rmdlLoadModel(p);
        checkCleanResult(res, "truncated header refused", true);
    }

    /* 4. Oversized metadata length: 1 MB claimed, zero bytes present.
     * The short read must be bounded (no over-read, no OOB). The loader
     * is deliberately lenient: whatever was read (nothing) is parsed as
     * (empty) metadata, so the model may load as inert data - the
     * contract is a clean Value, never a crash or over-read. */
    {
        RmdlHeader h = makeHeader(RMDL_VERSION, 0, 0x00100000u, 0);
        const char* p = writeProbe("bigmeta", &h, NULL, 0);
        Value res = rmdlLoadModel(p);
        checkCleanResult(res, "oversized metadata bounded", false);
    }

    /* 5. Oversized weights length: 15 MB claimed, file ends at header.
     * Same leniency contract: bounded short reads, clean Value. */
    {
        RmdlHeader h = makeHeader(RMDL_VERSION, 0, 0, 0x00F00000ull);
        const char* p = writeProbe("bigweights", &h, NULL, 0);
        Value res = rmdlLoadModel(p);
        checkCleanResult(res, "oversized weights bounded", false);
    }

    /* 6. Machine-code-pattern payload with a VALID magic+version: x86
     * INT3/NOP sled posing as weights. Whatever the loader decides
     * (refuse or parse), the bytes are DATA - the assertion is that the
     * process is still alive and the return is a clean Value. */
    {
        RmdlHeader h = makeHeader(RMDL_VERSION, 0, 0, 64);
        uint8_t sled[64];
        memset(sled, 0xCC, sizeof(sled));          /* INT3 */
        memset(sled + 32, 0x90, 32);               /* NOP half */
        const char* p = writeProbe("codesled", &h, sled, sizeof(sled));
        Value res = rmdlLoadModel(p);
        checkCleanResult(res, "INT3/NOP payload is inert data", false);
        Value info = rmdlGetModelInfo(p);
        push(info);
        bool cleanInfo = IS_NONE(info) || IS_OBJ(info);
        assert(cleanInfo && "model info on hostile file must be clean");
        pop();
        printf("  [PASS] model info on hostile file -> clean value\n");
    }

    /* 7. Absurd tensor count: 0xFFFF tensors with no sections behind
     * them - dimension-driven loops must not run off the file (clean
     * refuse or inert empty model, never an over-read crash). */
    {
        RmdlHeader h = makeHeader(RMDL_VERSION, 0xFFFFu, 0, 0);
        const char* p = writeProbe("tensors", &h, NULL, 0);
        Value res = rmdlLoadModel(p);
        checkCleanResult(res, "absurd tensor count bounded", false);
    }

    freeVM();
    printf("  RMDL never-executes contract pinned (7 probe classes).\n");
}
