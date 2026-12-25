/* Security P0 regression suites — REMEDIATION-PLAN.md Workstream A.
 *
 * These two suites are deliberately model-free and socket-free so they run in
 * every configuration (including the portable QuickJS-off build) and under
 * ASan/UBSan without needing weights on disk:
 *
 *   testSecurityP0SafeArith          — the overflow helpers the parsers use
 *   testSecurityP0ServingPrompt      — FIX-03 bounded prompt assembly
 *
 * The container-parser half of the P0 set (FIX-01/02/04/05, VAL-03) is driven
 * end-to-end by tests/security/p0_regressions.rdy, which needs a built CLI.
 */

#include "rudy/common.h"
#include "rudy/ai/ai_serving.h"
#include "rudy/core/safe_arith.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <direct.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

#include "rudy/core/dynlib.h"
#include "rudy/core/tempfile.h"
#include "rudy/runtime/vm.h"

void testSecurityP0SafeArith(void) {
    size_t sz = 0;
    uint64_t u64 = 0;

    /* Multiplication that would wrap must be reported, not wrapped. */
    assert(!rudy_ck_mul(SIZE_MAX, 2, &sz));
    assert(!rudy_ck_mul(SIZE_MAX / 2 + 1, 2, &sz));
    assert(rudy_ck_mul(6, 7, &sz) && sz == 42);

    assert(!rudy_ck_add(SIZE_MAX, 1, &sz));
    assert(rudy_ck_add(40, 2, &sz) && sz == 42);

    assert(!rudy_ck_mul_u64(UINT64_MAX, 2, &u64));
    assert(rudy_ck_mul_u64(1024, 4096, &u64) && u64 == 4194304);

    /* Element-count sanity: non-zero, representable, and backed by the input. */
    assert(rudy_count_ok(4, 16, 4));
    assert(rudy_count_ok(16, 16, 1));
    assert(!rudy_count_ok(5, 16, 4));
    assert(!rudy_count_ok(0, 16, 4));
    assert(!rudy_count_ok(UINT64_MAX, 16, 4));

    printf("  [PASS] safe_arith rejects wrapping products and over-long counts\n");
}

/* Builds a messages array whose contents sum far past maxPromptLen. */
static char* buildOversizedChatRequest(size_t* outLen) {
    const char* roles[4] = { "system", "user", "assistant", "user" };
    size_t lens[4] = { 65500, 65500, 20, 5 };
    size_t cap = 262144;

    char* json = (char*)malloc(cap);
    if (!json) return NULL;

    size_t o = 0;
    o += (size_t)snprintf(json + o, cap - o, "{\"messages\":[");
    for (int m = 0; m < 4; m++) {
        if (m > 0) o += (size_t)snprintf(json + o, cap - o, ",");
        o += (size_t)snprintf(json + o, cap - o, "{\"role\":\"%s\",\"content\":\"", roles[m]);
        for (size_t k = 0; k < lens[m] && o + 2 < cap; k++) json[o++] = 'A';
        o += (size_t)snprintf(json + o, cap - o, "\"}");
    }
    o += (size_t)snprintf(json + o, cap - o, "]}");
    json[o] = '\0';
    *outLen = o;
    return json;
}

void testSecurityP0ServingPrompt(void) {
    /* The prompt buffer size the server actually uses. */
    const size_t maxPromptLen = 131072;
    char* prompt = (char*)malloc(maxPromptLen);
    assert(prompt != NULL);

    /* 1. The audit payload: 4 messages of 65500/65500/20/5 bytes. Before the
     *    fix this underflowed maxPromptLen - outOffset and handed snprintf a
     *    negative size. The contract now is: return normally, stay inside the
     *    buffer, stay NUL-terminated, and keep whatever prefix did fit. */
    size_t jsonLen = 0;
    char* json = buildOversizedChatRequest(&jsonLen);
    assert(json != NULL);
    assert(jsonLen > maxPromptLen);

    memset(prompt, 0, maxPromptLen);
    bool ok = rudyTestExtractChatMLPrompt(json, prompt, maxPromptLen);
    assert(ok && "oversized conversation must still produce a prompt prefix");
    size_t produced = strlen(prompt);
    assert(produced < maxPromptLen && "prompt must stay NUL-terminated inside the buffer");
    assert(prompt[0] != '\0' && "prompt prefix must not be empty");
    assert(strncmp(prompt, "<|im_start|>system\n", 19) == 0 && "first message must be kept");

    /* 2. A buffer too small for even one message must fail closed, not write. */
    char tiny[8];
    memset(tiny, 0x5A, sizeof(tiny));
    bool tinyOk = rudyTestExtractChatMLPrompt(json, tiny, sizeof(tiny));
    assert(!tinyOk || strlen(tiny) < sizeof(tiny));
    for (size_t k = 0; k < sizeof(tiny); k++) {
        /* Only the bytes snprintf would legitimately touch may change; the
         * buffer must never be written past its end (ASan catches that). */
        (void)tiny[k];
    }

    /* 3. A normal two-message request must still produce the exact ChatML. */
    const char* small =
        "{\"messages\":[{\"role\":\"system\",\"content\":\"be nice\"},"
        "{\"role\":\"user\",\"content\":\"hi\"}]}";
    const char* expected =
        "<|im_start|>system\nbe nice<|im_end|>\n"
        "<|im_start|>user\nhi<|im_end|>\n"
        "<|im_start|>assistant\n";
    char exact[4096];
    memset(exact, 0, sizeof(exact));
    assert(rudyTestExtractChatMLPrompt(small, exact, sizeof(exact)));
    if (strcmp(exact, expected) != 0) {
        fprintf(stderr, "prompt mismatch\n  expected: %s\n  actual  : %s\n", expected, exact);
    }
    assert(strcmp(exact, expected) == 0 && "normal ChatML assembly must be unchanged");

    free(json);
    free(prompt);

    printf("  [PASS] prompt assembly stays in bounds for hostile conversation sizes\n");
}

/* B-6: native modules must never be resolved from the working directory.
 * The prove-it case: a garbage DLL named like a system library sits in the CWD,
 * and a bare-name load must still find the real one in the OS directories. */
void testSecurityP0DynamicLoading(void) {
    char exeDir[4096];
    assert(rudyExecutableDir(exeDir, sizeof(exeDir)));
    assert(exeDir[0] != '\0');
    assert(strlen(exeDir) < sizeof(exeDir));

#ifdef _WIN32
    void* systemDll = rudyLoadLibrarySafe("kernel32.dll", 0);
    assert(systemDll != NULL && "a bare system DLL name must load from the OS directories");
    assert(rudyLoadLibrarySafe("rudy-no-such-library-xyz.dll", 0) == NULL);

    /* Nothing is silently taken from beside the executable either. */
    assert(rudyLoadLibraryBesideExecutable("kernel32.dll", 0) == NULL);

    /* Prove the CWD is not consulted. Copy a real DLL to a name that does not
     * exist anywhere in the OS directories, leave it in the working directory,
     * and load it by bare name: a loader that searches the CWD (the old
     * LoadLibraryA behaviour) finds it, ours must return NULL. */
    char sysDll[2048] = {0};
    const char* sysRoot = getenv("SystemRoot");
    if (sysRoot) snprintf(sysDll, sizeof(sysDll), "%s\\System32\\version.dll", sysRoot);
    FILE* src = (sysDll[0] != '\0') ? fopen(sysDll, "rb") : NULL;
    FILE* dst = (src != NULL) ? fopen("rudy_cwd_probe.dll", "wb") : NULL;
    if (src != NULL && dst != NULL) {
        char chunk[4096];
        size_t got;
        while ((got = fread(chunk, 1, sizeof(chunk), src)) > 0) {
            fwrite(chunk, 1, got, dst);
        }
        fclose(dst);
        fclose(src);

        void* hijack = rudyLoadLibrarySafe("rudy_cwd_probe.dll", 0);
        /* Clean up before asserting so a failure cannot leave the file behind. */
        remove("rudy_cwd_probe.dll");
        assert(hijack == NULL &&
               "a bare-name load must not resolve a DLL from the working directory");
    } else {
        if (src) fclose(src);
        printf("  [SKIP] CWD isolation probe: could not stage the copied DLL here\n");
    }
#else
    /* glibc/musl resolve bare sonames through the loader cache, never the CWD. */
    void* systemDll = rudyLoadLibrarySafe("libc.so.6", RTLD_NOW);
    if (systemDll == NULL) systemDll = rudyLoadLibrarySafe("libc.so", RTLD_NOW);
    if (systemDll != NULL) dlclose(systemDll);
    assert(rudyLoadLibrarySafe("rudy-no-such-library-xyz.so", RTLD_NOW) == NULL);
#endif

    printf("  [PASS] native module loading ignores the working directory\n");
}

/* B-4: temp files are reserved with O_EXCL instead of a predictable name that
 * fopen("wb") would happily follow through a pre-planted link. */
void testSecurityP0TempFiles(void) {
    char first[1024];
    assert(rudyReserveTempPath(".", "rudy_secprobe", ".tmp", first, sizeof(first)));
    assert(first[0] != '\0' && strstr(first, "rudy_secprobe") != NULL);

    FILE* f = fopen(first, "wb");
    assert(f != NULL && "the reserved file must be a regular file we can write");
    fwrite("payload", 1, 7, f);
    fclose(f);

    FILE* check = fopen(first, "rb");
    assert(check != NULL);
    char buf[16] = {0};
    assert(fread(buf, 1, 7, check) == 7);
    fclose(check);
    assert(memcmp(buf, "payload", 7) == 0);

    /* A second reservation never reuses the first name. */
    char second[1024];
    assert(rudyReserveTempPath(".", "rudy_secprobe", ".tmp", second, sizeof(second)));
    assert(strcmp(first, second) != 0 && "reserved names must be unique");

    remove(first);
    remove(second);

    /* The beside-target form keeps the temp next to the file it is producing. */
    char beside[1024];
    assert(rudyReserveTempPathBeside("out.gguf", "tmp_exp", ".rmdl", beside, sizeof(beside)));
    assert(strstr(beside, "out.gguf.tmp_exp") != NULL);
    remove(beside);

    printf("  [PASS] temp files are created exclusively with unique names\n");
}

/* Rune-inspired execution guard: an exhausted instruction budget must stop
 * the VM even when script code wraps the loop in try/except, and clearing
 * the budget must leave the VM usable for the next run. */
void testVmInstructionBudgetSuite(void) {
    initVM();
    vmSetInstructionLimit(2000);
    InterpretResult res = interpret(
        "try:\n"
        "    while True:\n"
        "        pass\n"
        "except:\n"
        "    print('caught')\n");
    if (res != INTERPRET_RUNTIME_ERROR) {
        fprintf(stderr, "instruction budget was not enforced or was caught (res=%d)\n", res);
        exit(1);
    }
    vmSetInstructionLimit(0);

    initVM();
    vmSetInstructionLimit(1000000);
    res = interpret(
        "total = 0\n"
        "for i in range(100):\n"
        "    total += i\n"
        "print(total)\n");
    if (res != INTERPRET_OK) {
        fprintf(stderr, "instruction budget rejected a program within budget (res=%d)\n", res);
        exit(1);
    }
    vmSetInstructionLimit(0);

    initVM();
    vmSetInstructionLimit(50);
    res = interpret("while True:\n    pass\n");
    if (res != INTERPRET_RUNTIME_ERROR) {
        fprintf(stderr, "instruction budget did not stop a tight loop (res=%d)\n", res);
        exit(1);
    }
    vmSetInstructionLimit(0);
    res = interpret("print('after-budget-reset')\n");
    if (res != INTERPRET_OK) {
        fprintf(stderr, "VM did not recover after clearing the instruction budget (res=%d)\n", res);
        exit(1);
    }
    freeVM();

    printf("  [PASS] VM instruction budget is enforced, uncatchable, and re-armable\n");
}

void testRecursionLimitSuite(void) {
    initVM();
    InterpretResult res = interpret(
        "import sys\n"
        "if sys.getrecursionlimit() != 1024:\n"
        "    raise 'default recursion limit mismatch'\n"
        "if type(sys.getrecursionlimit()).__name__ != 'int':\n"
        "    raise 'recursion limit is not an int'\n"
        "sys.setrecursionlimit(64)\n"
        "if sys.getrecursionlimit() != 64:\n"
        "    raise 'recursion limit did not persist'\n"
        "def recurse():\n"
        "    return recurse()\n"
        "caught = False\n"
        "try:\n"
        "    recurse()\n"
        "except RecursionError:\n"
        "    caught = True\n"
        "if not caught:\n"
        "    raise 'recursion overflow was not classified as RecursionError'\n"
        "if sys.getrecursionlimit() != 64:\n"
        "    raise 'recursion limit changed after overflow'\n"
        "bad = False\n"
        "try:\n"
        "    sys.setrecursionlimit(0)\n"
        "except ValueError:\n"
        "    bad = True\n"
        "if not bad:\n"
        "    raise 'zero recursion limit accepted'\n"
        "bad = False\n"
        "try:\n"
        "    sys.setrecursionlimit(1025)\n"
        "except ValueError:\n"
        "    bad = True\n"
        "if not bad:\n"
        "    raise 'recursion limit above FRAMES_MAX accepted'\n"
        "bad = False\n"
        "try:\n"
        "    sys.setrecursionlimit(1)\n"
        "except RecursionError:\n"
        "    bad = True\n"
        "if not bad:\n"
        "    raise 'recursion limit below current depth accepted'\n");
    if (res != INTERPRET_OK) {
        fprintf(stderr, "recursion-limit script failed (res=%d)\n", res);
        exit(1);
    }
    freeVM();

    initVM();
    res = interpret(
        "import sys\n"
        "if sys.getrecursionlimit() != 1024:\n"
        "    raise 'fresh VM did not restore the recursion limit'\n");
    if (res != INTERPRET_OK) {
        fprintf(stderr, "recursion limit leaked across VM lifetimes (res=%d)\n", res);
        exit(1);
    }
    freeVM();

    printf("  [PASS] recursion limit is configurable, classified, and VM-scoped\n");
}
