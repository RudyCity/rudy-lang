/*
 * Rudy model-CLI embedded-safety leak driver (deterministic LSan probe).
 *
 * Sibling of fuzz/leak_driver.c / fuzz/leak_driver_rmdl.c covering the
 * generation CLI entries (rmdlRunTextGenerationCli*). Those entries used
 * to boot a VM unconditionally; under 'rudy model run' main.c already
 * owns a live VM, so the boot tore the caller's heap down mid-run (the
 * gcWriteBarrierSlow use-after-free) and vocab strings parsed in that
 * window outlived their owners (the measured 8.8KB LSan orphan, kept in
 * fuzz/lsan.supp until this design landed). The entries now adopt a live
 * VM and only boot + free their own when none exists (symmetric
 * ownership, the doctor-scan pattern).
 *
 * Modes (one process per invocation; LeakSanitizer attributes at exit):
 *   bare - no initVM() anywhere: the entry boots AND frees its own VM
 *          (embedding-host shape; also the strictest ownership check)
 *   live - initVM() first, the entry adopts it, freeVM() after (the
 *          main.c 'rudy model run' shape)
 *   mid  - initVM() + interpret() a script that leaves a live heap,
 *          the entry adopts mid-interpretation (REPL/dev-server shape)
 *   spec - bare speculative entry (boot + free ownership, two loads)
 *   all  - every shape above in one process; cross-shape interference
 *          shows up as leaks or ASan faults
 *
 * Fixture: RUDY_CLI_MODEL, else test_react_model.rmdl, resolved under
 * RUDY_ROOT (repo root by default). The richer rmdl corpus is untracked,
 * so a missing fixture skips loudly with exit 0 instead of failing every
 * fixture-less host.
 *
 * Build (reuses the .o files from ./fuzz/build_leak.sh):
 *   ./fuzz/build_leak_cli.sh
 * Run:
 *   ASAN_OPTIONS=detect_leaks=1 fuzz/build/leak_driver_cli all
 *
 * Exit status: LeakSanitizer's (non-zero on any leak) - CI-gateable,
 * same contract as leak_driver.
 */
#include "rudy/common.h"
#include "rudy/runtime/vm.h"
#include "rudy/core/object.h"
#include "rudy/ai/ai_generation.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fixturePath(char* out, size_t cap) {
    const char* root = getenv("RUDY_ROOT");
    if (root == NULL) root = ".";
    const char* name = getenv("RUDY_CLI_MODEL");
    if (name == NULL) name = "test_react_model.rmdl";
    snprintf(out, cap, "%s/%s", root, name);
}

static bool fixtureMissing(const char* path) {
    FILE* f = fopen(path, "rb");
    if (f == NULL) return true;
    fclose(f);
    return false;
}

/* Bare-host shape: no initVM() call of our own - the entry must boot its
 * own VM and free it before returning. Any leak here is an ownership bug
 * in the entry itself. */
static void runBare(void) {
    char path[1024];
    fixturePath(path, sizeof(path));
    int rc = rmdlRunTextGenerationCliEx(path, "hello rudy", 4, 0.7, NULL, false);
    printf("[cli-driver] bare rc=%d\n", rc);
}

/* main.c shape: the process owns a live VM; the entry must adopt it and
 * leave it usable (no mid-run teardown, no dangling static caches). */
static void runLive(void) {
    char path[1024];
    fixturePath(path, sizeof(path));
    initVM();
    int rc = rmdlRunTextGenerationCliMmap(path, "hello rudy", 4, 0.7, NULL, false, 0, false);
    printf("[cli-driver] live rc=%d\n", rc);
    freeVM();
}

/* REPL/dev-server shape: a real script ran first, so the heap holds user
 * objects and the write barrier is live when the entry is reached. */
static void runMid(void) {
    char path[1024];
    fixturePath(path, sizeof(path));
    initVM();
    interpret("s = 'live heap marker'\na = [1, 2, 3]\n");
    int rc = rmdlRunTextGenerationCliEx(path, "hello rudy", 4, 0.7, NULL, false);
    printf("[cli-driver] mid rc=%d\n", rc);
    freeVM();
}

/* Load-failure shape (bare): the entry boots its own VM, the model fails
 * to load, and the error return must still tear that VM down - the
 * ownership contract has to hold on the error path too. */
static void runBad(void) {
    char path[1024];
    fixturePath(path, sizeof(path));
    strncat(path, ".does-not-exist", sizeof(path) - strlen(path) - 1);
    int rc = rmdlRunTextGenerationCliEx(path, "hello rudy", 4, 0.7, NULL, false);
    printf("[cli-driver] bad rc=%d (expect 1)\n", rc);
}

/* Bare speculative shape: same ownership contract, two model loads in
 * one entry call (target + draft). */
static void runSpec(void) {
    char target[1024];
    char draft[1024];
    fixturePath(target, sizeof(target));
    fixturePath(draft, sizeof(draft));
    int rc = rmdlRunTextGenerationCliSpeculative(target, draft, "hello rudy", 4, 0.7, NULL, false);
    printf("[cli-driver] spec rc=%d\n", rc);
}

int main(int argc, char** argv) {
    const char* mode = (argc > 1) ? argv[1] : "all";
    char path[1024];
    fixturePath(path, sizeof(path));
    if (fixtureMissing(path)) {
        printf("[cli-driver] SKIP: fixture '%s' missing (set RUDY_ROOT / RUDY_CLI_MODEL) - nothing measured\n", path);
        return 0;
    }
    if (strcmp(mode, "bare") == 0) runBare();
    else if (strcmp(mode, "live") == 0) runLive();
    else if (strcmp(mode, "mid") == 0) runMid();
    else if (strcmp(mode, "spec") == 0) runSpec();
    else if (strcmp(mode, "bad") == 0) runBad();
    else if (strcmp(mode, "all") == 0) { runBare(); runLive(); runMid(); runSpec(); runBad(); }
    else {
        fprintf(stderr, "[cli-driver] unknown mode '%s' (bare|live|mid|spec|bad|all)\n", mode);
        return 2;
    }
    printf("[cli-driver] mode %s done\n", mode);
    return 0;
}
