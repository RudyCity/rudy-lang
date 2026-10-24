/*
 * Rudy rmdl model-loader leak driver (deterministic LSan probe).
 *
 * Standalone sibling of fuzz/leak_driver.c for the model-loader
 * teardown class documented in ci.yml's ASan-suite note: raw
 * allocations (mmap handles, transformer state, KV caches) that
 * live outside the GC object system and are dropped when a suite's
 * VM lifetime ends (~2.4GB across the full suite). Runs
 * initVM() -> rmdlLoadModel() (mmap-only, or with an eager
 * transformer context exactly like torch.load_model) -> freeVM()
 * over the fixed repo test-model corpus, one model per VM
 * lifetime, so LeakSanitizer attributes every leak to a
 * deterministic allocation stack.
 *
 * Build (reuses the .o files from ./fuzz/build_leak.sh):
 *   ./fuzz/build_leak_rmdl.sh
 * Run (from the repo root, or with RUDY_ROOT=/path/to/repo):
 *   ASAN_OPTIONS=detect_leaks=1 fuzz/build/leak_driver_rmdl all
 *   ASAN_OPTIONS=detect_leaks=1 fuzz/build/leak_driver_rmdl all-mmap
 *   ASAN_OPTIONS=detect_leaks=1 fuzz/build/leak_driver_rmdl all-ctx
 *   ASAN_OPTIONS=detect_leaks=1 fuzz/build/leak_driver_rmdl <model-index>
 *
 * Exit status: LeakSanitizer's (non-zero on any leak) - CI-gateable,
 * same contract as leak_driver.
 */
#include "rudy/common.h"
#include "rudy/runtime/vm.h"
#include "rudy/core/object.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_rmdl_engine.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char* MODELS[] = {
    "test_bitnet_ternary.rmdl",
    "test_gated_int4.rmdl",
    "test_lin_bit1.rmdl",
    "test_model_prod_int4.rmdl",
    "test_cross_int8.rmdl",
    "test_hyb_fp32.rmdl",
    "test_react_model.rmdl",
};
#define NMODEL ((int)(sizeof(MODELS) / sizeof(MODELS[0])))

static void modelPath(int i, char* out, size_t cap) {
    const char* root = getenv("RUDY_ROOT");
    if (root == NULL) root = ".";
    snprintf(out, cap, "%s/%s", root, MODELS[i]);
}

/* Loader path: exactly what a suite's VM lifetime does with a model
   that is loaded and then simply dropped (tests never call
   torch.close_model). */
static void loadOne(int i, int mmapOnly) {
    char path[1024];
    modelPath(i, path, sizeof(path));

    initVM();
    Value model = mmapOnly ? rmdlLoadModelMmap(path) : rmdlLoadModel(path);
    (void)model;
    freeVM();
    fprintf(stderr, "ran model %d: %s (%s path)\n", i, MODELS[i],
            mmapOnly ? "mmap" : "full");
}

/* Engine path: mirror the eager context instantiation that
   torch.load_model performs for Sequential models (ai_model_format.c
   "__rmdl_ctx__" block). Small maxSeqLen keeps the KV caches tiny;
   the allocation STACKS - not the sizes - are the probe target. */
static void loadCtxOne(int i) {
    char path[1024];
    modelPath(i, path, sizeof(path));

    initVM();
    Value model = rmdlLoadModel(path);
    if (IS_DICT(model)) {
        RmdlTransformerContext* ctx = rmdlTransformerCreate(AS_DICT(model), 256);
        (void)ctx;
    }
    (void)model;
    freeVM();
    fprintf(stderr, "ran model %d: %s (engine ctx path)\n", i, MODELS[i]);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <all|all-mmap|all-ctx|model-index>\n", argv[0]);
        return 1;
    }
    if (strcmp(argv[1], "all") == 0 || strcmp(argv[1], "all-mmap") == 0) {
        int mmapOnly = strcmp(argv[1], "all-mmap") == 0;
        for (int i = 0; i < NMODEL; i++) loadOne(i, mmapOnly);
        fprintf(stderr, "ran all %d models (%s path)\n", NMODEL,
                mmapOnly ? "mmap" : "full");
        return 0;
    }
    if (strcmp(argv[1], "all-ctx") == 0) {
        for (int i = 0; i < NMODEL; i++) loadCtxOne(i);
        fprintf(stderr, "ran all %d models (engine ctx path)\n", NMODEL);
        return 0;
    }
    int i = atoi(argv[1]);
    if (i < 0 || i >= NMODEL) {
        fprintf(stderr, "index out of range 0..%d\n", NMODEL - 1);
        return 2;
    }
    loadOne(i, 0);
    return 0;
}
