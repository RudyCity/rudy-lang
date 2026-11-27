/*
 * RMDL container loader fuzzer (libFuzzer target).
 *
 * Fuzz targets: rmdlLoadModel() and rmdlLoadModelMmap() in
 * src/ai/ai_model_format.c
 *
 *   Value rmdlLoadModel(const char* filepath);
 *   Value rmdlLoadModelMmap(const char* filepath);
 *
 * Both return a VM Value (an ObjDict model, or NONE on rejection), so
 * this harness boots the shared fuzz VM (see fuzz/fuzz_vm.h) - without
 * one, newDict()/runtimeError() inside the loader would dereference a
 * null VM. The returned dict is never inspected beyond IS_DICT(): the
 * loader's own parsing is the thing under test.
 *
 * The two entry points are kept separate on purpose. rmdlLoadModel()
 * tries the mmap reader first and only falls back to the buffered
 * fread path when mmap() fails, while rmdlLoadModelMmap() is the
 * direct mmap reader with its own bounds checks (curOff + N <=
 * mf->size). Calling both on the same bytes covers the mmap reader
 * twice from two call shapes and leaves the buffered fallback to the
 * explicit note in fuzz/README.md: a regular temp file always mmaps,
 * so the fread path (only reachable on mmap() failure) is not the
 * primary target here.
 *
 * Cleanup that is NOT optional for a long fuzzing run: the mmap reader
 * registers its RmdlMmapFile with the VM teardown registry, so a
 * process-lifetime VM would accumulate one mapping + one fd per input
 * until the kernel's max_map_count is hit (~65k inputs). rmdlUnmapModel()
 * closes the handle and drops the registry node, keeping the run flat.
 *
 * Build: fuzz/build.sh (see fuzz/README.md).
 * Run:   ./fuzz/build/rmdl_load_fuzzer fuzz/seed/rmdl \
 *            -max_total_time=60 -close_fd_mask=1
 */
#include "rudy/common.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

#include "fuzz_tempfile.h"
#include "fuzz_vm.h"

#include <stddef.h>
#include <stdint.h>

/* Release the model dict's mmap handle (if any) before the dict is
 * dropped: the GC cannot see an OS mapping. */
static void rudyFuzzDropModel(Value model) {
    if (IS_DICT(model)) {
        (void)rmdlUnmapModel(AS_DICT(model));
    }
}

int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (data == NULL || size == 0 || size > RUDY_FUZZ_MAX_INPUT) {
        return 0;
    }

    char path[RUDY_FUZZ_PATH_MAX];
    if (rudyFuzzWriteInput(data, size, path, sizeof(path)) != 0) {
        return 0;
    }

    rudyFuzzEnsureVm();

    /* Path 1: the public loader (mmap first, buffered fallback). */
    Value loaded = rmdlLoadModel(path);
    rudyFuzzDropModel(loaded);

    /* Path 2: the direct mmap reader, with its own bounds checks. */
    Value mapped = rmdlLoadModelMmap(path);
    rudyFuzzDropModel(mapped);

    rudyFuzzUnlink(path);
    return 0;
}
