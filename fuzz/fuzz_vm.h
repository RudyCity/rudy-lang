/*
 * VM lifetime shared by the model-parser libFuzzer harnesses.
 *
 * Why the parser harnesses need a VM at all:
 *   rmdlLoadModel(), rmdlLoadModelMmap(), rmdlLoraLoad() (its RMDL
 *   container branch calls rmdlLoadModel()) and onnxImportFile()
 *   allocate GC objects (newDict/newTensor/copyString) and report
 *   failures through runtimeError(), which needs a live VM and a live
 *   exception class to build the error value. convertGgufToRmdl() is a
 *   plain stdio/malloc path, but booting one VM for the process costs
 *   nothing measurable and keeps every harness on the same contract.
 *
 * Why one VM per process, not initVM()/freeVM() per input (the shape
 * fuzz/compile_fuzzer.c uses): initVM() registers ~3.6k builtins and
 * allocates a 1 MiB nursery, so a per-input cycle would cap throughput
 * in the low hundreds of exec/s - far too slow to explore a binary
 * format. A single VM lifetime is exactly how the model CLI and
 * torch.load_model() run in production, so it is also the honest shape.
 * Garbage is reclaimed by the ordinary threshold-driven GC; the raw
 * resources the loaders register with the VM (model mmap handles) are
 * closed explicitly by the RMDL harness (rmdlUnmapModel) and otherwise
 * by freeVM(), which drains that registry via closeVmResources().
 *
 * The VM is torn down from a destructor, so a clean run still exits
 * with the heap drained (and LeakSanitizer has nothing to report).
 */
#ifndef RUDY_FUZZ_VM_H
#define RUDY_FUZZ_VM_H

#include "rudy/runtime/vm.h"

static int gRudyFuzzVmReady = 0;

/* Boot the single fuzz VM on first use. Idempotent. */
static void rudyFuzzEnsureVm(void) {
    if (!gRudyFuzzVmReady) {
        initVM();
        gRudyFuzzVmReady = 1;
    }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((destructor))
#endif
static void rudyFuzzTeardownVm(void) {
    if (gRudyFuzzVmReady) {
        gRudyFuzzVmReady = 0;
        freeVM();
    }
}

#endif /* RUDY_FUZZ_VM_H */
