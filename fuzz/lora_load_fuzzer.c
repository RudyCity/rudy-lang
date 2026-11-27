/*
 * LoRA adapter loader fuzzer (libFuzzer target).
 *
 * Fuzz target: rmdlLoraLoad() in src/ai/ai_rmdl_lora.c
 *
 *   RmdlLoraAdapter* rmdlLoraLoad(const char* path)
 *
 * The loader sniffs the container by magic and then hands the file to
 * one of four parsers:
 *
 *   "RLOR" -> loadLoraBinary()        native binary adapter
 *   "GGUF" -> loadLoraGguf()          GGUF adapter (llama.cpp ecosystem)
 *   "RMDL" -> rmdlLoadModel(path)     adapter packed in an RMDL container
 *   other  -> rmdlLoraImportPeft()    safetensors / PEFT directory import
 *
 * All four read attacker-controlled lengths, ranks and dimensions, so
 * one harness over rmdlLoraLoad() covers the whole adapter attack
 * surface - `rudy run-model --lora <file>` and torch.lora.load() both
 * call exactly this function.
 *
 * The RMDL branch calls rmdlLoadModel() internally, which is why the
 * shared VM must be up (fuzz/fuzz_vm.h). The adapter itself is raw
 * malloc'd (not a GC object) and is released with rmdlLoraFree().
 *
 * Known, benign accumulation: the internal rmdlLoadModel() of the RMDL
 * branch drops its model dict without calling rmdlUnmapModel(), so one
 * mmap handle per RMDL-magic input stays in the VM teardown registry
 * until freeVM(). Once the kernel's max_map_count is reached the loader
 * degrades to the buffered read path (rmdlMmapOpen returns NULL) - it
 * does not crash or leak heap, and the mapping is closed at exit. Keep
 * LoRA runs bounded (the -max_total_time used for the other harnesses
 * is fine); this is a loader teardown wart tracked by
 * fuzz/leak_driver_rmdl.c, not a fuzzer harness assumption.
 *
 * Build: fuzz/build.sh (see fuzz/README.md).
 * Run:   ./fuzz/build/lora_load_fuzzer fuzz/seed/lora \
 *            -max_total_time=60 -close_fd_mask=1
 */
#include "rudy/common.h"
#include "rudy/ai/ai_rmdl_lora.h"

#include "fuzz_tempfile.h"
#include "fuzz_vm.h"

#include <stddef.h>
#include <stdint.h>

int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (data == NULL || size == 0 || size > RUDY_FUZZ_MAX_INPUT) {
        return 0;
    }

    char path[RUDY_FUZZ_PATH_MAX];
    if (rudyFuzzWriteInput(data, size, path, sizeof(path)) != 0) {
        return 0;
    }

    rudyFuzzEnsureVm();

    RmdlLoraAdapter* adapter = rmdlLoraLoad(path);
    if (adapter != NULL) {
        rmdlLoraFree(adapter);
    }

    rudyFuzzUnlink(path);
    return 0;
}
