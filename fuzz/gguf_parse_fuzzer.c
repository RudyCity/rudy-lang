/*
 * GGUF importer fuzzer (libFuzzer target).
 *
 * Fuzz target: convertGgufToRmdl() in src/ai/ai_gguf_converter.c
 *
 *   bool convertGgufToRmdl(const char* ggufPath, const char* rmdlPath,
 *                          const char* precision, int maxLayers,
 *                          GgufConvertStats* stats)
 *
 * The GGUF header is attacker-controlled: tensor counts, metadata KV
 * records, per-tensor rank/dims/type/offset, and the embedded tokenizer
 * blob are all read straight out of the file. The converter is the
 * first thing that touches a downloaded .gguf, so an out-of-bounds
 * read here is reachable from `rudy convert model.gguf` and from
 * torch.load_model(). The plan's Workstream D item 3 calls this out.
 *
 * Shape of one run (see fuzz/fuzz_tempfile.h for the temp-file rules):
 *   1. write the fuzzer bytes to an unpredictable mkstemp() path,
 *   2. create a second empty path for the RMDL the converter writes,
 *   3. run the converter, ignoring the return value (a crash inside the
 *      parser is the signal; "returned false" is a normal outcome for
 *      hostile input),
 *   4. unlink both paths.
 *
 * The output path is a temp path, never a fixed name, because the
 * converter truncates it with fopen(..., "wb") and a predictable name
 * would be a symlink target under -jobs=N parallel workers.
 *
 * fixed input: precision is pinned to the canonical CLI default
 * "q4_k_m" and maxLayers to 0 ("all layers"). Those are trusted argv
 * choices, not file bytes - the option grammar (`prune=`, `topic-index`
 * ...) is not part of the attack surface this harness covers.
 *
 * Build: fuzz/build.sh (see fuzz/README.md).
 * Run:   ./fuzz/build/gguf_parse_fuzzer fuzz/seed/gguf \
 *            -max_total_time=60 -close_fd_mask=1
 */
#include "rudy/common.h"
#include "rudy/ai/ai_gguf_converter.h"

#include "fuzz_tempfile.h"
#include "fuzz_vm.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (data == NULL || size == 0 || size > RUDY_FUZZ_MAX_INPUT) {
        return 0;
    }

    /* Booted for uniformity with the other parser harnesses: the
     * converter's own error paths are fprintf(), but the arch/vocab
     * helpers it calls (ggufParseArchParams, rmdlVocabParseFromGguf)
     * share the model-loader code and this keeps the harness honest if
     * one of them starts reporting through runtimeError(). */
    char inPath[RUDY_FUZZ_PATH_MAX];
    char outPath[RUDY_FUZZ_PATH_MAX];
    if (rudyFuzzWriteInput(data, size, inPath, sizeof(inPath)) != 0) {
        return 0;
    }
    if (rudyFuzzMakeTempPath(outPath, sizeof(outPath)) != 0) {
        rudyFuzzUnlink(inPath);
        return 0;
    }

    rudyFuzzEnsureVm();
    GgufConvertStats stats;
    memset(&stats, 0, sizeof(stats));
    /* Return value ignored on purpose: the fuzz oracle is "no crash". */
    (void)convertGgufToRmdl(inPath, outPath, "q4_k_m", 0, &stats);

    rudyFuzzUnlink(inPath);
    rudyFuzzUnlink(outPath);
    return 0;
}
