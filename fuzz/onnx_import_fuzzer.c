/*
 * ONNX importer fuzzer (libFuzzer target).
 *
 * Fuzz target: onnxImportFile() in src/ai/onnx_import.c
 *
 *   Value onnxImportFile(const char* onnxPath, char* errBuf, size_t errBufSize)
 *
 * The importer walks the Protobuf wire format directly - no protobuf
 * runtime, no ONNX library - and turns ModelProto.graph into a Rudy
 * model dict (state_dict tensors + mapped layer ops). Every varint,
 * length-delimited field, TensorProto dim/raw_data and node/attribute
 * list in the file is attacker-controlled, which makes this the most
 * parser-dense of the four model entry points. Reachable from
 * `rudy onnx-to-rmdl`, torch.load_model() on a .onnx path and
 * onnx.load().
 *
 * It returns a GC Value (an ObjDict, or NONE) and uses newDict()/
 * newTensor()/push(), hence the shared fuzz VM (see fuzz/fuzz_vm.h).
 * errBuf is a private stack buffer: the importer writes a short reason
 * string into it and the harness discards it, so every message path is
 * exercised without depending on the text.
 *
 * Note on OOM reports: a tiny .onnx can declare huge TensorProto dims,
 * and the importer allocates a tensor for each initializer it accepts.
 * If libFuzzer reports "out-of-memory" on such an input, triage it as a
 * resource-exhaustion finding for the parser (the security plan's
 * concern), not as a harness bug - the harness itself never sizes an
 * allocation from the input.
 *
 * Build: fuzz/build.sh (see fuzz/README.md).
 * Run:   ./fuzz/build/onnx_import_fuzzer fuzz/seed/onnx \
 *            -max_total_time=60 -close_fd_mask=1
 */
#include "rudy/common.h"
#include "rudy/ai/onnx_import.h"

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

    /* Fixed-size error buffer: the importer snprintf()s into it. */
    char err[256];
    err[0] = '\0';
    Value model = onnxImportFile(path, err, sizeof(err));
    (void)model; /* a dict or NONE - both are fine, a crash is the signal */

    rudyFuzzUnlink(path);
    return 0;
}
