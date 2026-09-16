#ifndef RUDY_ONNX_IMPORT_H
#define RUDY_ONNX_IMPORT_H

#include "rudy/common.h"
#include "rudy/core/value.h"

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// Lightweight ONNX (Protobuf) Importer — .onnx → Rudy model dict → .rmdl
// No external dependency: walks the protobuf wire format directly and
// extracts the graph nodes + initializer (weight) tensors.
// =============================================================================

// Parse an ONNX ModelProto file and build a Rudy model dict:
//   - "layers": list of mapped ops (Gemm/MatMul → Linear, ReLU, Conv, ...)
//   - "state_dict": every initializer tensor under its exact ONNX name
//   - metadata scalars: onnx_import=true, onnx_nodes, onnx_inputs, onnx_outputs
// Returns NULL Value (IS_UNDEFINED) on failure; errBuf receives the reason.
Value onnxImportFile(const char* onnxPath, char* errBuf, size_t errBufSize);

// CLI entry: `rudy onnx-to-rmdl <in.onnx> -o <out.rmdl>` (alias: convert-onnx)
int handleOnnxToRmdlCommand(int argc, const char** argv);

#ifdef __cplusplus
}
#endif

#endif // RUDY_ONNX_IMPORT_H
