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

// Core C API: Convert .rmdl container to standard Protobuf .onnx
bool convertRmdlToOnnx(const char* rmdlPath, const char* onnxPath);
bool convertRmdlToOnnxEx(const char* rmdlPath, const char* onnxPath, const char* loraPath, float loraScale);
bool convertRmdlToOnnxEx2(const char* rmdlPath, const char* onnxPath, const char* loraPath, float loraScale, bool dynamicAxes);

// CLI entry: `rudy rmdl-to-onnx <in.rmdl> -o <out.onnx>` (alias: to-onnx)
int handleRmdlToOnnxCommand(int argc, const char** argv);

// Native language binding (onnx.from_rmdl, rmdl.to_onnx, onnx.load, onnx.to_rmdl)
Value rmdlToOnnxNative(int argCount, Value* args);
Value onnxFromRmdlNative(int argCount, Value* args);
Value onnxLoadNative(int argCount, Value* args);
Value onnxToRmdlNative(int argCount, Value* args);

#ifdef __cplusplus
}
#endif

#endif // RUDY_ONNX_IMPORT_H
