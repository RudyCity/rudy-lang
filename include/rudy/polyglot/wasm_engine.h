#ifndef RUDY_WASM_ENGINE_H
#define RUDY_WASM_ENGINE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

#ifdef __cplusplus
extern "C" {
#endif

// Check if WebAssembly engine is available
bool wasmIsAvailable(void);

// Instantiate a WebAssembly binary from raw bytes
Value wasmInstantiateBytes(const uint8_t* bytes, size_t size);

// Instantiate a WebAssembly binary from file path
Value wasmInstantiateFile(const char* filePath);

// Decode WebAssembly binary header & sections metadata into dictionary
Value wasmDecodeModule(const uint8_t* bytes, size_t size);

// Compile high-level mathematical or Rudy function to WebAssembly binary
Value wasmCompileSource(const char* sourceCode);

// Evaluate a Rudy code string directly in WASM runtime and return string result
const char* rudyEvalWasm(const char* code);

// Register wasm module functions in global table
void registerWasmModule(void);

#ifdef __cplusplus
}
#endif

#endif // RUDY_WASM_ENGINE_H
