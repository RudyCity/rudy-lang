#ifndef RUDY_WASM_ENGINE_H
#define RUDY_WASM_ENGINE_H

#include "rudy/common.h"
#include "rudy/value.h"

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

#ifdef __cplusplus
}
#endif

#endif // RUDY_WASM_ENGINE_H
