#ifndef RUDY_WASM_RUNTIME_H
#define RUDY_WASM_RUNTIME_H

#include "rudy/common.h"
#include "rudy/core/value.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Minimal WebAssembly MVP runtime: parses a module once and executes exported
 * functions. Supported value types are i32/i64/f32/f64; control flow covers
 * block/loop/if/else/br/br_if and direct calls (including recursion). Imports,
 * tables and globals are rejected at parse time with a clear message. */

typedef struct WasmRuntimeModule WasmRuntimeModule;

WasmRuntimeModule* wasmRuntimeParse(const uint8_t* bytes, size_t size, char* err, size_t errLen);
void wasmRuntimeFree(WasmRuntimeModule* module);

/* Export enumeration for instantiate(): returns the count; writes the i-th
 * export name and kind ("function", "memory", "global", "table"). */
int wasmRuntimeExportCount(WasmRuntimeModule* module);
bool wasmRuntimeExportAt(WasmRuntimeModule* module, int index, const char** name, const char** kind);

/* Call an exported function. argv is an array of Values (int/float/bool).
 * Returns true and writes the result Value on success. */
bool wasmRuntimeCall(WasmRuntimeModule* module, const char* exportName, int argc,
                     const Value* argv, Value* out, char* err, size_t errLen);

/* Linear memory bridge. */
uint32_t wasmRuntimeMemoryPages(WasmRuntimeModule* module);
bool wasmRuntimeMemoryRead(WasmRuntimeModule* module, uint32_t offset, uint32_t length,
                           char** out, char* err, size_t errLen);
bool wasmRuntimeMemoryWrite(WasmRuntimeModule* module, uint32_t offset,
                            const char* data, uint32_t length, char* err, size_t errLen);

#ifdef __cplusplus
}
#endif

#endif /* RUDY_WASM_RUNTIME_H */
