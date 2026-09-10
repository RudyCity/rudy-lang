#ifndef RUDY_REACT_ENGINE_H
#define RUDY_REACT_ENGINE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// Rudy Native React Engine & Fullstack Unified AI Bridge
// Executes and renders React components (SSR) directly inside the Rudy runtime
// without external Node.js dependencies via embedded QuickJS-NG.
// =============================================================================

// Register the builtin 'react' module in the Rudy VM
void registerBuiltinReact(void);

// Native API implementations
Value reactCreateElementNative(int argCount, Value* args);
Value reactRenderToStringNative(int argCount, Value* args);
Value reactSsrNative(int argCount, Value* args);
Value reactRenderJsComponentNative(int argCount, Value* args);
Value reactValidateIntegrityNative(int argCount, Value* args);
Value reactExportForAiNative(int argCount, Value* args);
Value reactVersionNative(int argCount, Value* args);

#ifdef __cplusplus
}
#endif

#endif // RUDY_REACT_ENGINE_H
