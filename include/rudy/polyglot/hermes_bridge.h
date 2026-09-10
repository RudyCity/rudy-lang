#ifndef RUDY_HERMES_BRIDGE_H
#define RUDY_HERMES_BRIDGE_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// Hermes JavaScript Engine & Bytecode (HBC) Compiler Bridge
// =============================================================================

void initHermesBridge(void);
void freeHermesBridge(void);

bool isHermesAvailable(void);
const char* getHermesVersion(void);

// Compile JS source code to Hermes Bytecode (HBC format)
Value hermesCompileBytecode(const char* jsSource);

// Evaluate JS source code or HBC bytecode
Value hermesEval(const char* source);

// Factory function returning hermes module dictionary
Value createHermesModule(void);

#ifdef __cplusplus
}
#endif

#endif // RUDY_HERMES_BRIDGE_H
