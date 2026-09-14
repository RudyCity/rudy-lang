#ifndef RUDY_AI_DENDRITIC_ASM_H
#define RUDY_AI_DENDRITIC_ASM_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include "rudy/core/object.h"

// ============================================================================
// Dendritic Neural Assembly (.rasm) & Standalone SIMD Runner (v7.227.0)
// ============================================================================

// torch.export_dendritic_asm(model, filepath, [meta=None])
Value torchExportDendriticAsmNative(int argCount, Value* args);

// torch.run_dendritic_asm(filepath, input_tensor)
Value torchRunDendriticAsmNative(int argCount, Value* args);

// C API for direct assembly export
bool rasmExportDendriticModel(ObjDict* model, const char* filepath, ObjDict* extraMeta);

// Registration hook into torch
void registerDendriticAsmModule(ObjModule* torchMod);

#endif // RUDY_AI_DENDRITIC_ASM_H
