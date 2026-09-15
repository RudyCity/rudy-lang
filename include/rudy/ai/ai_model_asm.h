#ifndef RUDY_AI_MODEL_ASM_H
#define RUDY_AI_MODEL_ASM_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

// Core C functions for Rudy Neural Assembly (.rasm)
bool rasmExportModelFromDict(ObjDict* model, const char* filepath, ObjDict* extraMeta);
bool rasmExportModelFromRmdl(const char* rmdlPath, const char* rasmPath, ObjDict* extraMeta);
Value rasmLoadModel(const char* filepath);
Value rasmGetModelInfo(const char* filepath);
// Reverse AOT: reconstruct a binary .rmdl from a standalone .rasm container.
bool rasmToRmdl(const char* rasmPath, const char* rmdlPath);

// Native bindings for Rudy language (torch.export_asm, torch.load_asm, torch.model_info_asm, torch.train_asm_step)
Value torchExportAsmNative(int argCount, Value* args);
Value torchLoadAsmNative(int argCount, Value* args);
Value torchModelInfoAsmNative(int argCount, Value* args);
Value torchTrainAsmStepNative(int argCount, Value* args);
Value torchConvertRmdlToAsmNative(int argCount, Value* args);
Value torchAsmToModelNative(int argCount, Value* args);

// CLI handlers
int handleModelToAsmCommand(int argc, const char** argv);
int handleRunAsmCommand(int argc, const char** argv);
int handleTrainAsmCommand(int argc, const char** argv);
int handleAsmToModelCommand(int argc, const char** argv);

#endif // RUDY_AI_MODEL_ASM_H
