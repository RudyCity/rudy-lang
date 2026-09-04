#ifndef RUDY_VM_INTERNAL_H
#define RUDY_VM_INTERNAL_H

#include "rudy/vm.h"
#include "rudy/common.h"
#include "rudy/value.h"
#include "rudy/object.h"
#include "rudy/memory.h"
#include "rudy/table.h"
#include "rudy/diagnostic.h"
#include "rudy/opcode.h"
#include "rudy/compiler.h"
#include "rudy/builtin.h"
#include "rudy/autograd.h"
#include "rudy/nn.h"
#include "rudy/gpu.h"
#include "rudy/jit.h"
#include "rudy/js_engine.h"
#include "rudy/flutter_engine.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdarg.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define VM_GIL ((CRITICAL_SECTION*)vm.vmGIL)
#else
#include <unistd.h>
#endif

static inline uint16_t vmReadShort(CallFrame* frame) {
    frame->ip += 2;
    return (uint16_t)((frame->ip[-2] << 8) | frame->ip[-1]);
}

// Internal VM call functions
bool callValue(Value callee, int argCount);
bool invokeFromClass(ObjClass* klass, ObjString* name, int argCount);
bool invoke(ObjString* name, int argCount);
bool bindMethod(ObjClass* klass, ObjString* name);
ObjUpvalue* captureUpvalue(Value* local);
void closeUpvalues(Value* last);
void defineMethod(ObjString* name);
void resetStack(void);

// Opcode execution helper functions
bool vmExecuteEqual(void);
bool vmExecuteNotEqual(void);
bool vmExecuteGreater(void);
bool vmExecuteGreaterEqual(void);
bool vmExecuteLess(void);
bool vmExecuteLessEqual(void);
bool vmExecuteAdd(void);
bool vmExecuteSubtract(void);
bool vmExecuteMultiply(void);
bool vmExecuteDivide(void);
bool vmExecuteFloorDivide(void);
bool vmExecuteModulo(void);
bool vmExecutePower(void);
bool vmExecuteMatmul(void);
bool vmExecuteBitAnd(void);
bool vmExecuteBitOr(void);
bool vmExecuteBitXor(void);
bool vmExecuteBitNot(void);
bool vmExecuteShiftLeft(void);
bool vmExecuteShiftRight(void);

bool vmExecuteGetIndex(void);
bool vmExecuteSetIndex(void);
bool vmExecuteDeleteIndex(void);
bool vmExecuteSlice(void);
bool vmExecuteUnpack(uint8_t count);
bool vmExecuteUnpackEx(uint8_t before, uint8_t after);
bool vmExecuteIn(void);
bool vmExecuteIter(void);
void vmExecuteBuildList(int count);
void vmExecuteBuildDict(int count);
void vmExecuteBuildSet(int count);

bool vmExecuteGetProperty(ObjString* name);
bool vmExecuteSetProperty(ObjString* name);
bool vmExecuteDeleteProperty(ObjString* name);
bool vmExecuteSafeGetProperty(ObjString* name);
bool vmExecuteRecordDef(ObjString* name, int fieldCount, ObjString** fieldNames);
bool vmExecuteEnumDef(ObjString* name, int memberCount, ObjString** memberNames, int64_t* memberValues);
bool vmExecuteCallMethod(ObjString* name, int argCount);
bool vmExecuteGetAttr(void);
bool vmExecuteInherit(void);
bool vmExecuteCallVarargs(int posArgCount);
bool vmExecuteCallKw(int posArgCount);
bool vmExecuteInvokeKw(ObjString* method, int argCount);
bool vmExecuteInvokeVarargs(ObjString* method, int argCount);

bool vmExecuteImport(ObjString* name, ObjString* alias);
bool vmExecuteImportFrom(ObjString* moduleName, ObjString* symName, ObjString* aliasName);
ObjModule* vmGetOrLoadModule(ObjString* name);
void vmExecutePrint(uint8_t count);

#endif // RUDY_VM_INTERNAL_H
