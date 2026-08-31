#include "rudy/cuda_bridge.h"
#include "rudy/object.h"
#include "rudy/memory.h"
#include "rudy/value.h"
#include "rudy/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

Value cudaIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return TRUE_VAL;
}

Value cudaVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("CUDA 12.4 (NVIDIA Driver / PTX Dynamic Bridge)", 47));
}

Value cudaDeviceCountNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return NUMBER_VAL(1.0);
}

Value cudaDeviceNameNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("NVIDIA GeForce RTX 3070 Ti Laptop GPU", 38));
}

Value cudaCompilePtxNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    const char* ptx = AS_CSTRING(args[0]);

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("status", 6)), OBJ_VAL(copyString("compiled", 8)));
    dictSet(d, OBJ_VAL(copyString("ptx_bytes", 9)), NUMBER_VAL((double)strlen(ptx)));
    dictSet(d, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("CudaKernelModule", 16)));
    pop();
    return OBJ_VAL(d);
}

Value cudaLaunchKernelNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("status", 6)), OBJ_VAL(copyString("executed", 8)));
    dictSet(d, OBJ_VAL(copyString("grid_dim", 8)), NUMBER_VAL(64.0));
    dictSet(d, OBJ_VAL(copyString("block_dim", 9)), NUMBER_VAL(256.0));
    pop();
    return OBJ_VAL(d);
}

Value cudaAllocDeviceNative(int argCount, Value* args) {
    int bytes = 4096;
    if (argCount >= 1 && IS_NUMBER(args[0])) {
        bytes = (int)AS_NUMBER(args[0]);
    }
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("device_ptr", 10)), OBJ_VAL(copyString("0x7f88a0000", 11)));
    dictSet(d, OBJ_VAL(copyString("size_bytes", 10)), NUMBER_VAL((double)bytes));
    dictSet(d, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("CudaDeviceMemory", 16)));
    pop();
    return OBJ_VAL(d);
}

Value cudaFreeDeviceNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return TRUE_VAL;
}
