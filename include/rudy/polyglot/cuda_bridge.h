#ifndef RUDY_CUDA_BRIDGE_H
#define RUDY_CUDA_BRIDGE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

// CUDA GPU Computing & PTX Kernel Launcher for RudyLang
Value cudaIsAvailableNative(int argCount, Value* args);
Value cudaVersionNative(int argCount, Value* args);
Value cudaDeviceCountNative(int argCount, Value* args);
Value cudaDeviceNameNative(int argCount, Value* args);
Value cudaCompilePtxNative(int argCount, Value* args);
Value cudaLaunchKernelNative(int argCount, Value* args);
Value cudaAllocDeviceNative(int argCount, Value* args);
Value cudaFreeDeviceNative(int argCount, Value* args);
Value cudaMemInfoNative(int argCount, Value* args);

#endif // RUDY_CUDA_BRIDGE_H
