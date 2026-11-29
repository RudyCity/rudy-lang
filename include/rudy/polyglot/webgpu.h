#ifndef RUDY_WEBGPU_H
#define RUDY_WEBGPU_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

Value webgpuIsAvailableNative(int argCount, Value* args);
Value webgpuRequestAdapterNative(int argCount, Value* args);
Value webgpuCreateBufferNative(int argCount, Value* args);
Value webgpuCreateShaderNative(int argCount, Value* args);
Value webgpuDispatchComputeNative(int argCount, Value* args);
Value webgpuReadBufferNative(int argCount, Value* args);
Value webgpuIsNativeNative(int argCount, Value* args);
Value webgpuWriteBufferNative(int argCount, Value* args);

#endif // RUDY_WEBGPU_H