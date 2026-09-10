#ifndef RUDY_AI_DEVICE_H
#define RUDY_AI_DEVICE_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"
#include <stddef.h>

// Device factory & representations: torch.device("cuda:0"), torch.device("cpu")
Value torchDeviceNative(int argCount, Value* args);
bool isTorchDevice(Value val, const char** outType, int* outIndex);

// GPU / CUDA Memory Allocator Tracking
void aiDeviceTrackCudaAlloc(size_t bytes);
void aiDeviceTrackCudaFree(size_t bytes);
size_t aiDeviceGetCudaAllocated(void);
size_t aiDeviceGetCudaPeakAllocated(void);
size_t aiDeviceGetCudaReserved(void);
void aiDeviceResetPeakMemoryStats(void);

// torch.cuda Extended Telemetry & Memory APIs
Value torchCudaCurrentDeviceNative(int argCount, Value* args);
Value torchCudaGetDevicePropertiesNative(int argCount, Value* args);
Value torchCudaMemoryAllocatedNative(int argCount, Value* args);
Value torchCudaMemoryReservedNative(int argCount, Value* args);
Value torchCudaMaxMemoryAllocatedNative(int argCount, Value* args);
Value torchCudaResetPeakMemoryStatsNative(int argCount, Value* args);
Value torchCudaEmptyCacheNative(int argCount, Value* args);
Value torchCudaSynchronizeNative(int argCount, Value* args);
Value torchCudaMemorySummaryNative(int argCount, Value* args);

// torch.cpu Multi-Threading & Hardware Info
Value torchGetNumThreadsNative(int argCount, Value* args);
Value torchSetNumThreadsNative(int argCount, Value* args);
Value torchGetNumInteropThreadsNative(int argCount, Value* args);
Value torchSetNumInteropThreadsNative(int argCount, Value* args);
Value torchCpuIsAvailableNative(int argCount, Value* args);
Value torchCpuDeviceCountNative(int argCount, Value* args);
Value torchCpuDeviceNameNative(int argCount, Value* args);

// torch.ram Host System RAM Telemetry
Value torchRamTotalNative(int argCount, Value* args);
Value torchRamAvailableNative(int argCount, Value* args);
Value torchRamUsedNative(int argCount, Value* args);
Value torchRamPercentNative(int argCount, Value* args);
Value torchRamProcessMemoryNative(int argCount, Value* args);
Value torchRamSummaryNative(int argCount, Value* args);

// Registration of submodules under torchMod
void registerAiDeviceModules(ObjModule* torchMod);

#endif // RUDY_AI_DEVICE_H
