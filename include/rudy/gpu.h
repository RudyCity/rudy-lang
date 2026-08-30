#ifndef RUDY_GPU_H
#define RUDY_GPU_H

#include "rudy/common.h"

typedef enum {
    GPU_OP_ADD,
    GPU_OP_SUB,
    GPU_OP_MUL,
    GPU_OP_DIV
} GpuBinaryOp;

typedef enum {
    GPU_OP_RELU,
    GPU_OP_SIGMOID,
    GPU_OP_SQRT,
    GPU_OP_EXP,
    GPU_OP_NEG
} GpuUnaryOp;

typedef enum {
    GPU_RED_SUM,
    GPU_RED_MEAN,
    GPU_RED_MAX,
    GPU_RED_MIN
} GpuReductionOp;

// GPU Device & Memory Management
bool gpuIsAvailable(void);
const char* gpuGetDeviceName(int deviceIndex);
int gpuGetDeviceCount(void);
bool gpuGetMemoryInfo(size_t* outTotal, size_t* outFree);

void* gpuAlloc(size_t bytes);
void gpuFree(void* ptr);
bool gpuCopyToDevice(void* dstDevice, const void* srcHost, size_t bytes);
bool gpuCopyFromDevice(void* dstHost, const void* srcDevice, size_t bytes);

// GPU Parallel Compute Kernels
bool gpuMatMul(const double* A, const double* B, double* C, int64_t M, int64_t K, int64_t N);
bool gpuVectorOp(GpuBinaryOp op, const double* a, const double* b, double* out, int64_t count);
bool gpuUnaryOp(GpuUnaryOp op, const double* a, double* out, int64_t count);
double gpuReduction(GpuReductionOp op, const double* a, int64_t count);

#endif // RUDY_GPU_H
