#ifndef RUDY_CUDA_COMMON_CUH
#define RUDY_CUDA_COMMON_CUH

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdio.h>
#include <math.h>

#ifdef _WIN32
#define RUDY_CUDA_EXPORT __declspec(dllexport)
#else
#define RUDY_CUDA_EXPORT
#endif

static inline bool is_cuda_device_ptr(const void* ptr) {
    if (!ptr) return false;
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, ptr) == cudaSuccess) {
        return attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged;
    }
    return false;
}

__device__ inline double rudy_atomic_add_f64(double* address, double val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
    return atomicAdd(address, val);
#else
    unsigned long long int* address_as_ull = (unsigned long long int*)address;
    unsigned long long int old = *address_as_ull, assumed;
    do {
        assumed = old;
        old = atomicCAS(address_as_ull, assumed,
                        __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
    return __longlong_as_double(old);
#endif
}

#endif // RUDY_CUDA_COMMON_CUH
