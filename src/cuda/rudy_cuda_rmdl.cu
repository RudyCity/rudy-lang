// ==============================================================================
// RudyLang — Native CUDA GPU RMDL Neural Acceleration Engine (RTX 3070)
// High-Throughput Warp-Level Quantized GEMV Kernels (Q4_0 & Q8_0)
// ==============================================================================

#include "rudy_cuda_common.cuh"
#include <cuda_fp16.h>

#ifdef _WIN32
#define RUDY_CUDA_EXPORT __declspec(dllexport)
#else
#define RUDY_CUDA_EXPORT
#endif

// ------------------------------------------------------------------------------
// Hardware Alignment & Block Structures
// ------------------------------------------------------------------------------

struct __align__(2) RmdlBlockQ4_0_gpu {
    unsigned short d; // FP16 scale factor
    unsigned char qs[16]; // 32 4-bit nibbles
};

struct __align__(2) RmdlBlockQ8_0_gpu {
    unsigned short d; // FP16 scale factor
    signed char qs[32]; // 32 8-bit quantized weights
};

// ------------------------------------------------------------------------------
// CUDA GEMV Kernels: 1 Warp (32 Threads) per Row
// ------------------------------------------------------------------------------

__global__ void rudy_cuda_gemv_q4_0_kernel(const float* __restrict__ d_x,
                                           const RmdlBlockQ4_0_gpu* __restrict__ d_w,
                                           float* __restrict__ d_y,
                                           int inDim, int outDim,
                                           const unsigned char* __restrict__ d_mask) {
    int warpId = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x & 31;

    if (warpId >= outDim) return;

    // Check sparse / cerebellar neuron mask
    if (d_mask != NULL && !d_mask[warpId]) {
        if (lane == 0) d_y[warpId] = 0.0f;
        return;
    }

    int nb = inDim / 32;
    const RmdlBlockQ4_0_gpu* row = d_w + (size_t)warpId * (size_t)nb;
    float warp_acc = 0.0f;

    for (int b = 0; b < nb; b++) {
        half d_h = *reinterpret_cast<const half*>(&row[b].d);
        float d_scale = __half2float(d_h);

        int nibble;
        if (lane < 16) {
            unsigned char byteVal = row[b].qs[lane];
            nibble = (int)(byteVal & 0x0F) - 8;
        } else {
            unsigned char byteVal = row[b].qs[lane - 16];
            nibble = (int)(byteVal >> 4) - 8;
        }

        float x_val = d_x[b * 32 + lane];
        warp_acc += ((float)nibble * d_scale) * x_val;
    }

    // Warp-level parallel reduction via shuffle instructions
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        warp_acc += __shfl_down_sync(0xFFFFFFFF, warp_acc, offset);
    }

    if (lane == 0) {
        d_y[warpId] = warp_acc;
    }
}

__global__ void rudy_cuda_gemv_q8_0_kernel(const float* __restrict__ d_x,
                                           const RmdlBlockQ8_0_gpu* __restrict__ d_w,
                                           float* __restrict__ d_y,
                                           int inDim, int outDim,
                                           const unsigned char* __restrict__ d_mask) {
    int warpId = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x & 31;

    if (warpId >= outDim) return;

    // Check sparse / cerebellar neuron mask
    if (d_mask != NULL && !d_mask[warpId]) {
        if (lane == 0) d_y[warpId] = 0.0f;
        return;
    }

    int nb = inDim / 32;
    const RmdlBlockQ8_0_gpu* row = d_w + (size_t)warpId * (size_t)nb;
    float warp_acc = 0.0f;

    for (int b = 0; b < nb; b++) {
        half d_h = *reinterpret_cast<const half*>(&row[b].d);
        float d_scale = __half2float(d_h);

        signed char qsVal = row[b].qs[lane];
        float x_val = d_x[b * 32 + lane];
        warp_acc += ((float)qsVal * d_scale) * x_val;
    }

    // Warp-level parallel reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        warp_acc += __shfl_down_sync(0xFFFFFFFF, warp_acc, offset);
    }

    if (lane == 0) {
        d_y[warpId] = warp_acc;
    }
}

// ------------------------------------------------------------------------------
// Exported C API Functions for Rudy Dynamic Runtime Linkage
// ------------------------------------------------------------------------------

extern "C" {

// Reusable staging device buffers to minimize cudaMalloc overhead
static float* g_devX = NULL;
static size_t g_devXCap = 0;
static float* g_devY = NULL;
static size_t g_devYCap = 0;
static unsigned char* g_devMask = NULL;
static size_t g_devMaskCap = 0;

RUDY_CUDA_EXPORT void* rudy_cuda_rmdl_alloc(size_t bytes) {
    if (bytes == 0) return NULL;
    void* devPtr = NULL;
    if (cudaMalloc(&devPtr, bytes) == cudaSuccess) {
        return devPtr;
    }
    return NULL;
}

RUDY_CUDA_EXPORT void rudy_cuda_rmdl_free(void* devPtr) {
    if (devPtr != NULL) {
        cudaFree(devPtr);
    }
}

RUDY_CUDA_EXPORT int rudy_cuda_rmdl_upload(void* devDst, const void* hostSrc, size_t bytes) {
    if (!devDst || !hostSrc || bytes == 0) return 0;
    return (cudaMemcpy(devDst, hostSrc, bytes, cudaMemcpyHostToDevice) == cudaSuccess) ? 1 : 0;
}

RUDY_CUDA_EXPORT int rudy_cuda_rmdl_download(void* hostDst, const void* devSrc, size_t bytes) {
    if (!hostDst || !devSrc || bytes == 0) return 0;
    return (cudaMemcpy(hostDst, devSrc, bytes, cudaMemcpyDeviceToHost) == cudaSuccess) ? 1 : 0;
}

RUDY_CUDA_EXPORT int rudy_cuda_rmdl_is_device_ptr(const void* ptr) {
    return is_cuda_device_ptr(ptr) ? 1 : 0;
}

RUDY_CUDA_EXPORT int rudy_cuda_rmdl_gemv_q4_0(const float* h_x, const void* d_w, float* h_y,
                                            int inDim, int outDim, const unsigned char* h_mask) {
    if (!h_x || !d_w || !h_y || inDim <= 0 || outDim <= 0) return 0;

    // Ensure staging device buffers
    size_t xBytes = (size_t)inDim * sizeof(float);
    size_t yBytes = (size_t)outDim * sizeof(float);

    if (g_devXCap < xBytes) {
        if (g_devX) cudaFree(g_devX);
        if (cudaMalloc(&g_devX, xBytes * 2) != cudaSuccess) return 0;
        g_devXCap = xBytes * 2;
    }
    if (g_devYCap < yBytes) {
        if (g_devY) cudaFree(g_devY);
        if (cudaMalloc(&g_devY, yBytes * 2) != cudaSuccess) return 0;
        g_devYCap = yBytes * 2;
    }

    const float* devXPtr = h_x;
    if (!is_cuda_device_ptr(h_x)) {
        cudaMemcpyAsync(g_devX, h_x, xBytes, cudaMemcpyHostToDevice, 0);
        devXPtr = g_devX;
    }

    float* devYPtr = h_y;
    bool yIsDevice = is_cuda_device_ptr(h_y);
    if (!yIsDevice) {
        devYPtr = g_devY;
    }

    const unsigned char* devMaskPtr = NULL;
    if (h_mask != NULL) {
        size_t maskBytes = (size_t)outDim;
        if (is_cuda_device_ptr(h_mask)) {
            devMaskPtr = h_mask;
        } else {
            if (g_devMaskCap < maskBytes) {
                if (g_devMask) cudaFree(g_devMask);
                if (cudaMalloc(&g_devMask, maskBytes * 2) != cudaSuccess) return 0;
                g_devMaskCap = maskBytes * 2;
            }
            cudaMemcpyAsync(g_devMask, h_mask, maskBytes, cudaMemcpyHostToDevice, 0);
            devMaskPtr = g_devMask;
        }
    }

    // Launch configuration: 128 threads per block (4 warps per block)
    int threadsPerBlock = 128;
    int totalThreads = outDim * 32;
    int blocks = (totalThreads + threadsPerBlock - 1) / threadsPerBlock;

    rudy_cuda_gemv_q4_0_kernel<<<blocks, threadsPerBlock, 0, 0>>>(
        devXPtr,
        (const RmdlBlockQ4_0_gpu*)d_w,
        devYPtr,
        inDim, outDim,
        devMaskPtr
    );

    if (!yIsDevice) {
        cudaMemcpy(h_y, devYPtr, yBytes, cudaMemcpyDeviceToHost);
    } else {
        cudaStreamSynchronize(0);
    }

    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_rmdl_gemv_q8_0(const float* h_x, const void* d_w, float* h_y,
                                            int inDim, int outDim, const unsigned char* h_mask) {
    if (!h_x || !d_w || !h_y || inDim <= 0 || outDim <= 0) return 0;

    size_t xBytes = (size_t)inDim * sizeof(float);
    size_t yBytes = (size_t)outDim * sizeof(float);

    if (g_devXCap < xBytes) {
        if (g_devX) cudaFree(g_devX);
        if (cudaMalloc(&g_devX, xBytes * 2) != cudaSuccess) return 0;
        g_devXCap = xBytes * 2;
    }
    if (g_devYCap < yBytes) {
        if (g_devY) cudaFree(g_devY);
        if (cudaMalloc(&g_devY, yBytes * 2) != cudaSuccess) return 0;
        g_devYCap = yBytes * 2;
    }

    const float* devXPtr = h_x;
    if (!is_cuda_device_ptr(h_x)) {
        cudaMemcpyAsync(g_devX, h_x, xBytes, cudaMemcpyHostToDevice, 0);
        devXPtr = g_devX;
    }

    float* devYPtr = h_y;
    bool yIsDevice = is_cuda_device_ptr(h_y);
    if (!yIsDevice) {
        devYPtr = g_devY;
    }

    const unsigned char* devMaskPtr = NULL;
    if (h_mask != NULL) {
        size_t maskBytes = (size_t)outDim;
        if (is_cuda_device_ptr(h_mask)) {
            devMaskPtr = h_mask;
        } else {
            if (g_devMaskCap < maskBytes) {
                if (g_devMask) cudaFree(g_devMask);
                if (cudaMalloc(&g_devMask, maskBytes * 2) != cudaSuccess) return 0;
                g_devMaskCap = maskBytes * 2;
            }
            cudaMemcpyAsync(g_devMask, h_mask, maskBytes, cudaMemcpyHostToDevice, 0);
            devMaskPtr = g_devMask;
        }
    }

    int threadsPerBlock = 128;
    int totalThreads = outDim * 32;
    int blocks = (totalThreads + threadsPerBlock - 1) / threadsPerBlock;

    rudy_cuda_gemv_q8_0_kernel<<<blocks, threadsPerBlock, 0, 0>>>(
        devXPtr,
        (const RmdlBlockQ8_0_gpu*)d_w,
        devYPtr,
        inDim, outDim,
        devMaskPtr
    );

    if (!yIsDevice) {
        cudaMemcpy(h_y, devYPtr, yBytes, cudaMemcpyDeviceToHost);
    } else {
        cudaStreamSynchronize(0);
    }

    return 1;
}

} // extern "C"
