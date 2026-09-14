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

__global__ void __launch_bounds__(128, 8) rudy_cuda_gemv_q4_0_kernel(const float* __restrict__ d_x,
                                           const RmdlBlockQ4_0_gpu* __restrict__ d_w,
                                           float* __restrict__ d_y,
                                           int inDim, int outDim,
                                           const unsigned char* __restrict__ d_mask) {
    int warpId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;

    if (warpId >= outDim) return;

    // Check sparse / cerebellar neuron mask
    if (d_mask != NULL && !d_mask[warpId]) {
        if (lane == 0) d_y[warpId] = 0.0f;
        return;
    }

    int nb = inDim >> 5;
    const RmdlBlockQ4_0_gpu* row = d_w + (size_t)warpId * (size_t)nb;

    // Each lane pre-resolves its nibble-extraction source once; per-block
    // work is then a single byte load + arithmetic, no branch in the loop.
    float warp_acc = 0.0f;

    // NB known small at runtime; hint unroll 4x for FFN dims (8192->256 blocks)
    for (int b = 0; b < nb; b++) {
        float d_scale = __half2float(*reinterpret_cast<const half*>(&row[b].d));
        float x_val = __ldg(&d_x[(size_t)b * 32 + lane]);
        unsigned char byteVal = (lane < 16) ? row[b].qs[lane] : row[b].qs[lane - 16];
        int shift = (lane < 16) ? 0 : 4;
        float w = ((float)(((int)(byteVal >> shift) & 0x0F)) - 8.0f) * d_scale;
        warp_acc += w * x_val;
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

__global__ void __launch_bounds__(128, 8) rudy_cuda_gemv_q8_0_kernel(const float* __restrict__ d_x,
                                           const RmdlBlockQ8_0_gpu* __restrict__ d_w,
                                           float* __restrict__ d_y,
                                           int inDim, int outDim,
                                           const unsigned char* __restrict__ d_mask) {
    int warpId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;

    if (warpId >= outDim) return;

    // Check sparse / cerebellar neuron mask
    if (d_mask != NULL && !d_mask[warpId]) {
        if (lane == 0) d_y[warpId] = 0.0f;
        return;
    }

    int nb = inDim >> 5;
    const RmdlBlockQ8_0_gpu* row = d_w + (size_t)warpId * (size_t)nb;
    float warp_acc = 0.0f;

    for (int b = 0; b < nb; b++) {
        float d_scale = __half2float(*reinterpret_cast<const half*>(&row[b].d));
        float x_val = __ldg(&d_x[(size_t)b * 32 + lane]);
        warp_acc += (float)row[b].qs[lane] * d_scale * x_val;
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

// Shared async pipeline state — must precede all functions using it.
// Reusable staging device buffers (avoid cudaMalloc per GEMV).
static float* g_devX = NULL;
static size_t g_devXCap = 0;
static float* g_devY = NULL;
static size_t g_devYCap = 0;
static unsigned char* g_devMask = NULL;
static size_t g_devMaskCap = 0;

// Dedicated stream + page-locked (pinned) host staging for async DMA.
static cudaStream_t g_stream = NULL;
static float* g_pinX = NULL;
static size_t g_pinXCap = 0;
static float* g_pinY = NULL;
static size_t g_pinYCap = 0;

static int ensureAsyncPipe(size_t xBytes, size_t yBytes) {
    if (g_stream == NULL) {
        if (cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking) != cudaSuccess)
            return 0;
    }
    if (g_pinXCap < xBytes) {
        if (g_pinX) cudaFreeHost(g_pinX);
        if (cudaHostAlloc((void**)&g_pinX, xBytes * 2, cudaHostAllocDefault) != cudaSuccess) {
            g_pinX = NULL; g_pinXCap = 0; return 0;
        }
        g_pinXCap = xBytes * 2;
    }
    if (g_pinYCap < yBytes) {
        if (g_pinY) cudaFreeHost(g_pinY);
        if (cudaHostAlloc((void**)&g_pinY, yBytes * 2, cudaHostAllocDefault) != cudaSuccess) {
            g_pinY = NULL; g_pinYCap = 0; return 0;
        }
        g_pinYCap = yBytes * 2;
    }
    return (g_stream && g_pinX && g_pinY) ? 1 : 0;
}

// Persistent resident activations: x/y stay on device across ~340 GEMVs per
// token. Host only touches the first input (prompt embedding) and the final
// logits — all intermediate traffic eliminated (was 2 sync memcpys per GEMV).
static float* g_resX = NULL;
static size_t g_resXCap = 0;
static float* g_resY = NULL;
static size_t g_resYCap = 0;

static int ensureResident(size_t need) {
    if (g_resXCap < need) {
        if (g_resX) cudaFree(g_resX);
        if (cudaMalloc(&g_resX, need * 2) != cudaSuccess) { g_resX = NULL; g_resXCap = 0; return 0; }
        g_resXCap = need * 2;
    }
    if (g_resYCap < need) {
        if (g_resY) cudaFree(g_resY);
        if (cudaMalloc(&g_resY, need * 2) != cudaSuccess) { g_resY = NULL; g_resYCap = 0; return 0; }
        g_resYCap = need * 2;
    }
    if (g_stream == NULL) {
        if (cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking) != cudaSuccess) return 0;
    }
    return (g_resX && g_resY && g_stream) ? 1 : 0;
}

// Upload host vector to resident device input, returns device pointer.
RUDY_CUDA_EXPORT const float* rudy_cuda_rmdl_stage_x(const float* h_x, int n) {
    if (!h_x || n <= 0) return NULL;
    size_t bytes = (size_t)n * sizeof(float);
    if (!ensureResident(bytes > 32768 * sizeof(float) ? bytes : 32768 * sizeof(float))) return NULL;
    if (!ensureAsyncPipe(bytes, bytes)) return NULL;
    memcpy(g_pinX, h_x, bytes);
    cudaMemcpyAsync(g_resX, g_pinX, bytes, cudaMemcpyHostToDevice, g_stream);
    return (const float*)g_resX;
}

// Device->device GEMV: both activations resident, zero host traffic.
// y_dev must have room for outDim floats (use rudy_cuda_rmdl_res_y()).
RUDY_CUDA_EXPORT float* rudy_cuda_rmdl_res_y(void) {
    return g_resY;
}

RUDY_CUDA_EXPORT int rudy_cuda_rmdl_gemv_q4_0_dev(const float* d_x, const void* d_w, float* d_y,
                                                 int inDim, int outDim, const unsigned char* h_mask) {
    if (!d_x || !d_w || !d_y || inDim <= 0 || outDim <= 0) return 0;
    if (g_stream == NULL) {
        if (cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking) != cudaSuccess) return 0;
    }
    const unsigned char* devMaskPtr = NULL;
    if (h_mask != NULL) {
        size_t maskBytes = (size_t)outDim;
        if (g_devMaskCap < maskBytes) {
            if (g_devMask) cudaFree(g_devMask);
            if (cudaMalloc(&g_devMask, maskBytes * 2) != cudaSuccess) return 0;
            g_devMaskCap = maskBytes * 2;
        }
        cudaMemcpyAsync(g_devMask, h_mask, maskBytes, cudaMemcpyHostToDevice, g_stream);
        devMaskPtr = g_devMask;
    }
    int threadsPerBlock = 128;
    int blocks = (outDim * 32 + threadsPerBlock - 1) / threadsPerBlock;
    rudy_cuda_gemv_q4_0_kernel<<<blocks, threadsPerBlock, 0, g_stream>>>(
        d_x, (const RmdlBlockQ4_0_gpu*)d_w, d_y, inDim, outDim, devMaskPtr);
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_rmdl_gemv_q8_0_dev(const float* d_x, const void* d_w, float* d_y,
                                                 int inDim, int outDim, const unsigned char* h_mask) {
    if (!d_x || !d_w || !d_y || inDim <= 0 || outDim <= 0) return 0;
    if (g_stream == NULL) {
        if (cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking) != cudaSuccess) return 0;
    }
    const unsigned char* devMaskPtr = NULL;
    if (h_mask != NULL) {
        size_t maskBytes = (size_t)outDim;
        if (g_devMaskCap < maskBytes) {
            if (g_devMask) cudaFree(g_devMask);
            if (cudaMalloc(&g_devMask, maskBytes * 2) != cudaSuccess) return 0;
            g_devMaskCap = maskBytes * 2;
        }
        cudaMemcpyAsync(g_devMask, h_mask, maskBytes, cudaMemcpyHostToDevice, g_stream);
        devMaskPtr = g_devMask;
    }
    int threadsPerBlock = 128;
    int blocks = (outDim * 32 + threadsPerBlock - 1) / threadsPerBlock;
    rudy_cuda_gemv_q8_0_kernel<<<blocks, threadsPerBlock, 0, g_stream>>>(
        d_x, (const RmdlBlockQ8_0_gpu*)d_w, d_y, inDim, outDim, devMaskPtr);
    return 1;
}

// Download resident device vector to host (single sync point per token).
RUDY_CUDA_EXPORT int rudy_cuda_rmdl_fetch_y(const float* d_y, float* h_y, int n) {
    if (!d_y || !h_y || n <= 0) return 0;
    size_t bytes = (size_t)n * sizeof(float);
    if (!ensureAsyncPipe(bytes, bytes)) return 0;
    cudaMemcpyAsync(g_pinY, d_y, bytes, cudaMemcpyDeviceToHost, g_stream);
    cudaStreamSynchronize(g_stream);
    memcpy(h_y, g_pinY, bytes);
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_rmdl_sync(void) {
    if (g_stream == NULL) return 1;
    return (cudaStreamSynchronize(g_stream) == cudaSuccess) ? 1 : 0;
}

// Grouped GEMV: one H2D upload of shared x, N device GEMVs, N D2H downloads,
// ONE stream sync. Same numerics as N gemvQ4FastHH calls, minus (N-1)
// H2D copies and (N-1) syncs. isQ4 selects the Q4_0 vs Q8_0 kernel.
// h_ys[i]/outs[i]/masks[i] arrays have n entries; masks may be NULL.
static int gemvGroupHH(const float* h_x, int inDim,
                       const void** d_ws, float** h_ys, const int* outs,
                       const unsigned char** masks, int n, int isQ4) {
    if (!h_x || !d_ws || !h_ys || !outs || inDim <= 0 || n <= 0 || n > 16) return 0;
    size_t xBytes = (size_t)inDim * sizeof(float);
    size_t maxY = 0;
    for (int i = 0; i < n; i++) {
        if (!d_ws[i] || !h_ys[i] || outs[i] <= 0) return 0;
        size_t yb = (size_t)outs[i] * sizeof(float);
        if (yb > maxY) maxY = yb;
    }
    if (g_devXCap < xBytes) {
        if (g_devX) cudaFree(g_devX);
        if (cudaMalloc(&g_devX, xBytes * 2) != cudaSuccess) return 0;
        g_devXCap = xBytes * 2;
    }
    if (g_devYCap < maxY) {
        if (g_devY) cudaFree(g_devY);
        if (cudaMalloc(&g_devY, maxY * 2) != cudaSuccess) return 0;
        g_devYCap = maxY * 2;
    }
    if (!ensureAsyncPipe(xBytes, maxY)) return 0;

    memcpy(g_pinX, h_x, xBytes);
    cudaMemcpyAsync(g_devX, g_pinX, xBytes, cudaMemcpyHostToDevice, g_stream);

    // Per-member device outputs: N kernels + N async D2H, then ONE sync.
    // g_devY is reused as a staging slot of maxY; each member gets its own
    // device buffer so kernels can queue back-to-back without overwriting.
    // Pool of 4 covers the largest group (q/k/v = 3); realloc on growth.
    #define RMDL_GROUP_OUTS 4
    static float* g_grpY[RMDL_GROUP_OUTS] = { NULL, NULL, NULL, NULL };
    static size_t g_grpYCap[RMDL_GROUP_OUTS] = { 0, 0, 0, 0 };
    if (n > RMDL_GROUP_OUTS) return 0;
    for (int i = 0; i < n; i++) {
        size_t yb = (size_t)outs[i] * sizeof(float);
        if (g_grpYCap[i] < yb) {
            if (g_grpY[i]) cudaFree(g_grpY[i]);
            if (cudaMalloc(&g_grpY[i], yb * 2) != cudaSuccess) { g_grpY[i] = NULL; g_grpYCap[i] = 0; return 0; }
            g_grpYCap[i] = yb * 2;
        }
    }

    int threadsPerBlock = 128;
    size_t maxPin = 0;
    for (int i = 0; i < n; i++) {
        size_t yb = (size_t)outs[i] * sizeof(float);
        if (yb > maxPin) maxPin = yb;
    }
    if (!ensureAsyncPipe(xBytes, maxPin)) return 0;
    for (int i = 0; i < n; i++) {
        int outDim = outs[i];
        const unsigned char* devMaskPtr = NULL;
        if (masks && masks[i] != NULL) {
            size_t maskBytes = (size_t)outDim;
            if (g_devMaskCap < maskBytes) {
                if (g_devMask) cudaFree(g_devMask);
                if (cudaMalloc(&g_devMask, maskBytes * 2) != cudaSuccess) return 0;
                g_devMaskCap = maskBytes * 2;
            }
            cudaMemcpyAsync(g_devMask, masks[i], maskBytes, cudaMemcpyHostToDevice, g_stream);
            devMaskPtr = g_devMask;
        }
        int blocks = (outDim * 32 + threadsPerBlock - 1) / threadsPerBlock;
        if (isQ4) {
            rudy_cuda_gemv_q4_0_kernel<<<blocks, threadsPerBlock, 0, g_stream>>>(
                g_devX, (const RmdlBlockQ4_0_gpu*)d_ws[i], g_grpY[i], inDim, outDim, devMaskPtr);
        } else {
            rudy_cuda_gemv_q8_0_kernel<<<blocks, threadsPerBlock, 0, g_stream>>>(
                g_devX, (const RmdlBlockQ8_0_gpu*)d_ws[i], g_grpY[i], inDim, outDim, devMaskPtr);
        }
    }
    // One sync for the whole group; then N device->host copies (sync, since
    // kernels are done). Sync copies here avoid pinning-bookkeeping races
    // with the per-GEMV fast path sharing g_pinY.
    cudaStreamSynchronize(g_stream);
    for (int i = 0; i < n; i++) {
        size_t yBytes = (size_t)outs[i] * sizeof(float);
        cudaMemcpy(h_ys[i], g_grpY[i], yBytes, cudaMemcpyDeviceToHost);
    }
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_rmdl_gemv_q4_0_group(const float* h_x, int inDim,
                                                   const void** d_ws, float** h_ys,
                                                   const int* outs, const unsigned char** masks,
                                                   int n, int reserved) {
    (void)reserved;
    return gemvGroupHH(h_x, inDim, d_ws, h_ys, outs, masks, n, 1);
}

RUDY_CUDA_EXPORT int rudy_cuda_rmdl_gemv_q8_0_group(const float* h_x, int inDim,
                                                   const void** d_ws, float** h_ys,
                                                   const int* outs, const unsigned char** masks,
                                                   int n, int reserved) {
    (void)reserved;
    return gemvGroupHH(h_x, inDim, d_ws, h_ys, outs, masks, n, 0);
}

// Fast host->host GEMV core: caller guarantees h_x/h_y are pageable host
// pointers and d_w is a device pointer — no cudaPointerGetAttributes probing
// (~microseconds per query, previously 2x per GEMV x ~340 GEMVs/token).
// Returns 1 on success (y valid on return), 0 if async pipe unavailable.
static int gemvQ4FastHH(const float* h_x, const void* d_w, float* h_y,
                        int inDim, int outDim, const unsigned char* h_mask, int isQ4) {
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
    if (!ensureAsyncPipe(xBytes, yBytes)) return 0;

    memcpy(g_pinX, h_x, xBytes);
    const unsigned char* devMaskPtr = NULL;
    if (h_mask != NULL) {
        size_t maskBytes = (size_t)outDim;
        if (g_devMaskCap < maskBytes) {
            if (g_devMask) cudaFree(g_devMask);
            if (cudaMalloc(&g_devMask, maskBytes * 2) != cudaSuccess) return 0;
            g_devMaskCap = maskBytes * 2;
        }
        cudaMemcpyAsync(g_devMask, h_mask, maskBytes, cudaMemcpyHostToDevice, g_stream);
        devMaskPtr = g_devMask;
    }

    cudaMemcpyAsync(g_devX, g_pinX, xBytes, cudaMemcpyHostToDevice, g_stream);

    int threadsPerBlock = 128;
    int totalThreads = outDim * 32;
    int blocks = (totalThreads + threadsPerBlock - 1) / threadsPerBlock;

    if (isQ4) {
        rudy_cuda_gemv_q4_0_kernel<<<blocks, threadsPerBlock, 0, g_stream>>>(
            g_devX, (const RmdlBlockQ4_0_gpu*)d_w, g_devY, inDim, outDim, devMaskPtr);
    } else {
        rudy_cuda_gemv_q8_0_kernel<<<blocks, threadsPerBlock, 0, g_stream>>>(
            g_devX, (const RmdlBlockQ8_0_gpu*)d_w, g_devY, inDim, outDim, devMaskPtr);
    }
    cudaMemcpyAsync(g_pinY, g_devY, yBytes, cudaMemcpyDeviceToHost, g_stream);
    cudaStreamSynchronize(g_stream);
    memcpy(h_y, g_pinY, yBytes);
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_rmdl_gemv_q4_0_fast(const float* h_x, const void* d_w, float* h_y,
                                                  int inDim, int outDim, const unsigned char* h_mask) {
    if (!h_x || !d_w || !h_y || inDim <= 0 || outDim <= 0) return 0;
    return gemvQ4FastHH(h_x, d_w, h_y, inDim, outDim, h_mask, 1);
}

RUDY_CUDA_EXPORT int rudy_cuda_rmdl_gemv_q8_0_fast(const float* h_x, const void* d_w, float* h_y,
                                                  int inDim, int outDim, const unsigned char* h_mask) {
    if (!h_x || !d_w || !h_y || inDim <= 0 || outDim <= 0) return 0;
    return gemvQ4FastHH(h_x, d_w, h_y, inDim, outDim, h_mask, 0);
}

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
