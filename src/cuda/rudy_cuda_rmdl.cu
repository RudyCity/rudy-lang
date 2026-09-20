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
    int nb2 = nb >> 1;
    const RmdlBlockQ4_0_gpu* row = d_w + (size_t)warpId * (size_t)nb;

    float warp_acc = 0.0f;
    int b_offset = lane >> 4; // 0 for lanes 0..15, 1 for lanes 16..31
    int j = lane & 15;        // 0..15

    #pragma unroll 4
    for (int step = 0; step < nb2; step++) {
        int b_idx = (step << 1) + b_offset;

        float d_scale = __half2float(*reinterpret_cast<const half*>(&row[b_idx].d));
        unsigned char byteVal = row[b_idx].qs[j];

        float w0 = (float)((int)(byteVal & 0x0F) - 8);
        float w1 = (float)((int)(byteVal >> 4) - 8);

        size_t x_base = (size_t)b_idx * 32 + j;
        float x0 = __ldg(&d_x[x_base]);
        float x1 = __ldg(&d_x[x_base + 16]);

        warp_acc = fmaf(fmaf(w0, x0, w1 * x1), d_scale, warp_acc);
    }

    if (nb & 1) {
        int b_idx = nb - 1;
        float d_scale = __half2float(*reinterpret_cast<const half*>(&row[b_idx].d));
        int byteIdx = lane & 15;
        int shift = (lane < 16) ? 0 : 4;
        unsigned char byteVal = row[b_idx].qs[byteIdx];
        float x_val = __ldg(&d_x[(size_t)b_idx * 32 + lane]);
        float w = (float)(((int)(byteVal >> shift) & 0x0F)) - 8.0f;
        warp_acc = fmaf(w, x_val * d_scale, warp_acc);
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

__global__ void __launch_bounds__(128, 8) rudy_cuda_gemv_q4_0_qkv_fused_kernel(
    const float* __restrict__ d_x,
    const RmdlBlockQ4_0_gpu* __restrict__ d_wQ,
    const RmdlBlockQ4_0_gpu* __restrict__ d_wK,
    const RmdlBlockQ4_0_gpu* __restrict__ d_wV,
    float* __restrict__ d_q,
    float* __restrict__ d_k,
    float* __restrict__ d_v,
    int inDim, int qDim, int kvDim) {
    int warpId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;

    int totalOut = qDim + kvDim + kvDim;
    if (warpId >= totalOut) return;

    const RmdlBlockQ4_0_gpu* d_w;
    float* d_out;
    int outRow;

    if (warpId < qDim) {
        d_w = d_wQ;
        d_out = d_q;
        outRow = warpId;
    } else if (warpId < qDim + kvDim) {
        d_w = d_wK;
        d_out = d_k;
        outRow = warpId - qDim;
    } else {
        d_w = d_wV;
        d_out = d_v;
        outRow = warpId - (qDim + kvDim);
    }

    int nb = inDim >> 5;
    int nb2 = nb >> 1;
    const RmdlBlockQ4_0_gpu* row = d_w + (size_t)outRow * (size_t)nb;

    float warp_acc = 0.0f;
    int b_offset = lane >> 4;
    int j = lane & 15;

    #pragma unroll 4
    for (int step = 0; step < nb2; step++) {
        int b_idx = (step << 1) + b_offset;

        float d_scale = __half2float(*reinterpret_cast<const half*>(&row[b_idx].d));
        unsigned char byteVal = row[b_idx].qs[j];

        float w0 = (float)((int)(byteVal & 0x0F) - 8);
        float w1 = (float)((int)(byteVal >> 4) - 8);

        size_t x_base = (size_t)b_idx * 32 + j;
        float x0 = __ldg(&d_x[x_base]);
        float x1 = __ldg(&d_x[x_base + 16]);

        warp_acc = fmaf(fmaf(w0, x0, w1 * x1), d_scale, warp_acc);
    }

    if (nb & 1) {
        int b_idx = nb - 1;
        float d_scale = __half2float(*reinterpret_cast<const half*>(&row[b_idx].d));
        int byteIdx = lane & 15;
        int shift = (lane < 16) ? 0 : 4;
        unsigned char byteVal = row[b_idx].qs[byteIdx];
        float x_val = __ldg(&d_x[(size_t)b_idx * 32 + lane]);
        float w = (float)(((int)(byteVal >> shift) & 0x0F)) - 8.0f;
        warp_acc = fmaf(w, x_val * d_scale, warp_acc);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        warp_acc += __shfl_down_sync(0xFFFFFFFF, warp_acc, offset);
    }

    if (lane == 0) {
        d_out[outRow] = warp_acc;
    }
}

// Multi-Warp GEMV Q4_0: 2 Warps per Row, 2 Rows per Block (128 Threads, 100% SM Occupancy)
// Grid size: (outDim + 1) / 2 blocks
__global__ void __launch_bounds__(128, 12) rudy_cuda_gemv_q4_0_2warp_kernel(
    const float* __restrict__ d_x,
    const RmdlBlockQ4_0_gpu* __restrict__ d_w,
    float* __restrict__ d_y,
    int inDim, int outDim) {
    int warpId = threadIdx.x >> 5; // 0, 1, 2, 3
    int rowInBlock = warpId >> 1;  // 0 or 1
    int warpInRow  = warpId & 1;   // 0 or 1
    int rowId = (blockIdx.x << 1) + rowInBlock;
    if (rowId >= outDim) return;

    int lane = threadIdx.x & 31;        // 0..31
    int b_in_warp = lane >> 3;          // 0..3
    int g_lane = lane & 7;              // 0..7

    int nb = inDim >> 5;
    int half_nb = nb >> 1;
    int num_steps = half_nb >> 2;       // 8 steps for dim=2048!
    int warp_start_b = warpInRow * half_nb;

    const RmdlBlockQ4_0_gpu* row = d_w + (size_t)rowId * (size_t)nb;
    float warp_acc = 0.0f;

    #pragma unroll
    for (int step = 0; step < num_steps; step++) {
        int b = warp_start_b + (step << 2) + b_in_warp;
        float d_scale = __half2float(*reinterpret_cast<const half*>(&row[b].d));
        uint16_t qs16 = *reinterpret_cast<const uint16_t*>(&row[b].qs[g_lane * 2]);

        size_t b_off = (size_t)b * 32;
        float2 x_low  = *reinterpret_cast<const float2*>(&d_x[b_off + g_lane * 2]);
        float2 x_high = *reinterpret_cast<const float2*>(&d_x[b_off + 16 + g_lane * 2]);

        uint8_t byte0 = (uint8_t)(qs16 & 0xFF);
        uint8_t byte1 = (uint8_t)(qs16 >> 8);

        float w0 = (float)((int)(byte0 & 0x0F) - 8);
        float w1 = (float)((int)(byte0 >> 4) - 8);
        float w2 = (float)((int)(byte1 & 0x0F) - 8);
        float w3 = (float)((int)(byte1 >> 4) - 8);

        float sum4 = (w0 * x_low.x + w2 * x_low.y) + (w1 * x_high.x + w3 * x_high.y);
        warp_acc = fmaf(sum4, d_scale, warp_acc);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        warp_acc += __shfl_down_sync(0xFFFFFFFF, warp_acc, offset);
    }

    __shared__ float s_part[2][2];
    if (lane == 0) {
        s_part[rowInBlock][warpInRow] = warp_acc;
    }
    __syncthreads();

    if (warpInRow == 0 && lane == 0) {
        d_y[rowId] = s_part[rowInBlock][0] + s_part[rowInBlock][1];
    }
}

// Multi-Warp Fused QKV: 2 Warps per Row, 2 Rows per Block (128 Threads, 100% SM Occupancy)
// Grid size: (totalOut + 1) / 2 blocks
__global__ void __launch_bounds__(128, 12) rudy_cuda_gemv_q4_0_qkv_fused_2warp_kernel(
    const float* __restrict__ d_x,
    const RmdlBlockQ4_0_gpu* __restrict__ d_wQ,
    const RmdlBlockQ4_0_gpu* __restrict__ d_wK,
    const RmdlBlockQ4_0_gpu* __restrict__ d_wV,
    float* __restrict__ d_q,
    float* __restrict__ d_k,
    float* __restrict__ d_v,
    int inDim, int qDim, int kvDim) {
    int warpId = threadIdx.x >> 5; // 0, 1, 2, 3
    int rowInBlock = warpId >> 1;  // 0 or 1
    int warpInRow  = warpId & 1;   // 0 or 1
    int rowId = (blockIdx.x << 1) + rowInBlock;
    int totalOut = qDim + kvDim + kvDim;
    if (rowId >= totalOut) return;

    const RmdlBlockQ4_0_gpu* d_w;
    float* d_out;
    int outRow;

    if (rowId < qDim) {
        d_w = d_wQ;
        d_out = d_q;
        outRow = rowId;
    } else if (rowId < qDim + kvDim) {
        d_w = d_wK;
        d_out = d_k;
        outRow = rowId - qDim;
    } else {
        d_w = d_wV;
        d_out = d_v;
        outRow = rowId - (qDim + kvDim);
    }

    int lane = threadIdx.x & 31;
    int b_in_warp = lane >> 3;
    int g_lane = lane & 7;

    int nb = inDim >> 5;
    int half_nb = nb >> 1;
    int num_steps = half_nb >> 2;
    int warp_start_b = warpInRow * half_nb;

    const RmdlBlockQ4_0_gpu* row = d_w + (size_t)outRow * (size_t)nb;
    float warp_acc = 0.0f;

    #pragma unroll
    for (int step = 0; step < num_steps; step++) {
        int b = warp_start_b + (step << 2) + b_in_warp;
        float d_scale = __half2float(*reinterpret_cast<const half*>(&row[b].d));
        uint16_t qs16 = *reinterpret_cast<const uint16_t*>(&row[b].qs[g_lane * 2]);

        size_t b_off = (size_t)b * 32;
        float2 x_low  = *reinterpret_cast<const float2*>(&d_x[b_off + g_lane * 2]);
        float2 x_high = *reinterpret_cast<const float2*>(&d_x[b_off + 16 + g_lane * 2]);

        uint8_t byte0 = (uint8_t)(qs16 & 0xFF);
        uint8_t byte1 = (uint8_t)(qs16 >> 8);

        float w0 = (float)((int)(byte0 & 0x0F) - 8);
        float w1 = (float)((int)(byte0 >> 4) - 8);
        float w2 = (float)((int)(byte1 & 0x0F) - 8);
        float w3 = (float)((int)(byte1 >> 4) - 8);

        float sum4 = (w0 * x_low.x + w2 * x_low.y) + (w1 * x_high.x + w3 * x_high.y);
        warp_acc = fmaf(sum4, d_scale, warp_acc);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        warp_acc += __shfl_down_sync(0xFFFFFFFF, warp_acc, offset);
    }

    __shared__ float s_part[2][2];
    if (lane == 0) {
        s_part[rowInBlock][warpInRow] = warp_acc;
    }
    __syncthreads();

    if (warpInRow == 0 && lane == 0) {
        d_out[outRow] = s_part[rowInBlock][0] + s_part[rowInBlock][1];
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
    int nb2 = nb >> 1;
    const RmdlBlockQ8_0_gpu* row = d_w + (size_t)warpId * (size_t)nb;
    float warp_acc = 0.0f;

    int b_offset = lane >> 4;   // 0 for lanes 0..15, 1 for lanes 16..31
    int j2 = (lane & 15) << 1;  // 0, 2, 4, ..., 30

    #pragma unroll 4
    for (int step = 0; step < nb2; step++) {
        int b_idx = (step << 1) + b_offset;

        float d_scale = __half2float(*reinterpret_cast<const half*>(&row[b_idx].d));
        short q16 = *reinterpret_cast<const short*>(&row[b_idx].qs[j2]);
        int8_t q0 = (int8_t)(q16 & 0xFF);
        int8_t q1 = (int8_t)(q16 >> 8);

        size_t x_base = (size_t)b_idx * 32 + j2;
        float2 x01 = __ldg(reinterpret_cast<const float2*>(&d_x[x_base]));

        warp_acc = fmaf(fmaf((float)q0, x01.x, (float)q1 * x01.y), d_scale, warp_acc);
    }

    if (nb & 1) {
        int b_idx = nb - 1;
        float d_scale = __half2float(*reinterpret_cast<const half*>(&row[b_idx].d));
        float x_val = __ldg(&d_x[(size_t)b_idx * 32 + lane]);
        warp_acc = fmaf((float)row[b_idx].qs[lane], x_val * d_scale, warp_acc);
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

// Multi-Warp GEMV Q8_0: 4 Warps (128 Threads) per Row
// Grid size: outDim blocks (e.g. 130,560 blocks for LM Head)
// Block size: 128 threads (4 warps)
__global__ void __launch_bounds__(128, 8) rudy_cuda_gemv_q8_0_4warp_kernel(
    const float* __restrict__ d_x,
    const RmdlBlockQ8_0_gpu* __restrict__ d_w,
    float* __restrict__ d_y,
    int inDim, int outDim) {
    int rowId = blockIdx.x;
    if (rowId >= outDim) return;

    int warpInBlock = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int nb = inDim >> 5;
    int qtr_nb = nb >> 2;
    int warp_start_b = warpInBlock * qtr_nb;

    const RmdlBlockQ8_0_gpu* row = d_w + (size_t)rowId * (size_t)nb;
    float warp_acc = 0.0f;

    if ((qtr_nb & 1) == 0) {
        int b_offset = lane >> 4;
        int j2 = (lane & 15) << 1;
        int qtr_nb2 = qtr_nb >> 1;

        #pragma unroll 4
        for (int step = 0; step < qtr_nb2; step++) {
            int b_idx = warp_start_b + (step << 1) + b_offset;

            float d_scale = __half2float(*reinterpret_cast<const half*>(&row[b_idx].d));
            short q16 = *reinterpret_cast<const short*>(&row[b_idx].qs[j2]);
            int8_t q0 = (int8_t)(q16 & 0xFF);
            int8_t q1 = (int8_t)(q16 >> 8);

            size_t x_base = (size_t)b_idx * 32 + j2;
            float2 x01 = __ldg(reinterpret_cast<const float2*>(&d_x[x_base]));

            warp_acc = fmaf(fmaf((float)q0, x01.x, (float)q1 * x01.y), d_scale, warp_acc);
        }
    } else {
        #pragma unroll 4
        for (int step = 0; step < qtr_nb; step++) {
            int b = warp_start_b + step;
            float d_scale = __half2float(*reinterpret_cast<const half*>(&row[b].d));
            int8_t q = row[b].qs[lane];
            float x = __ldg(&d_x[(size_t)b * 32 + lane]);
            warp_acc = fmaf((float)q * d_scale, x, warp_acc);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        warp_acc += __shfl_down_sync(0xFFFFFFFF, warp_acc, offset);
    }

    __shared__ float s_part[4];
    if (lane == 0) {
        s_part[warpInBlock] = warp_acc;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        d_y[rowId] = s_part[0] + s_part[1] + s_part[2] + s_part[3];
    }
}

// Multi-Warp GEMV Q8_0: 2 Warps (64 Threads) per Row
__global__ void __launch_bounds__(64, 16) rudy_cuda_gemv_q8_0_2warp_kernel(
    const float* __restrict__ d_x,
    const RmdlBlockQ8_0_gpu* __restrict__ d_w,
    float* __restrict__ d_y,
    int inDim, int outDim) {
    int rowId = blockIdx.x;
    if (rowId >= outDim) return;

    int warpInBlock = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int nb = inDim >> 5;
    int half_nb = nb >> 1;
    int warp_start_b = warpInBlock * half_nb;

    const RmdlBlockQ8_0_gpu* row = d_w + (size_t)rowId * (size_t)nb;
    float warp_acc = 0.0f;

    if ((half_nb & 1) == 0) {
        int b_offset = lane >> 4;
        int j2 = (lane & 15) << 1;
        int half_nb2 = half_nb >> 1;

        #pragma unroll 4
        for (int step = 0; step < half_nb2; step++) {
            int b_idx = warp_start_b + (step << 1) + b_offset;

            float d_scale = __half2float(*reinterpret_cast<const half*>(&row[b_idx].d));
            short q16 = *reinterpret_cast<const short*>(&row[b_idx].qs[j2]);
            int8_t q0 = (int8_t)(q16 & 0xFF);
            int8_t q1 = (int8_t)(q16 >> 8);

            size_t x_base = (size_t)b_idx * 32 + j2;
            float2 x01 = __ldg(reinterpret_cast<const float2*>(&d_x[x_base]));

            warp_acc = fmaf(fmaf((float)q0, x01.x, (float)q1 * x01.y), d_scale, warp_acc);
        }
    } else {
        #pragma unroll 4
        for (int step = 0; step < half_nb; step++) {
            int b = warp_start_b + step;
            float d_scale = __half2float(*reinterpret_cast<const half*>(&row[b].d));
            int8_t q = row[b].qs[lane];
            float x = __ldg(&d_x[(size_t)b * 32 + lane]);
            warp_acc = fmaf((float)q * d_scale, x, warp_acc);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        warp_acc += __shfl_down_sync(0xFFFFFFFF, warp_acc, offset);
    }

    __shared__ float s_part[2];
    if (lane == 0) {
        s_part[warpInBlock] = warp_acc;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        d_y[rowId] = s_part[0] + s_part[1];
    }
}

// Ultra-Fast Coalesced Q8_0 GEMV: 1 Warp per Row, 8 Rows (256 Threads) per Block
// Shared memory cached d_x vector, 100% Coalesced reads, Zero Bank Conflicts
__global__ void __launch_bounds__(256, 4) rudy_cuda_gemv_q8_0_coalesced_kernel(
    const float* __restrict__ d_x,
    const RmdlBlockQ8_0_gpu* __restrict__ d_w,
    float* __restrict__ d_y,
    int inDim, int outDim) {
    extern __shared__ float s_x[];
    for (int i = threadIdx.x; i < inDim; i += blockDim.x) {
        s_x[i] = d_x[i];
    }
    __syncthreads();

    int rowId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (rowId >= outDim) return;

    int nb = inDim >> 5;
    const RmdlBlockQ8_0_gpu* row = d_w + (size_t)rowId * (size_t)nb;
    float warp_acc = 0.0f;

    #pragma unroll 8
    for (int b = 0; b < nb; b++) {
        float d_scale = (lane == 0) ? __half2float(*reinterpret_cast<const half*>(&row[b].d)) : 0.0f;
        d_scale = __shfl_sync(0xFFFFFFFF, d_scale, 0);
        float qf = (float)row[b].qs[lane];
        float x = s_x[(size_t)b * 32 + lane];
        warp_acc = fmaf(qf * x, d_scale, warp_acc);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        warp_acc += __shfl_down_sync(0xFFFFFFFF, warp_acc, offset);
    }

    if (lane == 0) {
        d_y[rowId] = warp_acc;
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
    static float* g_grpPinY[RMDL_GROUP_OUTS] = { NULL, NULL, NULL, NULL };
    static size_t g_grpPinYCap[RMDL_GROUP_OUTS] = { 0, 0, 0, 0 };
    if (n > RMDL_GROUP_OUTS) return 0;
    for (int i = 0; i < n; i++) {
        size_t yb = (size_t)outs[i] * sizeof(float);
        if (g_grpYCap[i] < yb) {
            if (g_grpY[i]) cudaFree(g_grpY[i]);
            if (cudaMalloc(&g_grpY[i], yb * 2) != cudaSuccess) { g_grpY[i] = NULL; g_grpYCap[i] = 0; return 0; }
            g_grpYCap[i] = yb * 2;
        }
        if (g_grpPinYCap[i] < yb) {
            if (g_grpPinY[i]) cudaFreeHost(g_grpPinY[i]);
            if (cudaHostAlloc((void**)&g_grpPinY[i], yb * 2, cudaHostAllocDefault) != cudaSuccess) {
                g_grpPinY[i] = NULL; g_grpPinYCap[i] = 0;
            } else {
                g_grpPinYCap[i] = yb * 2;
            }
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
    // Pipelined async D2H copies via pinned host memory + single sync barrier
    int usePin = 1;
    for (int i = 0; i < n; i++) {
        if (!g_grpPinY[i] || g_grpPinYCap[i] < (size_t)outs[i] * sizeof(float)) { usePin = 0; break; }
    }
    if (usePin) {
        for (int i = 0; i < n; i++) {
            size_t yBytes = (size_t)outs[i] * sizeof(float);
            cudaMemcpyAsync(g_grpPinY[i], g_grpY[i], yBytes, cudaMemcpyDeviceToHost, g_stream);
        }
        cudaStreamSynchronize(g_stream);
        for (int i = 0; i < n; i++) {
            size_t yBytes = (size_t)outs[i] * sizeof(float);
            memcpy(h_ys[i], g_grpPinY[i], yBytes);
        }
    } else {
        cudaStreamSynchronize(g_stream);
        for (int i = 0; i < n; i++) {
            size_t yBytes = (size_t)outs[i] * sizeof(float);
            cudaMemcpy(h_ys[i], g_grpY[i], yBytes, cudaMemcpyDeviceToHost);
        }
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

// ------------------------------------------------------------------------------
// Resident GPU FFN Engine (Gate + Up -> SwiGLU -> Down in VRAM)
// Eliminates intermediate host round-trips for the heaviest 80% of layer weights.
// ------------------------------------------------------------------------------

static float* g_devFfnSwiglu = NULL;
static size_t g_devFfnSwigluCap = 0;
static float* g_devFfnOut = NULL;
static size_t g_devFfnOutCap = 0;

__global__ void __launch_bounds__(128, 8) rudy_cuda_gemv_q4_0_gate_up_swiglu_kernel(
    const float* __restrict__ d_x,
    const RmdlBlockQ4_0_gpu* __restrict__ d_wGate,
    const RmdlBlockQ4_0_gpu* __restrict__ d_wUp,
    float* __restrict__ d_swiglu_out,
    int inDim, int ffnDim, float alpha, float sparsity_threshold = 0.0f) {
    int warpId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;

    if (warpId >= ffnDim) return;

    int nb = inDim >> 5;
    int nb2 = nb >> 1;
    const RmdlBlockQ4_0_gpu* rowGate = d_wGate + (size_t)warpId * (size_t)nb;
    const RmdlBlockQ4_0_gpu* rowUp   = d_wUp   + (size_t)warpId * (size_t)nb;

    float acc_gate = 0.0f;
    float acc_up   = 0.0f;
    int b_offset = lane >> 4;
    int j = lane & 15;

    #pragma unroll 4
    for (int step = 0; step < nb2; step++) {
        int b_idx = (step << 1) + b_offset;

        float d_gate = __half2float(*reinterpret_cast<const half*>(&rowGate[b_idx].d));
        float d_up   = __half2float(*reinterpret_cast<const half*>(&rowUp[b_idx].d));

        unsigned char qGate = rowGate[b_idx].qs[j];
        unsigned char qUp   = rowUp[b_idx].qs[j];

        float wg0 = (float)((int)(qGate & 0x0F) - 8);
        float wg1 = (float)((int)(qGate >> 4) - 8);
        float wu0 = (float)((int)(qUp   & 0x0F) - 8);
        float wu1 = (float)((int)(qUp   >> 4) - 8);

        size_t x_base = (size_t)b_idx * 32 + j;
        float x0 = __ldg(&d_x[x_base]);
        float x1 = __ldg(&d_x[x_base + 16]);

        acc_gate = fmaf(fmaf(wg0, x0, wg1 * x1), d_gate, acc_gate);
        acc_up   = fmaf(fmaf(wu0, x0, wu1 * x1), d_up,   acc_up);
    }

    if (nb & 1) {
        int b_idx = nb - 1;
        float d_gate = __half2float(*reinterpret_cast<const half*>(&rowGate[b_idx].d));
        float d_up   = __half2float(*reinterpret_cast<const half*>(&rowUp[b_idx].d));
        int byteIdx = lane & 15;
        int shift = (lane < 16) ? 0 : 4;
        unsigned char byteGate = rowGate[b_idx].qs[byteIdx];
        unsigned char byteUp   = rowUp[b_idx].qs[byteIdx];
        float x_val = __ldg(&d_x[(size_t)b_idx * 32 + lane]);
        float wg = (float)(((int)(byteGate >> shift) & 0x0F)) - 8.0f;
        float wu = (float)(((int)(byteUp   >> shift) & 0x0F)) - 8.0f;
        acc_gate = fmaf(wg, x_val * d_gate, acc_gate);
        acc_up   = fmaf(wu, x_val * d_up,   acc_up);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc_gate += __shfl_down_sync(0xFFFFFFFF, acc_gate, offset);
        acc_up   += __shfl_down_sync(0xFFFFFFFF, acc_up, offset);
    }

    if (lane == 0) {
        float silu_g = (acc_gate < -10.0f) ? 0.0f : ((acc_gate > 10.0f) ? acc_gate : (acc_gate / (1.0f + __expf(-acc_gate))));
        float z = silu_g * acc_up;
        float out_val = z;
        if (alpha > 0.0f) {
            float dendMod = 1.0f + alpha * tanhf(z);
            out_val = z * dendMod;
        }
        if (sparsity_threshold > 0.0f && fabsf(out_val) < sparsity_threshold) {
            d_swiglu_out[warpId] = 0.0f;
        } else {
            d_swiglu_out[warpId] = out_val;
        }
    }
}

// Multi-Warp Fused Gate + Up + SwiGLU: 2 Warps per Row, 2 Rows per Block (128 Threads, 100% SM Occupancy)
// Grid size: (ffnDim + 1) / 2 blocks
// Block size: 128 threads (4 warps)
__global__ void __launch_bounds__(128, 12) rudy_cuda_gemv_q4_0_gate_up_swiglu_2warp_kernel(
    const float* __restrict__ d_x,
    const RmdlBlockQ4_0_gpu* __restrict__ d_wGate,
    const RmdlBlockQ4_0_gpu* __restrict__ d_wUp,
    float* __restrict__ d_swiglu_out,
    int inDim, int ffnDim, float alpha, float sparsity_threshold = 0.0f) {
    int warpId = threadIdx.x >> 5; // 0, 1, 2, 3
    int rowInBlock = warpId >> 1;  // 0 or 1
    int warpInRow  = warpId & 1;   // 0 or 1
    int rowId = (blockIdx.x << 1) + rowInBlock;
    if (rowId >= ffnDim) return;

    int lane = threadIdx.x & 31;
    int b_in_warp = lane >> 3;
    int g_lane = lane & 7;

    int nb = inDim >> 5;
    int half_nb = nb >> 1;
    int num_steps = half_nb >> 2;
    int warp_start_b = warpInRow * half_nb;

    const RmdlBlockQ4_0_gpu* rowGate = d_wGate + (size_t)rowId * (size_t)nb;
    const RmdlBlockQ4_0_gpu* rowUp   = d_wUp   + (size_t)rowId * (size_t)nb;

    float acc_gate = 0.0f;
    float acc_up   = 0.0f;

    #pragma unroll
    for (int step = 0; step < num_steps; step++) {
        int b = warp_start_b + (step << 2) + b_in_warp;

        float d_gate = __half2float(*reinterpret_cast<const half*>(&rowGate[b].d));
        float d_up   = __half2float(*reinterpret_cast<const half*>(&rowUp[b].d));

        uint16_t qGate16 = *reinterpret_cast<const uint16_t*>(&rowGate[b].qs[g_lane * 2]);
        uint16_t qUp16   = *reinterpret_cast<const uint16_t*>(&rowUp[b].qs[g_lane * 2]);

        size_t b_off = (size_t)b * 32;
        float2 x_low  = *reinterpret_cast<const float2*>(&d_x[b_off + g_lane * 2]);
        float2 x_high = *reinterpret_cast<const float2*>(&d_x[b_off + 16 + g_lane * 2]);

        uint8_t gb0 = (uint8_t)(qGate16 & 0xFF);
        uint8_t gb1 = (uint8_t)(qGate16 >> 8);
        float wg0 = (float)((int)(gb0 & 0x0F) - 8);
        float wg1 = (float)((int)(gb0 >> 4) - 8);
        float wg2 = (float)((int)(gb1 & 0x0F) - 8);
        float wg3 = (float)((int)(gb1 >> 4) - 8);

        uint8_t ub0 = (uint8_t)(qUp16 & 0xFF);
        uint8_t ub1 = (uint8_t)(qUp16 >> 8);
        float wu0 = (float)((int)(ub0 & 0x0F) - 8);
        float wu1 = (float)((int)(ub0 >> 4) - 8);
        float wu2 = (float)((int)(ub1 & 0x0F) - 8);
        float wu3 = (float)((int)(ub1 >> 4) - 8);

        float sum_g = (wg0 * x_low.x + wg2 * x_low.y) + (wg1 * x_high.x + wg3 * x_high.y);
        float sum_u = (wu0 * x_low.x + wu2 * x_low.y) + (wu1 * x_high.x + wu3 * x_high.y);

        acc_gate = fmaf(sum_g, d_gate, acc_gate);
        acc_up   = fmaf(sum_u, d_up,   acc_up);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc_gate += __shfl_down_sync(0xFFFFFFFF, acc_gate, offset);
        acc_up   += __shfl_down_sync(0xFFFFFFFF, acc_up, offset);
    }

    __shared__ float s_gate[2][2];
    __shared__ float s_up[2][2];
    if (lane == 0) {
        s_gate[rowInBlock][warpInRow] = acc_gate;
        s_up[rowInBlock][warpInRow]   = acc_up;
    }
    __syncthreads();

    if (warpInRow == 0 && lane == 0) {
        float total_gate = s_gate[rowInBlock][0] + s_gate[rowInBlock][1];
        float total_up   = s_up[rowInBlock][0] + s_up[rowInBlock][1];
        float silu_g = (total_gate < -10.0f) ? 0.0f : ((total_gate > 10.0f) ? total_gate : (total_gate / (1.0f + __expf(-total_gate))));
        float z = silu_g * total_up;
        float out_val = z;
        if (alpha > 0.0f) {
            float dendMod = 1.0f + alpha * tanhf(z);
            out_val = z * dendMod;
        }
        if (sparsity_threshold > 0.0f && fabsf(out_val) < sparsity_threshold) {
            d_swiglu_out[rowId] = 0.0f;
        } else {
            d_swiglu_out[rowId] = out_val;
        }
    }
}

// Multi-Warp FFN Down Projection: 2 Warps per Row
// Cooperatively compute a row of size inDim (e.g. 6144 = 192 blocks).
// Warp 0 processes blocks 0 .. (nb/2 - 1).
// Warp 1 processes blocks (nb/2) .. (nb - 1).
// Grid: outDim blocks (e.g. 2048 blocks).
// Block: 64 threads (2 warps).
__global__ void __launch_bounds__(64, 16) rudy_cuda_gemv_q4_0_down_2warp_kernel(
    const float* __restrict__ d_x,
    const RmdlBlockQ4_0_gpu* __restrict__ d_wDown,
    float* __restrict__ d_out,
    int inDim, int outDim) {
    int rowId = blockIdx.x;
    if (rowId >= outDim) return;

    int warpInBlock = threadIdx.x >> 5; // 0 or 1
    int lane = threadIdx.x & 31;        // 0..31
    int b_in_warp = lane >> 3;          // 0..3
    int g_lane = lane & 7;              // 0..7

    int nb = inDim >> 5;
    int half_nb = nb >> 1; // e.g. 192 / 2 = 96 blocks per warp
    int num_steps = half_nb >> 2;

    const RmdlBlockQ4_0_gpu* row = d_wDown + (size_t)rowId * (size_t)nb;
    int warp_start_b = warpInBlock * half_nb;

    float warp_acc = 0.0f;

    #pragma unroll
    for (int step = 0; step < num_steps; step++) {
        int b = warp_start_b + (step << 2) + b_in_warp;

        size_t b_off = (size_t)b * 32;
        float2 x_low  = *reinterpret_cast<const float2*>(&d_x[b_off + g_lane * 2]);
        float2 x_high = *reinterpret_cast<const float2*>(&d_x[b_off + 16 + g_lane * 2]);

        if (x_low.x == 0.0f && x_low.y == 0.0f && x_high.x == 0.0f && x_high.y == 0.0f) {
            continue;
        }

        float d_scale = __half2float(*reinterpret_cast<const half*>(&row[b].d));
        uint16_t qs16 = *reinterpret_cast<const uint16_t*>(&row[b].qs[g_lane * 2]);

        uint8_t byte0 = (uint8_t)(qs16 & 0xFF);
        uint8_t byte1 = (uint8_t)(qs16 >> 8);

        float w0 = (float)((int)(byte0 & 0x0F) - 8);
        float w1 = (float)((int)(byte0 >> 4) - 8);
        float w2 = (float)((int)(byte1 & 0x0F) - 8);
        float w3 = (float)((int)(byte1 >> 4) - 8);

        float sum4 = (w0 * x_low.x + w2 * x_low.y) + (w1 * x_high.x + w3 * x_high.y);
        warp_acc = fmaf(sum4, d_scale, warp_acc);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        warp_acc += __shfl_down_sync(0xFFFFFFFF, warp_acc, offset);
    }

    __shared__ float s_part;
    if (warpInBlock == 1 && lane == 0) {
        s_part = warp_acc;
    }
    __syncthreads();

    if (warpInBlock == 0 && lane == 0) {
        d_out[rowId] = warp_acc + s_part;
    }
}

// Multi-Warp FFN Down Projection: 4 Warps per Row
// Grid: outDim blocks (e.g. 2048 blocks).
// Block: 128 threads (4 warps).
__global__ void __launch_bounds__(128, 12) rudy_cuda_gemv_q4_0_down_4warp_kernel(
    const float* __restrict__ d_x,
    const RmdlBlockQ4_0_gpu* __restrict__ d_wDown,
    float* __restrict__ d_out,
    int inDim, int outDim) {
    int rowId = blockIdx.x;
    if (rowId >= outDim) return;

    int warpInBlock = threadIdx.x >> 5; // 0, 1, 2, 3
    int lane = threadIdx.x & 31;
    int b_in_warp = lane >> 3;
    int g_lane = lane & 7;

    int nb = inDim >> 5;
    int quarter_nb = nb >> 2;            // e.g. 192 / 4 = 48 blocks per warp
    int num_steps = quarter_nb >> 2;     // 48 / 4 = 12 steps per warp!
    int warp_start_b = warpInBlock * quarter_nb;

    const RmdlBlockQ4_0_gpu* row = d_wDown + (size_t)rowId * (size_t)nb;
    float warp_acc = 0.0f;

    #pragma unroll
    for (int step = 0; step < num_steps; step++) {
        int b = warp_start_b + (step << 2) + b_in_warp;

        size_t b_off = (size_t)b * 32;
        float2 x_low  = *reinterpret_cast<const float2*>(&d_x[b_off + g_lane * 2]);
        float2 x_high = *reinterpret_cast<const float2*>(&d_x[b_off + 16 + g_lane * 2]);

        if (x_low.x == 0.0f && x_low.y == 0.0f && x_high.x == 0.0f && x_high.y == 0.0f) {
            continue;
        }

        float d_scale = __half2float(*reinterpret_cast<const half*>(&row[b].d));
        uint16_t qs16 = *reinterpret_cast<const uint16_t*>(&row[b].qs[g_lane * 2]);

        uint8_t byte0 = (uint8_t)(qs16 & 0xFF);
        uint8_t byte1 = (uint8_t)(qs16 >> 8);

        float w0 = (float)((int)(byte0 & 0x0F) - 8);
        float w1 = (float)((int)(byte0 >> 4) - 8);
        float w2 = (float)((int)(byte1 & 0x0F) - 8);
        float w3 = (float)((int)(byte1 >> 4) - 8);

        float sum4 = (w0 * x_low.x + w2 * x_low.y) + (w1 * x_high.x + w3 * x_high.y);
        warp_acc = fmaf(sum4, d_scale, warp_acc);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        warp_acc += __shfl_down_sync(0xFFFFFFFF, warp_acc, offset);
    }

    __shared__ float s_part[4];
    if (lane == 0) {
        s_part[warpInBlock] = warp_acc;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        d_out[rowId] = s_part[0] + s_part[1] + s_part[2] + s_part[3];
    }
}

RUDY_CUDA_EXPORT int rudy_cuda_rmdl_ffn_q4_0(const float* h_norm,
                                            const void* d_wGate, const void* d_wUp, const void* d_wDown,
                                            float* h_out, int inDim, int ffnDim, float dendAlpha) {
    if (!h_norm || !d_wGate || !d_wUp || !d_wDown || !h_out || inDim <= 0 || ffnDim <= 0) return 0;
    size_t xBytes = (size_t)inDim * sizeof(float);
    size_t ffnBytes = (size_t)ffnDim * sizeof(float);

    if (g_stream == NULL) {
        if (cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking) != cudaSuccess) return 0;
    }
    if (g_devXCap < xBytes) {
        if (g_devX) cudaFree(g_devX);
        if (cudaMalloc(&g_devX, xBytes * 2) != cudaSuccess) return 0;
        g_devXCap = xBytes * 2;
    }
    if (g_devFfnSwigluCap < ffnBytes) {
        if (g_devFfnSwiglu) cudaFree(g_devFfnSwiglu);
        if (cudaMalloc(&g_devFfnSwiglu, ffnBytes * 2) != cudaSuccess) return 0;
        g_devFfnSwigluCap = ffnBytes * 2;
    }
    if (g_devFfnOutCap < xBytes) {
        if (g_devFfnOut) cudaFree(g_devFfnOut);
        if (cudaMalloc(&g_devFfnOut, xBytes * 2) != cudaSuccess) return 0;
        g_devFfnOutCap = xBytes * 2;
    }
    if (!ensureAsyncPipe(xBytes, xBytes)) return 0;

    // 1. Stage input into pinned memory and copy H2D
    memcpy(g_pinX, h_norm, xBytes);
    cudaMemcpyAsync(g_devX, g_pinX, xBytes, cudaMemcpyHostToDevice, g_stream);

    int threadsPerBlock = 128;

    // 2. Launch Fused Gate + Up + SwiGLU GEMV: d_devX (inDim) -> g_devFfnSwiglu (ffnDim)
    int blocksFfn = (ffnDim * 32 + threadsPerBlock - 1) / threadsPerBlock;
    rudy_cuda_gemv_q4_0_gate_up_swiglu_kernel<<<blocksFfn, threadsPerBlock, 0, g_stream>>>(
        g_devX, (const RmdlBlockQ4_0_gpu*)d_wGate, (const RmdlBlockQ4_0_gpu*)d_wUp,
        g_devFfnSwiglu, inDim, ffnDim, dendAlpha);

    // 3. Launch Down GEMV: g_devFfnSwiglu (ffnDim) -> g_devFfnOut (inDim)
    if ((ffnDim % 64) == 0) {
        rudy_cuda_gemv_q4_0_down_2warp_kernel<<<inDim, 64, 0, g_stream>>>(
            g_devFfnSwiglu, (const RmdlBlockQ4_0_gpu*)d_wDown, g_devFfnOut, ffnDim, inDim);
    } else {
        int blocksOut = (inDim * 32 + threadsPerBlock - 1) / threadsPerBlock;
        rudy_cuda_gemv_q4_0_kernel<<<blocksOut, threadsPerBlock, 0, g_stream>>>(
            g_devFfnSwiglu, (const RmdlBlockQ4_0_gpu*)d_wDown, g_devFfnOut, ffnDim, inDim, NULL);
    }

    // 4. Async D2H of final FFN output into pinned memory + single sync
    cudaMemcpyAsync(g_pinY, g_devFfnOut, xBytes, cudaMemcpyDeviceToHost, g_stream);
    cudaStreamSynchronize(g_stream);
    memcpy(h_out, g_pinY, xBytes);
    return 1;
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
    cudaError_t err = cudaMalloc(&devPtr, bytes);
    if (err == cudaSuccess) {
        return devPtr;
    }
    fprintf(stderr, "[CUDA_MALLOC_FAIL] bytes=%zu: %s (code %d)\n", bytes, cudaGetErrorString(err), (int)err);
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

static cudaStream_t g_uploadStream = NULL;

RUDY_CUDA_EXPORT int rudy_cuda_rmdl_upload_async(void* devDst, const void* hostSrc, size_t bytes) {
    if (!devDst || !hostSrc || bytes == 0) return 0;
    if (g_uploadStream == NULL) {
        if (cudaStreamCreateWithFlags(&g_uploadStream, cudaStreamNonBlocking) != cudaSuccess) {
            return (cudaMemcpy(devDst, hostSrc, bytes, cudaMemcpyHostToDevice) == cudaSuccess) ? 1 : 0;
        }
    }
    return (cudaMemcpyAsync(devDst, hostSrc, bytes, cudaMemcpyHostToDevice, g_uploadStream) == cudaSuccess) ? 1 : 0;
}

RUDY_CUDA_EXPORT int rudy_cuda_rmdl_upload_sync(void) {
    if (g_uploadStream != NULL) {
        cudaError_t err = cudaStreamSynchronize(g_uploadStream);
        return (err == cudaSuccess) ? 1 : 0;
    }
    return (cudaDeviceSynchronize() == cudaSuccess) ? 1 : 0;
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

// ------------------------------------------------------------------------------
// Full VRAM Resident Transformer Engine (Zero Intermediate CPU-GPU Syncs)
// ------------------------------------------------------------------------------

struct RmdlResidentGpuContext {
    int initialized;
    int n_layers;
    int max_seq_len;
    int dim;
    int n_heads;
    int n_kv_heads;
    int head_dim;
    int kv_dim;
    int rope_dim;
    int ffn_dim;
    int vocab_size;
    float norm_eps;
    float rope_theta;
    float scale_res;
    float scale_embd;
    float scale_lmhead;
    int has_qk_norm;

    // Resident activation buffers
    float* d_h;
    float* d_norm;
    float* d_q;
    float* d_k;
    float* d_v;
    float* d_attn_out;
    float* d_ffn_swiglu;
    float* d_ffn_out;
    float* d_logits;

    // Resident KV Cache
    float* d_k_cache;
    float* d_v_cache;

    // Resident Layer Norm weights
    float* d_norms_arena;
    float** d_attn_norms;
    float** d_ffn_norms;
    float** d_q_norms;
    float** d_k_norms;
    float* d_out_norm;

    // Registered Layer Projections & Flags (All 42 layers callable in 1 GPU dispatch)
    const void** d_wQ;
    const void** d_wK;
    const void** d_wV;
    const void** d_wOut;
    const void** d_wGate;
    const void** d_wUp;
    const void** d_wDown;
    float* layer_dend_alpha;
    int* layer_is_out_q4;
    int* layer_is_down_q4;

    const void* d_lmhead;
    int is_lmhead_q4;
    const void* d_embd;
    int is_embd_q8;

    // CUDA Graph hardware acceleration
    cudaGraph_t graph;
    cudaGraphExec_t graphExec;
    cudaGraph_t graphPrefill;
    cudaGraphExec_t graphExecPrefill;
    int graph_captured;

    int* d_pos;
    int64_t* d_tokenId;
    int* h_pinPos;
    int64_t* h_pinTokenId;

    // Fast Batch Prefill Buffers (Single H2D upload, Zero CPU-GPU sync bubble)
    int64_t* d_prefillTokens;
    int* d_prefillPos;
    int64_t* h_pinPrefillTokens;
    int* h_pinPrefillPos;
    int prefill_cap;

    // Hardware Batched Prefill Activation Buffers (Up to 32 tokens, ~2MB total)
    float* d_batch_h;
    float* d_batch_norm;
    float* d_batch_q;
    float* d_batch_k;
    float* d_batch_v;
    float* d_batch_attn_out;
    float* d_batch_swiglu;
    float* d_batch_ffn_out;
    int batch_cap;

    // Passive-Active Architecture Controls
    float neuron_sparsity_threshold;
    uint64_t layer_skip_mask;
    int layer_skip_interval;
    int early_exit_layer;
};

static RmdlResidentGpuContext g_resGpu = { 0 };

__global__ void rudy_cuda_rmsnorm_dev_kernel(const float* __restrict__ x,
                                             const float* __restrict__ w,
                                             float* __restrict__ out,
                                             int dim, float eps) {
    int lane = threadIdx.x & 31;
    int warpId = threadIdx.x >> 5;
    int numWarps = blockDim.x >> 5;

    __shared__ float s_warp_sums[32];

    float sum_sq = 0.0f;
    if ((dim & 3) == 0) {
        int dim4 = dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
            float4 val = __ldg(&x4[i]);
            sum_sq = fmaf(val.x, val.x, fmaf(val.y, val.y, fmaf(val.z, val.z, fmaf(val.w, val.w, sum_sq))));
        }
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            float val = x[i];
            sum_sq += val * val;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_down_sync(0xFFFFFFFF, sum_sq, off);
    }

    if (lane == 0) {
        s_warp_sums[warpId] = sum_sq;
    }
    __syncthreads();

    if (warpId == 0) {
        float block_sum = (lane < numWarps) ? s_warp_sums[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            block_sum += __shfl_down_sync(0xFFFFFFFF, block_sum, off);
        }
        if (lane == 0) {
            s_warp_sums[0] = rsqrtf(block_sum / (float)dim + eps);
        }
    }
    __syncthreads();

    float scale = s_warp_sums[0];
    if ((dim & 3) == 0) {
        int dim4 = dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* out4 = reinterpret_cast<float4*>(out);
        if (w != NULL) {
            const float4* w4 = reinterpret_cast<const float4*>(w);
            for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
                float4 val = __ldg(&x4[i]);
                float4 weight = __ldg(&w4[i]);
                out4[i] = make_float4(val.x * scale * weight.x,
                                      val.y * scale * weight.y,
                                      val.z * scale * weight.z,
                                      val.w * scale * weight.w);
            }
        } else {
            for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
                float4 val = __ldg(&x4[i]);
                out4[i] = make_float4(val.x * scale,
                                      val.y * scale,
                                      val.z * scale,
                                      val.w * scale);
            }
        }
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            float weight = (w != NULL) ? w[i] : 1.0f;
            out[i] = x[i] * scale * weight;
        }
    }
}

__global__ void rudy_cuda_residual_rmsnorm_dev_kernel(
    float* __restrict__ h,
    const float* __restrict__ res,
    const float* __restrict__ w,
    float* __restrict__ out,
    int dim, float scale_res, float eps) {
    int lane = threadIdx.x & 31;
    int warpId = threadIdx.x >> 5;
    int numWarps = blockDim.x >> 5;

    __shared__ float s_warp_sums[32];

    float sum_sq = 0.0f;
    if ((dim & 3) == 0) {
        int dim4 = dim >> 2;
        float4* h4 = reinterpret_cast<float4*>(h);
        if (res != NULL) {
            const float4* res4 = reinterpret_cast<const float4*>(res);
            for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
                float4 h_val = h4[i];
                float4 r_val = __ldg(&res4[i]);
                float4 val = make_float4(
                    fmaf(r_val.x, scale_res, h_val.x),
                    fmaf(r_val.y, scale_res, h_val.y),
                    fmaf(r_val.z, scale_res, h_val.z),
                    fmaf(r_val.w, scale_res, h_val.w)
                );
                h4[i] = val;
                sum_sq = fmaf(val.x, val.x, fmaf(val.y, val.y, fmaf(val.z, val.z, fmaf(val.w, val.w, sum_sq))));
            }
        } else {
            for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
                float4 val = h4[i];
                sum_sq = fmaf(val.x, val.x, fmaf(val.y, val.y, fmaf(val.z, val.z, fmaf(val.w, val.w, sum_sq))));
            }
        }
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            float val = h[i] + (res ? (res[i] * scale_res) : 0.0f);
            h[i] = val;
            sum_sq += val * val;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_down_sync(0xFFFFFFFF, sum_sq, off);
    }

    if (lane == 0) s_warp_sums[warpId] = sum_sq;
    __syncthreads();

    if (warpId == 0) {
        float block_sum = (lane < numWarps) ? s_warp_sums[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            block_sum += __shfl_down_sync(0xFFFFFFFF, block_sum, off);
        }
        if (lane == 0) s_warp_sums[0] = rsqrtf(block_sum / (float)dim + eps);
    }
    __syncthreads();

    float scale = s_warp_sums[0];
    if ((dim & 3) == 0) {
        int dim4 = dim >> 2;
        const float4* h4 = reinterpret_cast<const float4*>(h);
        float4* out4 = reinterpret_cast<float4*>(out);
        if (w != NULL) {
            const float4* w4 = reinterpret_cast<const float4*>(w);
            for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
                float4 val = h4[i];
                float4 weight = __ldg(&w4[i]);
                out4[i] = make_float4(val.x * scale * weight.x,
                                      val.y * scale * weight.y,
                                      val.z * scale * weight.z,
                                      val.w * scale * weight.w);
            }
        } else {
            for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
                float4 val = h4[i];
                out4[i] = make_float4(val.x * scale,
                                      val.y * scale,
                                      val.z * scale,
                                      val.w * scale);
            }
        }
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            float weight = (w != NULL) ? w[i] : 1.0f;
            out[i] = h[i] * scale * weight;
        }
    }
}

__global__ void rudy_cuda_qk_norm_dev_kernel(float* __restrict__ vec,
                                            const float* __restrict__ w,
                                            int n_heads, int head_dim, float eps) {
    int head = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (head >= n_heads) return;

    float* h_ptr = vec + (size_t)head * (size_t)head_dim;
    float v0 = h_ptr[lane];
    float v1 = h_ptr[lane + 32];
    float v2 = h_ptr[lane + 64];
    float v3 = h_ptr[lane + 96];

    float sum_sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_down_sync(0xFFFFFFFF, sum_sq, off);
    }

    float scale = __shfl_sync(0xFFFFFFFF, sum_sq, 0);
    scale = rsqrtf(scale / (float)head_dim + eps);

    float w0 = (w != NULL) ? w[lane] : 1.0f;
    float w1 = (w != NULL) ? w[lane + 32] : 1.0f;
    float w2 = (w != NULL) ? w[lane + 64] : 1.0f;
    float w3 = (w != NULL) ? w[lane + 96] : 1.0f;

    h_ptr[lane]       = v0 * scale * w0;
    h_ptr[lane + 32]  = v1 * scale * w1;
    h_ptr[lane + 64]  = v2 * scale * w2;
    h_ptr[lane + 96]  = v3 * scale * w3;
}

__constant__ float c_rope_inv_freq[128];

__global__ void rudy_cuda_rope_and_kv_append_dev_kernel(
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    const float* __restrict__ v,
    int layer, int safePos, const int* __restrict__ d_pos_ptr, int max_seq_len,
    int head_dim, int rope_dim, int kv_dim,
    int n_heads, int n_kv_heads, float theta) {
    if (d_pos_ptr != NULL) {
        safePos = *d_pos_ptr;
        if (safePos >= max_seq_len) safePos = max_seq_len - 1;
    }
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_rope = rope_dim >> 1;

    // 1. Q RoPE (n_heads * 64 threads)
    int total_q = n_heads * half_rope;
    if (idx < total_q) {
        int head = idx / half_rope;
        int pair = idx % half_rope;
        float freq = c_rope_inv_freq[pair];
        float angle = (float)safePos * freq;
        float sin_val, cos_val;
        __sincosf(angle, &sin_val, &cos_val);

        size_t off = (size_t)head * (size_t)head_dim + (size_t)pair * 2;
        float2 q01 = *reinterpret_cast<const float2*>(&q[off]);
        float rot0 = q01.x * cos_val - q01.y * sin_val;
        float rot1 = q01.x * sin_val + q01.y * cos_val;
        *reinterpret_cast<float2*>(&q[off]) = make_float2(rot0, rot1);
    }

    // 2. K RoPE + Append to K Cache (n_kv_heads * 64 threads)
    int total_k = n_kv_heads * half_rope;
    size_t kv_cache_base = ((size_t)layer * (size_t)max_seq_len + (size_t)safePos) * (size_t)kv_dim;
    if (idx < total_k) {
        int head = idx / half_rope;
        int pair = idx % half_rope;
        float freq = c_rope_inv_freq[pair];
        float angle = (float)safePos * freq;
        float sin_val, cos_val;
        __sincosf(angle, &sin_val, &cos_val);

        size_t off = (size_t)head * (size_t)head_dim + (size_t)pair * 2;
        float2 k01 = *reinterpret_cast<const float2*>(&k[off]);
        float rot0 = k01.x * cos_val - k01.y * sin_val;
        float rot1 = k01.x * sin_val + k01.y * cos_val;
        float2 rot01 = make_float2(rot0, rot1);
        *reinterpret_cast<float2*>(&k[off]) = rot01;
        *reinterpret_cast<float2*>(&k_cache[kv_cache_base + off]) = rot01;
    }

    // 3. V Append to V Cache (kv_dim threads, float4 vectorized if aligned)
    if ((kv_dim & 3) == 0) {
        int kv_dim4 = kv_dim >> 2;
        if (idx < kv_dim4) {
            reinterpret_cast<float4*>(v_cache + kv_cache_base)[idx] = reinterpret_cast<const float4*>(v)[idx];
        }
    } else {
        if (idx < kv_dim) {
            v_cache[kv_cache_base + idx] = v[idx];
        }
    }
}

__global__ void __launch_bounds__(128, 12) rudy_cuda_flash_attn_1tok_4warp_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ out,
    int layer, int pos, const int* __restrict__ d_pos_ptr, int max_seq_len, int kv_dim,
    int n_heads, int n_kv_heads, int head_dim, float qk_scale) {
    int head = blockIdx.x;
    if (head >= n_heads) return;

    int warpInBlock = threadIdx.x >> 5; // 0, 1, 2, 3
    int lane = threadIdx.x & 31;

    if (d_pos_ptr != NULL) {
        pos = *d_pos_ptr;
    }

    int gqa_ratio = n_heads / n_kv_heads;
    if (gqa_ratio <= 0) gqa_ratio = 1;
    int kv_head = head / gqa_ratio;

    const float4* q_vec = reinterpret_cast<const float4*>(q + (size_t)head * (size_t)head_dim);
    float4 q_val = q_vec[lane];

    float m_val = -1e30f;
    float d_val = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    int evalLen = pos + 1;
    if (evalLen > max_seq_len) evalLen = max_seq_len;

    for (int t = warpInBlock; t < evalLen; t += 4) {
        size_t kv_off = ((size_t)layer * (size_t)max_seq_len + (size_t)t) * (size_t)kv_dim + (size_t)kv_head * (size_t)head_dim;
        const float4* k_vec = reinterpret_cast<const float4*>(k_cache + kv_off);
        const float4* v_vec = reinterpret_cast<const float4*>(v_cache + kv_off);

        float4 k_val = __ldg(&k_vec[lane]);
        float dot = q_val.x * k_val.x + q_val.y * k_val.y + q_val.z * k_val.z + q_val.w * k_val.w;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xFFFFFFFF, dot, off);
        }

        float score = __shfl_sync(0xFFFFFFFF, dot, 0) * qk_scale;

        float factor = 1.0f;
        if (score > m_val) {
            factor = (m_val <= -1e29f) ? 0.0f : __expf(m_val - score);
            m_val = score;
        }
        float exp_score = __expf(score - m_val);
        d_val = d_val * factor + exp_score;

        float4 v_val = __ldg(&v_vec[lane]);

        acc.x = acc.x * factor + exp_score * v_val.x;
        acc.y = acc.y * factor + exp_score * v_val.y;
        acc.z = acc.z * factor + exp_score * v_val.z;
        acc.w = acc.w * factor + exp_score * v_val.w;
    }

    __shared__ float s_m[4];
    __shared__ float s_d[4];
    __shared__ float4 s_acc[4][32];

    if (lane == 0) {
        s_m[warpInBlock] = m_val;
        s_d[warpInBlock] = d_val;
    }
    s_acc[warpInBlock][lane] = acc;
    __syncthreads();

    if (warpInBlock == 0) {
        float m_max = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float f0 = (s_m[0] <= -1e29f) ? 0.0f : __expf(s_m[0] - m_max);
        float f1 = (s_m[1] <= -1e29f) ? 0.0f : __expf(s_m[1] - m_max);
        float f2 = (s_m[2] <= -1e29f) ? 0.0f : __expf(s_m[2] - m_max);
        float f3 = (s_m[3] <= -1e29f) ? 0.0f : __expf(s_m[3] - m_max);

        float d_total = s_d[0] * f0 + s_d[1] * f1 + s_d[2] * f2 + s_d[3] * f3;
        float inv_d = 1.0f / fmaxf(d_total, 1e-6f);

        float4 a0 = s_acc[0][lane];
        float4 a1 = s_acc[1][lane];
        float4 a2 = s_acc[2][lane];
        float4 a3 = s_acc[3][lane];

        float4 final_acc = make_float4(
            (a0.x * f0 + a1.x * f1 + a2.x * f2 + a3.x * f3) * inv_d,
            (a0.y * f0 + a1.y * f1 + a2.y * f2 + a3.y * f3) * inv_d,
            (a0.z * f0 + a1.z * f1 + a2.z * f2 + a3.z * f3) * inv_d,
            (a0.w * f0 + a1.w * f1 + a2.w * f2 + a3.w * f3) * inv_d
        );
        float4* out_vec = reinterpret_cast<float4*>(out + (size_t)head * (size_t)head_dim);
        out_vec[lane] = final_acc;
    }
}

__global__ void rudy_cuda_residual_add_dev_kernel(float* __restrict__ h,
                                                 const float* __restrict__ res,
                                                 int dim, float scale) {
    if ((dim & 3) == 0) {
        int dim4 = dim >> 2;
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < dim4) {
            float4* h4 = reinterpret_cast<float4*>(h);
            const float4* res4 = reinterpret_cast<const float4*>(res);
            float4 h_val = h4[idx];
            float4 r_val = __ldg(&res4[idx]);
            h4[idx] = make_float4(
                fmaf(r_val.x, scale, h_val.x),
                fmaf(r_val.y, scale, h_val.y),
                fmaf(r_val.z, scale, h_val.z),
                fmaf(r_val.w, scale, h_val.w)
            );
        }
    } else {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < dim) {
            h[idx] += res[idx] * scale;
        }
    }
}

__global__ void rudy_cuda_scale_vec_kernel(float* __restrict__ vec, int n, float scale) {
    if ((n & 3) == 0) {
        int n4 = n >> 2;
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n4) {
            float4* vec4 = reinterpret_cast<float4*>(vec);
            float4 v = vec4[idx];
            vec4[idx] = make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
        }
    } else {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n) {
            vec[idx] *= scale;
        }
    }
}

__global__ void rudy_cuda_dequant_embd_q8_0_kernel(const RmdlBlockQ8_0_gpu* __restrict__ d_embd,
                                                    float* __restrict__ d_h,
                                                    int64_t tokenId,
                                                    const int64_t* __restrict__ d_tok_ptr,
                                                    int dim, float scale_embd, int vocab_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (d_tok_ptr != NULL) {
        tokenId = *d_tok_ptr;
    }
    if (tokenId < 0 || (vocab_size > 0 && tokenId >= vocab_size)) {
        tokenId = 0;
    }
    int nb = dim >> 5;
    const RmdlBlockQ8_0_gpu* row = d_embd + (size_t)tokenId * (size_t)nb;
    if (idx < dim) {
        int b = idx >> 5;
        int lane = idx & 31;
        float d = __half2float(*reinterpret_cast<const half*>(&row[b].d));
        d_h[idx] = (float)row[b].qs[lane] * d * scale_embd;
    }
}

// ------------------------------------------------------------------------------
// Hardware Batched Prefill Kernels (Weights read ONCE for all B tokens)
// ------------------------------------------------------------------------------

__global__ void rudy_cuda_rmsnorm_batch_kernel(
    const float* __restrict__ d_x,
    const float* __restrict__ d_w,
    float* __restrict__ d_out,
    int dim, float eps, int batchSize) {
    int tok = blockIdx.x;
    if (tok >= batchSize) return;

    const float* x = d_x + (size_t)tok * dim;
    float* out = d_out + (size_t)tok * dim;

    int lane = threadIdx.x & 31;
    int warpId = threadIdx.x >> 5;
    int numWarps = blockDim.x >> 5;
    __shared__ float s_warp_sums[32];

    float sum_sq = 0.0f;
    if ((dim & 3) == 0) {
        int dim4 = dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
            float4 val = __ldg(&x4[i]);
            sum_sq = fmaf(val.x, val.x, fmaf(val.y, val.y, fmaf(val.z, val.z, fmaf(val.w, val.w, sum_sq))));
        }
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            float val = x[i];
            sum_sq += val * val;
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_down_sync(0xFFFFFFFF, sum_sq, offset);
    }
    if (lane == 0) s_warp_sums[warpId] = sum_sq;
    __syncthreads();

    if (warpId == 0) {
        float block_sum = (lane < numWarps) ? s_warp_sums[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            block_sum += __shfl_down_sync(0xFFFFFFFF, block_sum, off);
        }
        if (lane == 0) {
            s_warp_sums[0] = rsqrtf(block_sum / (float)dim + eps);
        }
    }
    __syncthreads();

    float inv_rms = s_warp_sums[0];
    if ((dim & 3) == 0) {
        int dim4 = dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* out4 = reinterpret_cast<float4*>(out);
        if (d_w != NULL) {
            const float4* w4 = reinterpret_cast<const float4*>(d_w);
            for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
                float4 val = __ldg(&x4[i]);
                float4 weight = __ldg(&w4[i]);
                out4[i] = make_float4(val.x * inv_rms * weight.x,
                                      val.y * inv_rms * weight.y,
                                      val.z * inv_rms * weight.z,
                                      val.w * inv_rms * weight.w);
            }
        } else {
            for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
                float4 val = __ldg(&x4[i]);
                out4[i] = make_float4(val.x * inv_rms,
                                      val.y * inv_rms,
                                      val.z * inv_rms,
                                      val.w * inv_rms);
            }
        }
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            float weight = (d_w != NULL) ? d_w[i] : 1.0f;
            out[i] = x[i] * inv_rms * weight;
        }
    }
}

__global__ void rudy_cuda_residual_rmsnorm_batch_kernel(
    float* __restrict__ d_h,
    const float* __restrict__ d_res,
    const float* __restrict__ d_w,
    float* __restrict__ d_out,
    int dim, float scale_res, float eps, int batchSize) {
    int tok = blockIdx.x;
    if (tok >= batchSize) return;

    float* h = d_h + (size_t)tok * dim;
    const float* res = d_res + (size_t)tok * dim;
    float* out = d_out + (size_t)tok * dim;

    int lane = threadIdx.x & 31;
    int warpId = threadIdx.x >> 5;
    int numWarps = blockDim.x >> 5;
    __shared__ float s_warp_sums[32];

    float sum_sq = 0.0f;
    if ((dim & 3) == 0) {
        int dim4 = dim >> 2;
        float4* h4 = reinterpret_cast<float4*>(h);
        const float4* res4 = reinterpret_cast<const float4*>(res);
        for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
            float4 h_val = h4[i];
            float4 r_val = __ldg(&res4[i]);
            float4 val = make_float4(
                fmaf(r_val.x, scale_res, h_val.x),
                fmaf(r_val.y, scale_res, h_val.y),
                fmaf(r_val.z, scale_res, h_val.z),
                fmaf(r_val.w, scale_res, h_val.w)
            );
            h4[i] = val;
            sum_sq = fmaf(val.x, val.x, fmaf(val.y, val.y, fmaf(val.z, val.z, fmaf(val.w, val.w, sum_sq))));
        }
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            float val = h[i] + res[i] * scale_res;
            h[i] = val;
            sum_sq += val * val;
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_down_sync(0xFFFFFFFF, sum_sq, offset);
    }
    if (lane == 0) s_warp_sums[warpId] = sum_sq;
    __syncthreads();

    if (warpId == 0) {
        float block_sum = (lane < numWarps) ? s_warp_sums[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            block_sum += __shfl_down_sync(0xFFFFFFFF, block_sum, off);
        }
        if (lane == 0) {
            s_warp_sums[0] = rsqrtf(block_sum / (float)dim + eps);
        }
    }
    __syncthreads();

    float inv_rms = s_warp_sums[0];
    if ((dim & 3) == 0) {
        int dim4 = dim >> 2;
        const float4* h4 = reinterpret_cast<const float4*>(h);
        float4* out4 = reinterpret_cast<float4*>(out);
        if (d_w != NULL) {
            const float4* w4 = reinterpret_cast<const float4*>(d_w);
            for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
                float4 val = h4[i];
                float4 weight = __ldg(&w4[i]);
                out4[i] = make_float4(val.x * inv_rms * weight.x,
                                      val.y * inv_rms * weight.y,
                                      val.z * inv_rms * weight.z,
                                      val.w * inv_rms * weight.w);
            }
        } else {
            for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
                float4 val = h4[i];
                out4[i] = make_float4(val.x * inv_rms,
                                      val.y * inv_rms,
                                      val.z * inv_rms,
                                      val.w * inv_rms);
            }
        }
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            float weight = (d_w != NULL) ? d_w[i] : 1.0f;
            out[i] = h[i] * inv_rms * weight;
        }
    }
}

__global__ void rudy_cuda_residual_add_batch_kernel(
    float* __restrict__ d_h,
    const float* __restrict__ d_res,
    int dim, float scale_res, int batchSize) {
    int totalElements = batchSize * dim;
    if ((totalElements & 3) == 0) {
        int total4 = totalElements >> 2;
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < total4) {
            float4* h4 = reinterpret_cast<float4*>(d_h);
            const float4* res4 = reinterpret_cast<const float4*>(d_res);
            float4 h_val = h4[idx];
            float4 r_val = __ldg(&res4[idx]);
            h4[idx] = make_float4(
                fmaf(r_val.x, scale_res, h_val.x),
                fmaf(r_val.y, scale_res, h_val.y),
                fmaf(r_val.z, scale_res, h_val.z),
                fmaf(r_val.w, scale_res, h_val.w)
            );
        }
    } else {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < totalElements) {
            d_h[idx] += d_res[idx] * scale_res;
        }
    }
}

__global__ void rudy_cuda_dequant_embd_q8_0_batch_kernel(
    const RmdlBlockQ8_0_gpu* __restrict__ d_embd,
    float* __restrict__ d_h_batch,
    const int64_t* __restrict__ d_tokenIds,
    int dim, float scale_embd, int vocab_size, int batchSize) {
    int tok = blockIdx.y;
    if (tok >= batchSize) return;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim) return;

    int64_t tokenId = d_tokenIds[tok];
    if (tokenId < 0 || (vocab_size > 0 && tokenId >= vocab_size)) {
        tokenId = 0;
    }
    int nb = dim >> 5;
    const RmdlBlockQ8_0_gpu* row = d_embd + (size_t)tokenId * (size_t)nb;
    int b = idx >> 5;
    int lane = idx & 31;
    float d = __half2float(*reinterpret_cast<const half*>(&row[b].d));
    d_h_batch[(size_t)tok * dim + idx] = (float)row[b].qs[lane] * d * scale_embd;
}

// 2D Token-Parallel Batched GEMV Q4_0 (Tile-16): 1 Warp per Row, Grid: (outDim warps, (curBatch + 15) / 16)
__global__ void __launch_bounds__(128, 4) rudy_cuda_gemv_q4_0_batch_tokens_kernel(
    const float* __restrict__ d_x,
    const RmdlBlockQ4_0_gpu* __restrict__ d_w,
    float* __restrict__ d_y,
    int inDim, int outDim, int curBatch) {
    int t_base = blockIdx.y << 4;
    int warpId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warpId >= outDim) return;

    int t0 = t_base + 0;
    int t1 = t_base + 1;
    int t2 = t_base + 2;
    int t3 = t_base + 3;
    int t4 = t_base + 4;
    int t5 = t_base + 5;
    int t6 = t_base + 6;
    int t7 = t_base + 7;
    int t8 = t_base + 8;
    int t9 = t_base + 9;
    int t10 = t_base + 10;
    int t11 = t_base + 11;
    int t12 = t_base + 12;
    int t13 = t_base + 13;
    int t14 = t_base + 14;
    int t15 = t_base + 15;

    const float* xt0 = d_x + (size_t)t0 * inDim;
    const float* xt1 = (t1 < curBatch) ? (d_x + (size_t)t1 * inDim) : xt0;
    const float* xt2 = (t2 < curBatch) ? (d_x + (size_t)t2 * inDim) : xt0;
    const float* xt3 = (t3 < curBatch) ? (d_x + (size_t)t3 * inDim) : xt0;
    const float* xt4 = (t4 < curBatch) ? (d_x + (size_t)t4 * inDim) : xt0;
    const float* xt5 = (t5 < curBatch) ? (d_x + (size_t)t5 * inDim) : xt0;
    const float* xt6 = (t6 < curBatch) ? (d_x + (size_t)t6 * inDim) : xt0;
    const float* xt7 = (t7 < curBatch) ? (d_x + (size_t)t7 * inDim) : xt0;
    const float* xt8 = (t8 < curBatch) ? (d_x + (size_t)t8 * inDim) : xt0;
    const float* xt9 = (t9 < curBatch) ? (d_x + (size_t)t9 * inDim) : xt0;
    const float* xt10 = (t10 < curBatch) ? (d_x + (size_t)t10 * inDim) : xt0;
    const float* xt11 = (t11 < curBatch) ? (d_x + (size_t)t11 * inDim) : xt0;
    const float* xt12 = (t12 < curBatch) ? (d_x + (size_t)t12 * inDim) : xt0;
    const float* xt13 = (t13 < curBatch) ? (d_x + (size_t)t13 * inDim) : xt0;
    const float* xt14 = (t14 < curBatch) ? (d_x + (size_t)t14 * inDim) : xt0;
    const float* xt15 = (t15 < curBatch) ? (d_x + (size_t)t15 * inDim) : xt0;

    int nb = inDim >> 5;
    int nb2 = nb >> 1;
    const RmdlBlockQ4_0_gpu* row = d_w + (size_t)warpId * (size_t)nb;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    float acc8 = 0.0f, acc9 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    float acc12 = 0.0f, acc13 = 0.0f, acc14 = 0.0f, acc15 = 0.0f;

    int b_offset = lane >> 4;
    int j = lane & 15;

    #pragma unroll 4
    for (int step = 0; step < nb2; step++) {
        int b_idx = (step << 1) + b_offset;
        float d_scale = __half2float(*reinterpret_cast<const half*>(&row[b_idx].d));
        unsigned char byteVal = row[b_idx].qs[j];

        float w0 = (float)((int)(byteVal & 0x0F) - 8);
        float w1 = (float)((int)(byteVal >> 4) - 8);

        size_t x_base = (size_t)b_idx * 32 + j;

        #define ACC_Q4(k) \
        { \
            float x0 = __ldg(&xt##k[x_base]); float x1 = __ldg(&xt##k[x_base + 16]); \
            acc##k = fmaf(fmaf(w0, x0, w1 * x1), d_scale, acc##k); \
        }
        ACC_Q4(0); ACC_Q4(1); ACC_Q4(2); ACC_Q4(3);
        ACC_Q4(4); ACC_Q4(5); ACC_Q4(6); ACC_Q4(7);
        ACC_Q4(8); ACC_Q4(9); ACC_Q4(10); ACC_Q4(11);
        ACC_Q4(12); ACC_Q4(13); ACC_Q4(14); ACC_Q4(15);
        #undef ACC_Q4
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        #define REDUCE_Q4(k) acc##k += __shfl_down_sync(0xFFFFFFFF, acc##k, offset);
        REDUCE_Q4(0); REDUCE_Q4(1); REDUCE_Q4(2); REDUCE_Q4(3);
        REDUCE_Q4(4); REDUCE_Q4(5); REDUCE_Q4(6); REDUCE_Q4(7);
        REDUCE_Q4(8); REDUCE_Q4(9); REDUCE_Q4(10); REDUCE_Q4(11);
        REDUCE_Q4(12); REDUCE_Q4(13); REDUCE_Q4(14); REDUCE_Q4(15);
        #undef REDUCE_Q4
    }

    if (lane == 0) {
        #define WRITE_Q4(k) if (t##k < curBatch) d_y[(size_t)t##k * outDim + warpId] = acc##k;
        WRITE_Q4(0); WRITE_Q4(1); WRITE_Q4(2); WRITE_Q4(3);
        WRITE_Q4(4); WRITE_Q4(5); WRITE_Q4(6); WRITE_Q4(7);
        WRITE_Q4(8); WRITE_Q4(9); WRITE_Q4(10); WRITE_Q4(11);
        WRITE_Q4(12); WRITE_Q4(13); WRITE_Q4(14); WRITE_Q4(15);
        #undef WRITE_Q4
    }
}

// 2D Token-Parallel Batched GEMV Q8_0 (Tile-16): 1 Warp per Row, Grid: (outDim warps, (curBatch + 15) / 16)
__global__ void __launch_bounds__(128, 4) rudy_cuda_gemv_q8_0_batch_tokens_kernel(
    const float* __restrict__ d_x,
    const RmdlBlockQ8_0_gpu* __restrict__ d_w,
    float* __restrict__ d_y,
    int inDim, int outDim, int curBatch) {
    int t_base = blockIdx.y << 4;
    int warpId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warpId >= outDim) return;

    int t0 = t_base + 0;
    int t1 = t_base + 1;
    int t2 = t_base + 2;
    int t3 = t_base + 3;
    int t4 = t_base + 4;
    int t5 = t_base + 5;
    int t6 = t_base + 6;
    int t7 = t_base + 7;
    int t8 = t_base + 8;
    int t9 = t_base + 9;
    int t10 = t_base + 10;
    int t11 = t_base + 11;
    int t12 = t_base + 12;
    int t13 = t_base + 13;
    int t14 = t_base + 14;
    int t15 = t_base + 15;

    const float* xt0 = d_x + (size_t)t0 * inDim;
    const float* xt1 = (t1 < curBatch) ? (d_x + (size_t)t1 * inDim) : xt0;
    const float* xt2 = (t2 < curBatch) ? (d_x + (size_t)t2 * inDim) : xt0;
    const float* xt3 = (t3 < curBatch) ? (d_x + (size_t)t3 * inDim) : xt0;
    const float* xt4 = (t4 < curBatch) ? (d_x + (size_t)t4 * inDim) : xt0;
    const float* xt5 = (t5 < curBatch) ? (d_x + (size_t)t5 * inDim) : xt0;
    const float* xt6 = (t6 < curBatch) ? (d_x + (size_t)t6 * inDim) : xt0;
    const float* xt7 = (t7 < curBatch) ? (d_x + (size_t)t7 * inDim) : xt0;
    const float* xt8 = (t8 < curBatch) ? (d_x + (size_t)t8 * inDim) : xt0;
    const float* xt9 = (t9 < curBatch) ? (d_x + (size_t)t9 * inDim) : xt0;
    const float* xt10 = (t10 < curBatch) ? (d_x + (size_t)t10 * inDim) : xt0;
    const float* xt11 = (t11 < curBatch) ? (d_x + (size_t)t11 * inDim) : xt0;
    const float* xt12 = (t12 < curBatch) ? (d_x + (size_t)t12 * inDim) : xt0;
    const float* xt13 = (t13 < curBatch) ? (d_x + (size_t)t13 * inDim) : xt0;
    const float* xt14 = (t14 < curBatch) ? (d_x + (size_t)t14 * inDim) : xt0;
    const float* xt15 = (t15 < curBatch) ? (d_x + (size_t)t15 * inDim) : xt0;

    int nb = inDim >> 5;
    int nb2 = nb >> 1;
    const RmdlBlockQ8_0_gpu* row = d_w + (size_t)warpId * (size_t)nb;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    float acc8 = 0.0f, acc9 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    float acc12 = 0.0f, acc13 = 0.0f, acc14 = 0.0f, acc15 = 0.0f;

    int b_offset = lane >> 4;
    int j2 = (lane & 15) << 1;

    #pragma unroll 4
    for (int step = 0; step < nb2; step++) {
        int b_idx = (step << 1) + b_offset;

        float d_scale = __half2float(*reinterpret_cast<const half*>(&row[b_idx].d));
        short q16 = *reinterpret_cast<const short*>(&row[b_idx].qs[j2]);
        int8_t q0 = (int8_t)(q16 & 0xFF);
        int8_t q1 = (int8_t)(q16 >> 8);

        size_t x_base = (size_t)b_idx * 32 + j2;

        #define ACC_Q8(k) \
        { \
            float2 x01 = __ldg(reinterpret_cast<const float2*>(&xt##k[x_base])); \
            acc##k = fmaf(fmaf((float)q0, x01.x, (float)q1 * x01.y), d_scale, acc##k); \
        }
        ACC_Q8(0); ACC_Q8(1); ACC_Q8(2); ACC_Q8(3);
        ACC_Q8(4); ACC_Q8(5); ACC_Q8(6); ACC_Q8(7);
        ACC_Q8(8); ACC_Q8(9); ACC_Q8(10); ACC_Q8(11);
        ACC_Q8(12); ACC_Q8(13); ACC_Q8(14); ACC_Q8(15);
        #undef ACC_Q8
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        #define REDUCE_Q8(k) acc##k += __shfl_down_sync(0xFFFFFFFF, acc##k, offset);
        REDUCE_Q8(0); REDUCE_Q8(1); REDUCE_Q8(2); REDUCE_Q8(3);
        REDUCE_Q8(4); REDUCE_Q8(5); REDUCE_Q8(6); REDUCE_Q8(7);
        REDUCE_Q8(8); REDUCE_Q8(9); REDUCE_Q8(10); REDUCE_Q8(11);
        REDUCE_Q8(12); REDUCE_Q8(13); REDUCE_Q8(14); REDUCE_Q8(15);
        #undef REDUCE_Q8
    }

    if (lane == 0) {
        #define WRITE_Q8(k) if (t##k < curBatch) d_y[(size_t)t##k * outDim + warpId] = acc##k;
        WRITE_Q8(0); WRITE_Q8(1); WRITE_Q8(2); WRITE_Q8(3);
        WRITE_Q8(4); WRITE_Q8(5); WRITE_Q8(6); WRITE_Q8(7);
        WRITE_Q8(8); WRITE_Q8(9); WRITE_Q8(10); WRITE_Q8(11);
        WRITE_Q8(12); WRITE_Q8(13); WRITE_Q8(14); WRITE_Q8(15);
        #undef WRITE_Q8
    }
}

// 2D Token-Parallel Batched Fused QKV (Tile-16): 1 Warp per Row, Grid: (totalQKV warps, (curBatch + 15) / 16)
__global__ void __launch_bounds__(128, 4) rudy_cuda_gemv_q4_0_qkv_fused_batch_tokens_kernel(
    const float* __restrict__ d_x,
    const RmdlBlockQ4_0_gpu* __restrict__ d_wQ,
    const RmdlBlockQ4_0_gpu* __restrict__ d_wK,
    const RmdlBlockQ4_0_gpu* __restrict__ d_wV,
    float* __restrict__ d_q,
    float* __restrict__ d_k,
    float* __restrict__ d_v,
    int inDim, int qDim, int kvDim, int curBatch) {
    int t_base = blockIdx.y << 4;
    int warpId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int totalOut = qDim + kvDim + kvDim;
    if (warpId >= totalOut) return;

    int t0 = t_base + 0;
    int t1 = t_base + 1;
    int t2 = t_base + 2;
    int t3 = t_base + 3;
    int t4 = t_base + 4;
    int t5 = t_base + 5;
    int t6 = t_base + 6;
    int t7 = t_base + 7;
    int t8 = t_base + 8;
    int t9 = t_base + 9;
    int t10 = t_base + 10;
    int t11 = t_base + 11;
    int t12 = t_base + 12;
    int t13 = t_base + 13;
    int t14 = t_base + 14;
    int t15 = t_base + 15;

    const float* xt0 = d_x + (size_t)t0 * inDim;
    const float* xt1 = (t1 < curBatch) ? (d_x + (size_t)t1 * inDim) : xt0;
    const float* xt2 = (t2 < curBatch) ? (d_x + (size_t)t2 * inDim) : xt0;
    const float* xt3 = (t3 < curBatch) ? (d_x + (size_t)t3 * inDim) : xt0;
    const float* xt4 = (t4 < curBatch) ? (d_x + (size_t)t4 * inDim) : xt0;
    const float* xt5 = (t5 < curBatch) ? (d_x + (size_t)t5 * inDim) : xt0;
    const float* xt6 = (t6 < curBatch) ? (d_x + (size_t)t6 * inDim) : xt0;
    const float* xt7 = (t7 < curBatch) ? (d_x + (size_t)t7 * inDim) : xt0;
    const float* xt8 = (t8 < curBatch) ? (d_x + (size_t)t8 * inDim) : xt0;
    const float* xt9 = (t9 < curBatch) ? (d_x + (size_t)t9 * inDim) : xt0;
    const float* xt10 = (t10 < curBatch) ? (d_x + (size_t)t10 * inDim) : xt0;
    const float* xt11 = (t11 < curBatch) ? (d_x + (size_t)t11 * inDim) : xt0;
    const float* xt12 = (t12 < curBatch) ? (d_x + (size_t)t12 * inDim) : xt0;
    const float* xt13 = (t13 < curBatch) ? (d_x + (size_t)t13 * inDim) : xt0;
    const float* xt14 = (t14 < curBatch) ? (d_x + (size_t)t14 * inDim) : xt0;
    const float* xt15 = (t15 < curBatch) ? (d_x + (size_t)t15 * inDim) : xt0;

    int nb = inDim >> 5;
    int nb2 = nb >> 1;
    const RmdlBlockQ4_0_gpu* row = NULL;
    if (warpId < qDim) {
        row = d_wQ + (size_t)warpId * (size_t)nb;
    } else if (warpId < qDim + kvDim) {
        row = d_wK + (size_t)(warpId - qDim) * (size_t)nb;
    } else {
        row = d_wV + (size_t)(warpId - qDim - kvDim) * (size_t)nb;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    float acc8 = 0.0f, acc9 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    float acc12 = 0.0f, acc13 = 0.0f, acc14 = 0.0f, acc15 = 0.0f;

    int b_offset = lane >> 4;
    int j = lane & 15;

    #pragma unroll 4
    for (int step = 0; step < nb2; step++) {
        int b_idx = (step << 1) + b_offset;
        float d_scale = __half2float(*reinterpret_cast<const half*>(&row[b_idx].d));
        unsigned char byteVal = row[b_idx].qs[j];

        float w0 = (float)((int)(byteVal & 0x0F) - 8);
        float w1 = (float)((int)(byteVal >> 4) - 8);

        size_t x_base = (size_t)b_idx * 32 + j;

        #define ACC_QKV(k) \
        { \
            float x0 = __ldg(&xt##k[x_base]); float x1 = __ldg(&xt##k[x_base + 16]); \
            acc##k = fmaf(fmaf(w0, x0, w1 * x1), d_scale, acc##k); \
        }
        ACC_QKV(0); ACC_QKV(1); ACC_QKV(2); ACC_QKV(3);
        ACC_QKV(4); ACC_QKV(5); ACC_QKV(6); ACC_QKV(7);
        ACC_QKV(8); ACC_QKV(9); ACC_QKV(10); ACC_QKV(11);
        ACC_QKV(12); ACC_QKV(13); ACC_QKV(14); ACC_QKV(15);
        #undef ACC_QKV
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        #define REDUCE_QKV(k) acc##k += __shfl_down_sync(0xFFFFFFFF, acc##k, offset);
        REDUCE_QKV(0); REDUCE_QKV(1); REDUCE_QKV(2); REDUCE_QKV(3);
        REDUCE_QKV(4); REDUCE_QKV(5); REDUCE_QKV(6); REDUCE_QKV(7);
        REDUCE_QKV(8); REDUCE_QKV(9); REDUCE_QKV(10); REDUCE_QKV(11);
        REDUCE_QKV(12); REDUCE_QKV(13); REDUCE_QKV(14); REDUCE_QKV(15);
        #undef REDUCE_QKV
    }

    if (lane == 0) {
        #define WRITE_QKV(k) \
        if (t##k < curBatch) { \
            if (warpId < qDim) { \
                d_q[(size_t)t##k * qDim + warpId] = acc##k; \
            } else if (warpId < qDim + kvDim) { \
                d_k[(size_t)t##k * kvDim + (warpId - qDim)] = acc##k; \
            } else { \
                d_v[(size_t)t##k * kvDim + (warpId - qDim - kvDim)] = acc##k; \
            } \
        }
        WRITE_QKV(0); WRITE_QKV(1); WRITE_QKV(2); WRITE_QKV(3);
        WRITE_QKV(4); WRITE_QKV(5); WRITE_QKV(6); WRITE_QKV(7);
        WRITE_QKV(8); WRITE_QKV(9); WRITE_QKV(10); WRITE_QKV(11);
        WRITE_QKV(12); WRITE_QKV(13); WRITE_QKV(14); WRITE_QKV(15);
        #undef WRITE_QKV
    }
}

// 2D Token-Parallel Batched Gate + Up + SwiGLU (Tile-16): 1 Warp per Row, Grid: (ffnDim warps, (curBatch + 15) / 16)
__global__ void __launch_bounds__(128, 4) rudy_cuda_gemv_q4_0_gate_up_swiglu_batch_tokens_kernel(
    const float* __restrict__ d_x,
    const RmdlBlockQ4_0_gpu* __restrict__ d_wGate,
    const RmdlBlockQ4_0_gpu* __restrict__ d_wUp,
    float* __restrict__ d_swiglu_out,
    int inDim, int ffnDim, float alpha, int curBatch) {
    int t_base = blockIdx.y << 4;
    int warpId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warpId >= ffnDim) return;

    int t0 = t_base + 0;
    int t1 = t_base + 1;
    int t2 = t_base + 2;
    int t3 = t_base + 3;
    int t4 = t_base + 4;
    int t5 = t_base + 5;
    int t6 = t_base + 6;
    int t7 = t_base + 7;
    int t8 = t_base + 8;
    int t9 = t_base + 9;
    int t10 = t_base + 10;
    int t11 = t_base + 11;
    int t12 = t_base + 12;
    int t13 = t_base + 13;
    int t14 = t_base + 14;
    int t15 = t_base + 15;

    const float* xt0 = d_x + (size_t)t0 * inDim;
    const float* xt1 = (t1 < curBatch) ? (d_x + (size_t)t1 * inDim) : xt0;
    const float* xt2 = (t2 < curBatch) ? (d_x + (size_t)t2 * inDim) : xt0;
    const float* xt3 = (t3 < curBatch) ? (d_x + (size_t)t3 * inDim) : xt0;
    const float* xt4 = (t4 < curBatch) ? (d_x + (size_t)t4 * inDim) : xt0;
    const float* xt5 = (t5 < curBatch) ? (d_x + (size_t)t5 * inDim) : xt0;
    const float* xt6 = (t6 < curBatch) ? (d_x + (size_t)t6 * inDim) : xt0;
    const float* xt7 = (t7 < curBatch) ? (d_x + (size_t)t7 * inDim) : xt0;
    const float* xt8 = (t8 < curBatch) ? (d_x + (size_t)t8 * inDim) : xt0;
    const float* xt9 = (t9 < curBatch) ? (d_x + (size_t)t9 * inDim) : xt0;
    const float* xt10 = (t10 < curBatch) ? (d_x + (size_t)t10 * inDim) : xt0;
    const float* xt11 = (t11 < curBatch) ? (d_x + (size_t)t11 * inDim) : xt0;
    const float* xt12 = (t12 < curBatch) ? (d_x + (size_t)t12 * inDim) : xt0;
    const float* xt13 = (t13 < curBatch) ? (d_x + (size_t)t13 * inDim) : xt0;
    const float* xt14 = (t14 < curBatch) ? (d_x + (size_t)t14 * inDim) : xt0;
    const float* xt15 = (t15 < curBatch) ? (d_x + (size_t)t15 * inDim) : xt0;

    int nb = inDim >> 5;
    int nb2 = nb >> 1;
    const RmdlBlockQ4_0_gpu* rowGate = d_wGate + (size_t)warpId * (size_t)nb;
    const RmdlBlockQ4_0_gpu* rowUp   = d_wUp   + (size_t)warpId * (size_t)nb;

    float acc_g0 = 0.0f, acc_u0 = 0.0f;
    float acc_g1 = 0.0f, acc_u1 = 0.0f;
    float acc_g2 = 0.0f, acc_u2 = 0.0f;
    float acc_g3 = 0.0f, acc_u3 = 0.0f;
    float acc_g4 = 0.0f, acc_u4 = 0.0f;
    float acc_g5 = 0.0f, acc_u5 = 0.0f;
    float acc_g6 = 0.0f, acc_u6 = 0.0f;
    float acc_g7 = 0.0f, acc_u7 = 0.0f;
    float acc_g8 = 0.0f, acc_u8 = 0.0f;
    float acc_g9 = 0.0f, acc_u9 = 0.0f;
    float acc_g10 = 0.0f, acc_u10 = 0.0f;
    float acc_g11 = 0.0f, acc_u11 = 0.0f;
    float acc_g12 = 0.0f, acc_u12 = 0.0f;
    float acc_g13 = 0.0f, acc_u13 = 0.0f;
    float acc_g14 = 0.0f, acc_u14 = 0.0f;
    float acc_g15 = 0.0f, acc_u15 = 0.0f;

    int b_offset = lane >> 4;
    int j = lane & 15;

    #pragma unroll 4
    for (int step = 0; step < nb2; step++) {
        int b_idx = (step << 1) + b_offset;

        float d_gate = __half2float(*reinterpret_cast<const half*>(&rowGate[b_idx].d));
        unsigned char gByte = rowGate[b_idx].qs[j];
        float wg0 = (float)((int)(gByte & 0x0F) - 8);
        float wg1 = (float)((int)(gByte >> 4) - 8);

        float d_up = __half2float(*reinterpret_cast<const half*>(&rowUp[b_idx].d));
        unsigned char uByte = rowUp[b_idx].qs[j];
        float wu0 = (float)((int)(uByte & 0x0F) - 8);
        float wu1 = (float)((int)(uByte >> 4) - 8);

        size_t x_base = (size_t)b_idx * 32 + j;

        #define ACC_SWIGLU(k) \
        { \
            float x0 = __ldg(&xt##k[x_base]); float x1 = __ldg(&xt##k[x_base + 16]); \
            acc_g##k = fmaf(fmaf(wg0, x0, wg1 * x1), d_gate, acc_g##k); \
            acc_u##k = fmaf(fmaf(wu0, x0, wu1 * x1), d_up,   acc_u##k); \
        }
        ACC_SWIGLU(0); ACC_SWIGLU(1); ACC_SWIGLU(2); ACC_SWIGLU(3);
        ACC_SWIGLU(4); ACC_SWIGLU(5); ACC_SWIGLU(6); ACC_SWIGLU(7);
        ACC_SWIGLU(8); ACC_SWIGLU(9); ACC_SWIGLU(10); ACC_SWIGLU(11);
        ACC_SWIGLU(12); ACC_SWIGLU(13); ACC_SWIGLU(14); ACC_SWIGLU(15);
        #undef ACC_SWIGLU
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        #define REDUCE_SWIGLU(k) \
        acc_g##k += __shfl_down_sync(0xFFFFFFFF, acc_g##k, offset); \
        acc_u##k += __shfl_down_sync(0xFFFFFFFF, acc_u##k, offset);
        REDUCE_SWIGLU(0); REDUCE_SWIGLU(1); REDUCE_SWIGLU(2); REDUCE_SWIGLU(3);
        REDUCE_SWIGLU(4); REDUCE_SWIGLU(5); REDUCE_SWIGLU(6); REDUCE_SWIGLU(7);
        REDUCE_SWIGLU(8); REDUCE_SWIGLU(9); REDUCE_SWIGLU(10); REDUCE_SWIGLU(11);
        REDUCE_SWIGLU(12); REDUCE_SWIGLU(13); REDUCE_SWIGLU(14); REDUCE_SWIGLU(15);
        #undef REDUCE_SWIGLU
    }

    if (lane == 0) {
        #define FINISH_SWIGLU(k) \
        if (t##k < curBatch) { \
            float silu_g = (acc_g##k < -10.0f) ? 0.0f : ((acc_g##k > 10.0f) ? acc_g##k : (acc_g##k / (1.0f + __expf(-acc_g##k)))); \
            float z = silu_g * acc_u##k; \
            if (alpha > 0.0f) z *= (1.0f + alpha * tanhf(z)); \
            d_swiglu_out[(size_t)t##k * ffnDim + warpId] = z; \
        }
        FINISH_SWIGLU(0); FINISH_SWIGLU(1); FINISH_SWIGLU(2); FINISH_SWIGLU(3);
        FINISH_SWIGLU(4); FINISH_SWIGLU(5); FINISH_SWIGLU(6); FINISH_SWIGLU(7);
        FINISH_SWIGLU(8); FINISH_SWIGLU(9); FINISH_SWIGLU(10); FINISH_SWIGLU(11);
        FINISH_SWIGLU(12); FINISH_SWIGLU(13); FINISH_SWIGLU(14); FINISH_SWIGLU(15);
        #undef FINISH_SWIGLU
    }
}

// Batched RoPE + KV Cache Append Kernel
__global__ void rudy_cuda_rope_and_kv_append_batch_kernel(
    float* __restrict__ d_q,
    float* __restrict__ d_k,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    const float* __restrict__ d_v,
    int layer, int startPos, int max_seq_len,
    int head_dim, int rope_dim, int kv_dim,
    int n_heads, int n_kv_heads, float theta,
    int batchSize, int qDim) {
    int t = blockIdx.y;
    if (t >= batchSize) return;

    int safePos = startPos + t;
    if (safePos >= max_seq_len) safePos = max_seq_len - 1;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_rope = rope_dim >> 1;

    float* qt = d_q + (size_t)t * qDim;
    float* kt = d_k + (size_t)t * kv_dim;
    const float* vt = d_v + (size_t)t * kv_dim;
    size_t kv_cache_base = ((size_t)layer * (size_t)max_seq_len + (size_t)safePos) * (size_t)kv_dim;

    // 1. Q RoPE
    int total_q = n_heads * half_rope;
    if (idx < total_q) {
        int head = idx / half_rope;
        int pair = idx % half_rope;
        float freq = c_rope_inv_freq[pair];
        float angle = (float)safePos * freq;
        float sin_val, cos_val;
        __sincosf(angle, &sin_val, &cos_val);

        size_t off = (size_t)head * (size_t)head_dim + (size_t)pair * 2;
        float q0 = qt[off];
        float q1 = qt[off + 1];
        qt[off]     = q0 * cos_val - q1 * sin_val;
        qt[off + 1] = q0 * sin_val + q1 * cos_val;
    }

    // 2. K RoPE + Append to K Cache
    int total_k = n_kv_heads * half_rope;
    if (idx < total_k) {
        int head = idx / half_rope;
        int pair = idx % half_rope;
        float freq = c_rope_inv_freq[pair];
        float angle = (float)safePos * freq;
        float sin_val, cos_val;
        __sincosf(angle, &sin_val, &cos_val);

        size_t off = (size_t)head * (size_t)head_dim + (size_t)pair * 2;
        float k0 = kt[off];
        float k1 = kt[off + 1];
        float rot0 = k0 * cos_val - k1 * sin_val;
        float rot1 = k0 * sin_val + k1 * cos_val;
        kt[off]     = rot0;
        kt[off + 1] = rot1;
        k_cache[kv_cache_base + off]     = rot0;
        k_cache[kv_cache_base + off + 1] = rot1;
    }

    // 3. V Append to V Cache
    if (idx < kv_dim) {
        v_cache[kv_cache_base + idx] = vt[idx];
    }
}

// Batched FlashAttention-2 (4-warp Split-K per head, Grid: n_heads x batchSize)
__global__ void __launch_bounds__(128, 12) rudy_cuda_flash_attn_batch_kernel(
    const float* __restrict__ q_batch,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ out_batch,
    int layer, int startPos, int max_seq_len, int kv_dim,
    int n_heads, int n_kv_heads, int head_dim, float qk_scale,
    int batchSize, int qDim) {
    int head = blockIdx.x;
    int t = blockIdx.y;
    if (head >= n_heads || t >= batchSize) return;

    int pos = startPos + t;
    if (pos >= max_seq_len) pos = max_seq_len - 1;

    int warpInBlock = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int gqa_ratio = n_heads / n_kv_heads;
    if (gqa_ratio <= 0) gqa_ratio = 1;
    int kv_head = head / gqa_ratio;

    const float4* q_vec = reinterpret_cast<const float4*>(q_batch + (size_t)t * qDim + (size_t)head * (size_t)head_dim);
    float4 q_val = q_vec[lane];

    float m_val = -1e30f;
    float d_val = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    int evalLen = pos + 1;
    if (evalLen > max_seq_len) evalLen = max_seq_len;

    for (int p = warpInBlock; p < evalLen; p += 4) {
        size_t kv_off = ((size_t)layer * (size_t)max_seq_len + (size_t)p) * (size_t)kv_dim + (size_t)kv_head * (size_t)head_dim;
        const float4* k_vec = reinterpret_cast<const float4*>(k_cache + kv_off);
        const float4* v_vec = reinterpret_cast<const float4*>(v_cache + kv_off);

        float4 k_val = __ldg(&k_vec[lane]);
        float dot = q_val.x * k_val.x + q_val.y * k_val.y + q_val.z * k_val.z + q_val.w * k_val.w;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xFFFFFFFF, dot, off);
        }

        float score = __shfl_sync(0xFFFFFFFF, dot, 0) * qk_scale;

        float factor = 1.0f;
        if (score > m_val) {
            factor = (m_val <= -1e29f) ? 0.0f : __expf(m_val - score);
            m_val = score;
        }
        float exp_score = __expf(score - m_val);
        d_val = d_val * factor + exp_score;

        float4 v_val = __ldg(&v_vec[lane]);
        acc.x = acc.x * factor + exp_score * v_val.x;
        acc.y = acc.y * factor + exp_score * v_val.y;
        acc.z = acc.z * factor + exp_score * v_val.z;
        acc.w = acc.w * factor + exp_score * v_val.w;
    }

    __shared__ float s_m[4];
    __shared__ float s_d[4];
    __shared__ float4 s_acc[4][32];

    if (lane == 0) {
        s_m[warpInBlock] = m_val;
        s_d[warpInBlock] = d_val;
    }
    s_acc[warpInBlock][lane] = acc;
    __syncthreads();

    if (warpInBlock == 0) {
        float m_max = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float f0 = (s_m[0] <= -1e29f) ? 0.0f : __expf(s_m[0] - m_max);
        float f1 = (s_m[1] <= -1e29f) ? 0.0f : __expf(s_m[1] - m_max);
        float f2 = (s_m[2] <= -1e29f) ? 0.0f : __expf(s_m[2] - m_max);
        float f3 = (s_m[3] <= -1e29f) ? 0.0f : __expf(s_m[3] - m_max);

        float d_total = s_d[0] * f0 + s_d[1] * f1 + s_d[2] * f2 + s_d[3] * f3;
        float inv_d = 1.0f / fmaxf(d_total, 1e-6f);

        float4 a0 = s_acc[0][lane];
        float4 a1 = s_acc[1][lane];
        float4 a2 = s_acc[2][lane];
        float4 a3 = s_acc[3][lane];

        float4 final_acc = make_float4(
            (a0.x * f0 + a1.x * f1 + a2.x * f2 + a3.x * f3) * inv_d,
            (a0.y * f0 + a1.y * f1 + a2.y * f2 + a3.y * f3) * inv_d,
            (a0.z * f0 + a1.z * f1 + a2.z * f2 + a3.z * f3) * inv_d,
            (a0.w * f0 + a1.w * f1 + a2.w * f2 + a3.w * f3) * inv_d
        );
        float4* out_vec = reinterpret_cast<float4*>(out_batch + (size_t)t * qDim + (size_t)head * (size_t)head_dim);
        out_vec[lane] = final_acc;
    }
}

RUDY_CUDA_EXPORT int rudy_cuda_rmdl_resident_init(
    int n_layers, int max_seq_len, int dim,
    int n_heads, int n_kv_heads, int head_dim, int kv_dim,
    int rope_dim, int ffn_dim, int vocab_size,
    float norm_eps, float rope_theta, float scale_res, float scale_embd, float scale_lmhead) {

    if (g_resGpu.initialized) {
        // If dimensions match, keep existing allocations
        if (g_resGpu.n_layers == n_layers && g_resGpu.dim == dim &&
            g_resGpu.ffn_dim == ffn_dim && g_resGpu.vocab_size == vocab_size) {
            g_resGpu.max_seq_len = max_seq_len;
            g_resGpu.scale_res = scale_res;
            g_resGpu.scale_embd = scale_embd;
            g_resGpu.scale_lmhead = scale_lmhead;
            return 1;
        }
    }

    g_resGpu.n_layers = n_layers;
    g_resGpu.max_seq_len = max_seq_len;
    g_resGpu.dim = dim;
    g_resGpu.n_heads = n_heads;
    g_resGpu.n_kv_heads = n_kv_heads;
    g_resGpu.head_dim = head_dim;
    g_resGpu.kv_dim = kv_dim;
    g_resGpu.rope_dim = rope_dim;
    g_resGpu.ffn_dim = ffn_dim;
    g_resGpu.vocab_size = vocab_size;
    g_resGpu.norm_eps = norm_eps;
    g_resGpu.rope_theta = rope_theta;
    g_resGpu.scale_res = scale_res;
    g_resGpu.scale_embd = scale_embd;
    g_resGpu.scale_lmhead = scale_lmhead;
    g_resGpu.has_qk_norm = 0;
    g_resGpu.neuron_sparsity_threshold = 0.0f;
    g_resGpu.layer_skip_mask = 0;
    g_resGpu.layer_skip_interval = 0;
    g_resGpu.early_exit_layer = 0;

    float h_freq[128];
    int half_rope = rope_dim >> 1;
    if (half_rope > 128) half_rope = 128;
    for (int p = 0; p < half_rope; p++) {
        h_freq[p] = 1.0f / powf(rope_theta, (float)(p * 2) / (float)rope_dim);
    }
    cudaMemcpyToSymbol(c_rope_inv_freq, h_freq, (size_t)half_rope * sizeof(float));

    if (g_stream == NULL) {
        if (cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking) != cudaSuccess) return 0;
    }

    // Allocate resident activations
    cudaMalloc(&g_resGpu.d_h, (size_t)dim * sizeof(float));
    cudaMalloc(&g_resGpu.d_norm, (size_t)dim * sizeof(float));
    cudaMalloc(&g_resGpu.d_q, (size_t)n_heads * (size_t)head_dim * sizeof(float));
    cudaMalloc(&g_resGpu.d_k, (size_t)kv_dim * sizeof(float));
    cudaMalloc(&g_resGpu.d_v, (size_t)kv_dim * sizeof(float));
    cudaMalloc(&g_resGpu.d_attn_out, (size_t)dim * sizeof(float));
    cudaMalloc(&g_resGpu.d_ffn_swiglu, (size_t)ffn_dim * sizeof(float));
    cudaMalloc(&g_resGpu.d_ffn_out, (size_t)dim * sizeof(float));
    cudaMalloc(&g_resGpu.d_logits, (size_t)vocab_size * sizeof(float));

    // Allocate resident KV Cache
    size_t kvCacheSize = (size_t)n_layers * (size_t)max_seq_len * (size_t)kv_dim * sizeof(float);
    cudaMalloc(&g_resGpu.d_k_cache, kvCacheSize);
    cudaMalloc(&g_resGpu.d_v_cache, kvCacheSize);
    cudaMemsetAsync(g_resGpu.d_k_cache, 0, kvCacheSize, g_stream);
    cudaMemsetAsync(g_resGpu.d_v_cache, 0, kvCacheSize, g_stream);

    // Allocate contiguous norm weight arena (1 single cudaMalloc replaces 169 separate allocations)
    size_t layerNormFloats = ((size_t)dim * 2 + (size_t)head_dim * 2);
    size_t totalNormFloats = (size_t)n_layers * layerNormFloats + (size_t)dim;
    cudaMalloc(&g_resGpu.d_norms_arena, totalNormFloats * sizeof(float));

    g_resGpu.d_attn_norms = (float**)calloc((size_t)n_layers, sizeof(float*));
    g_resGpu.d_ffn_norms  = (float**)calloc((size_t)n_layers, sizeof(float*));
    g_resGpu.d_q_norms    = (float**)calloc((size_t)n_layers, sizeof(float*));
    g_resGpu.d_k_norms    = (float**)calloc((size_t)n_layers, sizeof(float*));
    for (int l = 0; l < n_layers; l++) {
        size_t base = (size_t)l * layerNormFloats;
        g_resGpu.d_attn_norms[l] = g_resGpu.d_norms_arena + base;
        g_resGpu.d_ffn_norms[l]  = g_resGpu.d_norms_arena + base + dim;
        g_resGpu.d_q_norms[l]    = g_resGpu.d_norms_arena + base + dim * 2;
        g_resGpu.d_k_norms[l]    = g_resGpu.d_norms_arena + base + dim * 2 + head_dim;
    }
    g_resGpu.d_out_norm = g_resGpu.d_norms_arena + (size_t)n_layers * layerNormFloats;

    // Allocate layer registration pointer arrays
    g_resGpu.d_wQ = (const void**)calloc((size_t)n_layers, sizeof(void*));
    g_resGpu.d_wK = (const void**)calloc((size_t)n_layers, sizeof(void*));
    g_resGpu.d_wV = (const void**)calloc((size_t)n_layers, sizeof(void*));
    g_resGpu.d_wOut = (const void**)calloc((size_t)n_layers, sizeof(void*));
    g_resGpu.d_wGate = (const void**)calloc((size_t)n_layers, sizeof(void*));
    g_resGpu.d_wUp = (const void**)calloc((size_t)n_layers, sizeof(void*));
    g_resGpu.d_wDown = (const void**)calloc((size_t)n_layers, sizeof(void*));
    g_resGpu.layer_dend_alpha = (float*)calloc((size_t)n_layers, sizeof(float));
    g_resGpu.layer_is_out_q4 = (int*)calloc((size_t)n_layers, sizeof(int));
    g_resGpu.layer_is_down_q4 = (int*)calloc((size_t)n_layers, sizeof(int));

    cudaMalloc(&g_resGpu.d_pos, sizeof(int));
    cudaMalloc(&g_resGpu.d_tokenId, sizeof(int64_t));
    cudaHostAlloc((void**)&g_resGpu.h_pinPos, sizeof(int), cudaHostAllocDefault);
    cudaHostAlloc((void**)&g_resGpu.h_pinTokenId, sizeof(int64_t), cudaHostAllocDefault);

    ensureAsyncPipe((size_t)vocab_size * sizeof(float), (size_t)vocab_size * sizeof(float));

    // Allocate batched prefill activations (up to 128 tokens, ~8MB total)
    int maxBatch = 128;
    int qDim_init = n_heads * head_dim;
    cudaMalloc(&g_resGpu.d_batch_h, (size_t)maxBatch * (size_t)dim * sizeof(float));
    cudaMalloc(&g_resGpu.d_batch_norm, (size_t)maxBatch * (size_t)dim * sizeof(float));
    cudaMalloc(&g_resGpu.d_batch_q, (size_t)maxBatch * (size_t)qDim_init * sizeof(float));
    cudaMalloc(&g_resGpu.d_batch_k, (size_t)maxBatch * (size_t)kv_dim * sizeof(float));
    cudaMalloc(&g_resGpu.d_batch_v, (size_t)maxBatch * (size_t)kv_dim * sizeof(float));
    cudaMalloc(&g_resGpu.d_batch_attn_out, (size_t)maxBatch * (size_t)qDim_init * sizeof(float));
    cudaMalloc(&g_resGpu.d_batch_swiglu, (size_t)maxBatch * (size_t)ffn_dim * sizeof(float));
    cudaMalloc(&g_resGpu.d_batch_ffn_out, (size_t)maxBatch * (size_t)dim * sizeof(float));
    g_resGpu.batch_cap = maxBatch;

    g_resGpu.initialized = 1;
    return 1;
}

RUDY_CUDA_EXPORT void rudy_cuda_rmdl_resident_free(void) {
    if (!g_resGpu.initialized) return;
    if (g_resGpu.graph_captured) {
        if (g_resGpu.graphExecPrefill) cudaGraphExecDestroy(g_resGpu.graphExecPrefill);
        if (g_resGpu.graphPrefill) cudaGraphDestroy(g_resGpu.graphPrefill);
        g_resGpu.graphExecPrefill = NULL;
        g_resGpu.graphPrefill = NULL;
        if (g_resGpu.graphExec) cudaGraphExecDestroy(g_resGpu.graphExec);
        if (g_resGpu.graph) cudaGraphDestroy(g_resGpu.graph);
        g_resGpu.graph_captured = 0;
    }
    if (g_resGpu.d_prefillTokens) cudaFree(g_resGpu.d_prefillTokens);
    if (g_resGpu.d_prefillPos) cudaFree(g_resGpu.d_prefillPos);
    if (g_resGpu.h_pinPrefillTokens) cudaFreeHost(g_resGpu.h_pinPrefillTokens);
    if (g_resGpu.h_pinPrefillPos) cudaFreeHost(g_resGpu.h_pinPrefillPos);
    g_resGpu.d_prefillTokens = NULL;
    g_resGpu.d_prefillPos = NULL;
    g_resGpu.h_pinPrefillTokens = NULL;
    g_resGpu.h_pinPrefillPos = NULL;
    g_resGpu.prefill_cap = 0;

    if (g_resGpu.d_pos) cudaFree(g_resGpu.d_pos);
    if (g_resGpu.d_tokenId) cudaFree(g_resGpu.d_tokenId);
    if (g_resGpu.h_pinPos) cudaFreeHost(g_resGpu.h_pinPos);
    if (g_resGpu.h_pinTokenId) cudaFreeHost(g_resGpu.h_pinTokenId);

    cudaFree(g_resGpu.d_h);
    cudaFree(g_resGpu.d_norm);
    cudaFree(g_resGpu.d_q);
    cudaFree(g_resGpu.d_k);
    cudaFree(g_resGpu.d_v);
    cudaFree(g_resGpu.d_attn_out);
    cudaFree(g_resGpu.d_ffn_swiglu);
    cudaFree(g_resGpu.d_ffn_out);
    cudaFree(g_resGpu.d_logits);
    cudaFree(g_resGpu.d_k_cache);
    cudaFree(g_resGpu.d_v_cache);

    if (g_resGpu.d_batch_h) cudaFree(g_resGpu.d_batch_h);
    if (g_resGpu.d_batch_norm) cudaFree(g_resGpu.d_batch_norm);
    if (g_resGpu.d_batch_q) cudaFree(g_resGpu.d_batch_q);
    if (g_resGpu.d_batch_k) cudaFree(g_resGpu.d_batch_k);
    if (g_resGpu.d_batch_v) cudaFree(g_resGpu.d_batch_v);
    if (g_resGpu.d_batch_attn_out) cudaFree(g_resGpu.d_batch_attn_out);
    if (g_resGpu.d_batch_swiglu) cudaFree(g_resGpu.d_batch_swiglu);
    if (g_resGpu.d_batch_ffn_out) cudaFree(g_resGpu.d_batch_ffn_out);
    g_resGpu.d_batch_h = NULL;
    g_resGpu.d_batch_norm = NULL;
    g_resGpu.d_batch_q = NULL;
    g_resGpu.d_batch_k = NULL;
    g_resGpu.d_batch_v = NULL;
    g_resGpu.d_batch_attn_out = NULL;
    g_resGpu.d_batch_swiglu = NULL;
    g_resGpu.d_batch_ffn_out = NULL;
    g_resGpu.batch_cap = 0;

    if (g_resGpu.d_norms_arena) {
        cudaFree(g_resGpu.d_norms_arena);
        g_resGpu.d_norms_arena = NULL;
    }
    if (g_resGpu.d_attn_norms) free(g_resGpu.d_attn_norms);
    if (g_resGpu.d_ffn_norms)  free(g_resGpu.d_ffn_norms);
    if (g_resGpu.d_q_norms)    free(g_resGpu.d_q_norms);
    if (g_resGpu.d_k_norms)    free(g_resGpu.d_k_norms);
    g_resGpu.d_out_norm = NULL;
    if (g_resGpu.d_wQ) free(g_resGpu.d_wQ);
    if (g_resGpu.d_wK) free(g_resGpu.d_wK);
    if (g_resGpu.d_wV) free(g_resGpu.d_wV);
    if (g_resGpu.d_wOut) free(g_resGpu.d_wOut);
    if (g_resGpu.d_wGate) free(g_resGpu.d_wGate);
    if (g_resGpu.d_wUp) free(g_resGpu.d_wUp);
    if (g_resGpu.d_wDown) free(g_resGpu.d_wDown);
    if (g_resGpu.layer_dend_alpha) free(g_resGpu.layer_dend_alpha);
    if (g_resGpu.layer_is_out_q4) free(g_resGpu.layer_is_out_q4);
    if (g_resGpu.layer_is_down_q4) free(g_resGpu.layer_is_down_q4);
    memset(&g_resGpu, 0, sizeof(g_resGpu));
}

RUDY_CUDA_EXPORT void rudy_cuda_rmdl_resident_clear_kv(void) {
    if (!g_resGpu.initialized || !g_resGpu.d_k_cache) return;
    size_t kvCacheSize = (size_t)g_resGpu.n_layers * (size_t)g_resGpu.max_seq_len * (size_t)g_resGpu.kv_dim * sizeof(float);
    cudaMemsetAsync(g_resGpu.d_k_cache, 0, kvCacheSize, g_stream);
    cudaMemsetAsync(g_resGpu.d_v_cache, 0, kvCacheSize, g_stream);
}

RUDY_CUDA_EXPORT int rudy_cuda_rmdl_resident_upload_layer_norms(
    int layer, const float* h_attn_norm, const float* h_ffn_norm,
    const float* h_q_norm, const float* h_k_norm) {
    if (!g_resGpu.initialized || layer < 0 || layer >= g_resGpu.n_layers) return 0;
    cudaStream_t st = g_stream ? g_stream : 0;
    if (h_attn_norm && g_resGpu.d_attn_norms[layer]) {
        cudaMemcpyAsync(g_resGpu.d_attn_norms[layer], h_attn_norm, (size_t)g_resGpu.dim * sizeof(float), cudaMemcpyHostToDevice, st);
    }
    if (h_ffn_norm && g_resGpu.d_ffn_norms[layer]) {
        cudaMemcpyAsync(g_resGpu.d_ffn_norms[layer], h_ffn_norm, (size_t)g_resGpu.dim * sizeof(float), cudaMemcpyHostToDevice, st);
    }
    if (h_q_norm && g_resGpu.d_q_norms[layer]) {
        cudaMemcpyAsync(g_resGpu.d_q_norms[layer], h_q_norm, (size_t)g_resGpu.head_dim * sizeof(float), cudaMemcpyHostToDevice, st);
        g_resGpu.has_qk_norm = 1;
    }
    if (h_k_norm && g_resGpu.d_k_norms[layer]) {
        cudaMemcpyAsync(g_resGpu.d_k_norms[layer], h_k_norm, (size_t)g_resGpu.head_dim * sizeof(float), cudaMemcpyHostToDevice, st);
        g_resGpu.has_qk_norm = 1;
    }
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_rmdl_resident_upload_out_norm(const float* h_out_norm) {
    if (!g_resGpu.initialized || !g_resGpu.d_out_norm || !h_out_norm) return 0;
    cudaStream_t st = g_stream ? g_stream : 0;
    cudaMemcpyAsync(g_resGpu.d_out_norm, h_out_norm, (size_t)g_resGpu.dim * sizeof(float), cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_rmdl_resident_stage_h(const float* h_embd) {
    if (!g_resGpu.initialized || !h_embd) return 0;
    size_t dimBytes = (size_t)g_resGpu.dim * sizeof(float);
    if (!ensureAsyncPipe(dimBytes, dimBytes)) return 0;
    memcpy(g_pinX, h_embd, dimBytes);
    cudaMemcpyAsync(g_resGpu.d_h, g_pinX, dimBytes, cudaMemcpyHostToDevice, g_stream);
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_rmdl_resident_dequant_embd(const void* d_embd, int64_t tokenId) {
    if (!g_resGpu.initialized || !d_embd) return 0;
    int threads = 256;
    int blocks = (g_resGpu.dim + threads - 1) / threads;
    rudy_cuda_dequant_embd_q8_0_kernel<<<blocks, threads, 0, g_stream>>>(
        (const RmdlBlockQ8_0_gpu*)d_embd, g_resGpu.d_h, tokenId, NULL, g_resGpu.dim, g_resGpu.scale_embd, g_resGpu.vocab_size);
    return 1;
}

static cudaEvent_t g_ev_start = NULL;
static cudaEvent_t g_ev_layers_done = NULL;
static cudaEvent_t g_ev_lmhead_done = NULL;
static cudaEvent_t g_ev_d2h_done = NULL;

static int resident_forward_layer_impl(
    int layer, int pos, const int* d_pos_ptr,
    const void* d_wQ, const void* d_wK, const void* d_wV, const void* d_wOut,
    const void* d_wGate, const void* d_wUp, const void* d_wDown, float dendAlpha,
    int is_out_q4, int is_down_q4) {
    if (!g_resGpu.initialized || layer < 0 || layer >= g_resGpu.n_layers) return 0;

    if (layer == 0 && d_pos_ptr == NULL) {
        if (!g_ev_start) {
            cudaEventCreate(&g_ev_start);
            cudaEventCreate(&g_ev_layers_done);
            cudaEventCreate(&g_ev_lmhead_done);
            cudaEventCreate(&g_ev_d2h_done);
        }
        cudaEventRecord(g_ev_start, g_stream);
    }

    // Passive-Active Layer Skipping
    bool is_passive = false;
    if (g_resGpu.early_exit_layer > 0 && layer >= g_resGpu.early_exit_layer) {
        is_passive = true;
    } else if (g_resGpu.layer_skip_mask != 0 && (layer < 64) && ((g_resGpu.layer_skip_mask & (1ULL << layer)) != 0)) {
        is_passive = true;
    } else if (g_resGpu.layer_skip_interval > 1 && (layer % g_resGpu.layer_skip_interval) == 1 && layer != 0 && layer != g_resGpu.n_layers - 1) {
        is_passive = true;
    }

    if (is_passive) {
        if (layer < g_resGpu.n_layers - 1) {
            rudy_cuda_rmsnorm_dev_kernel<<<1, 256, 0, g_stream>>>(
                g_resGpu.d_h, g_resGpu.d_attn_norms[layer + 1], g_resGpu.d_norm,
                g_resGpu.dim, g_resGpu.norm_eps);
        }
        if (layer == g_resGpu.n_layers - 1 && d_pos_ptr == NULL && g_ev_layers_done) {
            cudaEventRecord(g_ev_layers_done, g_stream);
        }
        return 1;
    }

    if (!d_wQ || !d_wK || !d_wV || !d_wOut || !d_wGate || !d_wUp || !d_wDown) {
        return 0;
    }

    // 1. Input RMSNorm: d_h -> d_norm (only on layer 0; subsequent layers were fused at Step 12!)
    if (layer == 0) {
        rudy_cuda_rmsnorm_dev_kernel<<<1, 256, 0, g_stream>>>(
            g_resGpu.d_h, g_resGpu.d_attn_norms[0], g_resGpu.d_norm,
            g_resGpu.dim, g_resGpu.norm_eps);
    }

    // 2. Fused Q, K, V Projections directly on GPU (Multi-Warp Fused 2-Warp Kernel, 2 rows/block!)
    int qDim = g_resGpu.n_heads * g_resGpu.head_dim;
    int totalQKV = qDim + g_resGpu.kv_dim + g_resGpu.kv_dim;
    if ((g_resGpu.dim % 64) == 0) {
        int blocksQKV = (totalQKV + 1) >> 1;
        rudy_cuda_gemv_q4_0_qkv_fused_2warp_kernel<<<blocksQKV, 128, 0, g_stream>>>(
            g_resGpu.d_norm,
            (const RmdlBlockQ4_0_gpu*)d_wQ,
            (const RmdlBlockQ4_0_gpu*)d_wK,
            (const RmdlBlockQ4_0_gpu*)d_wV,
            g_resGpu.d_q, g_resGpu.d_k, g_resGpu.d_v,
            g_resGpu.dim, qDim, g_resGpu.kv_dim);
    } else {
        int blocksQKV = (totalQKV * 32 + 127) / 128;
        rudy_cuda_gemv_q4_0_qkv_fused_kernel<<<blocksQKV, 128, 0, g_stream>>>(
            g_resGpu.d_norm,
            (const RmdlBlockQ4_0_gpu*)d_wQ,
            (const RmdlBlockQ4_0_gpu*)d_wK,
            (const RmdlBlockQ4_0_gpu*)d_wV,
            g_resGpu.d_q, g_resGpu.d_k, g_resGpu.d_v,
            g_resGpu.dim, qDim, g_resGpu.kv_dim);
    }

    // 3. Per-Head Q & K RMSNorm (only if model uses Q/K norm)
    if (g_resGpu.has_qk_norm) {
        int blocksNQ = (g_resGpu.n_heads * 32 + 127) / 128;
        int blocksNK = (g_resGpu.n_kv_heads * 32 + 127) / 128;
        rudy_cuda_qk_norm_dev_kernel<<<blocksNQ, 128, 0, g_stream>>>(
            g_resGpu.d_q, g_resGpu.d_q_norms[layer], g_resGpu.n_heads, g_resGpu.head_dim, g_resGpu.norm_eps);
        rudy_cuda_qk_norm_dev_kernel<<<blocksNK, 128, 0, g_stream>>>(
            g_resGpu.d_k, g_resGpu.d_k_norms[layer], g_resGpu.n_kv_heads, g_resGpu.head_dim, g_resGpu.norm_eps);
    }

    // 4 & 5. Fused RoPE + KV-Cache Append (Single Kernel Launch)
    int safePos = (pos >= g_resGpu.max_seq_len) ? (g_resGpu.max_seq_len - 1) : pos;
    int total_rope_threads = g_resGpu.n_heads * (g_resGpu.rope_dim >> 1);
    if (g_resGpu.kv_dim > total_rope_threads) total_rope_threads = g_resGpu.kv_dim;
    int blocksFusedRoPE = (total_rope_threads + 255) / 256;
    rudy_cuda_rope_and_kv_append_dev_kernel<<<blocksFusedRoPE, 256, 0, g_stream>>>(
        g_resGpu.d_q, g_resGpu.d_k, g_resGpu.d_k_cache, g_resGpu.d_v_cache, g_resGpu.d_v,
        layer, safePos, d_pos_ptr, g_resGpu.max_seq_len,
        g_resGpu.head_dim, g_resGpu.rope_dim, g_resGpu.kv_dim,
        g_resGpu.n_heads, g_resGpu.n_kv_heads, g_resGpu.rope_theta);

    // 6. Vectorized float4 FlashAttention-2 (4-warp Split-K per head across n_heads SM blocks)
    float qk_scale = 1.0f / sqrtf((float)g_resGpu.head_dim);
    rudy_cuda_flash_attn_1tok_4warp_kernel<<<g_resGpu.n_heads, 128, 0, g_stream>>>(
        g_resGpu.d_q, g_resGpu.d_k_cache, g_resGpu.d_v_cache, g_resGpu.d_attn_out,
        layer, safePos, d_pos_ptr, g_resGpu.max_seq_len, g_resGpu.kv_dim,
        g_resGpu.n_heads, g_resGpu.n_kv_heads, g_resGpu.head_dim, qk_scale);

    // 7. Output Projection (Multi-Warp 2-Warp Q4_0 or Q8_0, 2 rows/block!)
    int blocksOut = (g_resGpu.dim * 32 + 127) / 128;
    if (is_out_q4) {
        if ((qDim % 64) == 0) {
            int blocksOut2Row = (g_resGpu.dim + 1) >> 1;
            rudy_cuda_gemv_q4_0_2warp_kernel<<<blocksOut2Row, 128, 0, g_stream>>>(
                g_resGpu.d_attn_out, (const RmdlBlockQ4_0_gpu*)d_wOut, g_resGpu.d_ffn_out,
                qDim, g_resGpu.dim);
        } else {
            rudy_cuda_gemv_q4_0_kernel<<<blocksOut, 128, 0, g_stream>>>(
                g_resGpu.d_attn_out, (const RmdlBlockQ4_0_gpu*)d_wOut, g_resGpu.d_ffn_out,
                qDim, g_resGpu.dim, NULL);
        }
    } else {
        if ((qDim % 128) == 0) {
            rudy_cuda_gemv_q8_0_4warp_kernel<<<g_resGpu.dim, 128, 0, g_stream>>>(
                g_resGpu.d_attn_out, (const RmdlBlockQ8_0_gpu*)d_wOut, g_resGpu.d_ffn_out,
                qDim, g_resGpu.dim);
        } else if ((qDim % 64) == 0) {
            rudy_cuda_gemv_q8_0_2warp_kernel<<<g_resGpu.dim, 64, 0, g_stream>>>(
                g_resGpu.d_attn_out, (const RmdlBlockQ8_0_gpu*)d_wOut, g_resGpu.d_ffn_out,
                qDim, g_resGpu.dim);
        } else {
            rudy_cuda_gemv_q8_0_kernel<<<blocksOut, 128, 0, g_stream>>>(
                g_resGpu.d_attn_out, (const RmdlBlockQ8_0_gpu*)d_wOut, g_resGpu.d_ffn_out,
                qDim, g_resGpu.dim, NULL);
        }
    }

    // 8 & 9. Fused Residual Add 1 + Post-Attention / FFN RMSNorm: d_h += d_ffn_out * scale_res -> d_norm
    rudy_cuda_residual_rmsnorm_dev_kernel<<<1, 256, 0, g_stream>>>(
        g_resGpu.d_h, g_resGpu.d_ffn_out, g_resGpu.d_ffn_norms[layer], g_resGpu.d_norm,
        g_resGpu.dim, g_resGpu.scale_res, g_resGpu.norm_eps);

    // 10. FFN Fused Gate + Up + SwiGLU: d_norm -> d_ffn_swiglu (Multi-Warp 2-Warp Kernel, 2 rows/block!)
    if ((g_resGpu.dim % 64) == 0) {
        int blocksFfn2Row = (g_resGpu.ffn_dim + 1) >> 1;
        rudy_cuda_gemv_q4_0_gate_up_swiglu_2warp_kernel<<<blocksFfn2Row, 128, 0, g_stream>>>(
            g_resGpu.d_norm, (const RmdlBlockQ4_0_gpu*)d_wGate, (const RmdlBlockQ4_0_gpu*)d_wUp,
            g_resGpu.d_ffn_swiglu, g_resGpu.dim, g_resGpu.ffn_dim, dendAlpha, g_resGpu.neuron_sparsity_threshold);
    } else {
        int blocksFfn = (g_resGpu.ffn_dim * 32 + 127) / 128;
        rudy_cuda_gemv_q4_0_gate_up_swiglu_kernel<<<blocksFfn, 128, 0, g_stream>>>(
            g_resGpu.d_norm, (const RmdlBlockQ4_0_gpu*)d_wGate, (const RmdlBlockQ4_0_gpu*)d_wUp,
            g_resGpu.d_ffn_swiglu, g_resGpu.dim, g_resGpu.ffn_dim, dendAlpha, g_resGpu.neuron_sparsity_threshold);
    }

    // 11. FFN Down Projection: d_ffn_swiglu -> d_ffn_out (Multi-Warp 4-Warp / 2-Warp Q4_0 or Q8_0)
    if (is_down_q4) {
        if ((g_resGpu.ffn_dim % 128) == 0) {
            rudy_cuda_gemv_q4_0_down_4warp_kernel<<<g_resGpu.dim, 128, 0, g_stream>>>(
                g_resGpu.d_ffn_swiglu, (const RmdlBlockQ4_0_gpu*)d_wDown, g_resGpu.d_ffn_out,
                g_resGpu.ffn_dim, g_resGpu.dim);
        } else if ((g_resGpu.ffn_dim % 64) == 0) {
            rudy_cuda_gemv_q4_0_down_2warp_kernel<<<g_resGpu.dim, 64, 0, g_stream>>>(
                g_resGpu.d_ffn_swiglu, (const RmdlBlockQ4_0_gpu*)d_wDown, g_resGpu.d_ffn_out,
                g_resGpu.ffn_dim, g_resGpu.dim);
        } else {
            rudy_cuda_gemv_q4_0_kernel<<<blocksOut, 128, 0, g_stream>>>(
                g_resGpu.d_ffn_swiglu, (const RmdlBlockQ4_0_gpu*)d_wDown, g_resGpu.d_ffn_out,
                g_resGpu.ffn_dim, g_resGpu.dim, NULL);
        }
    } else {
        if ((g_resGpu.ffn_dim % 128) == 0) {
            rudy_cuda_gemv_q8_0_4warp_kernel<<<g_resGpu.dim, 128, 0, g_stream>>>(
                g_resGpu.d_ffn_swiglu, (const RmdlBlockQ8_0_gpu*)d_wDown, g_resGpu.d_ffn_out,
                g_resGpu.ffn_dim, g_resGpu.dim);
        } else if ((g_resGpu.ffn_dim % 64) == 0) {
            rudy_cuda_gemv_q8_0_2warp_kernel<<<g_resGpu.dim, 64, 0, g_stream>>>(
                g_resGpu.d_ffn_swiglu, (const RmdlBlockQ8_0_gpu*)d_wDown, g_resGpu.d_ffn_out,
                g_resGpu.ffn_dim, g_resGpu.dim);
        } else {
            rudy_cuda_gemv_q8_0_kernel<<<blocksOut, 128, 0, g_stream>>>(
                g_resGpu.d_ffn_swiglu, (const RmdlBlockQ8_0_gpu*)d_wDown, g_resGpu.d_ffn_out,
                g_resGpu.ffn_dim, g_resGpu.dim, NULL);
        }
    }

    // 12. Residual Add 2 (Fused with next layer's Input RMSNorm if layer < n_layers - 1)
    if (layer < g_resGpu.n_layers - 1) {
        rudy_cuda_residual_rmsnorm_dev_kernel<<<1, 256, 0, g_stream>>>(
            g_resGpu.d_h, g_resGpu.d_ffn_out, g_resGpu.d_attn_norms[layer + 1], g_resGpu.d_norm,
            g_resGpu.dim, g_resGpu.scale_res, g_resGpu.norm_eps);
    } else {
        int blocksRes = (g_resGpu.dim + 255) / 256;
        rudy_cuda_residual_add_dev_kernel<<<blocksRes, 256, 0, g_stream>>>(
            g_resGpu.d_h, g_resGpu.d_ffn_out, g_resGpu.dim, g_resGpu.scale_res);
    }

    if (layer == g_resGpu.n_layers - 1 && d_pos_ptr == NULL && g_ev_layers_done) {
        cudaEventRecord(g_ev_layers_done, g_stream);
    }

    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_rmdl_resident_forward_layer(
    int layer, int pos,
    const void* d_wQ, const void* d_wK, const void* d_wV, const void* d_wOut,
    const void* d_wGate, const void* d_wUp, const void* d_wDown, float dendAlpha,
    int is_out_q4, int is_down_q4) {
    return resident_forward_layer_impl(
        layer, pos, NULL,
        d_wQ, d_wK, d_wV, d_wOut,
        d_wGate, d_wUp, d_wDown, dendAlpha,
        is_out_q4, is_down_q4);
}

RUDY_CUDA_EXPORT int rudy_cuda_rmdl_resident_forward_finish(
    const void* d_lmhead, int is_q4, float* h_logits) {
    if (!g_resGpu.initialized || !d_lmhead || !h_logits) return 0;

    // 1. Final Output RMSNorm: d_h -> d_norm
    rudy_cuda_rmsnorm_dev_kernel<<<1, 256, 0, g_stream>>>(
        g_resGpu.d_h, g_resGpu.d_out_norm, g_resGpu.d_norm,
        g_resGpu.dim, g_resGpu.norm_eps);

    // 2. LM Head Projection: d_norm -> d_logits (Q4_0 or Q8_0)
    int blocksHead = (g_resGpu.vocab_size * 32 + 127) / 128;
    if (is_q4) {
        rudy_cuda_gemv_q4_0_kernel<<<blocksHead, 128, 0, g_stream>>>(
            g_resGpu.d_norm, (const RmdlBlockQ4_0_gpu*)d_lmhead, g_resGpu.d_logits,
            g_resGpu.dim, g_resGpu.vocab_size, NULL);
    } else {
        rudy_cuda_gemv_q8_0_kernel<<<blocksHead, 128, 0, g_stream>>>(
            g_resGpu.d_norm, (const RmdlBlockQ8_0_gpu*)d_lmhead, g_resGpu.d_logits,
            g_resGpu.dim, g_resGpu.vocab_size, NULL);
    }

    // 3. Scale LM Head if needed
    if (g_resGpu.scale_lmhead > 0.0f && g_resGpu.scale_lmhead != 1.0f) {
        int blocksScale = (g_resGpu.vocab_size + 255) / 256;
        rudy_cuda_scale_vec_kernel<<<blocksScale, 256, 0, g_stream>>>(
            g_resGpu.d_logits, g_resGpu.vocab_size, g_resGpu.scale_lmhead);
    }

    if (g_ev_lmhead_done) cudaEventRecord(g_ev_lmhead_done, g_stream);

    // 4. Download logits to host with SINGLE sync
    size_t vocabBytes = (size_t)g_resGpu.vocab_size * sizeof(float);
    if (!ensureAsyncPipe(vocabBytes, vocabBytes)) return 0;
    cudaMemcpyAsync(g_pinY, g_resGpu.d_logits, vocabBytes, cudaMemcpyDeviceToHost, g_stream);
    cudaStreamSynchronize(g_stream);
    if (h_logits != g_pinY) {
        memcpy(h_logits, g_pinY, vocabBytes);
    }

    if (getenv("RMDL_PROFILE") != NULL && g_ev_start && g_ev_layers_done && g_ev_lmhead_done && g_ev_d2h_done) {
        float t_layers = 0, t_lmhead = 0, t_d2h = 0;
        cudaEventElapsedTime(&t_layers, g_ev_start, g_ev_layers_done);
        cudaEventElapsedTime(&t_lmhead, g_ev_layers_done, g_ev_lmhead_done);
        cudaEventElapsedTime(&t_d2h, g_ev_lmhead_done, g_ev_d2h_done);
        static int ev_count = 0;
        if ((ev_count++ % 10) == 0) {
            fprintf(stderr, "[GPU_EVENT_PROFILE] 42 Layers: %.2f ms | LM Head: %.2f ms | D2H (522KB): %.2f ms | Total GPU: %.2f ms\n",
                    t_layers, t_lmhead, t_d2h, t_layers + t_lmhead + t_d2h);
        }
    }

    if (getenv("RUDY_DEBUG_INFERENCE") != NULL) {
        float maxL = -1e30f;
        int maxI = 0;
        int nanCount = 0;
        for (int i = 0; i < g_resGpu.vocab_size; i++) {
            if (isnan(h_logits[i])) nanCount++;
            if (h_logits[i] > maxL) { maxL = h_logits[i]; maxI = i; }
        }
        fprintf(stderr, "[DEBUG FINISH GPU] is_q4=%d logits[0..4]=[%.4f, %.4f, %.4f, %.4f, %.4f] maxLogit=%.4f (idx=%d) nans=%d\n",
                is_q4, h_logits[0], h_logits[1], h_logits[2], h_logits[3], h_logits[4], maxL, maxI, nanCount);
    }
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_rmdl_resident_register_layer(
    int layer,
    const void* d_wQ, const void* d_wK, const void* d_wV, const void* d_wOut,
    const void* d_wGate, const void* d_wUp, const void* d_wDown, float dendAlpha,
    int is_out_q4, int is_down_q4) {
    if (!g_resGpu.initialized || layer < 0 || layer >= g_resGpu.n_layers) return 0;
    if (!g_resGpu.d_wQ) return 0;
    g_resGpu.d_wQ[layer] = d_wQ;
    g_resGpu.d_wK[layer] = d_wK;
    g_resGpu.d_wV[layer] = d_wV;
    g_resGpu.d_wOut[layer] = d_wOut;
    g_resGpu.d_wGate[layer] = d_wGate;
    g_resGpu.d_wUp[layer] = d_wUp;
    g_resGpu.d_wDown[layer] = d_wDown;
    g_resGpu.layer_dend_alpha[layer] = dendAlpha;
    g_resGpu.layer_is_out_q4[layer] = is_out_q4;
    g_resGpu.layer_is_down_q4[layer] = is_down_q4;
    return 1;
}

static int captureResidentGraph(void) {
    if (!g_resGpu.initialized || !g_resGpu.d_lmhead || !g_resGpu.d_embd) return 0;
    for (int l = 0; l < g_resGpu.n_layers; l++) {
        if (!g_resGpu.d_wQ[l] || !g_resGpu.d_wK[l] || !g_resGpu.d_wV[l] || !g_resGpu.d_wOut[l] ||
            !g_resGpu.d_wGate[l] || !g_resGpu.d_wUp[l] || !g_resGpu.d_wDown[l]) return 0;
    }
    if (g_resGpu.graph_captured) {
        if (g_resGpu.graphExecPrefill) cudaGraphExecDestroy(g_resGpu.graphExecPrefill);
        if (g_resGpu.graphPrefill) cudaGraphDestroy(g_resGpu.graphPrefill);
        g_resGpu.graphExecPrefill = NULL;
        g_resGpu.graphPrefill = NULL;
        if (g_resGpu.graphExec) cudaGraphExecDestroy(g_resGpu.graphExec);
        if (g_resGpu.graph) cudaGraphDestroy(g_resGpu.graph);
        g_resGpu.graphExec = NULL;
        g_resGpu.graph = NULL;
        g_resGpu.graph_captured = 0;
    }

    *g_resGpu.h_pinPos = 0;
    *g_resGpu.h_pinTokenId = 0;
    cudaMemcpy(g_resGpu.d_pos, g_resGpu.h_pinPos, sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(g_resGpu.d_tokenId, g_resGpu.h_pinTokenId, sizeof(int64_t), cudaMemcpyHostToDevice);

    // 1. Capture Fast Prefill Graph (Embedding + 42 Layers, skips RMSNorm & 284MB LM Head)
    cudaError_t err = cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeGlobal);
    if (err == cudaSuccess) {
        if (g_resGpu.d_embd && g_resGpu.is_embd_q8) {
            int threads = 256;
            int blocks = (g_resGpu.dim + threads - 1) / threads;
            rudy_cuda_dequant_embd_q8_0_kernel<<<blocks, threads, 0, g_stream>>>(
                (const RmdlBlockQ8_0_gpu*)g_resGpu.d_embd, g_resGpu.d_h, 0, g_resGpu.d_tokenId,
                g_resGpu.dim, g_resGpu.scale_embd, g_resGpu.vocab_size);
        }
        for (int l = 0; l < g_resGpu.n_layers; l++) {
            resident_forward_layer_impl(
                l, 0, g_resGpu.d_pos,
                g_resGpu.d_wQ[l], g_resGpu.d_wK[l], g_resGpu.d_wV[l], g_resGpu.d_wOut[l],
                g_resGpu.d_wGate[l], g_resGpu.d_wUp[l], g_resGpu.d_wDown[l],
                g_resGpu.layer_dend_alpha[l],
                g_resGpu.layer_is_out_q4[l], g_resGpu.layer_is_down_q4[l]);
        }
        err = cudaStreamEndCapture(g_stream, &g_resGpu.graphPrefill);
        if (err == cudaSuccess) {
            cudaGraphInstantiate(&g_resGpu.graphExecPrefill, g_resGpu.graphPrefill, 0);
        }
    }

    // 2. Capture Full Generation Graph (Embedding + 42 Layers + RMSNorm + LM Head)
    err = cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeGlobal);
    if (err != cudaSuccess) {
        fprintf(stderr, "[RMDL CUDA GRAPH] Begin capture failed: %s\n", cudaGetErrorString(err));
        return 0;
    }

    // Embedding dequantization reading dynamically from d_tokenId
    if (g_resGpu.d_embd && g_resGpu.is_embd_q8) {
        int threads = 256;
        int blocks = (g_resGpu.dim + threads - 1) / threads;
        rudy_cuda_dequant_embd_q8_0_kernel<<<blocks, threads, 0, g_stream>>>(
            (const RmdlBlockQ8_0_gpu*)g_resGpu.d_embd, g_resGpu.d_h, 0, g_resGpu.d_tokenId,
            g_resGpu.dim, g_resGpu.scale_embd, g_resGpu.vocab_size);
    }

    // All 42 transformer layers reading pos dynamically from d_pos
    for (int l = 0; l < g_resGpu.n_layers; l++) {
        resident_forward_layer_impl(
            l, 0, g_resGpu.d_pos,
            g_resGpu.d_wQ[l], g_resGpu.d_wK[l], g_resGpu.d_wV[l], g_resGpu.d_wOut[l],
            g_resGpu.d_wGate[l], g_resGpu.d_wUp[l], g_resGpu.d_wDown[l],
            g_resGpu.layer_dend_alpha[l],
            g_resGpu.layer_is_out_q4[l], g_resGpu.layer_is_down_q4[l]);
    }

    // Final Output RMSNorm: d_h -> d_norm
    rudy_cuda_rmsnorm_dev_kernel<<<1, 256, 0, g_stream>>>(
        g_resGpu.d_h, g_resGpu.d_out_norm, g_resGpu.d_norm,
        g_resGpu.dim, g_resGpu.norm_eps);

    // LM Head Projection: d_norm -> d_logits
    int blocksHead = (g_resGpu.vocab_size * 32 + 127) / 128;
    if (g_resGpu.is_lmhead_q4) {
        rudy_cuda_gemv_q4_0_kernel<<<blocksHead, 128, 0, g_stream>>>(
            g_resGpu.d_norm, (const RmdlBlockQ4_0_gpu*)g_resGpu.d_lmhead, g_resGpu.d_logits,
            g_resGpu.dim, g_resGpu.vocab_size, NULL);
    } else {
        rudy_cuda_gemv_q8_0_kernel<<<blocksHead, 128, 0, g_stream>>>(
            g_resGpu.d_norm, (const RmdlBlockQ8_0_gpu*)g_resGpu.d_lmhead, g_resGpu.d_logits,
            g_resGpu.dim, g_resGpu.vocab_size, NULL);
    }

    // Scale LM Head if needed
    if (g_resGpu.scale_lmhead > 0.0f && g_resGpu.scale_lmhead != 1.0f) {
        int blocksScale = (g_resGpu.vocab_size + 255) / 256;
        rudy_cuda_scale_vec_kernel<<<blocksScale, 256, 0, g_stream>>>(
            g_resGpu.d_logits, g_resGpu.vocab_size, g_resGpu.scale_lmhead);
    }

    err = cudaStreamEndCapture(g_stream, &g_resGpu.graph);
    if (err != cudaSuccess) {
        fprintf(stderr, "[RMDL CUDA GRAPH] End capture failed: %s\n", cudaGetErrorString(err));
        return 0;
    }

    err = cudaGraphInstantiate(&g_resGpu.graphExec, g_resGpu.graph, 0);
    if (err != cudaSuccess) {
        fprintf(stderr, "[RMDL CUDA GRAPH] Graph instantiate failed: %s\n", cudaGetErrorString(err));
        cudaGraphDestroy(g_resGpu.graph);
        g_resGpu.graph = NULL;
        return 0;
    }

    g_resGpu.graph_captured = 1;
    fprintf(stderr, "[RMDL CUDA GRAPH] 100%% Hardware CUDA Dual-Graph instantiated! (Prefill Graph + Full Generation Graph)\n");
    return 1;
}

RUDY_CUDA_EXPORT void rudy_cuda_rmdl_resident_set_passive_active(
    float neuron_thresh, uint64_t skip_mask, int skip_interval, int early_exit) {
    int changed = (g_resGpu.neuron_sparsity_threshold != neuron_thresh ||
                   g_resGpu.layer_skip_mask != skip_mask ||
                   g_resGpu.layer_skip_interval != skip_interval ||
                   g_resGpu.early_exit_layer != early_exit);
    g_resGpu.neuron_sparsity_threshold = neuron_thresh;
    g_resGpu.layer_skip_mask = skip_mask;
    g_resGpu.layer_skip_interval = skip_interval;
    g_resGpu.early_exit_layer = early_exit;
    if (changed && g_resGpu.graph_captured && getenv("RUDY_NO_CUDA_GRAPH") == NULL) {
        captureResidentGraph();
    }
}

RUDY_CUDA_EXPORT int rudy_cuda_rmdl_resident_register_head(
    const void* d_lmhead, int is_lmhead_q4, const void* d_embd, int is_embd_q8) {
    if (!g_resGpu.initialized) return 0;
    g_resGpu.d_lmhead = d_lmhead;
    g_resGpu.is_lmhead_q4 = is_lmhead_q4;
    g_resGpu.d_embd = d_embd;
    g_resGpu.is_embd_q8 = is_embd_q8;

    if (getenv("RUDY_NO_CUDA_GRAPH") == NULL) {
        captureResidentGraph();
    }
    return 1;
}

static cudaEvent_t g_ev_graph_start = NULL;
static cudaEvent_t g_ev_graph_end = NULL;
static cudaEvent_t g_ev_d2h_end = NULL;

RUDY_CUDA_EXPORT int rudy_cuda_rmdl_resident_forward_token(
    int64_t tokenId, int pos, float* outLogits) {
    if (!g_resGpu.initialized) return 0;
    if (tokenId < 0 || (g_resGpu.vocab_size > 0 && tokenId >= g_resGpu.vocab_size)) {
        tokenId = 0;
    }

    // Hardware CUDA Graph Path: Instant single-dispatch execution with 0 CPU overhead
    if (g_resGpu.graph_captured) {
        *g_resGpu.h_pinPos = pos;
        *g_resGpu.h_pinTokenId = tokenId;
        cudaMemcpyAsync(g_resGpu.d_pos, g_resGpu.h_pinPos, sizeof(int), cudaMemcpyHostToDevice, g_stream);
        cudaMemcpyAsync(g_resGpu.d_tokenId, g_resGpu.h_pinTokenId, sizeof(int64_t), cudaMemcpyHostToDevice, g_stream);

        if (outLogits == NULL && g_resGpu.graphExecPrefill != NULL) {
            // Fast Prefill Graph: skips LM Head (saves 284MB reads per prefill token)
            cudaGraphLaunch(g_resGpu.graphExecPrefill, g_stream);
            cudaStreamSynchronize(g_stream);
            return 1;
        }

        if (getenv("RMDL_PROFILE") != NULL && outLogits != NULL) {
            if (!g_ev_graph_start) {
                cudaEventCreate(&g_ev_graph_start);
                cudaEventCreate(&g_ev_graph_end);
                cudaEventCreate(&g_ev_d2h_end);
            }
            cudaEventRecord(g_ev_graph_start, g_stream);
        }

        cudaGraphLaunch(g_resGpu.graphExec, g_stream);

        if (outLogits != NULL) {
            if (getenv("RMDL_PROFILE") != NULL && g_ev_graph_end) {
                cudaEventRecord(g_ev_graph_end, g_stream);
            }

            size_t vocabBytes = (size_t)g_resGpu.vocab_size * sizeof(float);
            if (ensureAsyncPipe(vocabBytes, vocabBytes)) {
                cudaMemcpyAsync(g_pinY, g_resGpu.d_logits, vocabBytes, cudaMemcpyDeviceToHost, g_stream);
                if (getenv("RMDL_PROFILE") != NULL && g_ev_d2h_end) {
                    cudaEventRecord(g_ev_d2h_end, g_stream);
                }
                cudaStreamSynchronize(g_stream);
                if (outLogits != g_pinY) {
                    memcpy(outLogits, g_pinY, vocabBytes);
                }

                static int graph_ev_count = 0;
                if (getenv("RMDL_PROFILE") != NULL && g_ev_graph_start && g_ev_graph_end && g_ev_d2h_end) {
                    if ((graph_ev_count++ % 20) == 0) {
                        float t_graph = 0, t_d2h = 0;
                        cudaEventElapsedTime(&t_graph, g_ev_graph_start, g_ev_graph_end);
                        cudaEventElapsedTime(&t_d2h, g_ev_graph_end, g_ev_d2h_end);
                        fprintf(stderr, "[GRAPH_EXEC_PROFILE] Graph (42 layers + Coalesced Head): %.2f ms | D2H (522KB): %.2f ms | Total GPU: %.2f ms\n",
                                t_graph, t_d2h, t_graph + t_d2h);
                    }
                }
            }
        } else {
            cudaStreamSynchronize(g_stream);
        }
        return 1;
    }

    // Fallback or prefill intermediate path:
    if (g_resGpu.d_embd && g_resGpu.is_embd_q8) {
        int threads = 256;
        int blocks = (g_resGpu.dim + threads - 1) / threads;
        rudy_cuda_dequant_embd_q8_0_kernel<<<blocks, threads, 0, g_stream>>>(
            (const RmdlBlockQ8_0_gpu*)g_resGpu.d_embd, g_resGpu.d_h, tokenId, NULL, g_resGpu.dim, g_resGpu.scale_embd, g_resGpu.vocab_size);
    }

    for (int l = 0; l < g_resGpu.n_layers; l++) {
        rudy_cuda_rmdl_resident_forward_layer(
            l, pos,
            g_resGpu.d_wQ[l], g_resGpu.d_wK[l], g_resGpu.d_wV[l], g_resGpu.d_wOut[l],
            g_resGpu.d_wGate[l], g_resGpu.d_wUp[l], g_resGpu.d_wDown[l],
            g_resGpu.layer_dend_alpha[l],
            g_resGpu.layer_is_out_q4[l], g_resGpu.layer_is_down_q4[l]);
    }

    if (outLogits != NULL) {
        return rudy_cuda_rmdl_resident_forward_finish(
            g_resGpu.d_lmhead, g_resGpu.is_lmhead_q4, outLogits);
    }
    return 1;
}

// ------------------------------------------------------------------------------
// Hardware Zero-Host-Sync Native Batch Prefill Sequence Pipeline
// All prompt tokens & positions uploaded in 1 single DMA H2D;
// intermediate prefill tokens queued on GPU hardware stream with zero CPU syncs;
// only final token executes LM Head; single sync at end.
// ------------------------------------------------------------------------------
RUDY_CUDA_EXPORT int rudy_cuda_rmdl_resident_prefill_sequence(
    const int64_t* tokenIds, int count, int startPos, float* outLogits) {
    if (!g_resGpu.initialized || count <= 0) return 0;

    if (count == 1) {
        return rudy_cuda_rmdl_resident_forward_token(tokenIds[0], startPos, outLogits);
    }

    // Hardware Batched Prefill Pipeline: Weights read ONCE per layer for all B tokens!
    if (g_resGpu.d_batch_h != NULL && g_resGpu.d_wQ != NULL && g_resGpu.d_wQ[0] != NULL &&
        g_resGpu.d_embd != NULL && g_resGpu.is_embd_q8) {
        // Ensure prefill staging buffers are allocated
        if (g_resGpu.prefill_cap < count) {
            int newCap = count + 512;
            if (g_resGpu.d_prefillTokens) cudaFree(g_resGpu.d_prefillTokens);
            if (g_resGpu.d_prefillPos) cudaFree(g_resGpu.d_prefillPos);
            if (g_resGpu.h_pinPrefillTokens) cudaFreeHost(g_resGpu.h_pinPrefillTokens);
            if (g_resGpu.h_pinPrefillPos) cudaFreeHost(g_resGpu.h_pinPrefillPos);

            cudaError_t e1 = cudaMalloc(&g_resGpu.d_prefillTokens, (size_t)newCap * sizeof(int64_t));
            cudaError_t e2 = cudaMalloc(&g_resGpu.d_prefillPos, (size_t)newCap * sizeof(int));
            cudaError_t e3 = cudaHostAlloc((void**)&g_resGpu.h_pinPrefillTokens, (size_t)newCap * sizeof(int64_t), cudaHostAllocDefault);
            cudaError_t e4 = cudaHostAlloc((void**)&g_resGpu.h_pinPrefillPos, (size_t)newCap * sizeof(int), cudaHostAllocDefault);
            (void)e1; (void)e2;
            if (e3 != cudaSuccess || !g_resGpu.h_pinPrefillTokens) {
                g_resGpu.h_pinPrefillTokens = (int64_t*)malloc((size_t)newCap * sizeof(int64_t));
            }
            if (e4 != cudaSuccess || !g_resGpu.h_pinPrefillPos) {
                g_resGpu.h_pinPrefillPos = (int*)malloc((size_t)newCap * sizeof(int));
            }
            g_resGpu.prefill_cap = newCap;
        }

        // 1. Stage all tokens and positions in pinned memory
        for (int i = 0; i < count; i++) {
            int64_t tid = tokenIds[i];
            if (tid < 0 || (g_resGpu.vocab_size > 0 && tid >= g_resGpu.vocab_size)) tid = 0;
            g_resGpu.h_pinPrefillTokens[i] = tid;
            g_resGpu.h_pinPrefillPos[i] = startPos + i;
        }

        // 2. Single H2D DMA upload for all tokens & positions
        cudaMemcpyAsync(g_resGpu.d_prefillTokens, g_resGpu.h_pinPrefillTokens,
                        (size_t)count * sizeof(int64_t), cudaMemcpyHostToDevice, g_stream);
        cudaMemcpyAsync(g_resGpu.d_prefillPos, g_resGpu.h_pinPrefillPos,
                        (size_t)count * sizeof(int), cudaMemcpyHostToDevice, g_stream);

        int qDim = g_resGpu.n_heads * g_resGpu.head_dim;
        int totalQKV = qDim + g_resGpu.kv_dim + g_resGpu.kv_dim;
        float qk_scale = 1.0f / sqrtf((float)g_resGpu.head_dim);
        if (getenv("RUDY_DEBUG_INFERENCE") != NULL) {
            fprintf(stderr, "[DEBUG RESIDENT] layer 0: is_out_q4=%d is_down_q4=%d\n",
                    g_resGpu.layer_is_out_q4[0], g_resGpu.layer_is_down_q4[0]);
        }

        int processed = 0;
        int curBatch = 0;
        while (processed < count) {
            curBatch = count - processed;
            if (curBatch > 128) curBatch = 128;
            int curStartPos = startPos + processed;

            int numTiles = (curBatch + 15) >> 4;
            dim3 gridQKV((totalQKV * 32 + 127) / 128, numTiles);
            dim3 gridOut((g_resGpu.dim * 32 + 127) / 128, numTiles);
            dim3 gridFfn((g_resGpu.ffn_dim * 32 + 127) / 128, numTiles);

            // Embedding lookup for curBatch tokens: d_prefillTokens + processed -> d_batch_h
            dim3 gridEmbd((g_resGpu.dim + 255) / 256, curBatch);
            rudy_cuda_dequant_embd_q8_0_batch_kernel<<<gridEmbd, 256, 0, g_stream>>>(
                (const RmdlBlockQ8_0_gpu*)g_resGpu.d_embd, g_resGpu.d_batch_h,
                g_resGpu.d_prefillTokens + processed,
                g_resGpu.dim, g_resGpu.scale_embd, g_resGpu.vocab_size, curBatch);

            // Layer-by-layer Batched Forward (42 layers)
            for (int l = 0; l < g_resGpu.n_layers; l++) {
                // 1. Input RMSNorm (only on layer 0; subsequent layers were fused at Step 8!)
                if (l == 0) {
                    rudy_cuda_rmsnorm_batch_kernel<<<curBatch, 256, 0, g_stream>>>(
                        g_resGpu.d_batch_h, g_resGpu.d_attn_norms[0], g_resGpu.d_batch_norm,
                        g_resGpu.dim, g_resGpu.norm_eps, curBatch);
                }

                // 2. Fused QKV Projections (Weights read ONCE per 16 tokens)
                rudy_cuda_gemv_q4_0_qkv_fused_batch_tokens_kernel<<<gridQKV, 128, 0, g_stream>>>(
                    g_resGpu.d_batch_norm,
                    (const RmdlBlockQ4_0_gpu*)g_resGpu.d_wQ[l],
                    (const RmdlBlockQ4_0_gpu*)g_resGpu.d_wK[l],
                    (const RmdlBlockQ4_0_gpu*)g_resGpu.d_wV[l],
                    g_resGpu.d_batch_q, g_resGpu.d_batch_k, g_resGpu.d_batch_v,
                    g_resGpu.dim, qDim, g_resGpu.kv_dim, curBatch);

                // 3. Optional Q/K norm
                if (g_resGpu.has_qk_norm) {
                    for (int t = 0; t < curBatch; t++) {
                        int blocksNQ = (g_resGpu.n_heads * 32 + 127) / 128;
                        int blocksNK = (g_resGpu.n_kv_heads * 32 + 127) / 128;
                        rudy_cuda_qk_norm_dev_kernel<<<blocksNQ, 128, 0, g_stream>>>(
                            g_resGpu.d_batch_q + (size_t)t * qDim, g_resGpu.d_q_norms[l],
                            g_resGpu.n_heads, g_resGpu.head_dim, g_resGpu.norm_eps);
                        rudy_cuda_qk_norm_dev_kernel<<<blocksNK, 128, 0, g_stream>>>(
                            g_resGpu.d_batch_k + (size_t)t * g_resGpu.kv_dim, g_resGpu.d_k_norms[l],
                            g_resGpu.n_kv_heads, g_resGpu.head_dim, g_resGpu.norm_eps);
                    }
                }

                // 4. RoPE + Append to KV Cache
                int half_rope = g_resGpu.rope_dim >> 1;
                int total_threads = g_resGpu.n_heads * half_rope;
                if (g_resGpu.kv_dim > total_threads) total_threads = g_resGpu.kv_dim;
                dim3 gridRoPE((total_threads + 255) / 256, curBatch);
                rudy_cuda_rope_and_kv_append_batch_kernel<<<gridRoPE, 256, 0, g_stream>>>(
                    g_resGpu.d_batch_q, g_resGpu.d_batch_k,
                    g_resGpu.d_k_cache, g_resGpu.d_v_cache, g_resGpu.d_batch_v,
                    l, curStartPos, g_resGpu.max_seq_len,
                    g_resGpu.head_dim, g_resGpu.rope_dim, g_resGpu.kv_dim,
                    g_resGpu.n_heads, g_resGpu.n_kv_heads, g_resGpu.rope_theta,
                    curBatch, qDim);

                // 5. FlashAttention-2 (All heads across curBatch tokens in 1 launch)
                dim3 gridAttn(g_resGpu.n_heads, curBatch);
                rudy_cuda_flash_attn_batch_kernel<<<gridAttn, 128, 0, g_stream>>>(
                    g_resGpu.d_batch_q, g_resGpu.d_k_cache, g_resGpu.d_v_cache,
                    g_resGpu.d_batch_attn_out,
                    l, curStartPos, g_resGpu.max_seq_len, g_resGpu.kv_dim,
                    g_resGpu.n_heads, g_resGpu.n_kv_heads, g_resGpu.head_dim, qk_scale,
                    curBatch, qDim);

                // 6. Output Projection (Weights read ONCE per 16 tokens)
                if (g_resGpu.layer_is_out_q4[l]) {
                    rudy_cuda_gemv_q4_0_batch_tokens_kernel<<<gridOut, 128, 0, g_stream>>>(
                        g_resGpu.d_batch_attn_out, (const RmdlBlockQ4_0_gpu*)g_resGpu.d_wOut[l],
                        g_resGpu.d_batch_ffn_out, qDim, g_resGpu.dim, curBatch);
                } else {
                    rudy_cuda_gemv_q8_0_batch_tokens_kernel<<<gridOut, 128, 0, g_stream>>>(
                        g_resGpu.d_batch_attn_out, (const RmdlBlockQ8_0_gpu*)g_resGpu.d_wOut[l],
                        g_resGpu.d_batch_ffn_out, qDim, g_resGpu.dim, curBatch);
                }

                // 7. Fused Residual Add 1 + Post-Attn RMSNorm
                rudy_cuda_residual_rmsnorm_batch_kernel<<<curBatch, 256, 0, g_stream>>>(
                    g_resGpu.d_batch_h, g_resGpu.d_batch_ffn_out, g_resGpu.d_ffn_norms[l], g_resGpu.d_batch_norm,
                    g_resGpu.dim, g_resGpu.scale_res, g_resGpu.norm_eps, curBatch);

                // 8. FFN Gate + Up + SwiGLU (Weights read ONCE per 16 tokens)
                rudy_cuda_gemv_q4_0_gate_up_swiglu_batch_tokens_kernel<<<gridFfn, 128, 0, g_stream>>>(
                    g_resGpu.d_batch_norm,
                    (const RmdlBlockQ4_0_gpu*)g_resGpu.d_wGate[l],
                    (const RmdlBlockQ4_0_gpu*)g_resGpu.d_wUp[l],
                    g_resGpu.d_batch_swiglu, g_resGpu.dim, g_resGpu.ffn_dim,
                    g_resGpu.layer_dend_alpha[l], curBatch);

                // 9. FFN Down Projection (Weights read ONCE per 16 tokens)
                if (g_resGpu.layer_is_down_q4[l]) {
                    rudy_cuda_gemv_q4_0_batch_tokens_kernel<<<gridOut, 128, 0, g_stream>>>(
                        g_resGpu.d_batch_swiglu, (const RmdlBlockQ4_0_gpu*)g_resGpu.d_wDown[l],
                        g_resGpu.d_batch_ffn_out, g_resGpu.ffn_dim, g_resGpu.dim, curBatch);
                } else {
                    rudy_cuda_gemv_q8_0_batch_tokens_kernel<<<gridOut, 128, 0, g_stream>>>(
                        g_resGpu.d_batch_swiglu, (const RmdlBlockQ8_0_gpu*)g_resGpu.d_wDown[l],
                        g_resGpu.d_batch_ffn_out, g_resGpu.ffn_dim, g_resGpu.dim, curBatch);
                }

                // 10. Residual Add 2 (Fused with next layer's Input RMSNorm if layer < n_layers - 1)
                if (l < g_resGpu.n_layers - 1) {
                    rudy_cuda_residual_rmsnorm_batch_kernel<<<curBatch, 256, 0, g_stream>>>(
                        g_resGpu.d_batch_h, g_resGpu.d_batch_ffn_out, g_resGpu.d_attn_norms[l + 1], g_resGpu.d_batch_norm,
                        g_resGpu.dim, g_resGpu.scale_res, g_resGpu.norm_eps, curBatch);
                } else {
                    int blocksRes = (curBatch * g_resGpu.dim + 255) / 256;
                    rudy_cuda_residual_add_batch_kernel<<<blocksRes, 256, 0, g_stream>>>(
                        g_resGpu.d_batch_h, g_resGpu.d_batch_ffn_out, g_resGpu.dim, g_resGpu.scale_res, curBatch);
                }
            } // end 42 layers

            processed += curBatch;
        } // end while

        // Copy last prompt token's hidden state to g_resGpu.d_h
        int lastTokIdx = curBatch - 1;
        cudaMemcpyAsync(g_resGpu.d_h, g_resGpu.d_batch_h + (size_t)lastTokIdx * (size_t)g_resGpu.dim,
                        (size_t)g_resGpu.dim * sizeof(float), cudaMemcpyDeviceToDevice, g_stream);

        // Compute logits for the final prompt token if requested
        if (outLogits != NULL) {
            return rudy_cuda_rmdl_resident_forward_finish(
                g_resGpu.d_lmhead, g_resGpu.is_lmhead_q4, outLogits);
        } else {
            cudaStreamSynchronize(g_stream);
        }
        return 1;
    }

    if (!g_resGpu.graph_captured || !g_resGpu.graphExecPrefill) {
        // Fallback: sequential token-by-token
        for (int i = 0; i < count; i++) {
            rudy_cuda_rmdl_resident_forward_token(tokenIds[i], startPos + i, (i == count - 1) ? outLogits : NULL);
        }
        return 1;
    }

    // Ensure prefill staging buffers are allocated
    if (g_resGpu.prefill_cap < count) {
        int newCap = count + 512;
        if (g_resGpu.d_prefillTokens) cudaFree(g_resGpu.d_prefillTokens);
        if (g_resGpu.d_prefillPos) cudaFree(g_resGpu.d_prefillPos);
        if (g_resGpu.h_pinPrefillTokens) cudaFreeHost(g_resGpu.h_pinPrefillTokens);
        if (g_resGpu.h_pinPrefillPos) cudaFreeHost(g_resGpu.h_pinPrefillPos);

        cudaMalloc(&g_resGpu.d_prefillTokens, (size_t)newCap * sizeof(int64_t));
        cudaMalloc(&g_resGpu.d_prefillPos, (size_t)newCap * sizeof(int));
        cudaHostAlloc((void**)&g_resGpu.h_pinPrefillTokens, (size_t)newCap * sizeof(int64_t), cudaHostAllocDefault);
        cudaHostAlloc((void**)&g_resGpu.h_pinPrefillPos, (size_t)newCap * sizeof(int), cudaHostAllocDefault);
        g_resGpu.prefill_cap = newCap;
    }

    // 1. Stage all tokens and positions in pinned memory
    for (int i = 0; i < count; i++) {
        int64_t tid = tokenIds[i];
        if (tid < 0 || (g_resGpu.vocab_size > 0 && tid >= g_resGpu.vocab_size)) tid = 0;
        g_resGpu.h_pinPrefillTokens[i] = tid;
        g_resGpu.h_pinPrefillPos[i] = startPos + i;
    }

    // 2. Single H2D DMA upload for all tokens & positions
    cudaMemcpyAsync(g_resGpu.d_prefillTokens, g_resGpu.h_pinPrefillTokens,
                    (size_t)count * sizeof(int64_t), cudaMemcpyHostToDevice, g_stream);
    cudaMemcpyAsync(g_resGpu.d_prefillPos, g_resGpu.h_pinPrefillPos,
                    (size_t)count * sizeof(int), cudaMemcpyHostToDevice, g_stream);

    // 3. Queue all prefill tokens (tokens 0 .. count - 2) on g_stream using graphExecPrefill
    for (int i = 0; i < count - 1; i++) {
        cudaMemcpyAsync(g_resGpu.d_tokenId, g_resGpu.d_prefillTokens + i,
                        sizeof(int64_t), cudaMemcpyDeviceToDevice, g_stream);
        cudaMemcpyAsync(g_resGpu.d_pos, g_resGpu.d_prefillPos + i,
                        sizeof(int), cudaMemcpyDeviceToDevice, g_stream);
        cudaGraphLaunch(g_resGpu.graphExecPrefill, g_stream);
    }

    // 4. Last token (count - 1): queue with full graphExec (includes LM Head)
    int lastIdx = count - 1;
    cudaMemcpyAsync(g_resGpu.d_tokenId, g_resGpu.d_prefillTokens + lastIdx,
                    sizeof(int64_t), cudaMemcpyDeviceToDevice, g_stream);
    cudaMemcpyAsync(g_resGpu.d_pos, g_resGpu.d_prefillPos + lastIdx,
                    sizeof(int), cudaMemcpyDeviceToDevice, g_stream);
    cudaGraphLaunch(g_resGpu.graphExec, g_stream);

    // 5. Download logits to host if requested, then synchronize ONCE
    if (outLogits != NULL) {
        size_t vocabBytes = (size_t)g_resGpu.vocab_size * sizeof(float);
        if (ensureAsyncPipe(vocabBytes, vocabBytes)) {
            cudaMemcpyAsync(g_pinY, g_resGpu.d_logits, vocabBytes, cudaMemcpyDeviceToHost, g_stream);
            cudaStreamSynchronize(g_stream);
            if (outLogits != g_pinY) {
                memcpy(outLogits, g_pinY, vocabBytes);
            }
        } else {
            cudaStreamSynchronize(g_stream);
        }
    } else {
        cudaStreamSynchronize(g_stream);
    }
    return 1;
}

RUDY_CUDA_EXPORT float* rudy_cuda_rmdl_resident_get_pinned_logits(void) {
    if (!g_resGpu.initialized || g_resGpu.vocab_size <= 0) return NULL;
    size_t vocabBytes = (size_t)g_resGpu.vocab_size * sizeof(float);
    if (!ensureAsyncPipe(vocabBytes, vocabBytes)) return NULL;
    return g_pinY;
}

} // extern "C"

