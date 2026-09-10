// ==============================================================================
// RudyLang — Native CUDA GPU Acceleration Engine (NVIDIA RTX 3070 Ti)
// Exposes High-Performance CUDA Kernels for Neural Network Tensor Operations
// ==============================================================================

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdio.h>
#include <math.h>

#ifdef _WIN32
#define RUDY_CUDA_EXPORT __declspec(dllexport)
#else
#define RUDY_CUDA_EXPORT
#endif

// ------------------------------------------------------------------------------
// CUDA Kernels
// ------------------------------------------------------------------------------

__global__ void matmul_f32_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int i = 0; i < K; i++) {
            sum += A[row * K + i] * B[i * N + col];
        }
        C[row * N + col] = sum;
    }
}

__global__ void rmsnorm_f32_kernel(const float* x, float* out, int N, float rms) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        out[idx] = x[idx] / rms;
    }
}

__global__ void swiglu_f32_kernel(const float* gate, const float* up, float* out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float g = gate[idx];
        float silu_g = g / (1.0f + expf(-g));
        out[idx] = silu_g * up[idx];
    }
}

__global__ void adam_step_f32_kernel(float* p, const float* g, float* m, float* v, int N,
                                     float lr, float beta1, float beta2, float eps, int step) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float grad = g[idx];
        m[idx] = beta1 * m[idx] + (1.0f - beta1) * grad;
        v[idx] = beta2 * v[idx] + (1.0f - beta2) * (grad * grad);

        float m_hat = m[idx] / (1.0f - powf(beta1, (float)step));
        float v_hat = v[idx] / (1.0f - powf(beta2, (float)step));

        p[idx] -= (lr * m_hat) / (sqrtf(v_hat) + eps);
    }
}

// ------------------------------------------------------------------------------
// C API Functions Exported to Rudy
// ------------------------------------------------------------------------------

extern "C" {

static char g_device_name[256] = "No CUDA Device";

RUDY_CUDA_EXPORT int rudy_cuda_is_available() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    return (err == cudaSuccess && count > 0) ? 1 : 0;
}

RUDY_CUDA_EXPORT const char* rudy_cuda_get_device_name() {
    int count = 0;
    if (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
            snprintf(g_device_name, sizeof(g_device_name), "%s", prop.name);
            return g_device_name;
        }
    }
    return g_device_name;
}

RUDY_CUDA_EXPORT int rudy_cuda_matmul_f32(const float* h_A, const float* h_B, float* h_C, int M, int N, int K) {
    size_t size_A = M * K * sizeof(float);
    size_t size_B = K * N * sizeof(float);
    size_t size_C = M * N * sizeof(float);

    float *d_A, *d_B, *d_C;
    if (cudaMalloc(&d_A, size_A) != cudaSuccess) return 0;
    if (cudaMalloc(&d_B, size_B) != cudaSuccess) { cudaFree(d_A); return 0; }
    if (cudaMalloc(&d_C, size_C) != cudaSuccess) { cudaFree(d_A); cudaFree(d_B); return 0; }

    cudaMemcpy(d_A, h_A, size_A, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size_B, cudaMemcpyHostToDevice);

    dim3 threads(16, 16);
    dim3 blocks((N + threads.x - 1) / threads.x, (M + threads.y - 1) / threads.y);

    matmul_f32_kernel<<<blocks, threads>>>(d_A, d_B, d_C, M, N, K);
    cudaDeviceSynchronize();

    cudaMemcpy(h_C, d_C, size_C, cudaMemcpyDeviceToHost);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_rmsnorm_f32(const float* h_x, float* h_out, int N, float eps) {
    double sum_sq = 0.0;
    for (int i = 0; i < N; i++) {
        sum_sq += (double)h_x[i] * (double)h_x[i];
    }
    float rms = (float)sqrt(sum_sq / (double)N + (double)eps);

    size_t size = N * sizeof(float);
    float *d_x, *d_out;
    if (cudaMalloc(&d_x, size) != cudaSuccess) return 0;
    if (cudaMalloc(&d_out, size) != cudaSuccess) { cudaFree(d_x); return 0; }

    cudaMemcpy(d_x, h_x, size, cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    rmsnorm_f32_kernel<<<blocks, threads>>>(d_x, d_out, N, rms);
    cudaDeviceSynchronize();

    cudaMemcpy(h_out, d_out, size, cudaMemcpyDeviceToHost);

    cudaFree(d_x);
    cudaFree(d_out);
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_swiglu_f32(const float* h_gate, const float* h_up, float* h_out, int N) {
    size_t size = N * sizeof(float);
    float *d_gate, *d_up, *d_out;
    if (cudaMalloc(&d_gate, size) != cudaSuccess) return 0;
    if (cudaMalloc(&d_up, size) != cudaSuccess) { cudaFree(d_gate); return 0; }
    if (cudaMalloc(&d_out, size) != cudaSuccess) { cudaFree(d_gate); cudaFree(d_up); return 0; }

    cudaMemcpy(d_gate, h_gate, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_up, h_up, size, cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    swiglu_f32_kernel<<<blocks, threads>>>(d_gate, d_up, d_out, N);
    cudaDeviceSynchronize();

    cudaMemcpy(h_out, d_out, size, cudaMemcpyDeviceToHost);

    cudaFree(d_gate);
    cudaFree(d_up);
    cudaFree(d_out);
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_adam_step_f32(float* h_p, const float* h_g, float* h_m, float* h_v, int N,
                                            float lr, float beta1, float beta2, float eps, int step) {
    size_t size = N * sizeof(float);
    float *d_p, *d_g, *d_m, *d_v;
    if (cudaMalloc(&d_p, size) != cudaSuccess) return 0;
    if (cudaMalloc(&d_g, size) != cudaSuccess) { cudaFree(d_p); return 0; }
    if (cudaMalloc(&d_m, size) != cudaSuccess) { cudaFree(d_p); cudaFree(d_g); return 0; }
    if (cudaMalloc(&d_v, size) != cudaSuccess) { cudaFree(d_p); cudaFree(d_g); cudaFree(d_m); return 0; }

    cudaMemcpy(d_p, h_p, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_g, h_g, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_m, h_m, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, h_v, size, cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    adam_step_f32_kernel<<<blocks, threads>>>(d_p, d_g, d_m, d_v, N, lr, beta1, beta2, eps, step);
    cudaDeviceSynchronize();

    cudaMemcpy(h_p, d_p, size, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_m, d_m, size, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_v, d_v, size, cudaMemcpyDeviceToHost);

    cudaFree(d_p);
    cudaFree(d_g);
    cudaFree(d_m);
    cudaFree(d_v);
    return 1;
}

__global__ void gelu_f32_kernel(const float* x, float* out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float val = x[idx];
        float val3 = val * val * val;
        float inner = 0.7978845608f * (val + 0.044715f * val3);
        out[idx] = 0.5f * val * (1.0f + tanhf(inner));
    }
}

RUDY_CUDA_EXPORT int rudy_cuda_gelu_f32(const float* h_in, float* h_out, int N) {
    size_t size = N * sizeof(float);
    float *d_in, *d_out;
    if (cudaMalloc(&d_in, size) != cudaSuccess) return 0;
    if (cudaMalloc(&d_out, size) != cudaSuccess) { cudaFree(d_in); return 0; }

    cudaMemcpy(d_in, h_in, size, cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    gelu_f32_kernel<<<blocks, threads>>>(d_in, d_out, N);
    cudaDeviceSynchronize();

    cudaMemcpy(h_out, d_out, size, cudaMemcpyDeviceToHost);

    cudaFree(d_in);
    cudaFree(d_out);
    return 1;
}

__global__ void rope_f32_kernel(const float* x, float* out, int pos, int dim, float theta) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_dim = dim / 2;
    if (idx < half_dim) {
        float freq = 1.0f / powf(theta, (float)(2 * idx) / (float)dim);
        float angle = (float)pos * freq;
        float cos_a = cosf(angle);
        float sin_a = sinf(angle);

        float x0 = x[2 * idx];
        float x1 = x[2 * idx + 1];

        out[2 * idx]     = x0 * cos_a - x1 * sin_a;
        out[2 * idx + 1] = x0 * sin_a + x1 * cos_a;
    }
}

RUDY_CUDA_EXPORT int rudy_cuda_rope_f32(const float* h_in, float* h_out, int pos, int dim, float theta) {
    size_t size = dim * sizeof(float);
    float *d_in, *d_out;
    if (cudaMalloc(&d_in, size) != cudaSuccess) return 0;
    if (cudaMalloc(&d_out, size) != cudaSuccess) { cudaFree(d_in); return 0; }

    cudaMemcpy(d_in, h_in, size, cudaMemcpyHostToDevice);

    int threads = 128;
    int blocks = (dim / 2 + threads - 1) / threads;

    rope_f32_kernel<<<blocks, threads>>>(d_in, d_out, pos, dim, theta);
    cudaDeviceSynchronize();

    cudaMemcpy(h_out, d_out, size, cudaMemcpyDeviceToHost);

    cudaFree(d_in);
    cudaFree(d_out);
    return 1;
}

__global__ void ternary_gemm_f32_kernel(const float* x, const signed char* W, float* out, int M, int K, float gamma) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M) {
        float sum = 0.0f;
        const signed char* w_row = W + row * K;
        for (int c = 0; c < K; c++) {
            signed char q = w_row[c];
            if (q == 1) {
                sum += x[c];
            } else if (q == -1) {
                sum -= x[c];
            }
        }
        out[row] = sum * gamma;
    }
}

RUDY_CUDA_EXPORT int rudy_cuda_ternary_gemm_f32(const float* h_x, const signed char* h_W, float* h_out,
                                               int M, int K, float gamma) {
    size_t size_x = K * sizeof(float);
    size_t size_W = (size_t)M * (size_t)K * sizeof(signed char);
    size_t size_out = (size_t)M * sizeof(float);

    float* d_x;
    signed char* d_W;
    float* d_out;

    if (cudaMalloc(&d_x, size_x) != cudaSuccess) return 0;
    if (cudaMalloc(&d_W, size_W) != cudaSuccess) { cudaFree(d_x); return 0; }
    if (cudaMalloc(&d_out, size_out) != cudaSuccess) { cudaFree(d_x); cudaFree(d_W); return 0; }

    cudaMemcpy(d_x, h_x, size_x, cudaMemcpyHostToDevice);
    cudaMemcpy(d_W, h_W, size_W, cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (M + threads - 1) / threads;

    ternary_gemm_f32_kernel<<<blocks, threads>>>(d_x, d_W, d_out, M, K, gamma);
    cudaDeviceSynchronize();

    cudaMemcpy(h_out, d_out, size_out, cudaMemcpyDeviceToHost);

    cudaFree(d_x);
    cudaFree(d_W);
    cudaFree(d_out);
    return 1;
}

__global__ void ternary_gemm_2bit_f32_kernel(const float* x, const unsigned char* W_packed, float* out,
                                             int M, int K, float gamma) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M) {
        float sum = 0.0f;
        int row_bytes = (K + 3) / 4;
        const unsigned char* w_row = W_packed + row * row_bytes;
        int c = 0;
        for (int b_idx = 0; b_idx < row_bytes && c < K; b_idx++) {
            unsigned char byte_val = w_row[b_idx];
            #pragma unroll
            for (int t = 0; t < 4 && c < K; t++, c++) {
                int q = (byte_val >> (t * 2)) & 0x03;
                if (q == 1) sum += x[c];
                else if (q == 2) sum -= x[c];
            }
        }
        out[row] = sum * gamma;
    }
}

RUDY_CUDA_EXPORT int rudy_cuda_ternary_gemm_2bit_f32(const float* h_x, const unsigned char* h_W_packed,
                                                    float* h_out, int M, int K, float gamma) {
    int row_bytes = (K + 3) / 4;
    size_t size_x = K * sizeof(float);
    size_t size_W = (size_t)M * (size_t)row_bytes * sizeof(unsigned char);
    size_t size_out = (size_t)M * sizeof(float);

    float* d_x;
    unsigned char* d_W;
    float* d_out;

    if (cudaMalloc(&d_x, size_x) != cudaSuccess) return 0;
    if (cudaMalloc(&d_W, size_W) != cudaSuccess) { cudaFree(d_x); return 0; }
    if (cudaMalloc(&d_out, size_out) != cudaSuccess) { cudaFree(d_x); cudaFree(d_W); return 0; }

    cudaMemcpy(d_x, h_x, size_x, cudaMemcpyHostToDevice);
    cudaMemcpy(d_W, h_W_packed, size_W, cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (M + threads - 1) / threads;

    ternary_gemm_2bit_f32_kernel<<<blocks, threads>>>(d_x, d_W, d_out, M, K, gamma);
    cudaDeviceSynchronize();

    cudaMemcpy(h_out, d_out, size_out, cudaMemcpyDeviceToHost);

    cudaFree(d_x);
    cudaFree(d_W);
    cudaFree(d_out);
    return 1;
}

} // extern "C"

