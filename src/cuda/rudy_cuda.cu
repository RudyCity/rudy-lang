// ==============================================================================
// RudyLang — Native CUDA GPU Acceleration Engine (NVIDIA RTX 3070 Ti)
// Exposes High-Performance CUDA Kernels for Neural Network Tensor Operations
// ==============================================================================

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#if defined(_WIN32)
#include <windows.h>
#include <cublas_v2.h> /* types only; functions resolved at runtime */
#endif

#ifdef _WIN32
#define RUDY_CUDA_EXPORT __declspec(dllexport)
#else
#define RUDY_CUDA_EXPORT
#endif

// ------------------------------------------------------------------------------
// P2-1 cuBLAS dynamic-load backend
// ------------------------------------------------------------------------------
// Policy (grand-plan risk item R3): NEVER statically link cuBLAS. The library
// is probed at first GEMM; when present we route float GEMM through
// cublasSgemm, when absent the naive kernel below stays as the documented
// fallback so toolkit-less machines still work. RUDY_NO_CUBLAS=1 in the
// environment forces the naive path (A/B benchmarking kill-switch).

#if defined(_WIN32)
static HMODULE g_cublas_dll = NULL;
static cublasHandle_t g_cublas_handle = NULL;
/* tri-state: 0 = not probed yet, 1 = ready, -1 = unavailable / kill-switched */
static int g_cublas_state = 0;

typedef cublasStatus_t (*fn_cublasCreate_v2)(cublasHandle_t*);
typedef cublasStatus_t (*fn_cublasSgemm)(cublasHandle_t, cublasOperation_t,
                                         cublasOperation_t, int, int, int,
                                         const float*, const float*, int,
                                         const float*, int, const float*,
                                         float*, int);
static fn_cublasCreate_v2 p_cublasCreate_v2 = NULL;
static fn_cublasSgemm      p_cublasSgemm    = NULL;
typedef cublasStatus_t (*fn_cublasDgemm)(cublasHandle_t, cublasOperation_t,
                                         cublasOperation_t, int, int, int,
                                         const double*, const double*, int,
                                         const double*, int, const double*,
                                         double*, int);
static fn_cublasDgemm      p_cublasDgemm    = NULL;
static int g_cublas_last = 0; /* last cublasSgemm status (diag) */

static int ensureCublas(void) {
    if (g_cublas_state != 0) return (g_cublas_state > 0) ? 1 : 0;
    g_cublas_state = -1; /* pessimistic until proven otherwise */
    if (getenv("RUDY_NO_CUBLAS") != NULL) return 0;

    /* Probe order mirrors the rudy_cuda.dll discovery convention:
     * 1. bare name -> whatever is on PATH (toolkit bin, the staged copy in
     *    %LOCALAPPDATA%\Programs\rudy, ...) - covers most installs;
     * 2. explicit %CUDA_PATH%\bin\<name> - the Toolkit installer sets
     *    CUDA_PATH machine-wide even when its bin dir is not on PATH;
     * 3. the CUDA 11 name as a last resort for older installs. */
    const char* versions[] = { "cublas64_12.dll", "cublas64_11.dll" };
    char path[MAX_PATH];
    for (int v = 0; v < 2 && !g_cublas_dll; v++) {
        g_cublas_dll = LoadLibraryA(versions[v]);
        if (!g_cublas_dll) {
            const char* cudaPath = getenv("CUDA_PATH");
            if (cudaPath && strlen(cudaPath) < MAX_PATH - 32) {
                snprintf(path, sizeof(path), "%s\\bin\\%s", cudaPath, versions[v]);
                g_cublas_dll = LoadLibraryA(path);
            }
        }
    }
    if (!g_cublas_dll) return 0;

    p_cublasCreate_v2 = (fn_cublasCreate_v2)GetProcAddress(g_cublas_dll, "cublasCreate_v2");
    p_cublasSgemm     = (fn_cublasSgemm)GetProcAddress(g_cublas_dll, "cublasSgemm_v2");
    /* P2-2: the _v2 suffix is load-bearing on Windows - the bare
     * "cublasDgemm" export is the Fortran-ABI wrapper (by-reference
     * args, no handle), the exact trap P2-1 hit with cublasSgemm. */
    p_cublasDgemm     = (fn_cublasDgemm)GetProcAddress(g_cublas_dll, "cublasDgemm_v2");
    if (!p_cublasCreate_v2 || !p_cublasSgemm || !p_cublasDgemm) return 0;
    if (p_cublasCreate_v2(&g_cublas_handle) != CUBLAS_STATUS_SUCCESS) return 0;

    g_cublas_state = 1;
    return 1;
}
#else
/* Non-Windows builds of this DLL do not exist today (nvcc -shared is the only
 * build path); keep the stub so the .cu still compiles everywhere. */
static int ensureCublas(void) { return 0; }
#endif

/* P2-2 perf finding (RTX 3070 Ti, zero-copy ctypes A/B, random data,
 * best-of-20): cuBLAS DGEMM loses to the naive kernel by 3-9% at every
 * probed size on GeForce (FP64 = 1/64 FP32 rate, no DP tensor cores,
 * DGEMM tuned for datacenter parts). Default therefore stays naive;
 * RUDY_CUBLAS_F64=1 opts in to the cuBLAS f64 route for machines with
 * strong FP64. RUDY_NO_CUBLAS=1 still kills every cuBLAS route. */
static int cublasF64Enabled(void) {
    static int cached = -1;
    if (cached == -1) cached = (getenv("RUDY_CUBLAS_F64") != NULL) ? 1 : 0;
    return cached;
}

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

/* Introspection for the harness / A/B scripts: 1 = cuBLAS GEMM will be
 * used by rudy_cuda_matmul_f32 (P2-1) and rudy_cuda_linear_forward_f64
 * (P2-2), 0 = naive kernel path. Probes lazily. */
RUDY_CUDA_EXPORT int rudy_cuda_cublas_available(void) {
    return ensureCublas();
}

/* 1 = the f64 linear forward AND backward GEMMs will route through
 * cublasDgemm (requires cuBLAS present AND RUDY_CUBLAS_F64=1; default
 * is the naive kernels per the P2-2 perf finding). */
RUDY_CUDA_EXPORT int rudy_cuda_cublas_f64_available(void) {
    return (ensureCublas() && cublasF64Enabled()) ? 1 : 0;
}

/* Diagnostics: low 16 bits = last cuBLAS gemm status (Sgemm or Dgemm,
 * 0 = success once attempted), bits 16+ = loader tri-state
 * (1 ready / -1 unavailable). */
RUDY_CUDA_EXPORT int rudy_cuda_cublas_diag(void) {
    return (g_cublas_last & 0xFFFF) | (g_cublas_state << 16);
}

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

    /* ---- GEMM dispatch (P2-1) ------------------------------------------
     * Rudy tensors are ROW-MAJOR: A[M,K] ld K, B[K,N] ld N, C[M,N] ld N.
     * cuBLAS is COLUMN-MAJOR. Instead of ever transposing data, use the
     * classic identity: a row-major MxK buffer viewed as column-major is
     * its own transpose (KxM). Hence
     *         C_row = A_row x B_row
     * is exactly
     *         C_col(NxM) = B_col(NxK) x A_col(KxM)
     * - a single NON-transposed gemm with m=N, n=M, k=K, the B buffer as
     * the first operand (lda = N), the A buffer as the second (ldb = K),
     * and C written with ldc = N. No extra buffers, no copies; this
     * adapter comment is the only place layout is handled. */
    int gemmDone = 0;
    if (ensureCublas()) {
        const float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t st = p_cublasSgemm(g_cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                          N, M, K, &alpha, d_B, N, d_A, K, &beta, d_C, N);
        g_cublas_last = (int)st;
        if (st == CUBLAS_STATUS_SUCCESS) {
            gemmDone = 1;
        }
        /* any cuBLAS failure falls through to the naive kernel below */
    }
    if (!gemmDone) {
        matmul_f32_kernel<<<blocks, threads>>>(d_A, d_B, d_C, M, N, K);
    }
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

// ------------------------------------------------------------------------------
// CUDA Neural Autograd FP64 Kernels (Linear, RMSNorm, Embedding, AdamW)
// ------------------------------------------------------------------------------

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
// Native atomicAdd(double*, double) is available
#else
__device__ inline double atomicAdd(double* address, double val) {
    unsigned long long int* address_as_ull = (unsigned long long int*)address;
    unsigned long long int old = *address_as_ull, assumed;
    do {
        assumed = old;
        old = atomicCAS(address_as_ull, assumed,
                        __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
    return __longlong_as_double(old);
}
#endif

static inline bool is_cuda_device_ptr(const void* ptr) {
    if (!ptr) return false;
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, ptr) == cudaSuccess) {
        return attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged;
    }
    return false;
}

// 1. Linear Forward: Y = X @ W + (has_bias ? B : 0)
__global__ void linear_fwd_f64_kernel(const double* X, const double* W, const double* B, double* Y,
                                      int M, int K, int N, int has_bias) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        double sum = 0.0;
        for (int k = 0; k < K; k++) {
            sum += X[row * K + k] * W[k * N + col];
        }
        if (has_bias && B != NULL) {
            sum += B[col];
        }
        Y[row * N + col] = sum;
    }
}

/* P2-2: broadcast bias add applied after the cuBLAS f64 GEMM.
 * Y[row*N+col] += B[col], matching the fused naive kernel semantics. */
__global__ void bias_add_f64_kernel(double* Y, const double* B, int total, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        Y[idx] += B[idx % N];
    }
}

// 2. Linear Backward: dX = dY @ W^T, dW = X^T @ dY, dB = sum(dY, dim=0)
__global__ void linear_bwd_dx_f64_kernel(const double* dY, const double* W, double* dX,
                                         int M, int K, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < K) {
        double sum = 0.0;
        for (int n = 0; n < N; n++) {
            sum += dY[row * N + n] * W[col * N + n];
        }
        dX[row * K + col] += sum;
    }
}

__global__ void linear_bwd_dw_f64_kernel(const double* X, const double* dY, double* dW,
                                         int M, int K, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < K && col < N) {
        double sum = 0.0;
        for (int m = 0; m < M; m++) {
            sum += X[m * K + row] * dY[m * N + col];
        }
        dW[row * N + col] += sum;
    }
}

__global__ void linear_bwd_db_f64_kernel(const double* dY, double* dB, int M, int N) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < N) {
        double sum = 0.0;
        for (int m = 0; m < M; m++) {
            sum += dY[m * N + col];
        }
        dB[col] += sum;
    }
}

// 3. RMSNorm Forward & Backward
__global__ void rmsnorm_fwd_f64_kernel(const double* X, const double* gamma, double* Y,
                                       int batches, int D, double eps) {
    int b = blockIdx.x;
    if (b < batches) {
        const double* x_row = X + b * D;
        double* y_row = Y + b * D;

        double sum_sq = 0.0;
        for (int d = 0; d < D; d++) {
            sum_sq += x_row[d] * x_row[d];
        }
        double rms = sqrt(sum_sq / (double)D + eps);
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            y_row[d] = (x_row[d] / rms) * (gamma ? gamma[d] : 1.0);
        }
    }
}

__global__ void rmsnorm_bwd_f64_kernel(const double* X, const double* gamma, const double* dY,
                                       double* dX, double* dgamma, int batches, int D, double eps) {
    int b = blockIdx.x;
    if (b < batches) {
        const double* x_row = X + b * D;
        const double* dy_row = dY + b * D;
        double* dx_row = dX ? (dX + b * D) : NULL;

        double sum_sq = 0.0;
        for (int d = 0; d < D; d++) {
            sum_sq += x_row[d] * x_row[d];
        }
        double rms = sqrt(sum_sq / (double)D + eps);

        // Dot product sum(dY * x * gamma)
        double s = 0.0;
        for (int d = 0; d < D; d++) {
            double g = gamma ? gamma[d] : 1.0;
            s += dy_row[d] * x_row[d] * g;
        }

        // dx and dgamma updates
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            double g = gamma ? gamma[d] : 1.0;
            if (dx_row != NULL) {
                double grad_val = (dy_row[d] * g - (x_row[d] / (rms * rms * (double)D)) * s) / rms;
                dx_row[d] += grad_val;
            }
            if (dgamma != NULL) {
                atomicAdd(&dgamma[d], dy_row[d] * (x_row[d] / rms));
            }
        }
    }
}

// 4. Embedding Forward & Backward
__global__ void embedding_fwd_f64_kernel(const double* W, const double* indices, double* Y,
                                         int num_indices, int D, int V) {
    int n = blockIdx.y * blockDim.y + threadIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;

    if (n < num_indices && d < D) {
        long long raw_idx = (long long)indices[n];
        if (raw_idx < 0) raw_idx = -raw_idx;
        long long idx = raw_idx % V;
        Y[n * D + d] = W[idx * D + d];
    }
}

__global__ void embedding_bwd_f64_kernel(const double* dY, const double* indices, double* dW,
                                         int num_indices, int D, int V) {
    int n = blockIdx.y * blockDim.y + threadIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;

    if (n < num_indices && d < D) {
        long long raw_idx = (long long)indices[n];
        if (raw_idx < 0) raw_idx = -raw_idx;
        long long idx = raw_idx % V;
        atomicAdd(&dW[idx * D + d], dY[n * D + d]);
    }
}

// 5. AdamW In-Place Optimizer Step Kernel
__global__ void adamw_step_f64_kernel(double* p, const double* g, double* m, double* v,
                                      int N, double lr, double beta1, double beta2,
                                      double eps, double weight_decay,
                                      double corr1, double corr2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        double grad = g[idx];
        if (isnan(grad) || isinf(grad)) grad = 0.0;
        if (grad > 1000.0) grad = 1000.0;
        else if (grad < -1000.0) grad = -1000.0;

        // AdamW Decoupled Weight Decay
        if (weight_decay > 0.0) {
            p[idx] -= lr * weight_decay * p[idx];
        }

        double m_val = beta1 * m[idx] + (1.0 - beta1) * grad;
        double v_val = beta2 * v[idx] + (1.0 - beta2) * (grad * grad);
        m[idx] = m_val;
        v[idx] = v_val;

        double m_hat = m_val / corr1;
        double v_hat = v_val / corr2;
        if (v_hat < 0.0) v_hat = 0.0;

        double step = (lr * m_hat) / (sqrt(v_hat) + eps);
        if (!isnan(step) && !isinf(step)) {
            p[idx] -= step;
        }
    }
}

// ------------------------------------------------------------------------------
// Exported C APIs for Neural Autograd Backend
// ------------------------------------------------------------------------------

RUDY_CUDA_EXPORT void* rudy_cuda_device_alloc(size_t bytes) {
    void* ptr = NULL;
    if (cudaMalloc(&ptr, bytes) == cudaSuccess) return ptr;
    return NULL;
}

RUDY_CUDA_EXPORT void rudy_cuda_device_free(void* dptr) {
    if (dptr != NULL) cudaFree(dptr);
}

RUDY_CUDA_EXPORT int rudy_cuda_memcpy_h2d(void* dst_device, const void* src_host, size_t bytes) {
    if (!dst_device || !src_host || bytes == 0) return 0;
    return (cudaMemcpy(dst_device, src_host, bytes, cudaMemcpyHostToDevice) == cudaSuccess) ? 1 : 0;
}

RUDY_CUDA_EXPORT int rudy_cuda_memcpy_d2h(void* dst_host, const void* src_device, size_t bytes) {
    if (!dst_host || !src_device || bytes == 0) return 0;
    return (cudaMemcpy(dst_host, src_device, bytes, cudaMemcpyDeviceToHost) == cudaSuccess) ? 1 : 0;
}

RUDY_CUDA_EXPORT int rudy_cuda_memcpy_d2d(void* dst_device, const void* src_device, size_t bytes) {
    if (!dst_device || !src_device || bytes == 0) return 0;
    return (cudaMemcpy(dst_device, src_device, bytes, cudaMemcpyDeviceToDevice) == cudaSuccess) ? 1 : 0;
}

RUDY_CUDA_EXPORT void rudy_cuda_device_sync(void) {
    cudaDeviceSynchronize();
}

RUDY_CUDA_EXPORT int rudy_cuda_device_memset(void* dst_device, int value, size_t bytes) {
    if (!dst_device || bytes == 0) return 0;
    return (cudaMemset(dst_device, value, bytes) == cudaSuccess) ? 1 : 0;
}

__global__ void transpose_f64_kernel(const double* in, double* out, int rows, int cols) {
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows && c < cols) {
        out[c * rows + r] = in[r * cols + c];
    }
}

RUDY_CUDA_EXPORT int rudy_cuda_transpose_f64(const double* in, double* out, int rows, int cols) {
    if (!in || !out || rows <= 0 || cols <= 0) return 0;
    size_t sz = (size_t)rows * cols * sizeof(double);
    bool free_in = false, free_out = false;
    double* d_in = (double*)in;
    double* d_out = out;
    if (!is_cuda_device_ptr(in)) {
        if (cudaMalloc(&d_in, sz) != cudaSuccess) return 0;
        cudaMemcpy(d_in, in, sz, cudaMemcpyHostToDevice);
        free_in = true;
    }
    if (!is_cuda_device_ptr(out)) {
        if (cudaMalloc(&d_out, sz) != cudaSuccess) {
            if (free_in) cudaFree(d_in);
            return 0;
        }
        free_out = true;
    }
    dim3 threads(16, 16);
    dim3 blocks((cols + 15) / 16, (rows + 15) / 16);
    transpose_f64_kernel<<<blocks, threads>>>(d_in, d_out, rows, cols);
    cudaDeviceSynchronize();
    if (free_out) {
        cudaMemcpy(out, d_out, sz, cudaMemcpyDeviceToHost);
        cudaFree(d_out);
    }
    if (free_in) cudaFree(d_in);
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_linear_forward_f64(const double* X, const double* W, const double* B,
                                                 double* Y, int M, int K, int N, int has_bias) {
    size_t sz_X = (size_t)M * K * sizeof(double);
    size_t sz_W = (size_t)K * N * sizeof(double);
    size_t sz_B = has_bias ? ((size_t)N * sizeof(double)) : 0;
    size_t sz_Y = (size_t)M * N * sizeof(double);

    bool free_X = false, free_W = false, free_B = false, free_Y = false;
    double *d_X = (double*)X, *d_W = (double*)W, *d_B = (double*)B, *d_Y = Y;

    if (!is_cuda_device_ptr(X)) {
        if (cudaMalloc(&d_X, sz_X) != cudaSuccess) return 0;
        cudaMemcpy(d_X, X, sz_X, cudaMemcpyHostToDevice);
        free_X = true;
    }
    if (!is_cuda_device_ptr(W)) {
        if (cudaMalloc(&d_W, sz_W) != cudaSuccess) { if (free_X) cudaFree(d_X); return 0; }
        cudaMemcpy(d_W, W, sz_W, cudaMemcpyHostToDevice);
        free_W = true;
    }
    if (has_bias && B && !is_cuda_device_ptr(B)) {
        if (cudaMalloc(&d_B, sz_B) != cudaSuccess) {
            if (free_X) cudaFree(d_X); if (free_W) cudaFree(d_W); return 0;
        }
        cudaMemcpy(d_B, B, sz_B, cudaMemcpyHostToDevice);
        free_B = true;
    }
    if (!is_cuda_device_ptr(Y)) {
        if (cudaMalloc(&d_Y, sz_Y) != cudaSuccess) {
            if (free_X) cudaFree(d_X); if (free_W) cudaFree(d_W); if (free_B) cudaFree(d_B); return 0;
        }
        free_Y = true;
    }

    dim3 threads(16, 16);
    dim3 blocks((N + threads.x - 1) / threads.x, (M + threads.y - 1) / threads.y);

    /* ---- P2-2 f64 cuBLAS routing (mirrors P2-1) -----------------------
     * Row-major identity (see rudy_cuda_matmul_f32): Y[M,N] = X[M,K] x W[K,N]
     * is exactly the single NON-transposed gemm
     *         Y_col(NxM) = W_col(NxK) x X_col(KxM)
     * with m=N, n=M, k=K, the W buffer as first operand (lda=N), the X
     * buffer as second (ldb=K), Y written with ldc=N. Optional bias is a
     * broadcast row-add applied by the tiny kernel above; when cuBLAS is
     * absent (RUDY_NO_CUBLAS) or fails, the naive fused kernel below stays
     * as the documented fallback (risk R3 policy). */
    int gemmDone = 0;
    if (ensureCublas() && cublasF64Enabled()) {
        const double alpha = 1.0, beta = 0.0;
        cublasStatus_t st = p_cublasDgemm(g_cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                          N, M, K, &alpha, d_W, N, d_X, K, &beta, d_Y, N);
        g_cublas_last = (int)st;
        if (st == CUBLAS_STATUS_SUCCESS) {
            if (has_bias && d_B != NULL) {
                int total = M * N;
                if (total > 0) {
                    int bt = 256;
                    int bb = (total + bt - 1) / bt;
                    bias_add_f64_kernel<<<bb, bt>>>(d_Y, d_B, total, N);
                }
            }
            gemmDone = 1;
        }
        /* any cuBLAS failure falls through to the naive kernel below */
    }
    if (!gemmDone) {
        linear_fwd_f64_kernel<<<blocks, threads>>>(d_X, d_W, d_B, d_Y, M, K, N, has_bias);
    }
    cudaDeviceSynchronize();

    if (free_Y) {
        cudaMemcpy(Y, d_Y, sz_Y, cudaMemcpyDeviceToHost);
        cudaFree(d_Y);
    }
    if (free_X) cudaFree(d_X);
    if (free_W) cudaFree(d_W);
    if (free_B) cudaFree(d_B);
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_linear_backward_f64(const double* X, const double* W, const double* dY,
                                                  double* dX, double* dW, double* dB,
                                                  int M, int K, int N, int has_bias) {
    size_t sz_X = (size_t)M * K * sizeof(double);
    size_t sz_W = (size_t)K * N * sizeof(double);
    size_t sz_dY = (size_t)M * N * sizeof(double);
    size_t sz_B = has_bias ? ((size_t)N * sizeof(double)) : 0;

    bool free_X = false, free_W = false, free_dY = false;
    bool free_dX = false, free_dW = false, free_dB = false;

    double *d_X = (double*)X, *d_W = (double*)W, *d_dY = (double*)dY;
    double *d_dX = dX, *d_dW = dW, *d_dB = dB;

    if (X && !is_cuda_device_ptr(X)) {
        if (cudaMalloc(&d_X, sz_X) != cudaSuccess) return 0;
        cudaMemcpy(d_X, X, sz_X, cudaMemcpyHostToDevice);
        free_X = true;
    }
    if (W && !is_cuda_device_ptr(W)) {
        if (cudaMalloc(&d_W, sz_W) != cudaSuccess) { if (free_X) cudaFree(d_X); return 0; }
        cudaMemcpy(d_W, W, sz_W, cudaMemcpyHostToDevice);
        free_W = true;
    }
    if (dY && !is_cuda_device_ptr(dY)) {
        if (cudaMalloc(&d_dY, sz_dY) != cudaSuccess) {
            if (free_X) cudaFree(d_X); if (free_W) cudaFree(d_W); return 0;
        }
        cudaMemcpy(d_dY, dY, sz_dY, cudaMemcpyHostToDevice);
        free_dY = true;
    }

    if (dX && !is_cuda_device_ptr(dX)) {
        if (cudaMalloc(&d_dX, sz_X) != cudaSuccess) return 0;
        cudaMemcpy(d_dX, dX, sz_X, cudaMemcpyHostToDevice);
        free_dX = true;
    }
    if (dW && !is_cuda_device_ptr(dW)) {
        if (cudaMalloc(&d_dW, sz_W) != cudaSuccess) return 0;
        cudaMemcpy(d_dW, dW, sz_W, cudaMemcpyHostToDevice);
        free_dW = true;
    }
    if (has_bias && dB && !is_cuda_device_ptr(dB)) {
        if (cudaMalloc(&d_dB, sz_B) != cudaSuccess) return 0;
        cudaMemcpy(d_dB, dB, sz_B, cudaMemcpyHostToDevice);
        free_dB = true;
    }

    dim3 threads(16, 16);

    /* ---- P2-2b backward cuBLAS routing (opt-in, same RUDY_CUBLAS_F64=1)
     * Grad-accumulation semantics: the naive kernels do `+=`, so the
     * cuBLAS path must use beta=1.0 on both gemms (KI-1b grad-doubling
     * depends on it). Row-major adapters (master identity, see
     * rudy_cuda_matmul_f32):
     *   dX[M,K] = dY[M,N] x W[K,N]^T
     *     -> dX'(KxM) = (W')^T(KxN) x dY'(NxM): gemm(OP_T, OP_N,
     *        K,M,N; d_W lda=N, d_dY ldb=N, d_dX ldc=K)
     *   dW[K,N] = dY[M,N]^T x X[M,K]
     *     -> dW'(NxK) = dY'(NxM) x (X')^T(MxK): gemm(OP_N, OP_T,
     *        N,K,M; d_dY lda=N, d_X ldb=K, d_dW ldc=N)
     * dB stays on the shared column-reduction kernel; any cuBLAS
     * failure falls back to the naive kernel for that output only. */
    int useCublasBwd = ensureCublas() && cublasF64Enabled();
    int dxDone = 0, dwDone = 0;
    if (useCublasBwd) {
        const double alpha = 1.0, beta = 1.0; /* += like the naive kernels */
        cublasStatus_t st1 = CUBLAS_STATUS_SUCCESS;
        cublasStatus_t st2 = CUBLAS_STATUS_SUCCESS;
        if (dX != NULL && d_W != NULL && d_dY != NULL) {
            st1 = p_cublasDgemm(g_cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                K, M, N, &alpha, d_W, N, d_dY, N, &beta, d_dX, K);
        }
        if (st1 == CUBLAS_STATUS_SUCCESS && dW != NULL && d_X != NULL && d_dY != NULL) {
            st2 = p_cublasDgemm(g_cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                                N, K, M, &alpha, d_dY, N, d_X, K, &beta, d_dW, N);
        }
        g_cublas_last = (int)(st1 != CUBLAS_STATUS_SUCCESS ? st1 : st2);
        dxDone = (st1 == CUBLAS_STATUS_SUCCESS);
        dwDone = (st2 == CUBLAS_STATUS_SUCCESS);
    }

    // 1. dX = dY @ W^T (naive fallback when the cuBLAS route did not run)
    if (!dxDone && dX != NULL && d_W != NULL && d_dY != NULL) {
        dim3 blocks_dx((K + threads.x - 1) / threads.x, (M + threads.y - 1) / threads.y);
        linear_bwd_dx_f64_kernel<<<blocks_dx, threads>>>(d_dY, d_W, d_dX, M, K, N);
    }

    // 2. dW = X^T @ dY (naive fallback when the cuBLAS route did not run)
    if (!dwDone && dW != NULL && d_X != NULL && d_dY != NULL) {
        dim3 blocks_dw((N + threads.x - 1) / threads.x, (K + threads.y - 1) / threads.y);
        linear_bwd_dw_f64_kernel<<<blocks_dw, threads>>>(d_X, d_dY, d_dW, M, K, N);
    }

    // 3. dB = sum(dY, dim=0)  (shared column reduction, both routes)
    if (has_bias && dB != NULL && d_dY != NULL) {
        int threads_db = 256;
        int blocks_db = (N + threads_db - 1) / threads_db;
        linear_bwd_db_f64_kernel<<<blocks_db, threads_db>>>(d_dY, d_dB, M, N);
    }

    cudaDeviceSynchronize();

    if (free_dX) { cudaMemcpy(dX, d_dX, sz_X, cudaMemcpyDeviceToHost); cudaFree(d_dX); }
    if (free_dW) { cudaMemcpy(dW, d_dW, sz_W, cudaMemcpyDeviceToHost); cudaFree(d_dW); }
    if (free_dB) { cudaMemcpy(dB, d_dB, sz_B, cudaMemcpyDeviceToHost); cudaFree(d_dB); }

    if (free_X) cudaFree(d_X);
    if (free_W) cudaFree(d_W);
    if (free_dY) cudaFree(d_dY);
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_rmsnorm_forward_f64(const double* X, const double* gamma, double* Y,
                                                  int batches, int D, double eps) {
    size_t sz_X = (size_t)batches * D * sizeof(double);
    size_t sz_G = (size_t)D * sizeof(double);

    bool free_X = false, free_G = false, free_Y = false;
    double *d_X = (double*)X, *d_G = (double*)gamma, *d_Y = Y;

    if (!is_cuda_device_ptr(X)) {
        if (cudaMalloc(&d_X, sz_X) != cudaSuccess) return 0;
        cudaMemcpy(d_X, X, sz_X, cudaMemcpyHostToDevice);
        free_X = true;
    }
    if (gamma && !is_cuda_device_ptr(gamma)) {
        if (cudaMalloc(&d_G, sz_G) != cudaSuccess) { if (free_X) cudaFree(d_X); return 0; }
        cudaMemcpy(d_G, gamma, sz_G, cudaMemcpyHostToDevice);
        free_G = true;
    }
    if (!is_cuda_device_ptr(Y)) {
        if (cudaMalloc(&d_Y, sz_X) != cudaSuccess) {
            if (free_X) cudaFree(d_X); if (free_G) cudaFree(d_G); return 0;
        }
        free_Y = true;
    }

    int threads = (D < 256) ? D : 256;
    if (threads < 32) threads = 32;
    rmsnorm_fwd_f64_kernel<<<batches, threads>>>(d_X, d_G, d_Y, batches, D, eps);
    cudaDeviceSynchronize();

    if (free_Y) { cudaMemcpy(Y, d_Y, sz_X, cudaMemcpyDeviceToHost); cudaFree(d_Y); }
    if (free_X) cudaFree(d_X);
    if (free_G) cudaFree(d_G);
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_rmsnorm_backward_f64(const double* X, const double* gamma, const double* dY,
                                                   double* dX, double* dgamma, int batches, int D, double eps) {
    size_t sz_X = (size_t)batches * D * sizeof(double);
    size_t sz_G = (size_t)D * sizeof(double);

    bool free_X = false, free_G = false, free_dY = false;
    bool free_dX = false, free_dG = false;

    double *d_X = (double*)X, *d_G = (double*)gamma, *d_dY = (double*)dY;
    double *d_dX = dX, *d_dG = dgamma;

    if (!is_cuda_device_ptr(X)) {
        if (cudaMalloc(&d_X, sz_X) != cudaSuccess) return 0;
        cudaMemcpy(d_X, X, sz_X, cudaMemcpyHostToDevice);
        free_X = true;
    }
    if (gamma && !is_cuda_device_ptr(gamma)) {
        if (cudaMalloc(&d_G, sz_G) != cudaSuccess) { if (free_X) cudaFree(d_X); return 0; }
        cudaMemcpy(d_G, gamma, sz_G, cudaMemcpyHostToDevice);
        free_G = true;
    }
    if (!is_cuda_device_ptr(dY)) {
        if (cudaMalloc(&d_dY, sz_X) != cudaSuccess) {
            if (free_X) cudaFree(d_X); if (free_G) cudaFree(d_G); return 0;
        }
        cudaMemcpy(d_dY, dY, sz_X, cudaMemcpyHostToDevice);
        free_dY = true;
    }

    if (dX && !is_cuda_device_ptr(dX)) {
        if (cudaMalloc(&d_dX, sz_X) != cudaSuccess) return 0;
        cudaMemcpy(d_dX, dX, sz_X, cudaMemcpyHostToDevice);
        free_dX = true;
    }
    if (dgamma && !is_cuda_device_ptr(dgamma)) {
        if (cudaMalloc(&d_dG, sz_G) != cudaSuccess) return 0;
        cudaMemcpy(d_dG, dgamma, sz_G, cudaMemcpyHostToDevice);
        free_dG = true;
    }

    int threads = (D < 256) ? D : 256;
    if (threads < 32) threads = 32;
    rmsnorm_bwd_f64_kernel<<<batches, threads>>>(d_X, d_G, d_dY, d_dX, d_dG, batches, D, eps);
    cudaDeviceSynchronize();

    if (free_dX) { cudaMemcpy(dX, d_dX, sz_X, cudaMemcpyDeviceToHost); cudaFree(d_dX); }
    if (free_dG) { cudaMemcpy(dgamma, d_dG, sz_G, cudaMemcpyDeviceToHost); cudaFree(d_dG); }

    if (free_X) cudaFree(d_X);
    if (free_G) cudaFree(d_G);
    if (free_dY) cudaFree(d_dY);
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_embedding_forward_f64(const double* W, const double* indices, double* Y,
                                                    int num_indices, int D, int V) {
    size_t sz_W = (size_t)V * D * sizeof(double);
    size_t sz_idx = (size_t)num_indices * sizeof(double);
    size_t sz_Y = (size_t)num_indices * D * sizeof(double);

    bool free_W = false, free_idx = false, free_Y = false;
    double *d_W = (double*)W, *d_idx = (double*)indices, *d_Y = Y;

    if (!is_cuda_device_ptr(W)) {
        if (cudaMalloc(&d_W, sz_W) != cudaSuccess) return 0;
        cudaMemcpy(d_W, W, sz_W, cudaMemcpyHostToDevice);
        free_W = true;
    }
    if (!is_cuda_device_ptr(indices)) {
        if (cudaMalloc(&d_idx, sz_idx) != cudaSuccess) { if (free_W) cudaFree(d_W); return 0; }
        cudaMemcpy(d_idx, indices, sz_idx, cudaMemcpyHostToDevice);
        free_idx = true;
    }
    if (!is_cuda_device_ptr(Y)) {
        if (cudaMalloc(&d_Y, sz_Y) != cudaSuccess) {
            if (free_W) cudaFree(d_W); if (free_idx) cudaFree(d_idx); return 0;
        }
        free_Y = true;
    }

    dim3 threads(16, 16);
    dim3 blocks((D + threads.x - 1) / threads.x, (num_indices + threads.y - 1) / threads.y);
    embedding_fwd_f64_kernel<<<blocks, threads>>>(d_W, d_idx, d_Y, num_indices, D, V);
    cudaDeviceSynchronize();

    if (free_Y) { cudaMemcpy(Y, d_Y, sz_Y, cudaMemcpyDeviceToHost); cudaFree(d_Y); }
    if (free_W) cudaFree(d_W);
    if (free_idx) cudaFree(d_idx);
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_embedding_backward_f64(const double* dY, const double* indices, double* dW,
                                                     int num_indices, int D, int V) {
    size_t sz_dY = (size_t)num_indices * D * sizeof(double);
    size_t sz_idx = (size_t)num_indices * sizeof(double);
    size_t sz_W = (size_t)V * D * sizeof(double);

    bool free_dY = false, free_idx = false, free_dW = false;
    double *d_dY = (double*)dY, *d_idx = (double*)indices, *d_dW = dW;

    if (!is_cuda_device_ptr(dY)) {
        if (cudaMalloc(&d_dY, sz_dY) != cudaSuccess) return 0;
        cudaMemcpy(d_dY, dY, sz_dY, cudaMemcpyHostToDevice);
        free_dY = true;
    }
    if (!is_cuda_device_ptr(indices)) {
        if (cudaMalloc(&d_idx, sz_idx) != cudaSuccess) { if (free_dY) cudaFree(d_dY); return 0; }
        cudaMemcpy(d_idx, indices, sz_idx, cudaMemcpyHostToDevice);
        free_idx = true;
    }
    if (!is_cuda_device_ptr(dW)) {
        if (cudaMalloc(&d_dW, sz_W) != cudaSuccess) {
            if (free_dY) cudaFree(d_dY); if (free_idx) cudaFree(d_idx); return 0;
        }
        cudaMemcpy(d_dW, dW, sz_W, cudaMemcpyHostToDevice);
        free_dW = true;
    }

    dim3 threads(16, 16);
    dim3 blocks((D + threads.x - 1) / threads.x, (num_indices + threads.y - 1) / threads.y);
    embedding_bwd_f64_kernel<<<blocks, threads>>>(d_dY, d_idx, d_dW, num_indices, D, V);
    cudaDeviceSynchronize();

    if (free_dW) { cudaMemcpy(dW, d_dW, sz_W, cudaMemcpyDeviceToHost); cudaFree(d_dW); }
    if (free_dY) cudaFree(d_dY);
    if (free_idx) cudaFree(d_idx);
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_adamw_step_f64(double* p, const double* g, double* m, double* v,
                                             int N, double lr, double beta1, double beta2,
                                             double eps, double weight_decay, int step) {
    if (N <= 0 || step <= 0) return 0;
    size_t sz = (size_t)N * sizeof(double);

    bool free_p = false, free_g = false, free_m = false, free_v = false;
    double *d_p = p, *d_g = (double*)g, *d_m = m, *d_v = v;

    if (!is_cuda_device_ptr(p)) {
        if (cudaMalloc(&d_p, sz) != cudaSuccess) return 0;
        cudaMemcpy(d_p, p, sz, cudaMemcpyHostToDevice);
        free_p = true;
    }
    if (!is_cuda_device_ptr(g)) {
        if (cudaMalloc(&d_g, sz) != cudaSuccess) { if (free_p) cudaFree(d_p); return 0; }
        cudaMemcpy(d_g, g, sz, cudaMemcpyHostToDevice);
        free_g = true;
    }
    if (!is_cuda_device_ptr(m)) {
        if (cudaMalloc(&d_m, sz) != cudaSuccess) {
            if (free_p) cudaFree(d_p); if (free_g) cudaFree(d_g); return 0;
        }
        cudaMemcpy(d_m, m, sz, cudaMemcpyHostToDevice);
        free_m = true;
    }
    if (!is_cuda_device_ptr(v)) {
        if (cudaMalloc(&d_v, sz) != cudaSuccess) {
            if (free_p) cudaFree(d_p); if (free_g) cudaFree(d_g); if (free_m) cudaFree(d_m); return 0;
        }
        cudaMemcpy(d_v, v, sz, cudaMemcpyHostToDevice);
        free_v = true;
    }

    double corr1 = 1.0 - pow(beta1, (double)step);
    double corr2 = 1.0 - pow(beta2, (double)step);
    if (corr1 < 1e-12) corr1 = 1e-12;
    if (corr2 < 1e-12) corr2 = 1e-12;

    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    adamw_step_f64_kernel<<<blocks, threads>>>(d_p, d_g, d_m, d_v, N, lr, beta1, beta2, eps,
                                              weight_decay, corr1, corr2);
    cudaDeviceSynchronize();

    if (free_p) { cudaMemcpy(p, d_p, sz, cudaMemcpyDeviceToHost); cudaFree(d_p); }
    if (free_m) { cudaMemcpy(m, d_m, sz, cudaMemcpyDeviceToHost); cudaFree(d_m); }
    if (free_v) { cudaMemcpy(v, d_v, sz, cudaMemcpyDeviceToHost); cudaFree(d_v); }
    if (free_g) cudaFree(d_g);
    return 1;
}

} // extern "C"


