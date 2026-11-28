#include "rudy/ai/cuda_autograd.h"
#include "rudy/ai/ai_device.h"
#include "rudy/ai/nn_extra.h"
#include "rudy/core/dynlib.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

// Function pointer signatures matching rudy_cuda.cu exports
typedef int (*fn_cuda_is_avail)(void);
typedef void* (*fn_cuda_device_alloc)(size_t);
typedef void (*fn_cuda_device_free)(void*);
typedef int (*fn_cuda_memcpy_h2d)(void*, const void*, size_t);
typedef int (*fn_cuda_memcpy_d2h)(void*, const void*, size_t);
typedef void (*fn_cuda_device_sync)(void);

typedef int (*fn_cuda_linear_fwd)(const double*, const double*, const double*, double*, int, int, int, int);
typedef int (*fn_cuda_linear_bwd)(const double*, const double*, const double*, double*, double*, double*, int, int, int, int);
typedef int (*fn_cuda_rmsnorm_fwd)(const double*, const double*, double*, int, int, double);
typedef int (*fn_cuda_rmsnorm_bwd)(const double*, const double*, const double*, double*, double*, int, int, double);
typedef int (*fn_cuda_embedding_fwd)(const double*, const double*, double*, int, int, int);
typedef int (*fn_cuda_embedding_bwd)(const double*, const double*, double*, int, int, int);
typedef int (*fn_cuda_adamw_step)(double*, const double*, double*, double*, int, double, double, double, double, double, int);

typedef int (*fn_cuda_layernorm_fwd)(const double*, const double*, const double*, double*, int, int, double, int);
typedef int (*fn_cuda_layernorm_bwd)(const double*, const double*, const double*, double*, double*, double*, int, int, double, int);
typedef int (*fn_cuda_activation_fwd)(const double*, double*, int, int);
typedef int (*fn_cuda_activation_bwd)(const double*, const double*, double*, int, int);
typedef int (*fn_cuda_cross_entropy_fwd)(const double*, const double*, double*, int, int);
typedef int (*fn_cuda_cross_entropy_bwd)(const double*, const double*, const double*, double*, int, int);
typedef int (*fn_cuda_sgd_step)(double*, const double*, double*, int, double, double, double, int);
typedef int (*fn_cuda_rope_fwd)(const double*, const double*, const double*, double*, int, int, int, int);
typedef int (*fn_cuda_sdpa_fwd)(const double*, const double*, const double*, const double*, double*, int, int, int, int, int, double, int);
typedef int (*fn_cuda_huber_loss_fwd)(const double*, const double*, double*, int, double);
typedef int (*fn_cuda_huber_loss_bwd)(const double*, const double*, const double*, double*, int, double);
typedef int (*fn_cuda_softmax_f64)(const double*, double*, int, int);
typedef int (*fn_cuda_softmax_bwd_f64)(const double*, const double*, double*, int, int);
typedef int (*fn_cuda_elem_math_fwd)(const double*, double*, int, int, double);
typedef int (*fn_cuda_elem_binary_fwd)(const double*, const double*, double*, int, int);
typedef int (*fn_cuda_norm_fwd)(const double*, double*, int, double);

#ifdef _WIN32
static HMODULE g_cudaDll = NULL;
#else
static void* g_cudaDll = NULL;
#endif

static fn_cuda_is_avail g_cudaIsAvail = NULL;
static fn_cuda_device_alloc g_cudaDeviceAlloc = NULL;
static fn_cuda_device_free g_cudaDeviceFree = NULL;
static fn_cuda_memcpy_h2d g_cudaMemcpyH2D = NULL;
static fn_cuda_memcpy_d2h g_cudaMemcpyD2H = NULL;
static fn_cuda_memcpy_d2h g_cudaMemcpyD2D = NULL;
static fn_cuda_device_sync g_cudaDeviceSync = NULL;

static fn_cuda_linear_fwd g_cudaLinearFwd = NULL;
static fn_cuda_linear_bwd g_cudaLinearBwd = NULL;
static fn_cuda_rmsnorm_fwd g_cudaRMSNormFwd = NULL;
static fn_cuda_rmsnorm_bwd g_cudaRMSNormBwd = NULL;
static fn_cuda_embedding_fwd g_cudaEmbeddingFwd = NULL;
static fn_cuda_embedding_bwd g_cudaEmbeddingBwd = NULL;
static fn_cuda_adamw_step g_cudaAdamWStep = NULL;

static fn_cuda_layernorm_fwd g_cudaLayerNormFwd = NULL;
static fn_cuda_layernorm_bwd g_cudaLayerNormBwd = NULL;
static fn_cuda_activation_fwd g_cudaActivationFwd = NULL;
static fn_cuda_activation_bwd g_cudaActivationBwd = NULL;
static fn_cuda_cross_entropy_fwd g_cudaCrossEntropyFwd = NULL;
static fn_cuda_cross_entropy_bwd g_cudaCrossEntropyBwd = NULL;
static fn_cuda_sgd_step g_cudaSGDStep = NULL;
static fn_cuda_rope_fwd g_cudaRoPEFwd = NULL;
static fn_cuda_sdpa_fwd g_cudaSDPAFwd = NULL;
static fn_cuda_huber_loss_fwd g_cudaHuberLossFwd = NULL;
static fn_cuda_huber_loss_bwd g_cudaHuberLossBwd = NULL;
static fn_cuda_softmax_f64 g_cudaSoftmaxFwd = NULL;
static fn_cuda_softmax_bwd_f64 g_cudaSoftmaxBwd = NULL;
static fn_cuda_elem_math_fwd g_cudaElemMathFwd = NULL;
static fn_cuda_elem_binary_fwd g_cudaElemBinaryFwd = NULL;
static fn_cuda_norm_fwd g_cudaNormFwd = NULL;
typedef int (*fn_cuda_total_mem_mb)(void);
static fn_cuda_total_mem_mb g_cudaTotalMemMb = NULL;
typedef int (*fn_cuda_device_memset)(void*, int, size_t);
typedef int (*fn_cuda_transpose)(const double*, double*, int, int);
static fn_cuda_device_memset g_cudaDeviceMemset = NULL;
static fn_cuda_transpose g_cudaTranspose = NULL;

static bool g_initAttempted = false;
static bool g_isReady = false;

bool cudaAutogradInit(void) {
    if (g_initAttempted) return g_isReady;
    g_initAttempted = true;

#ifdef _WIN32
    /* B-6: beside rudy.exe only - a bare "rudy_cuda.dll" load let the working
     * directory supply the binary, and the relative build path had the same
     * problem. */
    g_cudaDll = rudyLoadLibraryBesideExecutable("rudy_cuda.dll", 0);

    if (g_cudaDll != NULL) {
        g_cudaIsAvail = (fn_cuda_is_avail)GetProcAddress(g_cudaDll, "rudy_cuda_is_available");
        g_cudaDeviceAlloc = (fn_cuda_device_alloc)GetProcAddress(g_cudaDll, "rudy_cuda_device_alloc");
        g_cudaDeviceFree = (fn_cuda_device_free)GetProcAddress(g_cudaDll, "rudy_cuda_device_free");
        g_cudaMemcpyH2D = (fn_cuda_memcpy_h2d)GetProcAddress(g_cudaDll, "rudy_cuda_memcpy_h2d");
        g_cudaMemcpyD2H = (fn_cuda_memcpy_d2h)GetProcAddress(g_cudaDll, "rudy_cuda_memcpy_d2h");
        g_cudaMemcpyD2D = (fn_cuda_memcpy_d2h)GetProcAddress(g_cudaDll, "rudy_cuda_memcpy_d2d");
        g_cudaDeviceSync = (fn_cuda_device_sync)GetProcAddress(g_cudaDll, "rudy_cuda_device_sync");
        g_cudaDeviceMemset = (fn_cuda_device_memset)GetProcAddress(g_cudaDll, "rudy_cuda_device_memset");
        g_cudaTranspose = (fn_cuda_transpose)GetProcAddress(g_cudaDll, "rudy_cuda_transpose_f64");

        g_cudaLinearFwd = (fn_cuda_linear_fwd)GetProcAddress(g_cudaDll, "rudy_cuda_linear_forward_f64");
        g_cudaLinearBwd = (fn_cuda_linear_bwd)GetProcAddress(g_cudaDll, "rudy_cuda_linear_backward_f64");
        g_cudaRMSNormFwd = (fn_cuda_rmsnorm_fwd)GetProcAddress(g_cudaDll, "rudy_cuda_rmsnorm_forward_f64");
        g_cudaRMSNormBwd = (fn_cuda_rmsnorm_bwd)GetProcAddress(g_cudaDll, "rudy_cuda_rmsnorm_backward_f64");
        g_cudaEmbeddingFwd = (fn_cuda_embedding_fwd)GetProcAddress(g_cudaDll, "rudy_cuda_embedding_forward_f64");
        g_cudaEmbeddingBwd = (fn_cuda_embedding_bwd)GetProcAddress(g_cudaDll, "rudy_cuda_embedding_backward_f64");
        g_cudaAdamWStep = (fn_cuda_adamw_step)GetProcAddress(g_cudaDll, "rudy_cuda_adamw_step_f64");

        g_cudaLayerNormFwd = (fn_cuda_layernorm_fwd)GetProcAddress(g_cudaDll, "rudy_cuda_layernorm_forward_f64");
        g_cudaLayerNormBwd = (fn_cuda_layernorm_bwd)GetProcAddress(g_cudaDll, "rudy_cuda_layernorm_backward_f64");
        g_cudaActivationFwd = (fn_cuda_activation_fwd)GetProcAddress(g_cudaDll, "rudy_cuda_activation_forward_f64");
        g_cudaActivationBwd = (fn_cuda_activation_bwd)GetProcAddress(g_cudaDll, "rudy_cuda_activation_backward_f64");
        g_cudaCrossEntropyFwd = (fn_cuda_cross_entropy_fwd)GetProcAddress(g_cudaDll, "rudy_cuda_cross_entropy_forward_f64");
        g_cudaCrossEntropyBwd = (fn_cuda_cross_entropy_bwd)GetProcAddress(g_cudaDll, "rudy_cuda_cross_entropy_backward_f64");
        g_cudaSGDStep = (fn_cuda_sgd_step)GetProcAddress(g_cudaDll, "rudy_cuda_sgd_step_f64");
        g_cudaRoPEFwd = (fn_cuda_rope_fwd)GetProcAddress(g_cudaDll, "rudy_cuda_rope_forward_f64");
        g_cudaSDPAFwd = (fn_cuda_sdpa_fwd)GetProcAddress(g_cudaDll, "rudy_cuda_sdpa_forward_f64");
        g_cudaHuberLossFwd = (fn_cuda_huber_loss_fwd)GetProcAddress(g_cudaDll, "rudy_cuda_huber_loss_forward_f64");
        g_cudaHuberLossBwd = (fn_cuda_huber_loss_bwd)GetProcAddress(g_cudaDll, "rudy_cuda_huber_loss_backward_f64");
        g_cudaSoftmaxFwd = (fn_cuda_softmax_f64)GetProcAddress(g_cudaDll, "rudy_cuda_softmax_rows_forward_f64");
        g_cudaSoftmaxBwd = (fn_cuda_softmax_bwd_f64)GetProcAddress(g_cudaDll, "rudy_cuda_softmax_rows_backward_f64");
        g_cudaElemMathFwd = (fn_cuda_elem_math_fwd)GetProcAddress(g_cudaDll, "rudy_cuda_elem_math_f64");
        g_cudaTotalMemMb = (fn_cuda_total_mem_mb)GetProcAddress(g_cudaDll, "rudy_cuda_total_mem_mb");
        g_cudaElemBinaryFwd = (fn_cuda_elem_binary_fwd)GetProcAddress(g_cudaDll, "rudy_cuda_elem_binary_f64");
        g_cudaNormFwd = (fn_cuda_norm_fwd)GetProcAddress(g_cudaDll, "rudy_cuda_norm_f64");

        if (g_cudaIsAvail != NULL && g_cudaLinearFwd != NULL) {
            g_isReady = (g_cudaIsAvail() != 0);
        }
    }
#else
    /* B-6: resolve beside the executable first; a bare soname still goes
     * through the configured loader path, never the working directory. */
    g_cudaDll = rudyLoadLibraryBesideExecutable("librudy_cuda.so", RTLD_NOW);
    if (!g_cudaDll) g_cudaDll = rudyLoadLibrarySafe("librudy_cuda.so", RTLD_NOW);
    if (g_cudaDll != NULL) {
        g_cudaIsAvail = (fn_cuda_is_avail)dlsym(g_cudaDll, "rudy_cuda_is_available");
        g_cudaDeviceAlloc = (fn_cuda_device_alloc)dlsym(g_cudaDll, "rudy_cuda_device_alloc");
        g_cudaDeviceFree = (fn_cuda_device_free)dlsym(g_cudaDll, "rudy_cuda_device_free");
        g_cudaMemcpyH2D = (fn_cuda_memcpy_h2d)dlsym(g_cudaDll, "rudy_cuda_memcpy_h2d");
        g_cudaMemcpyD2H = (fn_cuda_memcpy_d2h)dlsym(g_cudaDll, "rudy_cuda_memcpy_d2h");
        g_cudaMemcpyD2D = (fn_cuda_memcpy_d2h)dlsym(g_cudaDll, "rudy_cuda_memcpy_d2d");
        g_cudaDeviceSync = (fn_cuda_device_sync)dlsym(g_cudaDll, "rudy_cuda_device_sync");
        g_cudaDeviceMemset = (fn_cuda_device_memset)dlsym(g_cudaDll, "rudy_cuda_device_memset");
        g_cudaTranspose = (fn_cuda_transpose)dlsym(g_cudaDll, "rudy_cuda_transpose_f64");

        g_cudaLinearFwd = (fn_cuda_linear_fwd)dlsym(g_cudaDll, "rudy_cuda_linear_forward_f64");
        g_cudaLinearBwd = (fn_cuda_linear_bwd)dlsym(g_cudaDll, "rudy_cuda_linear_backward_f64");
        g_cudaRMSNormFwd = (fn_cuda_rmsnorm_fwd)dlsym(g_cudaDll, "rudy_cuda_rmsnorm_forward_f64");
        g_cudaRMSNormBwd = (fn_cuda_rmsnorm_bwd)dlsym(g_cudaDll, "rudy_cuda_rmsnorm_backward_f64");
        g_cudaEmbeddingFwd = (fn_cuda_embedding_fwd)dlsym(g_cudaDll, "rudy_cuda_embedding_forward_f64");
        g_cudaEmbeddingBwd = (fn_cuda_embedding_bwd)dlsym(g_cudaDll, "rudy_cuda_embedding_backward_f64");
        g_cudaAdamWStep = (fn_cuda_adamw_step)dlsym(g_cudaDll, "rudy_cuda_adamw_step_f64");

        g_cudaLayerNormFwd = (fn_cuda_layernorm_fwd)dlsym(g_cudaDll, "rudy_cuda_layernorm_forward_f64");
        g_cudaLayerNormBwd = (fn_cuda_layernorm_bwd)dlsym(g_cudaDll, "rudy_cuda_layernorm_backward_f64");
        g_cudaActivationFwd = (fn_cuda_activation_fwd)dlsym(g_cudaDll, "rudy_cuda_activation_forward_f64");
        g_cudaActivationBwd = (fn_cuda_activation_bwd)dlsym(g_cudaDll, "rudy_cuda_activation_backward_f64");
        g_cudaCrossEntropyFwd = (fn_cuda_cross_entropy_fwd)dlsym(g_cudaDll, "rudy_cuda_cross_entropy_forward_f64");
        g_cudaCrossEntropyBwd = (fn_cuda_cross_entropy_bwd)dlsym(g_cudaDll, "rudy_cuda_cross_entropy_backward_f64");
        g_cudaSGDStep = (fn_cuda_sgd_step)dlsym(g_cudaDll, "rudy_cuda_sgd_step_f64");
        g_cudaRoPEFwd = (fn_cuda_rope_fwd)dlsym(g_cudaDll, "rudy_cuda_rope_forward_f64");
        g_cudaSDPAFwd = (fn_cuda_sdpa_fwd)dlsym(g_cudaDll, "rudy_cuda_sdpa_forward_f64");
        g_cudaHuberLossFwd = (fn_cuda_huber_loss_fwd)dlsym(g_cudaDll, "rudy_cuda_huber_loss_forward_f64");
        g_cudaHuberLossBwd = (fn_cuda_huber_loss_bwd)dlsym(g_cudaDll, "rudy_cuda_huber_loss_backward_f64");
        g_cudaSoftmaxFwd = (fn_cuda_softmax_f64)dlsym(g_cudaDll, "rudy_cuda_softmax_rows_forward_f64");
        g_cudaSoftmaxBwd = (fn_cuda_softmax_bwd_f64)dlsym(g_cudaDll, "rudy_cuda_softmax_rows_backward_f64");
        g_cudaElemMathFwd = (fn_cuda_elem_math_fwd)dlsym(g_cudaDll, "rudy_cuda_elem_math_f64");
        g_cudaElemBinaryFwd = (fn_cuda_elem_binary_fwd)dlsym(g_cudaDll, "rudy_cuda_elem_binary_f64");
        g_cudaTotalMemMb = (fn_cuda_total_mem_mb)dlsym(g_cudaDll, "rudy_cuda_total_mem_mb");
        g_cudaNormFwd = (fn_cuda_norm_fwd)dlsym(g_cudaDll, "rudy_cuda_norm_f64");

        if (g_cudaIsAvail != NULL && g_cudaLinearFwd != NULL) {
            g_isReady = (g_cudaIsAvail() != 0);
        }
    }
#endif

    return g_isReady;
}

bool cudaAutogradIsAvailable(void) {
    if (!g_initAttempted) cudaAutogradInit();
    return g_isReady;
}

void* cudaAutogradAlloc(size_t bytes) {
    if (!cudaAutogradIsAvailable() || g_cudaDeviceAlloc == NULL || bytes == 0) return NULL;
    void* ptr = g_cudaDeviceAlloc(bytes);
    if (ptr != NULL) {
        aiDeviceTrackCudaAlloc(bytes);
    }
    return ptr;
}

/* P2-2d residency registry forward decls (definitions live near Pin1). */
static int residencyActive(void);
static void residencyRemoveDev(const void* dev);
static void residencyTouch(ObjTensor* t);
static void residencyEnforceBudget(size_t incomingBytes);
static void residencyInsert(ObjTensor* t, void* dev, size_t bytes);

void cudaAutogradFree(void* ptr) {
    if (ptr == NULL) return;
    if (residencyActive()) residencyRemoveDev(ptr); /* P2-2d */
    if (g_cudaDeviceFree != NULL) {
        g_cudaDeviceFree(ptr);
    }
}

bool cudaAutogradMemcpyH2D(void* dst, const void* src, size_t bytes) {
    if (!cudaAutogradIsAvailable() || g_cudaMemcpyH2D == NULL || !dst || !src || bytes == 0) return false;
    return g_cudaMemcpyH2D(dst, src, bytes) != 0;
}

bool cudaAutogradMemcpyD2H(void* dst, const void* src, size_t bytes) {
    if (!cudaAutogradIsAvailable() || g_cudaMemcpyD2H == NULL || !dst || !src || bytes == 0) return false;
    return g_cudaMemcpyD2H(dst, src, bytes) != 0;
}

bool cudaAutogradMemcpyD2D(void* dst, const void* src, size_t bytes) {
    if (!dst || !src || bytes == 0) return true;
    if (cudaAutogradIsAvailable() && g_cudaMemcpyD2D != NULL) {
        return g_cudaMemcpyD2D(dst, src, bytes) != 0;
    }
    return false;
}

void cudaAutogradSync(void) {
    if (cudaAutogradIsAvailable() && g_cudaDeviceSync != NULL) {
        g_cudaDeviceSync();
    }
}

bool cudaTensorEnsureGpuBuffer(ObjTensor* t) {
    if (t == NULL) return false;
    if (!cudaAutogradIsAvailable()) return false;
    if (t->gpuPointer != NULL && t->onGpu) { residencyTouch(t); return true; } /* P2-2d */

    size_t bytes = (size_t)(t->totalElements * sizeof(double));
    if (bytes == 0) bytes = sizeof(double);

    residencyEnforceBudget(bytes); /* P2-2d */
    t->gpuPointer = cudaAutogradAlloc(bytes);
    if (t->gpuPointer != NULL) {
        cudaAutogradMemcpyH2D(t->gpuPointer, t->data, bytes);
        t->onGpu = true;
        t->intParam3 = 1;
        residencyInsert(t, t->gpuPointer, bytes); /* P2-2d */
        return true;
    }
    return false;
}

bool cudaTensorSyncToHost(ObjTensor* t) {
    if (t == NULL || !t->onGpu || t->gpuPointer == NULL) return false;
    size_t bytes = (size_t)(t->totalElements * sizeof(double));
    if (bytes == 0) return true;
    // Re-allocate host buffer if it was freed when tensor moved to GPU
    if (t->data == NULL && t->totalElements > 0) {
        t->data = ALLOCATE(double, t->totalElements);
        if (t->data == NULL) return false;
    }
    return cudaAutogradMemcpyD2H(t->data, t->gpuPointer, bytes);
}

bool cudaTensorSyncToDevice(ObjTensor* t) {
    if (t == NULL || !t->onGpu || t->gpuPointer == NULL) return false;
    size_t bytes = (size_t)(t->totalElements * sizeof(double));
    if (bytes == 0) return true;
    return cudaAutogradMemcpyH2D(t->gpuPointer, t->data, bytes);
}

bool cudaAutogradMemset(void* dptr, int value, size_t bytes) {
    if (!dptr || bytes == 0) return true;
    if (g_cudaDeviceMemset != NULL) {
        return g_cudaDeviceMemset(dptr, value, bytes) != 0;
    }
    return false;
}

/* KI-7 sweep: generic kernel-output mirror, declared here because
   cudaTranspose precedes the helper definition below (KI-1/KI-1b family).
   See benchmarks/KNOWN-ISSUES.md (KI-7). */
static void cudaAutogradMirrorBackwardOutput(ObjTensor* t, const double* dstUsed);

bool cudaTranspose(ObjTensor* in, ObjTensor* out) {
    if (!cudaAutogradIsAvailable() || g_cudaTranspose == NULL) return false;
    if (in == NULL || out == NULL || in->ndim != 2) return false;
    int rows = (int)in->shape[0];
    int cols = (int)in->shape[1];
    cudaTensorEnsureGpuBuffer(out);
    const double* pIn = (in->onGpu && in->gpuPointer) ? (const double*)in->gpuPointer : in->data;
    double* pOut = (out->onGpu && out->gpuPointer) ? (double*)out->gpuPointer : out->data;
    int ok = g_cudaTranspose(pIn, pOut, rows, cols);
    if (!ok) return false;
    /* KI-7: refresh the host mirror for the GPU-written destination. */
    cudaAutogradMirrorBackwardOutput(out, pOut);
    out->onGpu = true;
    return true;
}

bool cudaLinearForward(ObjTensor* x, ObjTensor* w, ObjTensor* b, ObjTensor* out) {
    if (!cudaAutogradIsAvailable() || g_cudaLinearFwd == NULL) return false;
    if (x == NULL || w == NULL || out == NULL || x->ndim != 2 || w->ndim != 2) return false;

    int M = (int)x->shape[0];
    int K = (int)x->shape[1];
    int N = (int)w->shape[1];
    int has_bias = (b != NULL) ? 1 : 0;
    cudaTensorEnsureGpuBuffer(out);

    const double* pX = (x->onGpu && x->gpuPointer) ? (const double*)x->gpuPointer : x->data;
    const double* pW = (w->onGpu && w->gpuPointer) ? (const double*)w->gpuPointer : w->data;
    const double* pB = (has_bias && b->onGpu && b->gpuPointer) ? (const double*)b->gpuPointer : (has_bias ? b->data : NULL);
    double* pY = (out->onGpu && out->gpuPointer) ? (double*)out->gpuPointer : out->data;

    int ok = g_cudaLinearFwd(pX, pW, pB, pY, M, K, N, has_bias);
    if (!ok) return false;

    /* KI-1 fix (Grand Plan P1-1 bring-up): keep the authoritative result on
       the GPU, but refresh the host mirror so CPU-side consumers (sum/print/
       indexing) never read the stale pre-kernel buffer.
       tensorGetDataOrDequant() short-circuits on t->data != NULL, so without
       this copyback every matmul with M*K*N >= 131072 silently returned
       zeros. See benchmarks/KNOWN-ISSUES.md (KI-1). */
    if (out->onGpu && out->gpuPointer != NULL && pY == (double*)out->gpuPointer) {
        size_t outBytes = (size_t)out->totalElements * sizeof(double);
        if (out->data == NULL && out->totalElements > 0) {
            out->data = ALLOCATE(double, out->totalElements);
        }
        if (out->data != NULL && outBytes > 0) {
            cudaAutogradMemcpyD2H(out->data, out->gpuPointer, outBytes);
        }
    }

    out->onGpu = true;
    return true;
}

/* KI-1b fix (Grand Plan P1 follow-up): keep backward outputs coherent.
   The .cu backward wrapper writes either the tensor's GPU buffer (when it
   has one) or stages a device temp and copies back into t->data (host
   destination). Only in the first case can t->data go stale, and only in
   the second case may onGpu stay false: tensorGetDataOrDequant()
   short-circuits on t->data != NULL, so an unrefreshed mirror silently
   feeds CPU consumers old values after grad accumulation. Mirror of the
   KI-1 forward fix; since the KI-7 sweep every backward/optimizer output
   and every forward destination in this file routes through this helper.
   See benchmarks/KNOWN-ISSUES.md (KI-1b, KI-7). */
/* ---- P2-2c residency pin helpers -------------------------------------------------
 * Opt-in persistent device mirrors ("residency"). RUDY_CUDA_RESIDENT
 * pins a host tensor to a device buffer on first CUDA-op contact; the
 * tensor then behaves exactly like an explicitly .cuda()'d tensor:
 * device-authoritative mirror, KI-1b mirror-back for kernel outputs,
 * destructor frees via cudaAutogradFree (intParam3==1). Repeated ops on
 * the same tensor stop paying per-call cudaMalloc+H2D+free staging.
 * Default (env unset) is a strict no-op. */
static bool cudaAutogradResidentEnabled(void) {
    static int cached = -1;
    if (cached == -1) cached = (getenv("RUDY_CUDA_RESIDENT") != NULL) ? 1 : 0;
    return cached == 1;
}

/* ---- P2-2d residency registry: budget + LRU eviction ------------------------------
 * RUDY_CUDA_RESIDENT_BUDGET (MB, requires RUDY_CUDA_RESIDENT=1) caps the total
 * bytes of tracked device mirrors. When a new pin would exceed the budget the
 * least-recently-used mirror is evicted: device sync, host-mirror refresh
 * (D2H), flag detach, then free. An evicted tensor simply falls back to
 * per-call staging until its next CUDA op re-pins it. P2-2e: an unset
 * budget defaults to 25% of total VRAM (min 256 MB); an explicit 0 (or a
 * DLL without the VRAM query) keeps the unlimited pin-until-GC behavior. */
#define RUDY_RESIDENT_MAX_SLOTS 4096
typedef struct ResidencyEntry {
    ObjTensor* t;                /* owning tensor (NULL = free slot) */
    void* dev;                  /* device buffer (== t->gpuPointer) */
    size_t bytes;
    unsigned long long lastUse; /* LRU stamp */
} ResidencyEntry;
static ResidencyEntry g_residency[RUDY_RESIDENT_MAX_SLOTS];
static int g_residencyCount = 0;
static unsigned long long g_residencyClock = 0;
static size_t g_residencyBytes = 0;
static size_t g_residencyBudgetBytes = 0;
static int g_residencyBudgetCached = -1;

static size_t residencyBudgetBytes(void) {
    if (g_residencyBudgetCached == -1) {
        g_residencyBudgetCached = 1;
        const char* s = getenv("RUDY_CUDA_RESIDENT_BUDGET");
        if (s != NULL && *s != '\0') {
            long v = atol(s);
            if (v > 0) {
                g_residencyBudgetBytes = (size_t)v * (size_t)(1024 * 1024);
                return g_residencyBudgetBytes;
            }
            if (v == 0) return g_residencyBudgetBytes; /* explicit 0 = unlimited */
        }
        /* P2-2e: unset budget defaults to 25% of total VRAM (min 256 MB) so
         * opt-in residency cannot OOM the device by pinning without bound.
         * A DLL without rudy_cuda_total_mem_mb keeps the old unlimited
         * behavior (g_cudaTotalMemMb == NULL). */
        if (g_cudaTotalMemMb != NULL) {
            int totalMb = g_cudaTotalMemMb();
            if (totalMb > 0) {
                size_t quarter = ((size_t)totalMb / 4) * (size_t)(1024 * 1024);
                size_t floorBytes = (size_t)256 * (size_t)(1024 * 1024);
                g_residencyBudgetBytes = (quarter > floorBytes) ? quarter : floorBytes;
            }
        }
    }
    return g_residencyBudgetBytes;
}

bool cudaAutogradResidencyEnabled(void) {
    return cudaAutogradResidentEnabled();
}

static int residencyActive(void) {
    return g_residencyCount > 0;
}

void cudaAutogradResidencyAdoptExternal(size_t bytes) {
    if (cudaAutogradResidentEnabled()) g_residencyBytes += bytes;
}

void cudaAutogradResidencyReleaseExternal(size_t bytes) {
    if (cudaAutogradResidentEnabled()) {
        g_residencyBytes = (bytes > g_residencyBytes) ? 0 : g_residencyBytes - bytes;
    }
}

static void residencyDebugEvict(const ObjTensor* t, size_t bytes) {
    if (getenv("RUDY_CUDA_RESIDENT_DEBUG") != NULL) {
        fprintf(stderr, "[rudy] residency: evicted %zu bytes (tensor %p)\n",
                bytes, (const void*)t);
    }
}

static void residencyTouch(ObjTensor* t) {
    if (t == NULL || residencyBudgetBytes() == 0) return;
    for (int i = 0; i < RUDY_RESIDENT_MAX_SLOTS; i++) {
        if (g_residency[i].t == t) {
            g_residency[i].lastUse = ++g_residencyClock;
            return;
        }
    }
}

static void residencyRemoveDev(const void* dev) {
    if (dev == NULL) return;
    for (int i = 0; i < RUDY_RESIDENT_MAX_SLOTS; i++) {
        if (g_residency[i].t != NULL && g_residency[i].dev == dev) {
            g_residencyBytes -= g_residency[i].bytes;
            g_residency[i].t = NULL;
            g_residency[i].dev = NULL;
            g_residency[i].bytes = 0;
            g_residency[i].lastUse = 0;
            g_residencyCount--;
            return;
        }
    }
}

static bool residencyEvictOldest(void) {
    int idx = -1;
    unsigned long long best = 0;
    for (int i = 0; i < RUDY_RESIDENT_MAX_SLOTS; i++) {
        if (g_residency[i].t == NULL) continue;
        if (idx == -1 || g_residency[i].lastUse < best) {
            idx = i;
            best = g_residency[i].lastUse;
        }
    }
    if (idx == -1) return false;
    ResidencyEntry* e = &g_residency[idx];
    ObjTensor* t = e->t;
    void* dev = e->dev;
    size_t bytes = e->bytes;
    cudaAutogradSync();          /* queued kernels must finish before free */
    cudaTensorSyncToHost(t);     /* refresh host mirror before detach */
    t->gpuPointer = NULL;
    t->onGpu = false;
    t->intParam3 = 0;
    e->t = NULL;
    e->dev = NULL;
    e->bytes = 0;
    e->lastUse = 0;
    g_residencyCount--;
    g_residencyBytes -= bytes;
    residencyDebugEvict(t, bytes);
    cudaAutogradFree(dev);       /* single free path (already unregistered) */
    return true;
}

static void residencyEnforceBudget(size_t incomingBytes) {
    size_t budget = residencyBudgetBytes();
    if (budget == 0) return;
    while (g_residencyCount > 0 && g_residencyBytes + incomingBytes > budget) {
        if (!residencyEvictOldest()) break;
    }
}

static void residencyInsert(ObjTensor* t, void* dev, size_t bytes) {
    if (!cudaAutogradResidentEnabled() || t == NULL || dev == NULL) return;
    for (int i = 0; i < RUDY_RESIDENT_MAX_SLOTS; i++) {
        if (g_residency[i].t == t) { /* refresh in place (defensive) */
            g_residency[i].dev = dev;
            g_residency[i].bytes = bytes;
            g_residency[i].lastUse = ++g_residencyClock;
            return;
        }
    }
    if (g_residencyCount >= RUDY_RESIDENT_MAX_SLOTS) {
        if (!residencyEvictOldest()) return;
    }
    for (int i = 0; i < RUDY_RESIDENT_MAX_SLOTS; i++) {
        if (g_residency[i].t == NULL) {
            g_residency[i].t = t;
            g_residency[i].dev = dev;
            g_residency[i].bytes = bytes;
            g_residency[i].lastUse = ++g_residencyClock;
            g_residencyCount++;
            g_residencyBytes += bytes;
            return;
        }
    }
}

void cudaAutogradResidentPin4(ObjTensor* a, ObjTensor* b, ObjTensor* c, ObjTensor* d) {
    cudaAutogradResidentPin1(a);
    cudaAutogradResidentPin1(b);
    cudaAutogradResidentPin1(c);
    cudaAutogradResidentPin1(d);
}

void cudaAutogradResidentPin1(ObjTensor* t) {
    if (t == NULL || t->onGpu || t->data == NULL || t->totalElements <= 0) return;
    if (t->gpuPointer != NULL) return; /* RMDL quant buffers: never touch */
    if (!cudaAutogradResidentEnabled() || !cudaAutogradIsAvailable()) return;
    if (residencyBudgetBytes() > 0 /* P2-2d */
        && (size_t)t->totalElements * sizeof(double) > residencyBudgetBytes()) {
        return; /* single tensor larger than budget: keep per-call staging */
    }
    cudaTensorEnsureGpuBuffer(t);
}

void cudaAutogradResidentPin2(ObjTensor* a, ObjTensor* b) {
    cudaAutogradResidentPin1(a);
    cudaAutogradResidentPin1(b);
}

void cudaAutogradResidentPin3(ObjTensor* a, ObjTensor* b, ObjTensor* c) {
    cudaAutogradResidentPin1(a);
    cudaAutogradResidentPin1(b);
    cudaAutogradResidentPin1(c);
}
/* ---- end P2-2c residency pin helpers ---------------------------------------------*/


static void cudaAutogradMirrorBackwardOutput(ObjTensor* t, const double* dstUsed) {
    if (t == NULL || dstUsed == NULL) return;
    if (!(t->onGpu && t->gpuPointer != NULL)) return;
    if (dstUsed != (const double*)t->gpuPointer) return;
    size_t outBytes = (size_t)t->totalElements * sizeof(double);
    if (outBytes == 0) return;
    if (t->data == NULL && t->totalElements > 0) {
        t->data = ALLOCATE(double, t->totalElements);
    }
    if (t->data != NULL) {
        cudaAutogradMemcpyD2H(t->data, t->gpuPointer, outBytes);
    }
}

bool cudaLinearBackward(ObjTensor* x, ObjTensor* w, ObjTensor* dy,
                        ObjTensor* dx, ObjTensor* dw, ObjTensor* db) {
    if (!cudaAutogradIsAvailable() || g_cudaLinearBwd == NULL) return false;
    if (x == NULL || w == NULL || dy == NULL || x->ndim != 2 || w->ndim != 2) return false;

    int M = (int)x->shape[0];
    int K = (int)x->shape[1];
    int N = (int)w->shape[1];
    int has_bias = (db != NULL) ? 1 : 0;

    const double* pX = (x->onGpu && x->gpuPointer) ? (const double*)x->gpuPointer : x->data;
    const double* pW = (w->onGpu && w->gpuPointer) ? (const double*)w->gpuPointer : w->data;
    const double* pdY = (dy->onGpu && dy->gpuPointer) ? (const double*)dy->gpuPointer : dy->data;

    double* pdX = (dx && dx->onGpu && dx->gpuPointer) ? (double*)dx->gpuPointer : (dx ? dx->data : NULL);
    double* pdW = (dw && dw->onGpu && dw->gpuPointer) ? (double*)dw->gpuPointer : (dw ? dw->data : NULL);
    double* pdB = (db && db->onGpu && db->gpuPointer) ? (double*)db->gpuPointer : (db ? db->data : NULL);

    int ok = g_cudaLinearBwd(pX, pW, pdY, pdX, pdW, pdB, M, K, N, has_bias);
    if (!ok) return false;

    /* KI-1b fix: refresh host mirrors for GPU-written outputs instead of
       unconditionally claiming onGpu (a host-written output has no valid
       device copy behind it and must not be flagged onGpu).
       See benchmarks/KNOWN-ISSUES.md (KI-1b). */
    cudaAutogradMirrorBackwardOutput(dx, pdX);
    cudaAutogradMirrorBackwardOutput(dw, pdW);
    cudaAutogradMirrorBackwardOutput(db, pdB);
    return true;
}

bool cudaRMSNormForward(ObjTensor* x, ObjTensor* gamma, ObjTensor* out, double eps) {
    if (!cudaAutogradIsAvailable() || g_cudaRMSNormFwd == NULL) return false;
    if (x == NULL || out == NULL) return false;

    int D = gamma ? (int)gamma->totalElements : (int)x->shape[x->ndim - 1];
    if (D <= 0) return false;
    int batches = (int)(x->totalElements / D);
    if (batches <= 0) batches = 1;
    cudaTensorEnsureGpuBuffer(out);

    const double* pX = (x->onGpu && x->gpuPointer) ? (const double*)x->gpuPointer : x->data;
    const double* pG = (gamma && gamma->onGpu && gamma->gpuPointer) ? (const double*)gamma->gpuPointer : (gamma ? gamma->data : NULL);
    double* pY = (out->onGpu && out->gpuPointer) ? (double*)out->gpuPointer : out->data;

    int ok = g_cudaRMSNormFwd(pX, pG, pY, batches, D, eps);
    if (!ok) return false;

    /* KI-7: refresh the host mirror (KI-1 contract, cudaLinearForward). */
    cudaAutogradMirrorBackwardOutput(out, pY);
    out->onGpu = true;
    return true;
}

bool cudaRMSNormBackward(ObjTensor* x, ObjTensor* gamma, ObjTensor* dy,
                         ObjTensor* dx, ObjTensor* dgamma, double eps) {
    if (!cudaAutogradIsAvailable() || g_cudaRMSNormBwd == NULL) return false;
    if (x == NULL || dy == NULL) return false;

    int D = gamma ? (int)gamma->totalElements : (int)x->shape[x->ndim - 1];
    if (D <= 0) return false;
    int batches = (int)(x->totalElements / D);
    if (batches <= 0) batches = 1;

    const double* pX = (x->onGpu && x->gpuPointer) ? (const double*)x->gpuPointer : x->data;
    const double* pG = (gamma && gamma->onGpu && gamma->gpuPointer) ? (const double*)gamma->gpuPointer : (gamma ? gamma->data : NULL);
    const double* pdY = (dy->onGpu && dy->gpuPointer) ? (const double*)dy->gpuPointer : dy->data;

    double* pdX = (dx && dx->onGpu && dx->gpuPointer) ? (double*)dx->gpuPointer : (dx ? dx->data : NULL);
    double* pdG = (dgamma && dgamma->onGpu && dgamma->gpuPointer) ? (double*)dgamma->gpuPointer : (dgamma ? dgamma->data : NULL);

    int ok = g_cudaRMSNormBwd(pX, pG, pdY, pdX, pdG, batches, D, eps);
    if (!ok) return false;

    /* KI-7: mirror refresh replaces the unconditional onGpu claims. */
    cudaAutogradMirrorBackwardOutput(dx, pdX);
    cudaAutogradMirrorBackwardOutput(dgamma, pdG);
    return true;
}

bool cudaEmbeddingForward(ObjTensor* w, ObjTensor* indices, ObjTensor* out) {
    if (!cudaAutogradIsAvailable() || g_cudaEmbeddingFwd == NULL) return false;
    if (w == NULL || indices == NULL || out == NULL) return false;

    int V = (w->ndim >= 1) ? (int)w->shape[0] : 1;
    int D = (w->ndim >= 2) ? (int)w->shape[1] : (int)w->totalElements;
    int num_indices = (int)indices->totalElements;
    if (V <= 0 || D <= 0 || num_indices <= 0) return false;
    cudaAutogradResidentPin2(w, indices); /* P2-2d: embedding weight auto-pin */
    cudaTensorEnsureGpuBuffer(out);

    const double* pW = (w->onGpu && w->gpuPointer) ? (const double*)w->gpuPointer : w->data;
    const double* pIdx = (indices->onGpu && indices->gpuPointer) ? (const double*)indices->gpuPointer : indices->data;
    double* pY = (out->onGpu && out->gpuPointer) ? (double*)out->gpuPointer : out->data;

    int ok = g_cudaEmbeddingFwd(pW, pIdx, pY, num_indices, D, V);
    if (!ok) return false;

    /* KI-7: refresh the host mirror (KI-1 contract, cudaLinearForward). */
    cudaAutogradMirrorBackwardOutput(out, pY);
    out->onGpu = true;
    return true;
}

bool cudaEmbeddingBackward(ObjTensor* dy, ObjTensor* indices, ObjTensor* dw) {
    if (!cudaAutogradIsAvailable() || g_cudaEmbeddingBwd == NULL) return false;
    if (dy == NULL || indices == NULL || dw == NULL) return false;

    int V = (dw->ndim >= 1) ? (int)dw->shape[0] : 1;
    int D = (dw->ndim >= 2) ? (int)dw->shape[1] : (int)dw->totalElements;
    int num_indices = (int)indices->totalElements;
    if (V <= 0 || D <= 0 || num_indices <= 0) return false;

    const double* pdY = (dy->onGpu && dy->gpuPointer) ? (const double*)dy->gpuPointer : dy->data;
    const double* pIdx = (indices->onGpu && indices->gpuPointer) ? (const double*)indices->gpuPointer : indices->data;
    double* pdW = (dw->onGpu && dw->gpuPointer) ? (double*)dw->gpuPointer : dw->data;

    int ok = g_cudaEmbeddingBwd(pdY, pIdx, pdW, num_indices, D, V);
    if (!ok) return false;

    /* KI-7: mirror refresh replaces the unconditional onGpu claim. */
    cudaAutogradMirrorBackwardOutput(dw, pdW);
    return true;
}

bool cudaAdamWStep(ObjTensor* p, ObjTensor* g, ObjTensor* m, ObjTensor* v,
                   double lr, double beta1, double beta2, double eps,
                   double weight_decay, int64_t stepCount) {
    if (!cudaAutogradIsAvailable() || g_cudaAdamWStep == NULL) return false;
    if (p == NULL || g == NULL || m == NULL || v == NULL || stepCount <= 0) return false;

    int N = (int)p->totalElements;
    if (N <= 0) return true;

    double* pdP = (p->onGpu && p->gpuPointer) ? (double*)p->gpuPointer : p->data;
    const double* pdG = (g->onGpu && g->gpuPointer) ? (const double*)g->gpuPointer : g->data;
    double* pdM = (m->onGpu && m->gpuPointer) ? (double*)m->gpuPointer : m->data;
    double* pdV = (v->onGpu && v->gpuPointer) ? (double*)v->gpuPointer : v->data;

    int ok = g_cudaAdamWStep(pdP, pdG, pdM, pdV, N, lr, beta1, beta2, eps, weight_decay, (int)stepCount);
    if (!ok) return false;

    /* KI-7: optimizer state written by the kernel must refresh its host
       mirror (a stale p mirror makes checkpoint/save and any CPU-side read
       observe pre-step values); host-written state no longer claims onGpu. */
    cudaAutogradMirrorBackwardOutput(p, pdP);
    cudaAutogradMirrorBackwardOutput(m, pdM);
    cudaAutogradMirrorBackwardOutput(v, pdV);
    return true;
}

bool nnForwardGpuEmbedding(ObjTensor* W, ObjTensor* x, int64_t D, ObjTensor** outTensor) {
    if (W == NULL || x == NULL || outTensor == NULL || D <= 0) return false;
    if (!(W->onGpu || x->onGpu) || !cudaAutogradIsAvailable()) return false;

    int64_t outShape[] = {x->totalElements, D};
    ObjTensor* out = newTensor(2, outShape);
    push(OBJ_VAL(out));

    if (!cudaEmbeddingForward(W, x, out)) {
        pop();
        return false;
    }

    if (W->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_EMBEDDING;
        out->prev1 = W;
        out->prev2 = x;
        out->intParam1 = (int)D;
        out->onGpu = true;
    }
    *outTensor = (ObjTensor*)AS_OBJ(pop());
    return true;
}

bool nnForwardGpuRMSNorm(ObjTensor* x, ObjTensor* gamma, double eps, ObjTensor** outTensor) {
    if (x == NULL || outTensor == NULL) return false;
    if (!(x->onGpu || (gamma && gamma->onGpu)) || !cudaAutogradIsAvailable()) return false;

    ObjTensor* out = newTensor(x->ndim, x->shape);
    push(OBJ_VAL(out));

    if (!cudaRMSNormForward(x, gamma, out, eps)) {
        pop();
        return false;
    }

    if (x->requiresGrad || (gamma && gamma->requiresGrad)) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_RMSNORM;
        out->prev1 = x;
        out->prev2 = gamma;
        out->scalarParam = eps;
        out->intParam1 = (int)(gamma ? gamma->totalElements : x->shape[x->ndim - 1]);
        out->onGpu = true;
    }
    *outTensor = (ObjTensor*)AS_OBJ(pop());
    return true;
}

bool cudaLayerNormForward(ObjTensor* x, ObjTensor* gamma, ObjTensor* beta, ObjTensor* out, double eps) {
    if (!cudaAutogradIsAvailable() || g_cudaLayerNormFwd == NULL) return false;
    if (x == NULL || out == NULL) return false;

    int D = gamma ? (int)gamma->totalElements : (int)x->shape[x->ndim - 1];
    if (D <= 0) return false;
    int batches = (int)(x->totalElements / D);
    if (batches <= 0) batches = 1;
    int has_beta = (beta != NULL) ? 1 : 0;
    cudaTensorEnsureGpuBuffer(out);

    const double* pX = (x->onGpu && x->gpuPointer) ? (const double*)x->gpuPointer : x->data;
    const double* pG = (gamma && gamma->onGpu && gamma->gpuPointer) ? (const double*)gamma->gpuPointer : (gamma ? gamma->data : NULL);
    const double* pB = (has_beta && beta->onGpu && beta->gpuPointer) ? (const double*)beta->gpuPointer : (has_beta ? beta->data : NULL);
    double* pY = (out->onGpu && out->gpuPointer) ? (double*)out->gpuPointer : out->data;

    int ok = g_cudaLayerNormFwd(pX, pG, pB, pY, batches, D, eps, has_beta);
    if (!ok) return false;

    /* KI-7: refresh the host mirror (KI-1 contract, cudaLinearForward). */
    cudaAutogradMirrorBackwardOutput(out, pY);
    out->onGpu = true;
    return true;
}

bool cudaLayerNormBackward(ObjTensor* x, ObjTensor* gamma, ObjTensor* dy,
                          ObjTensor* dx, ObjTensor* dgamma, ObjTensor* dbeta, double eps) {
    if (!cudaAutogradIsAvailable() || g_cudaLayerNormBwd == NULL) return false;
    if (x == NULL || dy == NULL) return false;

    int D = gamma ? (int)gamma->totalElements : (int)x->shape[x->ndim - 1];
    if (D <= 0) return false;
    int batches = (int)(x->totalElements / D);
    if (batches <= 0) batches = 1;
    int has_beta = (dbeta != NULL) ? 1 : 0;

    const double* pX = (x->onGpu && x->gpuPointer) ? (const double*)x->gpuPointer : x->data;
    const double* pG = (gamma && gamma->onGpu && gamma->gpuPointer) ? (const double*)gamma->gpuPointer : (gamma ? gamma->data : NULL);
    const double* pdY = (dy->onGpu && dy->gpuPointer) ? (const double*)dy->gpuPointer : dy->data;

    double* pdX = (dx && dx->onGpu && dx->gpuPointer) ? (double*)dx->gpuPointer : (dx ? dx->data : NULL);
    double* pdG = (dgamma && dgamma->onGpu && dgamma->gpuPointer) ? (double*)dgamma->gpuPointer : (dgamma ? dgamma->data : NULL);
    double* pdB = (has_beta && dbeta && dbeta->onGpu && dbeta->gpuPointer) ? (double*)dbeta->gpuPointer : (has_beta && dbeta ? dbeta->data : NULL);

    int ok = g_cudaLayerNormBwd(pX, pG, pdY, pdX, pdG, pdB, batches, D, eps, has_beta);
    if (!ok) return false;

    /* KI-7: mirror refresh replaces the unconditional onGpu claims. */
    cudaAutogradMirrorBackwardOutput(dx, pdX);
    cudaAutogradMirrorBackwardOutput(dgamma, pdG);
    cudaAutogradMirrorBackwardOutput(dbeta, pdB);
    return true;
}

bool cudaActivationForward(ObjTensor* x, ObjTensor* out, int act_type) {
    if (!cudaAutogradIsAvailable() || g_cudaActivationFwd == NULL) return false;
    if (x == NULL || out == NULL) return false;

    int N = (int)x->totalElements;
    if (N <= 0) return false;
    cudaTensorEnsureGpuBuffer(out);

    const double* pX = (x->onGpu && x->gpuPointer) ? (const double*)x->gpuPointer : x->data;
    double* pY = (out->onGpu && out->gpuPointer) ? (double*)out->gpuPointer : out->data;

    int ok = g_cudaActivationFwd(pX, pY, N, act_type);
    if (!ok) return false;

    /* KI-7: refresh the host mirror (KI-1 contract, cudaLinearForward). */
    cudaAutogradMirrorBackwardOutput(out, pY);
    out->onGpu = true;
    return true;
}

bool cudaActivationBackward(ObjTensor* x, ObjTensor* dy, ObjTensor* dx, int act_type) {
    if (!cudaAutogradIsAvailable() || g_cudaActivationBwd == NULL) return false;
    if (x == NULL || dy == NULL || dx == NULL) return false;

    int N = (int)x->totalElements;
    if (N <= 0) return false;

    const double* pX = (x->onGpu && x->gpuPointer) ? (const double*)x->gpuPointer : x->data;
    const double* pdY = (dy->onGpu && dy->gpuPointer) ? (const double*)dy->gpuPointer : dy->data;
    double* pdX = (dx->onGpu && dx->gpuPointer) ? (double*)dx->gpuPointer : dx->data;

    int ok = g_cudaActivationBwd(pX, pdY, pdX, N, act_type);
    if (!ok) return false;

    /* KI-7: mirror refresh replaces the unconditional onGpu claim. */
    cudaAutogradMirrorBackwardOutput(dx, pdX);
    return true;
}

bool cudaCrossEntropyForward(ObjTensor* x, ObjTensor* target, ObjTensor* loss) {
    if (!cudaAutogradIsAvailable() || g_cudaCrossEntropyFwd == NULL) return false;
    if (x == NULL || target == NULL || loss == NULL || x->ndim != 2) return false;

    int B = (int)x->shape[0];
    int C = (int)x->shape[1];
    if (B <= 0 || C <= 0) return false;
    cudaTensorEnsureGpuBuffer(loss);

    const double* pX = (x->onGpu && x->gpuPointer) ? (const double*)x->gpuPointer : x->data;
    const double* pT = (target->onGpu && target->gpuPointer) ? (const double*)target->gpuPointer : target->data;
    double* pL = (loss->onGpu && loss->gpuPointer) ? (double*)loss->gpuPointer : loss->data;

    int ok = g_cudaCrossEntropyFwd(pX, pT, pL, B, C);
    if (!ok) return false;

    loss->onGpu = true;
    if (loss->gpuPointer != NULL) {
        cudaTensorSyncToHost(loss);
    }
    return true;
}

bool cudaCrossEntropyBackward(ObjTensor* x, ObjTensor* target, ObjTensor* grad_loss, ObjTensor* dx) {
    if (!cudaAutogradIsAvailable() || g_cudaCrossEntropyBwd == NULL) return false;
    if (x == NULL || target == NULL || dx == NULL || x->ndim != 2) return false;

    int B = (int)x->shape[0];
    int C = (int)x->shape[1];
    if (B <= 0 || C <= 0) return false;

    const double* pX = (x->onGpu && x->gpuPointer) ? (const double*)x->gpuPointer : x->data;
    const double* pT = (target->onGpu && target->gpuPointer) ? (const double*)target->gpuPointer : target->data;
    const double* pG = (grad_loss && grad_loss->onGpu && grad_loss->gpuPointer) ? (const double*)grad_loss->gpuPointer : (grad_loss ? grad_loss->data : NULL);
    double* pdX = (dx->onGpu && dx->gpuPointer) ? (double*)dx->gpuPointer : dx->data;

    int ok = g_cudaCrossEntropyBwd(pX, pT, pG, pdX, B, C);
    if (!ok) return false;

    /* KI-7: mirror refresh replaces the unconditional onGpu claim. */
    cudaAutogradMirrorBackwardOutput(dx, pdX);
    return true;
}

bool cudaSGDStep(ObjTensor* p, ObjTensor* g, ObjTensor* v,
                 double lr, double momentum, double weight_decay, bool has_v) {
    if (!cudaAutogradIsAvailable() || g_cudaSGDStep == NULL) return false;
    if (p == NULL || g == NULL) return false;

    int N = (int)p->totalElements;
    if (N <= 0) return true;

    double* pdP = (p->onGpu && p->gpuPointer) ? (double*)p->gpuPointer : p->data;
    const double* pdG = (g->onGpu && g->gpuPointer) ? (const double*)g->gpuPointer : g->data;
    double* pdV = (has_v && v && v->onGpu && v->gpuPointer) ? (double*)v->gpuPointer : (has_v && v ? v->data : NULL);

    int ok = g_cudaSGDStep(pdP, pdG, pdV, N, lr, momentum, weight_decay, has_v ? 1 : 0);
    if (!ok) return false;

    /* KI-7: optimizer state mirror refresh (same contract as AdamW). */
    cudaAutogradMirrorBackwardOutput(p, pdP);
    cudaAutogradMirrorBackwardOutput(v, pdV);
    return true;
}

bool cudaRoPEForward(ObjTensor* x, ObjTensor* cos_tab, ObjTensor* sin_tab, ObjTensor* out, int batches, int seq_len, int num_heads, int head_dim) {
    if (!cudaAutogradIsAvailable() || g_cudaRoPEFwd == NULL) return false;
    if (x == NULL || cos_tab == NULL || sin_tab == NULL || out == NULL) return false;

    cudaTensorEnsureGpuBuffer(out);
    const double* pX = (x->onGpu && x->gpuPointer) ? (const double*)x->gpuPointer : x->data;
    const double* pC = (cos_tab->onGpu && cos_tab->gpuPointer) ? (const double*)cos_tab->gpuPointer : cos_tab->data;
    const double* pS = (sin_tab->onGpu && sin_tab->gpuPointer) ? (const double*)sin_tab->gpuPointer : sin_tab->data;
    double* pY = (out->onGpu && out->gpuPointer) ? (double*)out->gpuPointer : out->data;

    int ok = g_cudaRoPEFwd(pX, pC, pS, pY, batches, seq_len, num_heads, head_dim);
    if (!ok) return false;

    /* KI-7: refresh the host mirror (KI-1 contract, cudaLinearForward). */
    cudaAutogradMirrorBackwardOutput(out, pY);
    out->onGpu = true;
    return true;
}

bool nnForwardGpuLayerNorm(ObjTensor* x, ObjTensor* gamma, ObjTensor* beta, double eps, ObjTensor** outTensor) {
    if (x == NULL || gamma == NULL || outTensor == NULL) return false;
    if (!(x->onGpu || gamma->onGpu || (beta && beta->onGpu)) || !cudaAutogradIsAvailable()) return false;

    ObjTensor* out = newTensor(x->ndim, x->shape);
    push(OBJ_VAL(out));

    if (!cudaLayerNormForward(x, gamma, beta, out, eps)) {
        pop();
        return false;
    }

    if (x->requiresGrad || gamma->requiresGrad || (beta && beta->requiresGrad)) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_LAYERNORM;
        out->prev1 = x;
        out->prev2 = gamma;
        out->prev3 = beta;
        out->scalarParam = eps;
        out->intParam1 = (int)gamma->totalElements;
        out->onGpu = true;
    }
    *outTensor = (ObjTensor*)AS_OBJ(pop());
    return true;
}

bool nnForwardGpuCrossEntropy(ObjTensor* logits, ObjTensor* target, ObjTensor** outLoss) {
    if (logits == NULL || target == NULL || outLoss == NULL || logits->ndim != 2) return false;
    if (!(logits->onGpu || target->onGpu) || !cudaAutogradIsAvailable()) return false;

    int64_t shape[] = {1};
    ObjTensor* loss = newTensor(1, shape);
    push(OBJ_VAL(loss));

    if (!cudaCrossEntropyForward(logits, target, loss)) {
        pop();
        return false;
    }

    if (logits->requiresGrad || target->requiresGrad) {
        loss->requiresGrad = true;
        loss->op = AUTOGRAD_CROSS_ENTROPY;
        loss->prev1 = logits;
        loss->prev2 = target;
        loss->onGpu = true;
    }
    *outLoss = (ObjTensor*)AS_OBJ(pop());
    return true;
}

/* P2-2d: RoPE forward whose cos/sin tables live on the device already
 * (device-resident table cache in ai_advanced_arch.c). Mirrors the KI-7
 * contract of cudaRoPEForward for the output tensor. */
bool cudaRoPERawForward(ObjTensor* x, const void* cosDev, const void* sinDev,
                        ObjTensor* out, int batches, int seq_len, int num_heads,
                        int head_dim) {
    if (!cudaAutogradIsAvailable() || g_cudaRoPEFwd == NULL) return false;
    if (x == NULL || out == NULL || cosDev == NULL || sinDev == NULL) return false;
    if (!(x->onGpu && x->gpuPointer)) return false;

    cudaTensorEnsureGpuBuffer(out);
    const double* pX = (const double*)x->gpuPointer;
    const double* pC = (const double*)cosDev;
    const double* pS = (const double*)sinDev;
    double* pY = (out->onGpu && out->gpuPointer) ? (double*)out->gpuPointer : out->data;

    int ok = g_cudaRoPEFwd(pX, pC, pS, pY, batches, seq_len, num_heads, head_dim);
    if (!ok) return false;

    cudaAutogradMirrorBackwardOutput(out, pY);
    out->onGpu = true;
    return true;
}

bool cudaSDPAForward(ObjTensor* q, ObjTensor* k, ObjTensor* v, ObjTensor* mask, ObjTensor* out, double scale, bool is_causal) {
    if (!cudaAutogradIsAvailable() || g_cudaSDPAFwd == NULL) return false;
    if (q == NULL || k == NULL || v == NULL || out == NULL) return false;

    int batches = 1;
    int Sq = 1, Sk = 1, D = 1, Dv = 1;

    if (q->ndim == 1) {
        Sq = 1;
        D = (int)q->shape[0];
        Sk = 1;
        Dv = (int)v->totalElements;
    } else if (q->ndim == 2) {
        Sq = (int)q->shape[0];
        D = (int)q->shape[1];
        Sk = (int)k->shape[0];
        Dv = (v->ndim >= 2) ? (int)v->shape[1] : (int)v->totalElements;
    } else if (q->ndim == 3) {
        batches = (int)q->shape[0];
        Sq = (int)q->shape[1];
        D = (int)q->shape[2];
        Sk = (int)k->shape[1];
        Dv = (int)v->shape[2];
    } else if (q->ndim >= 4) {
        batches = 1;
        for (int d = 0; d < q->ndim - 2; d++) {
            batches *= (int)q->shape[d];
        }
        Sq = (int)q->shape[q->ndim - 2];
        D = (int)q->shape[q->ndim - 1];
        Sk = (int)k->shape[k->ndim - 2];
        Dv = (int)v->shape[v->ndim - 1];
    }

    if (scale <= 0.0) {
        scale = (D > 0) ? (1.0 / sqrt((double)D)) : 1.0;
    }

    cudaAutogradResidentPin4(q, k, v, mask); /* P2-2d: SDPA/FA2 wrapper auto-pin */
    cudaTensorEnsureGpuBuffer(out);

    const double* pQ = (q->onGpu && q->gpuPointer) ? (const double*)q->gpuPointer : q->data;
    const double* pK = (k->onGpu && k->gpuPointer) ? (const double*)k->gpuPointer : k->data;
    const double* pV = (v->onGpu && v->gpuPointer) ? (const double*)v->gpuPointer : v->data;
    const double* pM = (mask && mask->onGpu && mask->gpuPointer) ? (const double*)mask->gpuPointer : (mask ? mask->data : NULL);
    double* pO = (out->onGpu && out->gpuPointer) ? (double*)out->gpuPointer : out->data;

    int ok = g_cudaSDPAFwd(pQ, pK, pV, pM, pO, batches, Sq, Sk, D, Dv, scale, is_causal ? 1 : 0);
    if (!ok) return false;

    /* KI-7: refresh the host mirror (KI-1 contract, cudaLinearForward). */
    cudaAutogradMirrorBackwardOutput(out, pO);
    out->onGpu = true;
    return true;
}

bool cudaHuberLossForward(ObjTensor* pred, ObjTensor* target, ObjTensor* loss, double delta) {
    if (!cudaAutogradIsAvailable() || g_cudaHuberLossFwd == NULL) return false;
    if (pred == NULL || target == NULL || loss == NULL) return false;

    int N = (int)pred->totalElements;
    if (N <= 0) return false;
    cudaTensorEnsureGpuBuffer(loss);

    const double* pP = (pred->onGpu && pred->gpuPointer) ? (const double*)pred->gpuPointer : pred->data;
    const double* pT = (target->onGpu && target->gpuPointer) ? (const double*)target->gpuPointer : target->data;
    double* pL = (loss->onGpu && loss->gpuPointer) ? (double*)loss->gpuPointer : loss->data;

    int ok = g_cudaHuberLossFwd(pP, pT, pL, N, delta);
    if (!ok) return false;

    /* KI-7: refresh the host mirror (KI-1 contract, cudaLinearForward). */
    cudaAutogradMirrorBackwardOutput(loss, pL);
    loss->onGpu = true;
    return true;
}

bool cudaHuberLossBackward(ObjTensor* pred, ObjTensor* target, ObjTensor* grad_loss, ObjTensor* dx, double delta) {
    if (!cudaAutogradIsAvailable() || g_cudaHuberLossBwd == NULL) return false;
    if (pred == NULL || target == NULL || dx == NULL) return false;

    int N = (int)pred->totalElements;
    if (N <= 0) return false;
    cudaTensorEnsureGpuBuffer(dx);

    const double* pP = (pred->onGpu && pred->gpuPointer) ? (const double*)pred->gpuPointer : pred->data;
    const double* pT = (target->onGpu && target->gpuPointer) ? (const double*)target->gpuPointer : target->data;
    const double* pG = (grad_loss && grad_loss->onGpu && grad_loss->gpuPointer) ? (const double*)grad_loss->gpuPointer : (grad_loss ? grad_loss->data : NULL);
    double* pdX = (dx->onGpu && dx->gpuPointer) ? (double*)dx->gpuPointer : dx->data;

    int ok = g_cudaHuberLossBwd(pP, pT, pG, pdX, N, delta);
    if (!ok) return false;

    /* KI-7: mirror refresh replaces the unconditional onGpu claim. */
    cudaAutogradMirrorBackwardOutput(dx, pdX);
    return true;
}

/* RML07: optional CUDA F64 row softmax. ABI loaded at runtime.
 * All kernels use GPU-addressed tensors and mirror back for CPU consumers,
 * matching KI-1/KI-1b tensor residency contracts. */
bool cudaSoftmaxRowsForward(ObjTensor* in, ObjTensor* out) {
    if (!cudaAutogradIsAvailable() || !g_cudaSoftmaxFwd ||
        !in || !out || in->ndim != 2 || out->ndim != 2)
        return false;
    if (!in->onGpu || !in->gpuPointer) return false;
    if (in->shape[0] <= 0 || in->shape[1] <= 0) return false;
    if (!cudaTensorEnsureGpuBuffer(out)) return false;
    const double* src=(const double*)in->gpuPointer;
    double* dst=(double*)out->gpuPointer;
    if (!g_cudaSoftmaxFwd(src,dst,(int)in->shape[0],(int)in->shape[1]))
        return false;
    cudaAutogradMirrorBackwardOutput(out,dst);
    out->onGpu=true;
    return true;
}
bool cudaSoftmaxRowsBackward(ObjTensor* y, ObjTensor* dy, ObjTensor* dx) {
    if (!cudaAutogradIsAvailable() || !g_cudaSoftmaxBwd ||
        !y || !dy || !dx || y->ndim!=2)
        return false;
    if (!y->onGpu || !y->gpuPointer || !dx->onGpu)
        return false;
    if (dy->totalElements!=y->totalElements ||
        dx->totalElements!=y->totalElements)
        return false;
    if (!cudaTensorEnsureGpuBuffer(dx)) return false;
    if (dx->data != NULL && !cudaTensorSyncToDevice(dx)) return false;
    /* dy's host mirror can have been modified by CPU autograd nodes.
     * Upload it when present; this deliberately prioritizes correctness
     * over full zero-transfer CUDA training. */
    if (dy->onGpu && dy->gpuPointer && dy->data != NULL &&
        !cudaTensorSyncToDevice(dy)) return false;
    const double* src=(const double*)y->gpuPointer;
    const double* grad=(dy->onGpu && dy->gpuPointer) ?
        (const double*)dy->gpuPointer : dy->data;
    double* result=(double*)dx->gpuPointer;
    if (!grad || !g_cudaSoftmaxBwd(src,grad,result,(int)y->shape[0],(int)y->shape[1]))
        return false;
    cudaAutogradMirrorBackwardOutput(dx,result);
    return true;
}

bool cudaElemMathForward(ObjTensor* in, ObjTensor* out, int op_code, double scalar_param) {
    if (!cudaAutogradIsAvailable() || g_cudaElemMathFwd == NULL) return false;
    if (in == NULL || out == NULL) return false;

    int N = (int)in->totalElements;
    if (N <= 0) return false;
    cudaTensorEnsureGpuBuffer(out);

    const double* pIn = (in->onGpu && in->gpuPointer) ? (const double*)in->gpuPointer : in->data;
    double* pOut = (out->onGpu && out->gpuPointer) ? (double*)out->gpuPointer : out->data;

    int ok = g_cudaElemMathFwd(pIn, pOut, N, op_code, scalar_param);
    if (!ok) return false;

    /* KI-7: refresh the host mirror (KI-1 contract, cudaLinearForward). */
    cudaAutogradMirrorBackwardOutput(out, pOut);
    out->onGpu = true;
    return true;
}

bool cudaElemBinaryForward(ObjTensor* a, ObjTensor* b, ObjTensor* out, int op_code) {
    if (!cudaAutogradIsAvailable() || g_cudaElemBinaryFwd == NULL) return false;
    if (a == NULL || b == NULL || out == NULL) return false;

    int N = (int)a->totalElements;
    if (N <= 0) return false;
    cudaTensorEnsureGpuBuffer(out);

    const double* pA = (a->onGpu && a->gpuPointer) ? (const double*)a->gpuPointer : a->data;
    const double* pB = (b->onGpu && b->gpuPointer) ? (const double*)b->gpuPointer : b->data;
    double* pC = (out->onGpu && out->gpuPointer) ? (double*)out->gpuPointer : out->data;

    int ok = g_cudaElemBinaryFwd(pA, pB, pC, N, op_code);
    if (!ok) return false;

    /* KI-7: refresh the host mirror (KI-1 contract, cudaLinearForward). */
    cudaAutogradMirrorBackwardOutput(out, pC);
    out->onGpu = true;
    return true;
}

bool cudaNormForward(ObjTensor* in, double* out_val, double p) {
    if (!cudaAutogradIsAvailable() || g_cudaNormFwd == NULL) return false;
    if (in == NULL || out_val == NULL) return false;

    int N = (int)in->totalElements;
    if (N <= 0) {
        *out_val = 0.0;
        return true;
    }

    const double* pIn = (in->onGpu && in->gpuPointer) ? (const double*)in->gpuPointer : in->data;
    int ok = g_cudaNormFwd(pIn, out_val, N, p);
    return (ok != 0);
}

bool cudaFlashAttention2Forward(ObjTensor* q, ObjTensor* k, ObjTensor* v, ObjTensor* out, bool is_causal) {
    if (q == NULL || k == NULL || v == NULL || out == NULL) return false;
    int64_t D = (q->ndim >= 1) ? q->shape[q->ndim - 1] : 64;
    double scale = 1.0 / sqrt((double)(D > 0 ? D : 1));

    if (cudaAutogradIsAvailable() && g_cudaSDPAFwd != NULL) {
        return cudaSDPAForward(q, k, v, NULL, out, scale, is_causal);
    }

    Value fwdArgs[4] = { OBJ_VAL(q), OBJ_VAL(k), OBJ_VAL(v), BOOL_VAL(is_causal) };
    Value res = nnFunctionalFlashAttention2Native(4, fwdArgs);
    if (IS_TENSOR(res)) {
        ObjTensor* tRes = AS_TENSOR(res);
        int64_t count = tRes->totalElements < out->totalElements ? tRes->totalElements : out->totalElements;
        memcpy(out->data, tRes->data, sizeof(double) * (size_t)count);
        return true;
    }
    return false;
}

bool cudaFusedAdamWStep(ObjList* params, ObjList* grads, ObjList* m_list, ObjList* v_list,
                       double lr, double beta1, double beta2, double eps, double weight_decay, int64_t stepCount) {
    if (!params || !grads || !m_list || !v_list) return false;
    int count = params->items.count;
    for (int i = 0; i < count; i++) {
        if (!IS_TENSOR(params->items.values[i]) || !IS_TENSOR(grads->items.values[i])) continue;
        ObjTensor* p = AS_TENSOR(params->items.values[i]);
        ObjTensor* g = AS_TENSOR(grads->items.values[i]);
        ObjTensor* m = IS_TENSOR(m_list->items.values[i]) ? AS_TENSOR(m_list->items.values[i]) : NULL;
        ObjTensor* v = IS_TENSOR(v_list->items.values[i]) ? AS_TENSOR(v_list->items.values[i]) : NULL;
        if (!m || !v) continue;
        cudaAdamWStep(p, g, m, v, lr, beta1, beta2, eps, weight_decay, stepCount);
    }
    return true;
}

static inline ObjString* ampKeyStr(const char* s) {
    return copyString(s, (int)strlen(s));
}

Value torchCudaAmpGradScalerNative(int argCount, Value* args) {
    double init_scale = (argCount >= 1 && IS_NUMBER(args[0])) ? AS_NUMBER(args[0]) : 65536.0;
    double growth_factor = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 2.0;
    double backoff_factor = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 0.5;
    int64_t growth_interval = (argCount >= 4 && IS_NUMBER(args[3])) ? (int64_t)AS_NUMBER(args[3]) : 2000;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(ampKeyStr("type")), OBJ_VAL(ampKeyStr("GradScaler")));
    dictSet(d, OBJ_VAL(ampKeyStr("scale")), NUMBER_VAL(init_scale));
    dictSet(d, OBJ_VAL(ampKeyStr("growth_factor")), NUMBER_VAL(growth_factor));
    dictSet(d, OBJ_VAL(ampKeyStr("backoff_factor")), NUMBER_VAL(backoff_factor));
    dictSet(d, OBJ_VAL(ampKeyStr("growth_interval")), INT_VAL(growth_interval));
    dictSet(d, OBJ_VAL(ampKeyStr("_consecutive_success")), INT_VAL(0));
    dictSet(d, OBJ_VAL(ampKeyStr("_has_inf_nan")), BOOL_VAL(false));
    pop();
    return OBJ_VAL(d);
}

Value torchCudaAmpAutocastNative(int argCount, Value* args) {
    bool enabled = (argCount >= 1 && IS_BOOL(args[0])) ? AS_BOOL(args[0]) : true;
    const char* dtype = (argCount >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "float16";

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(ampKeyStr("type")), OBJ_VAL(ampKeyStr("autocast")));
    dictSet(d, OBJ_VAL(ampKeyStr("enabled")), BOOL_VAL(enabled));
    dictSet(d, OBJ_VAL(ampKeyStr("dtype")), OBJ_VAL(ampKeyStr(dtype)));
    pop();
    return OBJ_VAL(d);
}


