#include "rudy/ai/cuda_autograd.h"
#include "rudy/ai/ai_device.h"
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
    g_cudaDll = LoadLibraryA("rudy_cuda.dll");
    if (!g_cudaDll) g_cudaDll = LoadLibraryA("build\\Release\\rudy_cuda.dll");
    if (!g_cudaDll) g_cudaDll = LoadLibraryA("C:\\Users\\<user>\\.local\\bin\\rudy_cuda.dll");
    if (!g_cudaDll) g_cudaDll = LoadLibraryA("a sibling project folder\\rudy_cuda.dll");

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

        if (g_cudaIsAvail != NULL && g_cudaLinearFwd != NULL) {
            g_isReady = (g_cudaIsAvail() != 0);
        }
    }
#else
    g_cudaDll = dlopen("librudy_cuda.so", RTLD_NOW);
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

void cudaAutogradFree(void* ptr) {
    if (ptr == NULL) return;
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
    if (t->gpuPointer != NULL && t->onGpu) return true;

    size_t bytes = (size_t)(t->totalElements * sizeof(double));
    if (bytes == 0) bytes = sizeof(double);

    t->gpuPointer = cudaAutogradAlloc(bytes);
    if (t->gpuPointer != NULL) {
        cudaAutogradMemcpyH2D(t->gpuPointer, t->data, bytes);
        t->onGpu = true;
        t->intParam3 = 1;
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

    out->onGpu = true;
    return true;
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

    if (dx) dx->onGpu = true;
    if (dw) dw->onGpu = true;
    if (db) db->onGpu = true;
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

    if (dx) dx->onGpu = true;
    if (dgamma) dgamma->onGpu = true;
    return true;
}

bool cudaEmbeddingForward(ObjTensor* w, ObjTensor* indices, ObjTensor* out) {
    if (!cudaAutogradIsAvailable() || g_cudaEmbeddingFwd == NULL) return false;
    if (w == NULL || indices == NULL || out == NULL) return false;

    int V = (w->ndim >= 1) ? (int)w->shape[0] : 1;
    int D = (w->ndim >= 2) ? (int)w->shape[1] : (int)w->totalElements;
    int num_indices = (int)indices->totalElements;
    if (V <= 0 || D <= 0 || num_indices <= 0) return false;
    cudaTensorEnsureGpuBuffer(out);

    const double* pW = (w->onGpu && w->gpuPointer) ? (const double*)w->gpuPointer : w->data;
    const double* pIdx = (indices->onGpu && indices->gpuPointer) ? (const double*)indices->gpuPointer : indices->data;
    double* pY = (out->onGpu && out->gpuPointer) ? (double*)out->gpuPointer : out->data;

    int ok = g_cudaEmbeddingFwd(pW, pIdx, pY, num_indices, D, V);
    if (!ok) return false;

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

    dw->onGpu = true;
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

    p->onGpu = true;
    m->onGpu = true;
    v->onGpu = true;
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

    if (dx) dx->onGpu = true;
    if (dgamma) dgamma->onGpu = true;
    if (dbeta) dbeta->onGpu = true;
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

    dx->onGpu = true;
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

    dx->onGpu = true;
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

    p->onGpu = true;
    if (has_v && v) v->onGpu = true;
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

