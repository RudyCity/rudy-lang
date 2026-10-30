#include "rudy_tensor_cuda_adapter.h"
#include "rudy/ai/cuda_autograd.h"

static int default_available(void *ctx) {
    (void)ctx;
    return cudaAutogradIsAvailable() ? 1 : 0;
}

static void *default_alloc(void *ctx, size_t bytes) {
    (void)ctx;
    return cudaAutogradAlloc(bytes);
}

static void default_free(void *ctx, void *ptr) {
    (void)ctx;
    cudaAutogradFree(ptr);
}

static int default_h2d(void *ctx, void *dst, const void *src, size_t bytes) {
    (void)ctx;
    return cudaAutogradMemcpyH2D(dst, src, bytes) ? 1 : 0;
}

static int default_d2h(void *ctx, void *dst, const void *src, size_t bytes) {
    (void)ctx;
    return cudaAutogradMemcpyD2H(dst, src, bytes) ? 1 : 0;
}

static int default_memset_zero(void *ctx, void *dst, size_t bytes) {
    (void)ctx;
    return cudaAutogradMemset(dst, 0, bytes) ? 1 : 0;
}

static void default_sync(void *ctx) {
    (void)ctx;
    cudaAutogradSync();
}

const RudyCudaTransferBackend *rudy_cuda_default_backend(void) {
    static const RudyCudaTransferBackend backend = {
        NULL,
        default_available,
        default_alloc,
        default_free,
        default_h2d,
        default_d2h,
        default_memset_zero,
        default_sync
    };
    return &backend;
}
