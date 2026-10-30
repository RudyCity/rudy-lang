#ifndef RUDY_TENSOR_CUDA_ADAPTER_H
#define RUDY_TENSOR_CUDA_ADAPTER_H

#include "rudy_tensor_file_adapter.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RudyCudaTransferBackend {
    void *ctx;
    int (*available)(void *ctx);
    void *(*alloc)(void *ctx, size_t bytes);
    void (*free)(void *ctx, void *ptr);
    int (*copy_h2d)(void *ctx, void *dst, const void *src, size_t bytes);
    int (*copy_d2h)(void *ctx, void *dst, const void *src, size_t bytes);
    int (*memset_zero)(void *ctx, void *dst, size_t bytes);
    void (*sync)(void *ctx);
} RudyCudaTransferBackend;

typedef struct RudyMemoryReadHandle {
    const uint8_t *data;
    uint64_t capacity;
    size_t chunk_bytes;
} RudyMemoryReadHandle;

typedef struct RudyCudaBufferHandle {
    void *device_ptr;
    uint64_t capacity;
    const RudyCudaTransferBackend *backend;
    int owns_memory;
} RudyCudaBufferHandle;

const RudyCudaTransferBackend *rudy_cuda_default_backend(void);

int rudy_cuda_buffer_alloc(RudyCudaBufferHandle *buffer,
                           uint64_t bytes,
                           const RudyCudaTransferBackend *backend);
void rudy_cuda_buffer_release(RudyCudaBufferHandle *buffer);

int rudy_transfer_copy_memory_to_cuda(void *ctx,
                                      uint64_t tensor_id,
                                      const void *source_handle,
                                      void *destination_handle,
                                      uint64_t bytes,
                                      RudyTransferCancelFn should_cancel,
                                      void *cancel_ctx);

int rudy_transfer_copy_cuda_to_memory(void *ctx,
                                      uint64_t tensor_id,
                                      const void *source_handle,
                                      void *destination_handle,
                                      uint64_t bytes,
                                      RudyTransferCancelFn should_cancel,
                                      void *cancel_ctx);

/* Certification verifier: copies the bounded device region back to host and
 * verifies the registered SHA-256 before residency metadata may commit. */
int rudy_transfer_verify_cuda_sha256(void *ctx,
                                     uint64_t tensor_id,
                                     const void *destination_handle,
                                     uint64_t bytes,
                                     const RudyTensorRecord *expected_record);

#ifdef __cplusplus
}
#endif
#endif
