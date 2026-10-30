#include "rudy_tensor_cuda_adapter.h"
#include "rudy_sha256.h"

#include <stdlib.h>
#include <string.h>

static int backend_ready(const RudyCudaTransferBackend *backend) {
    return backend && backend->available && backend->alloc && backend->free &&
           backend->copy_h2d && backend->copy_d2h &&
           backend->memset_zero && backend->sync &&
           backend->available(backend->ctx);
}

int rudy_cuda_buffer_alloc(RudyCudaBufferHandle *buffer,
                           uint64_t bytes,
                           const RudyCudaTransferBackend *backend) {
    if (!buffer || bytes == 0 || bytes > (uint64_t)SIZE_MAX ||
        !backend_ready(backend)) {
        return 0;
    }

    memset(buffer, 0, sizeof(*buffer));
    void *ptr = backend->alloc(backend->ctx, (size_t)bytes);
    if (!ptr) return 0;

    buffer->device_ptr = ptr;
    buffer->capacity = bytes;
    buffer->backend = backend;
    buffer->owns_memory = 1;
    return 1;
}

void rudy_cuda_buffer_release(RudyCudaBufferHandle *buffer) {
    if (!buffer) return;
    if (buffer->owns_memory && buffer->device_ptr && buffer->backend &&
        buffer->backend->free) {
        buffer->backend->free(buffer->backend->ctx, buffer->device_ptr);
    }
    memset(buffer, 0, sizeof(*buffer));
}

static size_t choose_chunk(size_t requested, uint64_t bytes) {
    size_t chunk = requested ? requested : (size_t)(1024 * 1024);
    if ((uint64_t)chunk > bytes) chunk = (size_t)bytes;
    return chunk;
}

int rudy_transfer_copy_memory_to_cuda(void *ctx,
                                      uint64_t tensor_id,
                                      const void *source_handle,
                                      void *destination_handle,
                                      uint64_t bytes,
                                      RudyTransferCancelFn should_cancel,
                                      void *cancel_ctx) {
    (void)ctx;
    (void)tensor_id;

    const RudyMemoryReadHandle *source =
        (const RudyMemoryReadHandle *)source_handle;
    RudyCudaBufferHandle *destination =
        (RudyCudaBufferHandle *)destination_handle;

    if (!source || !source->data || !destination ||
        !destination->device_ptr || !destination->backend ||
        bytes == 0 || bytes > (uint64_t)SIZE_MAX ||
        source->capacity < bytes || destination->capacity < bytes ||
        !backend_ready(destination->backend)) {
        return 0;
    }

    size_t chunk = choose_chunk(source->chunk_bytes, bytes);
    if (chunk == 0) return 0;

    uint64_t copied = 0;
    while (copied < bytes) {
        if (should_cancel && should_cancel(cancel_ctx)) {
            (void)destination->backend->memset_zero(
                destination->backend->ctx,
                destination->device_ptr,
                (size_t)bytes);
            destination->backend->sync(destination->backend->ctx);
            return 0;
        }

        uint64_t remaining = bytes - copied;
        size_t current = remaining < (uint64_t)chunk ?
                         (size_t)remaining : chunk;
        void *dst = (uint8_t *)destination->device_ptr + (size_t)copied;
        const void *src = source->data + (size_t)copied;

        if (!destination->backend->copy_h2d(
                destination->backend->ctx, dst, src, current)) {
            (void)destination->backend->memset_zero(
                destination->backend->ctx,
                destination->device_ptr,
                (size_t)bytes);
            destination->backend->sync(destination->backend->ctx);
            return 0;
        }
        copied += (uint64_t)current;
    }

    destination->backend->sync(destination->backend->ctx);
    return 1;
}

int rudy_transfer_copy_cuda_to_memory(void *ctx,
                                      uint64_t tensor_id,
                                      const void *source_handle,
                                      void *destination_handle,
                                      uint64_t bytes,
                                      RudyTransferCancelFn should_cancel,
                                      void *cancel_ctx) {
    (void)ctx;
    (void)tensor_id;

    const RudyCudaBufferHandle *source =
        (const RudyCudaBufferHandle *)source_handle;
    RudyMemoryWriteHandle *destination =
        (RudyMemoryWriteHandle *)destination_handle;

    if (!source || !source->device_ptr || !source->backend ||
        !destination || !destination->data ||
        bytes == 0 || bytes > (uint64_t)SIZE_MAX ||
        source->capacity < bytes || destination->capacity < bytes ||
        !backend_ready(source->backend)) {
        return 0;
    }

    size_t chunk = choose_chunk((size_t)(1024 * 1024), bytes);
    uint64_t copied = 0;

    while (copied < bytes) {
        if (should_cancel && should_cancel(cancel_ctx)) {
            memset(destination->data, 0, (size_t)bytes);
            return 0;
        }

        uint64_t remaining = bytes - copied;
        size_t current = remaining < (uint64_t)chunk ?
                         (size_t)remaining : chunk;
        void *dst = destination->data + (size_t)copied;
        const void *src =
            (const uint8_t *)source->device_ptr + (size_t)copied;

        if (!source->backend->copy_d2h(
                source->backend->ctx, dst, src, current)) {
            memset(destination->data, 0, (size_t)bytes);
            return 0;
        }
        copied += (uint64_t)current;
    }

    source->backend->sync(source->backend->ctx);
    return 1;
}

int rudy_transfer_verify_cuda_sha256(void *ctx,
                                     uint64_t tensor_id,
                                     const void *destination_handle,
                                     uint64_t bytes,
                                     const RudyTensorRecord *expected_record) {
    (void)ctx;
    (void)tensor_id;

    const RudyCudaBufferHandle *destination =
        (const RudyCudaBufferHandle *)destination_handle;

    if (!destination || !destination->device_ptr || !destination->backend ||
        !expected_record || !expected_record->has_sha256 ||
        bytes == 0 || bytes > (uint64_t)SIZE_MAX ||
        destination->capacity < bytes || expected_record->bytes != bytes ||
        !backend_ready(destination->backend)) {
        return 0;
    }

    uint8_t *host = (uint8_t *)malloc((size_t)bytes);
    if (!host) return 0;

    int copied = destination->backend->copy_d2h(
        destination->backend->ctx,
        host,
        destination->device_ptr,
        (size_t)bytes);
    destination->backend->sync(destination->backend->ctx);

    int ok = 0;
    if (copied) {
        uint8_t actual[32] = {0};
        compute_sha256_raw(host, (size_t)bytes, actual);
        ok = memcmp(actual, expected_record->content_sha256, 32) == 0;
    }

    memset(host, 0, (size_t)bytes);
    free(host);
    return ok;
}
