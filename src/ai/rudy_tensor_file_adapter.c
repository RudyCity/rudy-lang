#include "rudy_tensor_file_adapter.h"
#include "rudy_sha256.h"

#include <stdio.h>
#include <string.h>

#ifdef _WIN32
static int seek64(FILE *file, uint64_t offset) {
    if (offset > (uint64_t)INT64_MAX) return 0;
    return _fseeki64(file, (int64_t)offset, SEEK_SET) == 0;
}
#else
#include <sys/types.h>
static int seek64(FILE *file, uint64_t offset) {
    if (offset > (uint64_t)INT64_MAX) return 0;
    return fseeko(file, (off_t)offset, SEEK_SET) == 0;
}
#endif

int rudy_transfer_copy_file_to_memory(void *ctx,
                                      uint64_t tensor_id,
                                      const void *source_handle,
                                      void *destination_handle,
                                      uint64_t bytes,
                                      RudyTransferCancelFn should_cancel,
                                      void *cancel_ctx) {
    (void)ctx;
    (void)tensor_id;

    const RudyFileReadHandle *source = (const RudyFileReadHandle *)source_handle;
    RudyMemoryWriteHandle *destination = (RudyMemoryWriteHandle *)destination_handle;
    if (!source || !source->path || !destination || !destination->data ||
        bytes == 0 || destination->capacity < bytes) {
        return 0;
    }

    size_t chunk = source->chunk_bytes ? source->chunk_bytes : (size_t)(1024 * 1024);
    if (chunk > bytes) chunk = (size_t)bytes;
    if (chunk == 0) return 0;

    FILE *file = fopen(source->path, "rb");
    if (!file) return 0;
    if (!seek64(file, source->offset)) {
        fclose(file);
        return 0;
    }

    uint64_t copied = 0;
    int ok = 1;
    while (copied < bytes) {
        if (should_cancel && should_cancel(cancel_ctx)) {
            ok = 0;
            break;
        }
        uint64_t remaining = bytes - copied;
        size_t current = remaining < (uint64_t)chunk ? (size_t)remaining : chunk;
        size_t got = fread(destination->data + copied, 1, current, file);
        if (got != current) {
            ok = 0;
            break;
        }
        copied += (uint64_t)got;
    }

    if (ferror(file)) ok = 0;
    fclose(file);

    if (!ok || copied != bytes) {
        uint64_t clear_bytes = bytes < destination->capacity ? bytes : destination->capacity;
        memset(destination->data, 0, (size_t)clear_bytes);
        return 0;
    }
    return 1;
}

int rudy_transfer_verify_memory_sha256(void *ctx,
                                       uint64_t tensor_id,
                                       const void *destination_handle,
                                       uint64_t bytes,
                                       const RudyTensorRecord *expected_record) {
    (void)ctx;
    (void)tensor_id;
    const RudyMemoryWriteHandle *destination = (const RudyMemoryWriteHandle *)destination_handle;
    if (!destination || !destination->data || !expected_record ||
        !expected_record->has_sha256 || destination->capacity < bytes ||
        expected_record->bytes != bytes) {
        return 0;
    }

    uint8_t actual[32] = {0};
    compute_sha256_raw(destination->data, (size_t)bytes, actual);
    return memcmp(actual, expected_record->content_sha256, 32) == 0;
}
