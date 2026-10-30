#ifndef RUDY_TENSOR_FILE_ADAPTER_H
#define RUDY_TENSOR_FILE_ADAPTER_H

#include "rudy_tensor_transfer.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RudyFileReadHandle {
    const char *path;
    uint64_t offset;
    size_t chunk_bytes;
} RudyFileReadHandle;

typedef struct RudyMemoryWriteHandle {
    uint8_t *data;
    uint64_t capacity;
} RudyMemoryWriteHandle;

/* Real file-backed prefetch: reads an exact file region into a bounded RAM
 * destination in chunks and polls cooperative cancellation between chunks.
 * Partial destination bytes are zeroed on any failure/cancellation. */
int rudy_transfer_copy_file_to_memory(void *ctx,
                                      uint64_t tensor_id,
                                      const void *source_handle,
                                      void *destination_handle,
                                      uint64_t bytes,
                                      RudyTransferCancelFn should_cancel,
                                      void *cancel_ctx);

/* Cold-page verification requires a SHA-256 registered on the residency
 * record. FNV content_hash is deliberately not accepted as a substitute. */
int rudy_transfer_verify_memory_sha256(void *ctx,
                                       uint64_t tensor_id,
                                       const void *destination_handle,
                                       uint64_t bytes,
                                       const RudyTensorRecord *expected_record);

#ifdef __cplusplus
}
#endif
#endif
