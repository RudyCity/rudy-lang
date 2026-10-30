#ifndef RUDY_TENSOR_MMAP_ADAPTER_H
#define RUDY_TENSOR_MMAP_ADAPTER_H

#include "rudy_tensor_file_adapter.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RudyMappedFile {
    void *address;
    uint64_t size;
    void *os_file;
    void *os_mapping;
    int os_fd;
    int open;
} RudyMappedFile;

typedef struct RudyMmapReadHandle {
    RudyMappedFile *mapping;
    uint64_t offset;
    size_t chunk_bytes;
} RudyMmapReadHandle;

int rudy_mapped_file_open(RudyMappedFile *mapping, const char *path);
void rudy_mapped_file_close(RudyMappedFile *mapping);

/* Best-effort OS page-cache hint. A failed hint does not invalidate a valid
 * mapping because correctness never depends on prefetch support. */
int rudy_mapped_file_prefetch(RudyMappedFile *mapping,
                              uint64_t offset,
                              uint64_t bytes);

int rudy_transfer_copy_mmap_to_memory(void *ctx,
                                      uint64_t tensor_id,
                                      const void *source_handle,
                                      void *destination_handle,
                                      uint64_t bytes,
                                      RudyTransferCancelFn should_cancel,
                                      void *cancel_ctx);

#ifdef __cplusplus
}
#endif
#endif
