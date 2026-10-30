#ifndef RUDY_GGUF_TENSOR_INVENTORY_H
#define RUDY_GGUF_TENSOR_INVENTORY_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RUDY_GGUF_TENSOR_NAME_MAX 192

typedef struct RudyGgufTensorEntry {
    char name[RUDY_GGUF_TENSOR_NAME_MAX];
    uint64_t file_offset;
    uint64_t storage_span;
    uint64_t elements;
    uint32_t quant_type;
    int32_t layer;
} RudyGgufTensorEntry;

typedef struct RudyGgufTensorInventory {
    RudyGgufTensorEntry *entries;
    size_t count;
    uint64_t data_offset;
    uint64_t file_size;
    uint32_t alignment;
} RudyGgufTensorInventory;

int rudy_gguf_tensor_inventory_load(const char *path,
                                    RudyGgufTensorInventory *inventory);
void rudy_gguf_tensor_inventory_free(RudyGgufTensorInventory *inventory);

#ifdef __cplusplus
}
#endif
#endif
