#ifndef RUDY_LLAMA_SCHEDULER_BRIDGE_H
#define RUDY_LLAMA_SCHEDULER_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RUDY_LLAMA_SCHEDULER_ABI_VERSION 1
#define RUDY_LLAMA_TENSOR_NAME_MAX 192

typedef enum RudyLlamaSchedulerStatus {
    RUDY_LLAMA_SCHEDULER_DISABLED = 0,
    RUDY_LLAMA_SCHEDULER_ABI_UNAVAILABLE,
    RUDY_LLAMA_SCHEDULER_ABI_MISMATCH,
    RUDY_LLAMA_SCHEDULER_READY,
    RUDY_LLAMA_SCHEDULER_INVENTORY_ONLY,
    RUDY_LLAMA_SCHEDULER_INVENTORY_ERROR
} RudyLlamaSchedulerStatus;

typedef struct RudyLlamaTensorInfo {
    uint64_t tensor_id;
    uint64_t bytes;
    uint64_t file_offset;
    uint32_t quant_type;
    int32_t layer;
    int32_t device_tier;
    int exact_bytes;
    char name[RUDY_LLAMA_TENSOR_NAME_MAX];
} RudyLlamaTensorInfo;

typedef int32_t (*RudyLlamaSchedulerAbiVersionFn)(void);
typedef size_t (*RudyLlamaTensorCountFn)(const void *model);
typedef int32_t (*RudyLlamaTensorInfoFn)(const void *model,
                                        size_t index,
                                        char *name,
                                        size_t name_capacity,
                                        uint64_t *bytes,
                                        int32_t *layer,
                                        int32_t *device_tier);

typedef struct RudyLlamaSchedulerProvider {
    RudyLlamaSchedulerAbiVersionFn abi_version;
    RudyLlamaTensorCountFn tensor_count;
    RudyLlamaTensorInfoFn tensor_info;
} RudyLlamaSchedulerProvider;

typedef struct RudyLlamaSchedulerBridge {
    RudyLlamaSchedulerStatus status;
    size_t tensor_count;
    RudyLlamaTensorInfo *tensors;
} RudyLlamaSchedulerBridge;

int rudy_llama_scheduler_requested(void);

RudyLlamaSchedulerBridge *rudy_llama_scheduler_bridge_create(
    const void *native_model,
    int enabled,
    const RudyLlamaSchedulerProvider *provider);

RudyLlamaSchedulerBridge *rudy_llama_scheduler_bridge_create_dynamic(
    const void *native_model,
    void *dll_handle,
    int enabled);

RudyLlamaSchedulerBridge *rudy_llama_scheduler_bridge_create_gguf(
    const char *gguf_path,
    int enabled);

/* Automatic fail-closed selection:
 * 1. try the native scheduler extension ABI;
 * 2. if it is unavailable/mismatched/inventory-invalid, fall back to a
 *    validated GGUF inventory-only bridge when gguf_path is available;
 * 3. never report READY for a GGUF fallback because native movement hooks are
 *    still absent. */
RudyLlamaSchedulerBridge *rudy_llama_scheduler_bridge_create_auto(
    const void *native_model,
    void *dll_handle,
    const char *gguf_path,
    int enabled);

void rudy_llama_scheduler_bridge_destroy(RudyLlamaSchedulerBridge *bridge);

const char *rudy_llama_scheduler_status_name(RudyLlamaSchedulerStatus status);

const RudyLlamaTensorInfo *rudy_llama_scheduler_tensor(
    const RudyLlamaSchedulerBridge *bridge,
    size_t index);

#ifdef __cplusplus
}
#endif
#endif
