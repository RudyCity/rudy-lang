#include "rudy_llama_scheduler_bridge.h"
#include "rudy_gguf_tensor_inventory.h"
#include "rudy_tensor_residency.h"

#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

static int env_enabled(const char *value) {
    if (!value || !*value) return 0;
    return strcmp(value, "1") == 0 ||
           strcmp(value, "true") == 0 ||
           strcmp(value, "TRUE") == 0 ||
           strcmp(value, "on") == 0 ||
           strcmp(value, "ON") == 0;
}

int rudy_llama_scheduler_requested(void) {
    return env_enabled(getenv("RUDY_EDGE_LLAMA_SCHEDULER"));
}

static RudyLlamaSchedulerBridge *alloc_bridge(RudyLlamaSchedulerStatus status) {
    RudyLlamaSchedulerBridge *bridge =
        (RudyLlamaSchedulerBridge *)calloc(1, sizeof(*bridge));
    if (bridge) bridge->status = status;
    return bridge;
}

static uint64_t stable_tensor_id(const char *name,
                                 uint64_t bytes,
                                 int32_t layer) {
    uint64_t hash = rudy_tensor_hash64(name, strlen(name));
    hash ^= bytes + UINT64_C(0x9e3779b97f4a7c15) + (hash << 6) + (hash >> 2);
    hash ^= (uint64_t)(uint32_t)layer +
            UINT64_C(0x517cc1b727220a95) + (hash << 6) + (hash >> 2);
    return hash ? hash : UINT64_C(1);
}

RudyLlamaSchedulerBridge *rudy_llama_scheduler_bridge_create(
    const void *native_model,
    int enabled,
    const RudyLlamaSchedulerProvider *provider) {
    if (!enabled) return alloc_bridge(RUDY_LLAMA_SCHEDULER_DISABLED);

    if (!native_model || !provider ||
        !provider->abi_version ||
        !provider->tensor_count ||
        !provider->tensor_info) {
        return alloc_bridge(RUDY_LLAMA_SCHEDULER_ABI_UNAVAILABLE);
    }

    if (provider->abi_version() != RUDY_LLAMA_SCHEDULER_ABI_VERSION) {
        return alloc_bridge(RUDY_LLAMA_SCHEDULER_ABI_MISMATCH);
    }

    size_t count = provider->tensor_count(native_model);
    if (count == 0 || count > 1000000u ||
        count > SIZE_MAX / sizeof(RudyLlamaTensorInfo)) {
        return alloc_bridge(RUDY_LLAMA_SCHEDULER_INVENTORY_ERROR);
    }

    RudyLlamaSchedulerBridge *bridge =
        alloc_bridge(RUDY_LLAMA_SCHEDULER_INVENTORY_ERROR);
    if (!bridge) return NULL;

    bridge->tensors =
        (RudyLlamaTensorInfo *)calloc(count, sizeof(*bridge->tensors));
    if (!bridge->tensors) {
        free(bridge);
        return NULL;
    }

    for (size_t i = 0; i < count; ++i) {
        RudyLlamaTensorInfo *info = &bridge->tensors[i];
        uint64_t bytes = 0;
        int32_t layer = -1;
        int32_t device_tier = -1;
        char name[RUDY_LLAMA_TENSOR_NAME_MAX] = {0};

        int ok = provider->tensor_info(native_model,
                                       i,
                                       name,
                                       sizeof(name),
                                       &bytes,
                                       &layer,
                                       &device_tier);
        name[sizeof(name) - 1] = '\0';
        if (!ok || name[0] == '\0' || bytes == 0) {
            rudy_llama_scheduler_bridge_destroy(bridge);
            return alloc_bridge(RUDY_LLAMA_SCHEDULER_INVENTORY_ERROR);
        }

        uint64_t tensor_id = stable_tensor_id(name, bytes, layer);
        for (size_t prior = 0; prior < i; ++prior) {
            if (bridge->tensors[prior].tensor_id == tensor_id ||
                strcmp(bridge->tensors[prior].name, name) == 0) {
                rudy_llama_scheduler_bridge_destroy(bridge);
                return alloc_bridge(RUDY_LLAMA_SCHEDULER_INVENTORY_ERROR);
            }
        }

        info->tensor_id = tensor_id;
        info->bytes = bytes;
        info->file_offset = 0;
        info->quant_type = UINT32_MAX;
        info->layer = layer;
        info->device_tier = device_tier;
        info->exact_bytes = 1;
        strncpy(info->name, name, sizeof(info->name) - 1);
        info->name[sizeof(info->name) - 1] = '\0';
    }

    bridge->tensor_count = count;
    bridge->status = RUDY_LLAMA_SCHEDULER_READY;
    return bridge;
}

static void *lookup_symbol(void *handle, const char *name) {
    if (!handle || !name) return NULL;
#ifdef _WIN32
    return (void *)GetProcAddress((HMODULE)handle, name);
#else
    return dlsym(handle, name);
#endif
}

RudyLlamaSchedulerBridge *rudy_llama_scheduler_bridge_create_dynamic(
    const void *native_model,
    void *dll_handle,
    int enabled) {
    if (!enabled) return rudy_llama_scheduler_bridge_create(
        native_model, 0, NULL);

    RudyLlamaSchedulerProvider provider;
    memset(&provider, 0, sizeof(provider));
    provider.abi_version = (RudyLlamaSchedulerAbiVersionFn)
        lookup_symbol(dll_handle, "rudy_llama_scheduler_abi_version");
    provider.tensor_count = (RudyLlamaTensorCountFn)
        lookup_symbol(dll_handle, "rudy_llama_tensor_count");
    provider.tensor_info = (RudyLlamaTensorInfoFn)
        lookup_symbol(dll_handle, "rudy_llama_tensor_info");

    return rudy_llama_scheduler_bridge_create(
        native_model, 1, &provider);
}

RudyLlamaSchedulerBridge *rudy_llama_scheduler_bridge_create_gguf(
    const char *gguf_path,
    int enabled) {
    if (!enabled) return alloc_bridge(RUDY_LLAMA_SCHEDULER_DISABLED);
    if (!gguf_path || !*gguf_path) {
        return alloc_bridge(RUDY_LLAMA_SCHEDULER_INVENTORY_ERROR);
    }

    RudyGgufTensorInventory inventory;
    if (!rudy_gguf_tensor_inventory_load(gguf_path, &inventory)) {
        return alloc_bridge(RUDY_LLAMA_SCHEDULER_INVENTORY_ERROR);
    }

    RudyLlamaSchedulerBridge *bridge =
        alloc_bridge(RUDY_LLAMA_SCHEDULER_INVENTORY_ERROR);
    if (!bridge) {
        rudy_gguf_tensor_inventory_free(&inventory);
        return NULL;
    }

    bridge->tensors = (RudyLlamaTensorInfo *)calloc(
        inventory.count, sizeof(*bridge->tensors));
    if (!bridge->tensors) {
        rudy_gguf_tensor_inventory_free(&inventory);
        free(bridge);
        return NULL;
    }

    for (size_t i = 0; i < inventory.count; ++i) {
        const RudyGgufTensorEntry *entry = &inventory.entries[i];
        RudyLlamaTensorInfo *info = &bridge->tensors[i];
        uint64_t tensor_id = stable_tensor_id(
            entry->name, entry->storage_span, entry->layer);

        for (size_t prior = 0; prior < i; ++prior) {
            if (bridge->tensors[prior].tensor_id == tensor_id ||
                strcmp(bridge->tensors[prior].name, entry->name) == 0) {
                rudy_gguf_tensor_inventory_free(&inventory);
                rudy_llama_scheduler_bridge_destroy(bridge);
                return alloc_bridge(RUDY_LLAMA_SCHEDULER_INVENTORY_ERROR);
            }
        }

        info->tensor_id = tensor_id;
        info->bytes = entry->storage_span;
        info->file_offset = entry->file_offset;
        info->quant_type = entry->quant_type;
        info->layer = entry->layer;
        info->device_tier = 2;
        info->exact_bytes = 0;
        strncpy(info->name, entry->name, sizeof(info->name) - 1);
        info->name[sizeof(info->name) - 1] = '\0';
    }

    bridge->tensor_count = inventory.count;
    bridge->status = RUDY_LLAMA_SCHEDULER_INVENTORY_ONLY;
    rudy_gguf_tensor_inventory_free(&inventory);
    return bridge;
}

RudyLlamaSchedulerBridge *rudy_llama_scheduler_bridge_create_auto(
    const void *native_model,
    void *dll_handle,
    const char *gguf_path,
    int enabled) {
    if (!enabled) return alloc_bridge(RUDY_LLAMA_SCHEDULER_DISABLED);

    RudyLlamaSchedulerBridge *native =
        rudy_llama_scheduler_bridge_create_dynamic(native_model, dll_handle, 1);
    if (!native) return NULL;

    if (native->status == RUDY_LLAMA_SCHEDULER_READY) return native;

    RudyLlamaSchedulerStatus native_status = native->status;
    rudy_llama_scheduler_bridge_destroy(native);

    if (gguf_path && *gguf_path) {
        RudyLlamaSchedulerBridge *fallback =
            rudy_llama_scheduler_bridge_create_gguf(gguf_path, 1);
        if (!fallback) return NULL;
        if (fallback->status == RUDY_LLAMA_SCHEDULER_INVENTORY_ONLY) return fallback;
        rudy_llama_scheduler_bridge_destroy(fallback);
    }

    return alloc_bridge(native_status);
}

void rudy_llama_scheduler_bridge_destroy(RudyLlamaSchedulerBridge *bridge) {
    if (!bridge) return;
    free(bridge->tensors);
    bridge->tensors = NULL;
    bridge->tensor_count = 0;
    free(bridge);
}

const char *rudy_llama_scheduler_status_name(RudyLlamaSchedulerStatus status) {
    switch (status) {
        case RUDY_LLAMA_SCHEDULER_DISABLED: return "disabled";
        case RUDY_LLAMA_SCHEDULER_ABI_UNAVAILABLE: return "abi_unavailable";
        case RUDY_LLAMA_SCHEDULER_ABI_MISMATCH: return "abi_mismatch";
        case RUDY_LLAMA_SCHEDULER_READY: return "ready";
        case RUDY_LLAMA_SCHEDULER_INVENTORY_ONLY: return "inventory_only";
        case RUDY_LLAMA_SCHEDULER_INVENTORY_ERROR: return "inventory_error";
        default: return "unknown";
    }
}

const RudyLlamaTensorInfo *rudy_llama_scheduler_tensor(
    const RudyLlamaSchedulerBridge *bridge,
    size_t index) {
    if (!bridge ||
        (bridge->status != RUDY_LLAMA_SCHEDULER_READY &&
         bridge->status != RUDY_LLAMA_SCHEDULER_INVENTORY_ONLY) ||
        index >= bridge->tensor_count) {
        return NULL;
    }
    return &bridge->tensors[index];
}
