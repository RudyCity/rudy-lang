#ifndef RUDY_MEMORY_H
#define RUDY_MEMORY_H

#include "rudy/common.h"
#include "rudy/core/object.h"

#define ALLOCATE(type, count) \
    (type*)reallocate(NULL, 0, sizeof(type) * (count))

#define FREE(type, pointer) \
    reallocate(pointer, sizeof(type), 0)

#define GROW_CAPACITY(capacity) \
    ((capacity) < 8 ? 8 : (capacity) * 2)

#define GROW_ARRAY(type, pointer, oldCount, newCount) \
    (type*)reallocate(pointer, sizeof(type) * (oldCount), \
        sizeof(type) * (newCount))

#define FREE_ARRAY(type, pointer, oldCount) \
    reallocate(pointer, sizeof(type) * (oldCount), 0)

void* reallocate(void* pointer, size_t oldSize, size_t newSize);
void markObject(Obj* object);
void markValue(Value value);
void collectGarbage(void);

/* KI-25: DEBUG_STRESS_GC suppression window. initVM() suspends the forced
 * collection during the builtin-registration boot phase (unrooted C-local
 * table keys/values) and re-arms it once boot structures are rooted. */
void rudySuppressStressGc(void);
void rudyResumeStressGc(void);
void collectNursery(void);
void gcProtectTemp(Value value); /* KI-27 (T26): temporary GC-protection stack */
void gcPopTemps(int count);      /* KI-27 (T26): release n protected values */

void gcWriteBarrierSlow(Obj* container, Value stored);
static inline void gcWriteBarrier(Obj* container, Value stored) {
    if (container == NULL || container->generation == 0 || !IS_OBJ(stored)) return;
    gcWriteBarrierSlow(container, stored);
}
void freeObjects(void);

/* ---- VM external-resource registry ------------------------------------
 * Raw C allocations that must not outlive the VM lifetime (model-loader
 * mmap handles, transformer contexts with their KV caches) are invisible
 * to the GC object system: model dicts smuggle them as plain ints under
 * __rmdl_mmap__ / __rmdl_ctx__, so no marker ever walks them. The VM
 * therefore tracks every such resource here. Creators register the handle
 * plus its closer; explicit owners (torch.close_model, rmdlUnmapModel)
 * unregister when they close early; freeVM()/initVM() drain whatever is
 * still tracked when the lifetime ends or is re-initialized. */
typedef struct VmResource VmResource;
typedef void (*VmResourceCloser)(void* resource);
void* trackVmResource(void* resource, VmResourceCloser closer);
bool untrackVmResource(void* resource);
void closeVmResources(void);

// Fast object recycling freelist pool
Obj* popObjFromFreelist(ObjType type);
bool pushObjToFreelist(Obj* object);
void clearObjFreelist(void);

#ifdef DEBUG_VALIDATE_HEAP
void validateObjects(const char* label);
#else
static inline void validateObjects(const char* label) { (void)label; }
#endif

#endif // RUDY_MEMORY_H
