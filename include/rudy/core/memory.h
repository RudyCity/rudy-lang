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
void collectNursery(void);
void gcWriteBarrierSlow(Obj* container, Value stored);
static inline void gcWriteBarrier(Obj* container, Value stored) {
    if (container == NULL || container->generation == 0 || !IS_OBJ(stored)) return;
    gcWriteBarrierSlow(container, stored);
}
void freeObjects(void);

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
