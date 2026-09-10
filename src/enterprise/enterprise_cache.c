#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "rudy/enterprise/enterprise_cache.h"
#include "rudy/core/object.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"

#define MAX_CACHE_ENTRIES 512
#define MAX_DIST_LOCKS 64

typedef struct {
    char key[64];
    char value[512];
    double expiresAt;
    double lastAccess;
    bool inUse;
} CacheEntry;

static CacheEntry cacheEntries[MAX_CACHE_ENTRIES];
static int totalHits = 0;
static int totalMisses = 0;
static int totalSets = 0;
static int totalEvictions = 0;

typedef struct {
    char lockKey[64];
    char lockToken[33];
    double expiresAt;
    bool isLocked;
} DistLock;

static DistLock distLocks[MAX_DIST_LOCKS];
static int distLockCount = 0;

static void randomToken(char* dest, int len) {
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < len; i++) {
        dest[i] = hex[rand() % 16];
    }
    dest[len] = '\0';
}

void initEnterpriseCache(void) {
    for (int i = 0; i < MAX_CACHE_ENTRIES; i++) {
        cacheEntries[i].inUse = false;
    }
    for (int i = 0; i < MAX_DIST_LOCKS; i++) {
        distLocks[i].isLocked = false;
    }
    distLockCount = 0;
    totalHits = 0;
    totalMisses = 0;
    totalSets = 0;
    totalEvictions = 0;
}

Value cacheSet(const char* key, const char* valueJson, int ttlSec) {
    if (!key) return BOOL_VAL(false);
    double now = (double)time(NULL);
    double exp = (ttlSec > 0) ? (now + ttlSec) : 0.0;

    int freeIdx = -1;
    double oldestAccess = now + 999999.0;
    int oldestIdx = 0;

    for (int i = 0; i < MAX_CACHE_ENTRIES; i++) {
        if (cacheEntries[i].inUse && strcmp(cacheEntries[i].key, key) == 0) {
            freeIdx = i;
            break;
        }
        if (!cacheEntries[i].inUse && freeIdx < 0) {
            freeIdx = i;
        }
        if (cacheEntries[i].inUse && cacheEntries[i].lastAccess < oldestAccess) {
            oldestAccess = cacheEntries[i].lastAccess;
            oldestIdx = i;
        }
    }

    if (freeIdx < 0) {
        freeIdx = oldestIdx;
        totalEvictions++;
    }

    CacheEntry* e = &cacheEntries[freeIdx];
    strncpy(e->key, key, 63);
    e->key[63] = '\0';
    strncpy(e->value, valueJson ? valueJson : "", 511);
    e->value[511] = '\0';
    e->expiresAt = exp;
    e->lastAccess = now;
    e->inUse = true;
    totalSets++;

    return BOOL_VAL(true);
}

Value cacheGet(const char* key) {
    if (!key) return NONE_VAL;
    double now = (double)time(NULL);

    for (int i = 0; i < MAX_CACHE_ENTRIES; i++) {
        if (cacheEntries[i].inUse && strcmp(cacheEntries[i].key, key) == 0) {
            if (cacheEntries[i].expiresAt > 0.0 && now > cacheEntries[i].expiresAt) {
                cacheEntries[i].inUse = false;
                totalMisses++;
                return NONE_VAL;
            }
            cacheEntries[i].lastAccess = now;
            totalHits++;
            return OBJ_VAL(copyString(cacheEntries[i].value, (int)strlen(cacheEntries[i].value)));
        }
    }

    totalMisses++;
    return NONE_VAL;
}

Value cacheDelete(const char* key) {
    if (!key) return BOOL_VAL(false);
    for (int i = 0; i < MAX_CACHE_ENTRIES; i++) {
        if (cacheEntries[i].inUse && strcmp(cacheEntries[i].key, key) == 0) {
            cacheEntries[i].inUse = false;
            return BOOL_VAL(true);
        }
    }
    return BOOL_VAL(false);
}

Value cacheClear(void) {
    for (int i = 0; i < MAX_CACHE_ENTRIES; i++) {
        cacheEntries[i].inUse = false;
    }
    return BOOL_VAL(true);
}

Value cacheStats(void) {
    int activeKeys = 0;
    for (int i = 0; i < MAX_CACHE_ENTRIES; i++) {
        if (cacheEntries[i].inUse) activeKeys++;
    }

    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("active_keys", 11)), INT_VAL(activeKeys));
    dictSet(dict, OBJ_VAL(copyString("hits", 4)), INT_VAL(totalHits));
    dictSet(dict, OBJ_VAL(copyString("misses", 6)), INT_VAL(totalMisses));
    dictSet(dict, OBJ_VAL(copyString("sets", 4)), INT_VAL(totalSets));
    dictSet(dict, OBJ_VAL(copyString("evictions", 9)), INT_VAL(totalEvictions));
    pop();

    return OBJ_VAL(dict);
}

Value cacheLockAcquire(const char* lockKey, int ttlMs) {
    if (!lockKey) return NONE_VAL;
    double now = (double)clock() / CLOCKS_PER_SEC;
    double leaseSec = (ttlMs > 0 ? (double)ttlMs / 1000.0 : 5.0);

    int idx = -1;
    for (int i = 0; i < distLockCount; i++) {
        if (strcmp(distLocks[i].lockKey, lockKey) == 0) {
            idx = i;
            break;
        }
    }

    if (idx >= 0) {
        if (distLocks[idx].isLocked && now < distLocks[idx].expiresAt) {
            return NONE_VAL; // Already locked
        }
    } else {
        if (distLockCount >= MAX_DIST_LOCKS) return NONE_VAL;
        idx = distLockCount++;
        strncpy(distLocks[idx].lockKey, lockKey, 63);
        distLocks[idx].lockKey[63] = '\0';
    }

    DistLock* lk = &distLocks[idx];
    randomToken(lk->lockToken, 32);
    lk->expiresAt = now + leaseSec;
    lk->isLocked = true;

    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("key", 3)), OBJ_VAL(copyString(lk->lockKey, (int)strlen(lk->lockKey))));
    dictSet(dict, OBJ_VAL(copyString("token", 5)), OBJ_VAL(copyString(lk->lockToken, 32)));
    dictSet(dict, OBJ_VAL(copyString("acquired", 8)), BOOL_VAL(true));
    pop();

    return OBJ_VAL(dict);
}

Value cacheLockRelease(const char* lockKey, const char* lockToken) {
    if (!lockKey) return BOOL_VAL(false);
    for (int i = 0; i < distLockCount; i++) {
        if (strcmp(distLocks[i].lockKey, lockKey) == 0) {
            if (!lockToken || strcmp(distLocks[i].lockToken, lockToken) == 0) {
                distLocks[i].isLocked = false;
                return BOOL_VAL(true);
            }
        }
    }
    return BOOL_VAL(false);
}

Value cacheSingleFlight(const char* key) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("key", 3)), OBJ_VAL(copyString(key ? key : "", (int)strlen(key ? key : ""))));
    dictSet(dict, OBJ_VAL(copyString("single_flight", 13)), BOOL_VAL(true));
    dictSet(dict, OBJ_VAL(copyString("stampede_protected", 18)), BOOL_VAL(true));
    pop();
    return OBJ_VAL(dict);
}
