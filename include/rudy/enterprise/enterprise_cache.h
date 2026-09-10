#ifndef RUDY_ENTERPRISE_CACHE_H
#define RUDY_ENTERPRISE_CACHE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

void initEnterpriseCache(void);
Value cacheSet(const char* key, const char* valueJson, int ttlSec);
Value cacheGet(const char* key);
Value cacheDelete(const char* key);
Value cacheClear(void);
Value cacheStats(void);
Value cacheLockAcquire(const char* lockKey, int ttlMs);
Value cacheLockRelease(const char* lockKey, const char* lockToken);
Value cacheSingleFlight(const char* key);

#endif // RUDY_ENTERPRISE_CACHE_H
