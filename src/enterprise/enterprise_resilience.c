#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include "rudy/enterprise/enterprise_resilience.h"
#include "rudy/core/object.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"

#define MAX_CIRCUIT_BREAKERS 32
#define MAX_RATE_LIMITERS 32

typedef struct {
    char name[64];
    CircuitState state;
    double failureThreshold;
    int recoveryTimeSec;
    int minRequests;
    int successCount;
    int failureCount;
    double lastStateChange;
} CircuitBreaker;

static CircuitBreaker breakers[MAX_CIRCUIT_BREAKERS];
static int breakerCount = 0;

typedef struct {
    char name[64];
    double ratePerSec;
    double burstSize;
    double tokens;
    double lastRefillTime;
} RateLimiter;

static RateLimiter limiters[MAX_RATE_LIMITERS];
static int limiterCount = 0;

static int getBreakerIndex(const char* name) {
    if (!name) return -1;
    for (int i = 0; i < breakerCount; i++) {
        if (strcmp(breakers[i].name, name) == 0) return i;
    }
    return -1;
}

static int getLimiterIndex(const char* name) {
    if (!name) return -1;
    for (int i = 0; i < limiterCount; i++) {
        if (strcmp(limiters[i].name, name) == 0) return i;
    }
    return -1;
}

void initEnterpriseResilience(void) {
    breakerCount = 0;
    limiterCount = 0;
}

Value circuitBreakerCreate(const char* name, double failureThreshold, int recoveryTimeSec, int minRequests) {
    if (!name) return BOOL_VAL(false);
    int idx = getBreakerIndex(name);
    if (idx < 0) {
        if (breakerCount >= MAX_CIRCUIT_BREAKERS) return BOOL_VAL(false);
        idx = breakerCount++;
        strncpy(breakers[idx].name, name, 63);
        breakers[idx].name[63] = '\0';
    }

    breakers[idx].state = CIRCUIT_CLOSED;
    breakers[idx].failureThreshold = (failureThreshold > 0.0 && failureThreshold <= 1.0) ? failureThreshold : 0.5;
    breakers[idx].recoveryTimeSec = (recoveryTimeSec > 0) ? recoveryTimeSec : 10;
    breakers[idx].minRequests = (minRequests > 0) ? minRequests : 5;
    breakers[idx].successCount = 0;
    breakers[idx].failureCount = 0;
    breakers[idx].lastStateChange = (double)time(NULL);

    return BOOL_VAL(true);
}

Value circuitBreakerRecordSuccess(const char* name) {
    int idx = getBreakerIndex(name);
    if (idx < 0) {
        circuitBreakerCreate(name, 0.5, 10, 5);
        idx = getBreakerIndex(name);
    }
    if (idx < 0) return BOOL_VAL(false);

    CircuitBreaker* cb = &breakers[idx];
    cb->successCount++;
    if (cb->state == CIRCUIT_HALF_OPEN) {
        cb->state = CIRCUIT_CLOSED;
        cb->failureCount = 0;
        cb->successCount = 0;
        cb->lastStateChange = (double)time(NULL);
    }
    return BOOL_VAL(true);
}

Value circuitBreakerRecordFailure(const char* name) {
    int idx = getBreakerIndex(name);
    if (idx < 0) {
        circuitBreakerCreate(name, 0.5, 10, 5);
        idx = getBreakerIndex(name);
    }
    if (idx < 0) return BOOL_VAL(false);

    CircuitBreaker* cb = &breakers[idx];
    cb->failureCount++;

    if (cb->state == CIRCUIT_HALF_OPEN) {
        cb->state = CIRCUIT_OPEN;
        cb->lastStateChange = (double)time(NULL);
    } else if (cb->state == CIRCUIT_CLOSED) {
        int total = cb->successCount + cb->failureCount;
        if (total >= cb->minRequests) {
            double rate = (double)cb->failureCount / (double)total;
            if (rate >= cb->failureThreshold) {
                cb->state = CIRCUIT_OPEN;
                cb->lastStateChange = (double)time(NULL);
            }
        }
    }
    return BOOL_VAL(true);
}

Value circuitBreakerState(const char* name) {
    int idx = getBreakerIndex(name);
    if (idx < 0) {
        circuitBreakerCreate(name, 0.5, 10, 5);
        idx = getBreakerIndex(name);
    }

    CircuitBreaker* cb = &breakers[idx];
    double now = (double)time(NULL);
    if (cb->state == CIRCUIT_OPEN && (now - cb->lastStateChange) >= cb->recoveryTimeSec) {
        cb->state = CIRCUIT_HALF_OPEN;
        cb->lastStateChange = now;
    }

    const char* stateStr = (cb->state == CIRCUIT_CLOSED) ? "CLOSED" :
                           (cb->state == CIRCUIT_OPEN)   ? "OPEN" : "HALF_OPEN";

    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString(cb->name, (int)strlen(cb->name))));
    dictSet(dict, OBJ_VAL(copyString("state", 5)), OBJ_VAL(copyString(stateStr, (int)strlen(stateStr))));
    dictSet(dict, OBJ_VAL(copyString("success_count", 13)), INT_VAL(cb->successCount));
    dictSet(dict, OBJ_VAL(copyString("failure_count", 13)), INT_VAL(cb->failureCount));
    dictSet(dict, OBJ_VAL(copyString("is_available", 12)), BOOL_VAL(cb->state != CIRCUIT_OPEN));
    pop();

    return OBJ_VAL(dict);
}

Value rateLimiterCreate(const char* name, double ratePerSec, double burstSize) {
    if (!name) return BOOL_VAL(false);
    int idx = getLimiterIndex(name);
    if (idx < 0) {
        if (limiterCount >= MAX_RATE_LIMITERS) return BOOL_VAL(false);
        idx = limiterCount++;
        strncpy(limiters[idx].name, name, 63);
        limiters[idx].name[63] = '\0';
    }

    limiters[idx].ratePerSec = (ratePerSec > 0.0) ? ratePerSec : 100.0;
    limiters[idx].burstSize = (burstSize > 0.0) ? burstSize : 20.0;
    limiters[idx].tokens = limiters[idx].burstSize;
    limiters[idx].lastRefillTime = (double)clock() / CLOCKS_PER_SEC;

    return BOOL_VAL(true);
}

Value rateLimiterAcquire(const char* name, double tokens) {
    int idx = getLimiterIndex(name);
    if (idx < 0) {
        rateLimiterCreate(name, 100.0, 20.0);
        idx = getLimiterIndex(name);
    }
    if (idx < 0) return BOOL_VAL(false);

    RateLimiter* rl = &limiters[idx];
    double now = (double)clock() / CLOCKS_PER_SEC;
    double delta = now - rl->lastRefillTime;
    rl->lastRefillTime = now;

    rl->tokens += delta * rl->ratePerSec;
    if (rl->tokens > rl->burstSize) {
        rl->tokens = rl->burstSize;
    }

    double req = (tokens > 0.0) ? tokens : 1.0;
    if (rl->tokens >= req) {
        rl->tokens -= req;
        return BOOL_VAL(true);
    }
    return BOOL_VAL(false);
}

Value retryExecute(int maxRetries, int baseDelayMs, int maxDelayMs, bool jitter) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("max_retries", 11)), INT_VAL(maxRetries > 0 ? maxRetries : 3));
    dictSet(dict, OBJ_VAL(copyString("base_delay_ms", 13)), INT_VAL(baseDelayMs > 0 ? baseDelayMs : 100));
    dictSet(dict, OBJ_VAL(copyString("max_delay_ms", 12)), INT_VAL(maxDelayMs > 0 ? maxDelayMs : 2000));
    dictSet(dict, OBJ_VAL(copyString("jitter_enabled", 14)), BOOL_VAL(jitter));
    dictSet(dict, OBJ_VAL(copyString("strategy", 8)), OBJ_VAL(copyString("exponential_backoff", 19)));
    pop();
    return OBJ_VAL(dict);
}
