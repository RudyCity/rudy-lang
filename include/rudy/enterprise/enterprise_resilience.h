#ifndef RUDY_ENTERPRISE_RESILIENCE_H
#define RUDY_ENTERPRISE_RESILIENCE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

typedef enum {
    CIRCUIT_CLOSED,
    CIRCUIT_OPEN,
    CIRCUIT_HALF_OPEN
} CircuitState;

void initEnterpriseResilience(void);
Value circuitBreakerCreate(const char* name, double failureThreshold, int recoveryTimeSec, int minRequests);
Value circuitBreakerRecordSuccess(const char* name);
Value circuitBreakerRecordFailure(const char* name);
Value circuitBreakerState(const char* name);
Value rateLimiterCreate(const char* name, double ratePerSec, double burstSize);
Value rateLimiterAcquire(const char* name, double tokens);
Value retryExecute(int maxRetries, int baseDelayMs, int maxDelayMs, bool jitter);

#endif // RUDY_ENTERPRISE_RESILIENCE_H
