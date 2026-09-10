#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "rudy/stdlib/builtin.h"
#include "rudy/stdlib/builtin_internal.h"
#include "rudy/enterprise/enterprise_telemetry.h"
#include "rudy/enterprise/enterprise_security.h"
#include "rudy/enterprise/enterprise_queue.h"
#include "rudy/enterprise/enterprise_resilience.h"
#include "rudy/enterprise/enterprise_cache.h"
#include "rudy/core/object.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"

// Helper macro
#define REG_NAT(mod, name, fn, arity) \
    defineNativeInTable(&(mod)->globals, name, fn, arity)

// -------------------------------------------------------------
// 1. Telemetry / OTel / Prometheus Native Callbacks
// -------------------------------------------------------------
static Value telemetryStartSpanNative(int argCount, Value* args) {
    const char* name = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "span";
    const char* parentId = (argCount >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "";
    return createSpanValue(name, parentId);
}

static Value telemetryEndSpanNative(int argCount, Value* args) {
    const char* spanId = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "";
    return endSpanValue(spanId);
}

static Value telemetryTraceparentNative(int argCount, Value* args) {
    const char* tId = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "00";
    const char* sId = (argCount >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "00";
    return generateW3CTraceparent(tId, sId);
}

static Value telemetryParseTraceparentNative(int argCount, Value* args) {
    const char* header = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "";
    return parseW3CTraceparent(header);
}

static Value telemetryCounterNative(int argCount, Value* args) {
    const char* name = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "counter";
    double val = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 1.0;
    const char* labels = (argCount >= 3 && IS_STRING(args[2])) ? AS_CSTRING(args[2]) : "";
    const char* help = (argCount >= 4 && IS_STRING(args[3])) ? AS_CSTRING(args[3]) : "";
    return recordPrometheusMetric(name, val, PROM_COUNTER, labels, help);
}

static Value telemetryGaugeNative(int argCount, Value* args) {
    const char* name = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "gauge";
    double val = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.0;
    const char* labels = (argCount >= 3 && IS_STRING(args[2])) ? AS_CSTRING(args[2]) : "";
    const char* help = (argCount >= 4 && IS_STRING(args[3])) ? AS_CSTRING(args[3]) : "";
    return recordPrometheusMetric(name, val, PROM_GAUGE, labels, help);
}

static Value telemetryHistogramNative(int argCount, Value* args) {
    const char* name = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "histogram";
    double val = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.0;
    const char* labels = (argCount >= 3 && IS_STRING(args[2])) ? AS_CSTRING(args[2]) : "";
    const char* help = (argCount >= 4 && IS_STRING(args[3])) ? AS_CSTRING(args[3]) : "";
    return recordPrometheusMetric(name, val, PROM_HISTOGRAM, labels, help);
}

static Value telemetryExportMetricsNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return exportPrometheusText();
}

static Value telemetryHealthCheckNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return getHealthStatus();
}

// -------------------------------------------------------------
// 2. Security / Auth / Audit Native Callbacks
// -------------------------------------------------------------
static Value authJwtEncodeNative(int argCount, Value* args) {
    Value payload = (argCount >= 1) ? args[0] : NONE_VAL;
    const char* secret = (argCount >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "secret";
    int expSec = (argCount >= 3 && IS_INT(args[2])) ? (int)AS_INT(args[2]) : 3600;
    return jwtEncode(payload, secret, expSec);
}

static Value authJwtDecodeNative(int argCount, Value* args) {
    const char* token = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "";
    const char* secret = (argCount >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "secret";
    return jwtDecode(token, secret);
}

static Value authRbacDefineNative(int argCount, Value* args) {
    const char* role = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "user";
    Value perms = (argCount >= 2) ? args[1] : NONE_VAL;
    return rbacDefineRole(role, perms);
}

static Value authRbacCheckNative(int argCount, Value* args) {
    Value roles = (argCount >= 1) ? args[0] : NONE_VAL;
    const char* perm = (argCount >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "";
    return rbacCheckPermission(roles, perm);
}

static Value auditLogNative(int argCount, Value* args) {
    const char* event = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "EVENT";
    const char* userId = (argCount >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "user";
    const char* action = (argCount >= 3 && IS_STRING(args[2])) ? AS_CSTRING(args[2]) : "read";
    const char* res = (argCount >= 4 && IS_STRING(args[3])) ? AS_CSTRING(args[3]) : "system";
    const char* meta = (argCount >= 5 && IS_STRING(args[4])) ? AS_CSTRING(args[4]) : "{}";
    return auditLogEvent(event, userId, action, res, meta);
}

static Value auditVerifyChainNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return auditVerifyChain();
}

static Value securityMaskNative(int argCount, Value* args) {
    const char* str = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "";
    return maskSensitiveData(str);
}

// -------------------------------------------------------------
// 3. Queue / Messaging Native Callbacks
// -------------------------------------------------------------
static Value queueCreateNative(int argCount, Value* args) {
    const char* name = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "default";
    int maxSize = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 500;
    int maxRetries = (argCount >= 3 && IS_INT(args[2])) ? (int)AS_INT(args[2]) : 3;
    const char* dlq = (argCount >= 4 && IS_STRING(args[3])) ? AS_CSTRING(args[3]) : NULL;
    return queueCreate(name, maxSize, maxRetries, dlq);
}

static Value queuePushNative(int argCount, Value* args) {
    const char* name = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "default";
    const char* payload = (argCount >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "";
    const char* headers = (argCount >= 3 && IS_STRING(args[2])) ? AS_CSTRING(args[2]) : "{}";
    return queuePush(name, payload, headers);
}

static Value queuePopNative(int argCount, Value* args) {
    const char* name = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "default";
    return queuePop(name);
}

static Value queueAckNative(int argCount, Value* args) {
    const char* name = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "default";
    int msgId = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 0;
    return queueAck(name, msgId);
}

static Value queueNackNative(int argCount, Value* args) {
    const char* name = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "default";
    int msgId = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 0;
    bool requeue = (argCount >= 3 && IS_BOOL(args[2])) ? AS_BOOL(args[2]) : true;
    return queueNack(name, msgId, requeue);
}

static Value queueStatsNative(int argCount, Value* args) {
    const char* name = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "default";
    return queueStats(name);
}

static Value topicPublishNative(int argCount, Value* args) {
    const char* topic = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "events";
    const char* payload = (argCount >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "";
    const char* headers = (argCount >= 3 && IS_STRING(args[2])) ? AS_CSTRING(args[2]) : "{}";
    return topicPublish(topic, payload, headers);
}

static Value topicSubscribeNative(int argCount, Value* args) {
    const char* topic = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "events";
    const char* group = (argCount >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "worker_group";
    return topicSubscribe(topic, group);
}

// -------------------------------------------------------------
// 4. Resilience / Breaker Native Callbacks
// -------------------------------------------------------------
static Value breakerCreateNative(int argCount, Value* args) {
    const char* name = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "default";
    double threshold = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.5;
    int recoverySec = (argCount >= 3 && IS_INT(args[2])) ? (int)AS_INT(args[2]) : 10;
    int minReqs = (argCount >= 4 && IS_INT(args[3])) ? (int)AS_INT(args[3]) : 5;
    return circuitBreakerCreate(name, threshold, recoverySec, minReqs);
}

static Value breakerSuccessNative(int argCount, Value* args) {
    const char* name = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "default";
    return circuitBreakerRecordSuccess(name);
}

static Value breakerFailureNative(int argCount, Value* args) {
    const char* name = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "default";
    return circuitBreakerRecordFailure(name);
}

static Value breakerStateNative(int argCount, Value* args) {
    const char* name = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "default";
    return circuitBreakerState(name);
}

static Value rateLimiterCreateNative(int argCount, Value* args) {
    const char* name = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "default";
    double rate = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 100.0;
    double burst = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 20.0;
    return rateLimiterCreate(name, rate, burst);
}

static Value rateLimiterAcquireNative(int argCount, Value* args) {
    const char* name = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "default";
    double tokens = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 1.0;
    return rateLimiterAcquire(name, tokens);
}

static Value retryExecuteNative(int argCount, Value* args) {
    int maxR = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 3;
    int baseD = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 100;
    int maxD = (argCount >= 3 && IS_INT(args[2])) ? (int)AS_INT(args[2]) : 2000;
    bool jit = (argCount >= 4 && IS_BOOL(args[3])) ? AS_BOOL(args[3]) : true;
    return retryExecute(maxR, baseD, maxD, jit);
}

// -------------------------------------------------------------
// 5. Cache Native Callbacks
// -------------------------------------------------------------
static Value cacheSetNative(int argCount, Value* args) {
    const char* key = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "";
    const char* val = (argCount >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "";
    int ttl = (argCount >= 3 && IS_INT(args[2])) ? (int)AS_INT(args[2]) : 0;
    return cacheSet(key, val, ttl);
}

static Value cacheGetNative(int argCount, Value* args) {
    const char* key = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "";
    return cacheGet(key);
}

static Value cacheDeleteNative(int argCount, Value* args) {
    const char* key = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "";
    return cacheDelete(key);
}

static Value cacheClearNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return cacheClear();
}

static Value cacheStatsNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return cacheStats();
}

static Value cacheLockAcquireNative(int argCount, Value* args) {
    const char* key = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "lock";
    int ttlMs = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 5000;
    return cacheLockAcquire(key, ttlMs);
}

static Value cacheLockReleaseNative(int argCount, Value* args) {
    const char* key = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "lock";
    const char* tok = (argCount >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "";
    return cacheLockRelease(key, tok);
}

static Value cacheSingleFlightNative(int argCount, Value* args) {
    const char* key = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "flight";
    return cacheSingleFlight(key);
}

// -------------------------------------------------------------
// Enterprise Module Registrar
// -------------------------------------------------------------
void registerBuiltinEnterprise(void) {
    initEnterpriseTelemetry();
    initEnterpriseSecurity();
    initEnterpriseQueue();
    initEnterpriseResilience();
    initEnterpriseCache();

    // 1. telemetry / otel / prometheus
    ObjModule* telemMod = getOrCreateModule("telemetry");
    REG_NAT(telemMod, "start_span", telemetryStartSpanNative, -1);
    REG_NAT(telemMod, "end_span", telemetryEndSpanNative, 1);
    REG_NAT(telemMod, "traceparent", telemetryTraceparentNative, 2);
    REG_NAT(telemMod, "parse_traceparent", telemetryParseTraceparentNative, 1);
    REG_NAT(telemMod, "counter", telemetryCounterNative, -1);
    REG_NAT(telemMod, "gauge", telemetryGaugeNative, -1);
    REG_NAT(telemMod, "histogram", telemetryHistogramNative, -1);
    REG_NAT(telemMod, "export_metrics", telemetryExportMetricsNative, 0);
    REG_NAT(telemMod, "health_check", telemetryHealthCheckNative, 0);
    REG_NAT(telemMod, "livez", telemetryHealthCheckNative, 0);
    REG_NAT(telemMod, "readyz", telemetryHealthCheckNative, 0);

    ObjModule* otelMod = getOrCreateModule("otel");
    REG_NAT(otelMod, "start_span", telemetryStartSpanNative, -1);
    REG_NAT(otelMod, "end_span", telemetryEndSpanNative, 1);
    REG_NAT(otelMod, "traceparent", telemetryTraceparentNative, 2);
    REG_NAT(otelMod, "parse_traceparent", telemetryParseTraceparentNative, 1);

    ObjModule* promMod = getOrCreateModule("prometheus");
    REG_NAT(promMod, "counter", telemetryCounterNative, -1);
    REG_NAT(promMod, "gauge", telemetryGaugeNative, -1);
    REG_NAT(promMod, "histogram", telemetryHistogramNative, -1);
    REG_NAT(promMod, "export_metrics", telemetryExportMetricsNative, 0);

    // 2. auth / security / audit
    ObjModule* authMod = getOrCreateModule("auth");
    REG_NAT(authMod, "jwt_encode", authJwtEncodeNative, -1);
    REG_NAT(authMod, "jwt_decode", authJwtDecodeNative, -1);
    REG_NAT(authMod, "rbac_define", authRbacDefineNative, 2);
    REG_NAT(authMod, "rbac_check", authRbacCheckNative, 2);

    ObjModule* secMod = getOrCreateModule("security");
    REG_NAT(secMod, "jwt_encode", authJwtEncodeNative, -1);
    REG_NAT(secMod, "jwt_decode", authJwtDecodeNative, -1);
    REG_NAT(secMod, "mask", securityMaskNative, 1);

    ObjModule* auditMod = getOrCreateModule("audit");
    REG_NAT(auditMod, "log", auditLogNative, -1);
    REG_NAT(auditMod, "verify_chain", auditVerifyChainNative, 0);

    // 3. queue / messaging
    ObjModule* qMod = getOrCreateModule("queue");
    REG_NAT(qMod, "create", queueCreateNative, -1);
    REG_NAT(qMod, "push", queuePushNative, -1);
    REG_NAT(qMod, "pop", queuePopNative, 1);
    REG_NAT(qMod, "ack", queueAckNative, 2);
    REG_NAT(qMod, "nack", queueNackNative, -1);
    REG_NAT(qMod, "stats", queueStatsNative, 1);
    REG_NAT(qMod, "publish", topicPublishNative, -1);
    REG_NAT(qMod, "subscribe", topicSubscribeNative, 2);

    ObjModule* msgMod = getOrCreateModule("messaging");
    REG_NAT(msgMod, "publish", topicPublishNative, -1);
    REG_NAT(msgMod, "subscribe", topicSubscribeNative, 2);

    // 4. resilience / breaker
    ObjModule* resMod = getOrCreateModule("resilience");
    REG_NAT(resMod, "circuit_breaker", breakerCreateNative, -1);
    REG_NAT(resMod, "breaker_success", breakerSuccessNative, 1);
    REG_NAT(resMod, "breaker_failure", breakerFailureNative, 1);
    REG_NAT(resMod, "breaker_state", breakerStateNative, 1);
    REG_NAT(resMod, "rate_limiter", rateLimiterCreateNative, -1);
    REG_NAT(resMod, "acquire", rateLimiterAcquireNative, -1);
    REG_NAT(resMod, "retry", retryExecuteNative, -1);

    ObjModule* brkMod = getOrCreateModule("breaker");
    REG_NAT(brkMod, "create", breakerCreateNative, -1);
    REG_NAT(brkMod, "success", breakerSuccessNative, 1);
    REG_NAT(brkMod, "failure", breakerFailureNative, 1);
    REG_NAT(brkMod, "state", breakerStateNative, 1);

    // 5. cache
    ObjModule* cMod = getOrCreateModule("cache");
    REG_NAT(cMod, "set", cacheSetNative, -1);
    REG_NAT(cMod, "get", cacheGetNative, 1);
    REG_NAT(cMod, "delete", cacheDeleteNative, 1);
    REG_NAT(cMod, "clear", cacheClearNative, 0);
    REG_NAT(cMod, "stats", cacheStatsNative, 0);
    REG_NAT(cMod, "lock", cacheLockAcquireNative, -1);
    REG_NAT(cMod, "unlock", cacheLockReleaseNative, -1);
    REG_NAT(cMod, "single_flight", cacheSingleFlightNative, 1);
}
