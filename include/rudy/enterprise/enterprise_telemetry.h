#ifndef RUDY_ENTERPRISE_TELEMETRY_H
#define RUDY_ENTERPRISE_TELEMETRY_H

#include "rudy/common.h"
#include "rudy/core/value.h"

// OpenTelemetry Span Context
typedef struct {
    char traceId[33];      // 128-bit hex string
    char spanId[17];       // 64-bit hex string
    char parentSpanId[17]; // 64-bit hex string (empty if root)
    char name[64];
    double startTime;
    double endTime;
    bool isEnded;
    char traceparent[64];  // W3C traceparent header
} OTelSpan;

// Prometheus Metric Entry
typedef enum {
    PROM_COUNTER,
    PROM_GAUGE,
    PROM_HISTOGRAM
} PromMetricType;

typedef struct {
    char name[64];
    char help[128];
    PromMetricType type;
    double value;
    char labels[128];
} PromMetric;

void initEnterpriseTelemetry(void);
Value createSpanValue(const char* name, const char* parentSpanId);
Value endSpanValue(const char* spanId);
Value generateW3CTraceparent(const char* traceId, const char* spanId);
Value parseW3CTraceparent(const char* header);
Value recordPrometheusMetric(const char* name, double value, PromMetricType type, const char* labels, const char* help);
Value exportPrometheusText(void);
Value getHealthStatus(void);

#endif // RUDY_ENTERPRISE_TELEMETRY_H
