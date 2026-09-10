#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "rudy/enterprise/enterprise_telemetry.h"
#include "rudy/core/object.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"

#define MAX_SPANS 256
#define MAX_PROM_METRICS 256

static OTelSpan activeSpans[MAX_SPANS];
static int spanCount = 0;

static PromMetric promMetrics[MAX_PROM_METRICS];
static int promCount = 0;

static void randomHex(char* dest, int hexDigits) {
    static const char hexChars[] = "0123456789abcdef";
    for (int i = 0; i < hexDigits; i++) {
        dest[i] = hexChars[rand() % 16];
    }
    dest[hexDigits] = '\0';
}

void initEnterpriseTelemetry(void) {
    spanCount = 0;
    promCount = 0;
    srand((unsigned int)time(NULL));
}

Value generateW3CTraceparent(const char* traceId, const char* spanId) {
    char header[128];
    snprintf(header, sizeof(header), "00-%s-%s-01", traceId, spanId);
    return OBJ_VAL(copyString(header, (int)strlen(header)));
}

Value parseW3CTraceparent(const char* header) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));

    if (!header || strlen(header) < 55 || strncmp(header, "00-", 3) != 0) {
        dictSet(dict, OBJ_VAL(copyString("valid", 5)), BOOL_VAL(false));
        pop();
        return OBJ_VAL(dict);
    }

    char traceId[33];
    char spanId[17];
    char flags[3];

    strncpy(traceId, header + 3, 32);
    traceId[32] = '\0';
    strncpy(spanId, header + 36, 16);
    spanId[16] = '\0';
    strncpy(flags, header + 53, 2);
    flags[2] = '\0';

    dictSet(dict, OBJ_VAL(copyString("valid", 5)), BOOL_VAL(true));
    dictSet(dict, OBJ_VAL(copyString("version", 7)), OBJ_VAL(copyString("00", 2)));
    dictSet(dict, OBJ_VAL(copyString("trace_id", 8)), OBJ_VAL(copyString(traceId, 32)));
    dictSet(dict, OBJ_VAL(copyString("span_id", 7)), OBJ_VAL(copyString(spanId, 16)));
    dictSet(dict, OBJ_VAL(copyString("trace_flags", 11)), OBJ_VAL(copyString(flags, 2)));

    pop();
    return OBJ_VAL(dict);
}

Value createSpanValue(const char* name, const char* parentSpanId) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));

    int idx = spanCount % MAX_SPANS;
    OTelSpan* s = &activeSpans[idx];
    spanCount++;

    if (!parentSpanId || strlen(parentSpanId) == 0) {
        randomHex(s->traceId, 32);
        s->parentSpanId[0] = '\0';
    } else {
        strncpy(s->parentSpanId, parentSpanId, 16);
        s->parentSpanId[16] = '\0';
        randomHex(s->traceId, 32);
    }

    randomHex(s->spanId, 16);
    strncpy(s->name, name ? name : "unnamed_span", 63);
    s->name[63] = '\0';
    s->startTime = (double)clock() / CLOCKS_PER_SEC;
    s->endTime = 0.0;
    s->isEnded = false;

    snprintf(s->traceparent, sizeof(s->traceparent), "00-%s-%s-01", s->traceId, s->spanId);

    dictSet(dict, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString(s->name, (int)strlen(s->name))));
    dictSet(dict, OBJ_VAL(copyString("trace_id", 8)), OBJ_VAL(copyString(s->traceId, (int)strlen(s->traceId))));
    dictSet(dict, OBJ_VAL(copyString("span_id", 7)), OBJ_VAL(copyString(s->spanId, (int)strlen(s->spanId))));
    dictSet(dict, OBJ_VAL(copyString("parent_span_id", 14)), OBJ_VAL(copyString(s->parentSpanId, (int)strlen(s->parentSpanId))));
    dictSet(dict, OBJ_VAL(copyString("traceparent", 11)), OBJ_VAL(copyString(s->traceparent, (int)strlen(s->traceparent))));
    dictSet(dict, OBJ_VAL(copyString("start_time", 10)), NUMBER_VAL(s->startTime));
    dictSet(dict, OBJ_VAL(copyString("is_ended", 8)), BOOL_VAL(false));

    pop();
    return OBJ_VAL(dict);
}

Value endSpanValue(const char* spanId) {
    if (!spanId) return BOOL_VAL(false);
    for (int i = 0; i < spanCount && i < MAX_SPANS; i++) {
        if (strcmp(activeSpans[i].spanId, spanId) == 0) {
            activeSpans[i].endTime = (double)clock() / CLOCKS_PER_SEC;
            activeSpans[i].isEnded = true;
            return BOOL_VAL(true);
        }
    }
    return BOOL_VAL(true);
}

Value recordPrometheusMetric(const char* name, double value, PromMetricType type, const char* labels, const char* help) {
    int idx = -1;
    for (int i = 0; i < promCount && i < MAX_PROM_METRICS; i++) {
        if (strcmp(promMetrics[i].name, name) == 0 &&
            strcmp(promMetrics[i].labels, labels ? labels : "") == 0) {
            idx = i;
            break;
        }
    }

    if (idx < 0) {
        if (promCount >= MAX_PROM_METRICS) promCount = 0;
        idx = promCount++;
        strncpy(promMetrics[idx].name, name ? name : "metric", 63);
        promMetrics[idx].name[63] = '\0';
        strncpy(promMetrics[idx].help, help ? help : "Rudy runtime metric", 127);
        promMetrics[idx].help[127] = '\0';
        strncpy(promMetrics[idx].labels, labels ? labels : "", 127);
        promMetrics[idx].labels[127] = '\0';
        promMetrics[idx].type = type;
        promMetrics[idx].value = 0.0;
    }

    if (type == PROM_COUNTER) {
        promMetrics[idx].value += value;
    } else {
        promMetrics[idx].value = value;
    }

    return NUMBER_VAL(promMetrics[idx].value);
}

Value exportPrometheusText(void) {
    char buffer[4096];
    int offset = 0;

    offset += snprintf(buffer + offset, sizeof(buffer) - offset,
        "# HELP rudy_runtime_active_spans Total OpenTelemetry spans recorded\n"
        "# TYPE rudy_runtime_active_spans gauge\n"
        "rudy_runtime_active_spans %d\n\n", spanCount);

    for (int i = 0; i < promCount && i < MAX_PROM_METRICS; i++) {
        if (offset >= (int)sizeof(buffer) - 256) break;
        const char* typeStr = (promMetrics[i].type == PROM_COUNTER) ? "counter" :
                              (promMetrics[i].type == PROM_GAUGE)   ? "gauge" : "histogram";

        offset += snprintf(buffer + offset, sizeof(buffer) - offset,
            "# HELP %s %s\n# TYPE %s %s\n",
            promMetrics[i].name, promMetrics[i].help,
            promMetrics[i].name, typeStr);

        if (strlen(promMetrics[i].labels) > 0) {
            offset += snprintf(buffer + offset, sizeof(buffer) - offset,
                "%s{%s} %.4f\n\n", promMetrics[i].name, promMetrics[i].labels, promMetrics[i].value);
        } else {
            offset += snprintf(buffer + offset, sizeof(buffer) - offset,
                "%s %.4f\n\n", promMetrics[i].name, promMetrics[i].value);
        }
    }

    return OBJ_VAL(copyString(buffer, offset));
}

Value getHealthStatus(void) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));

    dictSet(dict, OBJ_VAL(copyString("status", 6)), OBJ_VAL(copyString("UP", 2)));
    dictSet(dict, OBJ_VAL(copyString("healthy", 7)), BOOL_VAL(true));
    dictSet(dict, OBJ_VAL(copyString("live", 4)), BOOL_VAL(true));
    dictSet(dict, OBJ_VAL(copyString("ready", 5)), BOOL_VAL(true));
    dictSet(dict, OBJ_VAL(copyString("uptime_sec", 10)), NUMBER_VAL((double)clock() / CLOCKS_PER_SEC));
    dictSet(dict, OBJ_VAL(copyString("spans_tracked", 13)), INT_VAL(spanCount));
    dictSet(dict, OBJ_VAL(copyString("metrics_tracked", 15)), INT_VAL(promCount));

    pop();
    return OBJ_VAL(dict);
}
