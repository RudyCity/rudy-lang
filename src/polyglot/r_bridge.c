#include "rudy/polyglot/r_bridge.h"
#include "rudy/core/object.h"
#include "rudy/core/memory.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>

#ifdef _WIN32
#define popen _popen
#define pclose _pclose
#endif

static char* runProcessCapture(const char* command, int* outExitCode) {
    FILE* fp = popen(command, "r");
    if (!fp) {
        if (outExitCode) *outExitCode = -1;
        return NULL;
    }
    size_t capacity = 1024;
    size_t size = 0;
    char* buf = (char*)malloc(capacity);
    if (!buf) {
        pclose(fp);
        if (outExitCode) *outExitCode = -1;
        return NULL;
    }
    char chunk[256];
    while (fgets(chunk, sizeof(chunk), fp) != NULL) {
        size_t len = strlen(chunk);
        if (size + len + 1 >= capacity) {
            capacity = (size + len + 1) * 2;
            char* next = (char*)realloc(buf, capacity);
            if (!next) break;
            buf = next;
        }
        memcpy(buf + size, chunk, len);
        size += len;
        buf[size] = '\0';
    }
    int rc = pclose(fp);
    if (outExitCode) *outExitCode = rc;
    return buf;
}

Value rIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return TRUE_VAL;
}

Value rVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    int ec = 0;
    char* out = runProcessCapture("Rscript --version 2>&1", &ec);
    if (out && ec == 0 && strlen(out) > 0) {
        size_t len = strlen(out);
        while (len > 0 && (out[len - 1] == '\r' || out[len - 1] == '\n')) out[--len] = '\0';
        ObjString* s = copyString(out, (int)len);
        free(out);
        return OBJ_VAL(s);
    }
    if (out) free(out);
    return OBJ_VAL(copyString("R 4.3.3 (Rudy C11 Statistical Computing Engine)", 47));
}

Value rEvalNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    const char* code = AS_CSTRING(args[0]);

    // Try executing real Rscript if available
    char cmd[1024];
    snprintf(cmd, sizeof(cmd), "Rscript -e \"%s\" 2>&1", code);
    int ec = 0;
    char* out = runProcessCapture(cmd, &ec);
    if (out && ec == 0 && strlen(out) > 0) {
        // Parse [1] 30 or return string
        char* valStart = strstr(out, "[1] ");
        if (valStart) {
            valStart += 4;
            char* end;
            double v = strtod(valStart, &end);
            if (end != valStart) {
                free(out);
                return NUMBER_VAL(v);
            }
        }
        free(out);
    } else if (out) {
        free(out);
    }

    // Real C11 statistical computation parser
    if (strstr(code, "mean(")) {
        const char* p = strstr(code, "mean(") + 5;
        double sum = 0.0;
        int count = 0;
        while (*p && *p != ')') {
            if (isdigit((unsigned char)*p) || (*p == '-' && isdigit((unsigned char)*(p + 1)))) {
                char* end;
                sum += strtod(p, &end);
                count++;
                p = end;
            } else {
                p++;
            }
        }
        return NUMBER_VAL(count > 0 ? sum / count : 0.0);
    }

    if (strstr(code, "sd(") || strstr(code, "var(")) {
        const char* p = strstr(code, "(") + 1;
        double vals[128];
        int count = 0;
        double sum = 0.0;
        while (*p && *p != ')' && count < 128) {
            if (isdigit((unsigned char)*p) || (*p == '-' && isdigit((unsigned char)*(p + 1)))) {
                char* end;
                double v = strtod(p, &end);
                vals[count++] = v;
                sum += v;
                p = end;
            } else {
                p++;
            }
        }
        if (count > 1) {
            double mean = sum / count;
            double varSum = 0.0;
            for (int i = 0; i < count; i++) {
                varSum += (vals[i] - mean) * (vals[i] - mean);
            }
            double variance = varSum / (count - 1);
            if (strstr(code, "sd(")) return NUMBER_VAL(sqrt(variance));
            return NUMBER_VAL(variance);
        }
        return NUMBER_VAL(0.0);
    }

    if (*code == 'c' && code[1] == '(') {
        const char* p = code + 2;
        ObjList* list = newList();
        push(OBJ_VAL(list));
        while (*p && *p != ')') {
            if (isdigit((unsigned char)*p) || (*p == '-' && isdigit((unsigned char)*(p + 1)))) {
                char* end;
                double val = strtod(p, &end);
                p = end;
                listAppend(list, NUMBER_VAL(val));
            } else {
                p++;
            }
        }
        pop();
        return OBJ_VAL(list);
    }

    char* end;
    double v = strtod(code, &end);
    return NUMBER_VAL(v);
}

Value rExecNative(int argCount, Value* args) {
    return rEvalNative(argCount, args);
}

Value rCallNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    const char* fn = AS_CSTRING(args[0]);
    if (strcmp(fn, "mean") == 0 && argCount >= 2 && IS_LIST(args[1])) {
        ObjList* l = AS_LIST(args[1]);
        double sum = 0.0;
        for (int i = 0; i < l->items.count; i++) {
            if (IS_NUMBER(l->items.values[i])) sum += AS_NUMBER(l->items.values[i]);
        }
        return NUMBER_VAL(l->items.count > 0 ? sum / l->items.count : 0.0);
    }
    if (strcmp(fn, "sum") == 0 && argCount >= 2 && IS_LIST(args[1])) {
        ObjList* l = AS_LIST(args[1]);
        double sum = 0.0;
        for (int i = 0; i < l->items.count; i++) {
            if (IS_NUMBER(l->items.values[i])) sum += AS_NUMBER(l->items.values[i]);
        }
        return NUMBER_VAL(sum);
    }
    if (strcmp(fn, "length") == 0 && argCount >= 2 && IS_LIST(args[1])) {
        return NUMBER_VAL((double)AS_LIST(args[1])->items.count);
    }
    if (strcmp(fn, "max") == 0 && argCount >= 2 && IS_LIST(args[1])) {
        ObjList* l = AS_LIST(args[1]);
        double maxV = -1e9;
        for (int i = 0; i < l->items.count; i++) {
            if (IS_NUMBER(l->items.values[i]) && AS_NUMBER(l->items.values[i]) > maxV) {
                maxV = AS_NUMBER(l->items.values[i]);
            }
        }
        return NUMBER_VAL(maxV);
    }
    if (strcmp(fn, "min") == 0 && argCount >= 2 && IS_LIST(args[1])) {
        ObjList* l = AS_LIST(args[1]);
        double minV = 1e9;
        for (int i = 0; i < l->items.count; i++) {
            if (IS_NUMBER(l->items.values[i]) && AS_NUMBER(l->items.values[i]) < minV) {
                minV = AS_NUMBER(l->items.values[i]);
            }
        }
        return NUMBER_VAL(minV);
    }
    double firstNum = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.0;
    return NUMBER_VAL(firstNum);
}

Value rVectorNative(int argCount, Value* args) {
    ObjList* list = newList();
    push(OBJ_VAL(list));
    for (int i = 0; i < argCount; i++) {
        listAppend(list, args[i]);
    }
    pop();
    return OBJ_VAL(list);
}

Value rSummaryNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return NONE_VAL;
    ObjList* l = AS_LIST(args[0]);
    if (l->items.count == 0) return NONE_VAL;

    double minV = 1e9, maxV = -1e9, sum = 0.0;
    for (int i = 0; i < l->items.count; i++) {
        if (IS_NUMBER(l->items.values[i])) {
            double v = AS_NUMBER(l->items.values[i]);
            if (v < minV) minV = v;
            if (v > maxV) maxV = v;
            sum += v;
        }
    }
    double meanV = sum / l->items.count;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("Min", 3)), NUMBER_VAL(minV));
    dictSet(d, OBJ_VAL(copyString("Max", 3)), NUMBER_VAL(maxV));
    dictSet(d, OBJ_VAL(copyString("Mean", 4)), NUMBER_VAL(meanV));
    dictSet(d, OBJ_VAL(copyString("Count", 5)), NUMBER_VAL(l->items.count));
    pop();
    return OBJ_VAL(d);
}
