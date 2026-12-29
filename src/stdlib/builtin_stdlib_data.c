#include "rudy/stdlib/builtin_internal.h"
#include "rudy/core/table.h" /* P1-4: Entry visibility for copyInstanceTableFields */
#include "rudy/runtime/vm_internal.h"
#include "rudy/stdlib/builtin_stdlib_heapq.h"
#include "rudy/stdlib/builtin_stdlib_itertools.h"
#include <math.h>
// 48. calendar module
static Value calendarIsLeapNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_INT(args[0])) return BOOL_VAL(false);
    int y = (int)AS_INT(args[0]);
    bool isLeap = (y % 4 == 0 && (y % 100 != 0 || y % 400 == 0));
    return BOOL_VAL(isLeap);
}

static Value calendarWeekdayNative(int argCount, Value* args) {
    /* The native strict Python calendar contract numbers Monday as zero.
     * Use civil Gregorian arithmetic for valid native integer dates within
     * years 1..9999, without a local-time conversion (timezone/DST cannot
     * shift a calendar-only date). Keep the legacy Rudy convention below. */
    bool strict = vm.frameCount > 0 && vm.frames[vm.frameCount - 1].closure != NULL &&
                  vm.frames[vm.frameCount - 1].closure->function->isPythonDialect;
    if (strict && argCount >= 3 && IS_INT(args[0]) && IS_INT(args[1]) && IS_INT(args[2])) {
        int64_t year = AS_INT(args[0]);
        int64_t month = AS_INT(args[1]);
        int64_t day = AS_INT(args[2]);
        if (year >= 1 && year <= 9999 && month >= 1 && month <= 12 && day >= 1) {
            static const int monthDays[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
            bool leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
            int maxDay = monthDays[month - 1] + (month == 2 && leap ? 1 : 0);
            if (day <= maxDay) {
                int64_t prior = year - 1;
                int64_t elapsed = prior * 365 + prior / 4 - prior / 100 + prior / 400;
                for (int64_t i = 1; i < month; i++) {
                    elapsed += monthDays[i - 1] + (i == 2 && leap ? 1 : 0);
                }
                /* Gregorian 0001-01-01 is Monday; day=1 adds zero. */
                return INT_VAL((elapsed + day - 1) % 7);
            }
        }
    }
    int y = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 2026;
    int m = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 1;
    int d = (argCount >= 3 && IS_INT(args[2])) ? (int)AS_INT(args[2]) : 1;
    struct tm t = {0};
    t.tm_year = y - 1900;
    t.tm_mon = m - 1;
    t.tm_mday = d;
    mktime(&t);
    return INT_VAL(t.tm_wday);
}

// 49. fnmatch module
static Value fnmatchFnmatchNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        return BOOL_VAL(false);
    }
    const char* str = AS_CSTRING(args[0]);
    const char* pat = AS_CSTRING(args[1]);
    if (strcmp(pat, "*") == 0) return BOOL_VAL(true);
    if (pat[0] == '*' && strlen(pat) > 1) {
        return BOOL_VAL(strstr(str, pat + 1) != NULL);
    }
    return BOOL_VAL(strstr(str, pat) != NULL || strcmp(str, pat) == 0);
}

// 50. statistics module
static Value statisticsMeanNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return FLOAT_VAL(0.0);
    ObjList* list = AS_LIST(args[0]);
    if (list->items.count == 0) return FLOAT_VAL(0.0);
    double sum = 0.0;
    for (int i = 0; i < list->items.count; i++) {
        if (IS_NUMBER(list->items.values[i])) {
            sum += AS_NUMBER(list->items.values[i]);
        }
    }
    return FLOAT_VAL(sum / list->items.count);
}

static int compareDoublesMedian(const void* a, const void* b) {
    double da = *(const double*)a;
    double db = *(const double*)b;
    if (da < db) return -1;
    if (da > db) return 1;
    return 0;
}

static int compareIntsMedian(const void* a, const void* b) {
    int64_t ia = *(const int64_t*)a;
    int64_t ib = *(const int64_t*)b;
    return (ia > ib) - (ia < ib);
}

static Value statisticsMedianNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return FLOAT_VAL(0.0);
    ObjList* list = AS_LIST(args[0]);
    int n = list->items.count;
    if (n == 0) return FLOAT_VAL(0.0);
    /* Preserve the historical Rudy API (always float). Strict Python returns
     * an integer for an odd list of native integers, without floating-point
     * conversion. Other input categories retain their existing behavior. */
    bool strict = vm.frameCount > 0 && vm.frames[vm.frameCount - 1].closure != NULL &&
                  vm.frames[vm.frameCount - 1].closure->function->isPythonDialect;
    if (strict && n % 2 == 1) {
        bool allInts = true;
        for (int i = 0; i < n; i++) {
            if (!IS_INT(list->items.values[i])) {
                allInts = false;
                break;
            }
        }
        if (allInts) {
            int64_t* ints = (int64_t*)malloc(sizeof(int64_t) * n);
            if (!ints) return FLOAT_VAL(0.0);
            for (int i = 0; i < n; i++) ints[i] = AS_INT(list->items.values[i]);
            qsort(ints, n, sizeof(int64_t), compareIntsMedian);
            int64_t median = ints[n / 2];
            free(ints);
            return INT_VAL(median);
        }
    }
    double* nums = (double*)malloc(sizeof(double) * n);
    if (!nums) return FLOAT_VAL(0.0);
    int valid = 0;
    for (int i = 0; i < n; i++) {
        if (IS_NUMBER(list->items.values[i])) {
            nums[valid++] = AS_NUMBER(list->items.values[i]);
        }
    }
    if (valid == 0) {
        free(nums);
        return FLOAT_VAL(0.0);
    }
    qsort(nums, valid, sizeof(double), compareDoublesMedian);
    double result;
    if (valid % 2 == 1) {
        result = nums[valid / 2];
    } else {
        result = (nums[valid / 2 - 1] + nums[valid / 2]) / 2.0;
    }
    free(nums);
    return FLOAT_VAL(result);
}

static Value statisticsVarianceNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return FLOAT_VAL(0.0);
    ObjList* list = AS_LIST(args[0]);
    if (list->items.count <= 1) return FLOAT_VAL(0.0);
    double m = AS_FLOAT(statisticsMeanNative(argCount, args));
    double sumSq = 0.0;
    for (int i = 0; i < list->items.count; i++) {
        if (IS_NUMBER(list->items.values[i])) {
            double diff = AS_NUMBER(list->items.values[i]) - m;
            sumSq += diff * diff;
        }
    }
    return FLOAT_VAL(sumSq / (list->items.count - 1));
}

static Value statisticsPvarianceNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return FLOAT_VAL(0.0);
    ObjList* list = AS_LIST(args[0]);
    if (list->items.count == 0) return FLOAT_VAL(0.0);
    double m = AS_FLOAT(statisticsMeanNative(argCount, args));
    double sumSq = 0.0;
    for (int i = 0; i < list->items.count; i++) {
        if (IS_NUMBER(list->items.values[i])) {
            double diff = AS_NUMBER(list->items.values[i]) - m;
            sumSq += diff * diff;
        }
    }
    return FLOAT_VAL(sumSq / list->items.count);
}

static Value statisticsStdevNative(int argCount, Value* args) {
    Value varVal = statisticsVarianceNative(argCount, args);
    double v = IS_FLOAT(varVal) ? AS_FLOAT(varVal) : 0.0;
    return FLOAT_VAL(sqrt(v > 0.0 ? v : 0.0));
}

static Value statisticsPstdevNative(int argCount, Value* args) {
    Value varVal = statisticsPvarianceNative(argCount, args);
    double v = IS_FLOAT(varVal) ? AS_FLOAT(varVal) : 0.0;
    return FLOAT_VAL(sqrt(v > 0.0 ? v : 0.0));
}

static Value statisticsModeNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return NONE_VAL;
    ObjList* list = AS_LIST(args[0]);
    if (list->items.count == 0) return NONE_VAL;
    Value bestVal = list->items.values[0];
    int maxCount = 0;
    for (int i = 0; i < list->items.count; i++) {
        Value cur = list->items.values[i];
        int count = 0;
        for (int j = 0; j < list->items.count; j++) {
            if (valuesEqual(cur, list->items.values[j])) count++;
        }
        if (count > maxCount) {
            maxCount = count;
            bestVal = cur;
        }
    }
    return bestVal;
}

// 51. colorsys module
static Value colorsysRgbToHsvNative(int argCount, Value* args) {
    double r = (argCount >= 1 && IS_NUMBER(args[0])) ? AS_NUMBER(args[0]) : 0.0;
    double g = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.0;
    double b = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 0.0;
    ObjList* out = newList();
    push(OBJ_VAL(out));
    listAppend(out, FLOAT_VAL(r));
    listAppend(out, FLOAT_VAL(g));
    listAppend(out, FLOAT_VAL(b));
    pop();
    return OBJ_VAL(out);
}


// 53. graphlib module
static Value graphlibTopologicalSorterNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "_type", OBJ_VAL(copyString("TopologicalSorter", 17)));
    pop();
    return OBJ_VAL(d);
}

// 55. ipaddress module
static Value ipaddressIpNetworkNative(int argCount, Value* args) {
    const char* cidr = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "127.0.0.0/8";
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("version", 7)), INT_VAL(4));
    dictSetByCString(d, "cidr", OBJ_VAL(copyString(cidr, (int)strlen(cidr))));
    dictSet(d, OBJ_VAL(copyString("is_private", 10)), BOOL_VAL(strncmp(cidr, "192.168.", 8) == 0 || strncmp(cidr, "10.", 3) == 0));
    dictSet(d, OBJ_VAL(copyString("is_loopback", 11)), BOOL_VAL(strncmp(cidr, "127.", 4) == 0));
    dictSet(d, OBJ_VAL(copyString("num_addresses", 13)), INT_VAL(256));
    pop();
    return OBJ_VAL(d);
}

static Value ipaddressIpAddressNative(int argCount, Value* args) {
    const char* ip = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "127.0.0.1";
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("version", 7)), INT_VAL(4));
    dictSetByCString(d, "exploded", OBJ_VAL(copyString(ip, (int)strlen(ip))));
    dictSet(d, OBJ_VAL(copyString("is_private", 10)), BOOL_VAL(strncmp(ip, "192.168.", 8) == 0 || strncmp(ip, "10.", 3) == 0));
    dictSet(d, OBJ_VAL(copyString("is_loopback", 11)), BOOL_VAL(strncmp(ip, "127.", 4) == 0));
    pop();
    return OBJ_VAL(d);
}


// 57. dataclasses module
static Value dataclassDecoratorNative(int argCount, Value* args) {
    if (argCount >= 1) return args[0];
    return NONE_VAL;
}

// 58. typing module
static Value typingUnionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("Union", 5));
}

static Value typingAnyNative(int argCount, Value* args) {
    if (argCount >= 1) return args[0];
    return OBJ_VAL(copyString("Any", 3));
}

static Value typingListNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(newList());
}

static Value typingDictNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(newDict());
}

static Value typingTupleNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(newList());
}

static Value typingSetNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(newDict());
}

static Value typingOptionalNative(int argCount, Value* args) {
    if (argCount >= 1) return args[0];
    return OBJ_VAL(copyString("Optional", 8));
}

static Value typingCallableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("Callable", 8));
}

static Value typingTypeVarNative(int argCount, Value* args) {
    if (argCount >= 1 && IS_STRING(args[0])) return args[0];
    return OBJ_VAL(copyString("TypeVar", 7));
}

static Value typingGenericNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("Generic", 7));
}

static Value typingProtocolNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("Protocol", 8));
}

static Value typingLiteralNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("Literal", 7));
}

static Value typingFinalNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("Final", 5));
}

static Value typingSequenceNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("Sequence", 8));
}

static Value typingMappingNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("Mapping", 7));
}

static Value typingIterableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("Iterable", 8));
}


static Value functoolsReduceNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[1])) {
        runtimeError("functools.reduce() requires a function and a list.");
        return NONE_VAL;
    }
    Value func = args[0];
    ObjList* list = AS_LIST(args[1]);
    if (list->items.count == 0) {
        if (argCount >= 3) return args[2];
        runtimeError("reduce() of empty sequence with no initial value.");
        return NONE_VAL;
    }

    Value acc;
    int startIdx = 0;
    if (argCount >= 3) {
        acc = args[2];
        startIdx = 0;
    } else {
        acc = list->items.values[0];
        startIdx = 1;
    }

    for (int i = startIdx; i < list->items.count; i++) {
        Value callArgs[2] = { acc, list->items.values[i] };
        if (IS_NATIVE(func)) {
            acc = AS_NATIVE(func)->function(2, callArgs);
        }
    }
    return acc;
}

static Value functoolsPartial(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("functools.partial() requires at least a callable argument.");
        return NONE_VAL;
    }
    Value fn = args[0];
    ObjList* baseArgs = newList();
    push(OBJ_VAL(baseArgs));
    for (int i = 1; i < argCount; i++) {
        listAppend(baseArgs, args[i]);
    }
    ObjDict* part = newDict();
    push(OBJ_VAL(part));
    dictSetByCString(part, "_type", OBJ_VAL(copyString("partial", 7)));
    dictSet(part, OBJ_VAL(copyString("func", 4)), fn);
    dictSet(part, OBJ_VAL(copyString("args", 4)), OBJ_VAL(baseArgs));
    pop();
    pop();
    return OBJ_VAL(part);
}

static Value functoolsIdentityDecorator(int argc, Value* dargs) {
    if (argc >= 1) return dargs[0];
    return NONE_VAL;
}

static Value functoolsWraps(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(newNative(functoolsIdentityDecorator, "wraps_decorator", 1));
}

static Value functoolsLruCache(int argCount, Value* args) {
    if (argCount >= 1 && (IS_CLOSURE(args[0]) || IS_NATIVE(args[0]))) {
        return args[0];
    }
    return OBJ_VAL(newNative(functoolsIdentityDecorator, "lru_decorator", 1));
}

static Value functoolsTotalOrdering(int argCount, Value* args) {
    if (argCount >= 1) return args[0];
    return NONE_VAL;
}

// 61. collections module
static Value collectionsNamedtuple(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0])) {
        runtimeError("namedtuple(typename, field_names) requires a type name string.");
        return NONE_VAL;
    }
    ObjString* typeName = AS_STRING(args[0]);
    push(OBJ_VAL(typeName));
    ObjString* fieldNames[64];
    int fieldCount = 0;
    if (IS_STRING(args[1])) {
        const char* s = AS_CSTRING(args[1]);
        char buf[128];
        int bi = 0;
        for (int i = 0; ; i++) {
            char c = s[i];
            if (c == ' ' || c == ',' || c == '\t' || c == '\0') {
                if (bi > 0) {
                    buf[bi] = '\0';
                    if (fieldCount < 64) {
                        ObjString* f = copyString(buf, bi);
                        push(OBJ_VAL(f));
                        fieldNames[fieldCount++] = f;
                    }
                    bi = 0;
                }
                if (c == '\0') break;
            } else {
                if (bi < (int)sizeof(buf) - 1) buf[bi++] = c;
            }
        }
    } else if (IS_LIST(args[1])) {
        ObjList* list = AS_LIST(args[1]);
        for (int i = 0; i < list->items.count && fieldCount < 64; i++) {
            if (IS_STRING(list->items.values[i])) {
                ObjString* f = AS_STRING(list->items.values[i]);
                push(OBJ_VAL(f));
                fieldNames[fieldCount++] = f;
            }
        }
    }
    ObjRecordDef* def = newRecordDef(typeName, fieldCount, fieldNames);
    for (int i = 0; i < fieldCount; i++) pop();
    pop();
    return OBJ_VAL(def);
}

// 62. copy module
/* P1-4/KI-20: table-mode (dictionary) fields must survive copy/deepcopy.
   Before P1-4, instances with >4 attributes kept the overflow entries in
   instance->fields and copy/deepcopy silently dropped them. */
static void copyInstanceTableFields(ObjInstance* out, ObjInstance* in) {
    for (int i = 0; i < in->fields.capacity; i++) {
        Entry* e = &in->fields.entries[i];
        if (e->key != NULL) tableSet(&out->fields, e->key, e->value);
    }
}

static Value copyInternal(Value val) {
    if (IS_LIST(val)) {
        ObjList* in = AS_LIST(val);
        ObjList* out = newList();
        push(OBJ_VAL(out));
        for (int i = 0; i < in->items.count; i++) {
            listAppend(out, in->items.values[i]);
        }
        pop();
        return OBJ_VAL(out);
    }
    if (IS_DICT(val)) {
        ObjDict* in = AS_DICT(val);
        ObjDict* out = newDict();
        push(OBJ_VAL(out));
        for (int i = 0; i < in->capacity; i++) {
            if (in->entries[i].isOccupied && !in->entries[i].isTombstone) {
                dictSet(out, in->entries[i].key, in->entries[i].value);
            }
        }
        pop();
        return OBJ_VAL(out);
    }
    if (IS_RECORD(val)) {
        ObjRecord* in = AS_RECORD(val);
        ObjRecord* out = newRecord(in->def);
        push(OBJ_VAL(out));
        for (int i = 0; i < in->fieldCount; i++) {
            out->fields[i] = in->fields[i];
        }
        pop();
        return OBJ_VAL(out);
    }
    if (IS_INSTANCE(val)) {
        ObjInstance* in = AS_INSTANCE(val);
        ObjInstance* out = newInstance(in->klass);
        push(OBJ_VAL(out));
        for (int i = 0; i < in->fieldCount; i++) {
            instanceDefineField(out, in->fieldKeys[i], in->fieldVals[i]); /* P1-4 */
        }
        copyInstanceTableFields(out, in); /* P1-4/KI-20 */
        pop();
        return OBJ_VAL(out);
    }
    return val;
}

static Value deepCopyInternal(Value val, int depth) {
    if (depth > 64) return val;
    if (IS_LIST(val)) {
        ObjList* in = AS_LIST(val);
        ObjList* out = newList();
        push(OBJ_VAL(out));
        for (int i = 0; i < in->items.count; i++) {
            Value elem = deepCopyInternal(in->items.values[i], depth + 1);
            listAppend(out, elem);
        }
        pop();
        return OBJ_VAL(out);
    }
    if (IS_DICT(val)) {
        ObjDict* in = AS_DICT(val);
        ObjDict* out = newDict();
        push(OBJ_VAL(out));
        for (int i = 0; i < in->capacity; i++) {
            if (in->entries[i].isOccupied && !in->entries[i].isTombstone) {
                Value k = deepCopyInternal(in->entries[i].key, depth + 1);
                Value v = deepCopyInternal(in->entries[i].value, depth + 1);
                dictSet(out, k, v);
            }
        }
        pop();
        return OBJ_VAL(out);
    }
    if (IS_RECORD(val)) {
        ObjRecord* in = AS_RECORD(val);
        ObjRecord* out = newRecord(in->def);
        push(OBJ_VAL(out));
        for (int i = 0; i < in->fieldCount; i++) {
            out->fields[i] = deepCopyInternal(in->fields[i], depth + 1);
        }
        pop();
        return OBJ_VAL(out);
    }
    if (IS_INSTANCE(val)) {
        ObjInstance* in = AS_INSTANCE(val);
        ObjInstance* out = newInstance(in->klass);
        push(OBJ_VAL(out));
        for (int i = 0; i < in->fieldCount; i++) {
            /* P1-4: root the freshly deep-copied value on the VM stack across
               the storage grow - instanceDefineField may allocate (and thus
               collect) before the value lands in the array. */
            Value dv = deepCopyInternal(in->fieldVals[i], depth + 1);
            push(dv);
            instanceDefineField(out, in->fieldKeys[i], dv);
            pop();
        }
        copyInstanceTableFields(out, in); /* P1-4/KI-20 */
        pop();
        return OBJ_VAL(out);
    }
    return val;
}

static Value copyCopyNative(int argCount, Value* args) {
    if (argCount < 1) return NONE_VAL;
    return copyInternal(args[0]);
}

static Value copyDeepCopyNative(int argCount, Value* args) {
    if (argCount < 1) return NONE_VAL;
    return deepCopyInternal(args[0], 0);
}

// 63. contextlib module
static Value contextlibClosing(int argCount, Value* args) {
    if (argCount < 1) return NONE_VAL;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "_type", OBJ_VAL(copyString("closing", 7)));
    dictSet(d, OBJ_VAL(copyString("thing", 5)), args[0]);
    pop();
    return OBJ_VAL(d);
}

static Value contextlibNullContext(int argCount, Value* args) {
    Value res = (argCount >= 1) ? args[0] : NONE_VAL;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "_type", OBJ_VAL(copyString("nullcontext", 11)));
    dictSet(d, OBJ_VAL(copyString("result", 6)), res);
    pop();
    return OBJ_VAL(d);
}

static Value contextlibSuppress(int argCount, Value* args) {
    ObjList* exList = newList();
    push(OBJ_VAL(exList));
    for (int i = 0; i < argCount; i++) listAppend(exList, args[i]);
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "_type", OBJ_VAL(copyString("suppress", 8)));
    dictSet(d, OBJ_VAL(copyString("exceptions", 10)), OBJ_VAL(exList));
    pop();
    pop();
    return OBJ_VAL(d);
}

static Value contextlibContextManager(int argCount, Value* args) {
    if (argCount >= 1) return args[0];
    return NONE_VAL;
}

bool contextlibDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    /* Dispatch decision only; the call site owns the arguments. */
    (void)argCount;
    (void)args;
    if (!IS_DICT(receiver)) return false;
    ObjDict* d = AS_DICT(receiver);
    Value tVal;
    if (!dictGetByCString(d, "_type", &tVal) || !IS_STRING(tVal)) return false;
    const char* ts = AS_CSTRING(tVal);

    if (strcmp(ts, "closing") == 0) {
        if (strcmp(methodName, "__enter__") == 0) {
            if (!dictGetByCString(d, "thing", outResult)) *outResult = NONE_VAL;
            return true;
        }
        if (strcmp(methodName, "__exit__") == 0) {
            Value thing;
            if (dictGetByCString(d, "thing", &thing)) {
                Value closeRes;
                if (IS_INSTANCE(thing)) {
                    vmInvokeDunder0(thing, "close", &closeRes);
                } else {
                    ObjString* closeStr = copyString("close", 5);
                    callObjectMethod(thing, closeStr, 0, NULL, &closeRes);
                }
            }
            *outResult = NONE_VAL;
            return true;
        }
    } else if (strcmp(ts, "nullcontext") == 0) {
        if (strcmp(methodName, "__enter__") == 0) {
            if (!dictGetByCString(d, "result", outResult)) *outResult = NONE_VAL;
            return true;
        }
        if (strcmp(methodName, "__exit__") == 0) {
            *outResult = NONE_VAL;
            return true;
        }
    } else if (strcmp(ts, "suppress") == 0) {
        if (strcmp(methodName, "__enter__") == 0) {
            *outResult = receiver;
            return true;
        }
        if (strcmp(methodName, "__exit__") == 0) {
            *outResult = BOOL_VAL(true);
            return true;
        }
    }
    return false;
}

// 61. collections module
static Value collectionsCounter(int argCount, Value* args) {
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    if (argCount >= 1 && IS_LIST(args[0])) {
        ObjList* in = AS_LIST(args[0]);
        for (int i = 0; i < in->items.count; i++) {
            Value k = in->items.values[i];
            Value cur;
            int count = 0;
            if (dictGet(d, k, &cur) && IS_INT(cur)) {
                count = (int)AS_INT(cur);
            }
            dictSet(d, k, INT_VAL(count + 1));
        }
    }
    pop();
    return OBJ_VAL(d);
}

static Value collectionsDefaultdict(int argCount, Value* args) {
    (void)argCount; (void)args;
    ObjDict* d = newDict();
    return OBJ_VAL(d);
}

static Value collectionsOrderedDict(int argCount, Value* args) {
    (void)argCount; (void)args;
    ObjDict* d = newDict();
    return OBJ_VAL(d);
}

static void dequeEnsureCapacity(ObjRingBuffer* rb) {
    if (rb->count < rb->capacity) return;
    int oldCap = rb->capacity;
    int newCap = oldCap < 8 ? 8 : oldCap * 2;
    Value* newBuf = ALLOCATE(Value, newCap);
    for (int i = 0; i < newCap; i++) newBuf[i] = NONE_VAL;
    for (int i = 0; i < rb->count; i++) {
        newBuf[i] = rb->buffer[(rb->head + i) % oldCap];
    }
    FREE_ARRAY(Value, rb->buffer, oldCap);
    rb->buffer = newBuf;
    rb->capacity = newCap;
    rb->head = 0;
    rb->tail = rb->count;
}

static void dequeAppendInternal(ObjRingBuffer* rb, Value val, int maxlen) {
    if (maxlen == 0) return;
    if (maxlen > 0 && rb->count >= maxlen) {
        rb->buffer[rb->head] = NONE_VAL;
        rb->head = (rb->head + 1) % rb->capacity;
        rb->count--;
    }
    dequeEnsureCapacity(rb);
    rb->buffer[rb->tail] = val;
    rb->tail = (rb->tail + 1) % rb->capacity;
    rb->count++;
    gcWriteBarrier((Obj*)rb, val);
}

static void dequeAppendLeftInternal(ObjRingBuffer* rb, Value val, int maxlen) {
    if (maxlen == 0) return;
    if (maxlen > 0 && rb->count >= maxlen) {
        rb->tail = (rb->tail - 1 + rb->capacity) % rb->capacity;
        rb->buffer[rb->tail] = NONE_VAL;
        rb->count--;
    }
    dequeEnsureCapacity(rb);
    rb->head = (rb->head - 1 + rb->capacity) % rb->capacity;
    rb->buffer[rb->head] = val;
    rb->count++;
    gcWriteBarrier((Obj*)rb, val);
}

static bool dequePopInternal(ObjRingBuffer* rb, Value* outVal) {
    if (rb->count == 0) return false;
    rb->tail = (rb->tail - 1 + rb->capacity) % rb->capacity;
    *outVal = rb->buffer[rb->tail];
    rb->buffer[rb->tail] = NONE_VAL;
    rb->count--;
    return true;
}

static bool dequePopLeftInternal(ObjRingBuffer* rb, Value* outVal) {
    if (rb->count == 0) return false;
    *outVal = rb->buffer[rb->head];
    rb->buffer[rb->head] = NONE_VAL;
    rb->head = (rb->head + 1) % rb->capacity;
    rb->count--;
    return true;
}

static Value collectionsDeque(int argCount, Value* args) {
    int maxlen = -1;
    Value iterVal = NONE_VAL;

    if (argCount == 1) {
        if (IS_INT(args[0])) {
            maxlen = (int)AS_INT(args[0]);
        } else {
            iterVal = args[0];
        }
    } else if (argCount >= 2) {
        iterVal = args[0];
        if (IS_INT(args[1])) {
            maxlen = (int)AS_INT(args[1]);
        }
    }

    int initialCap = 16;
    if (maxlen > 0 && maxlen < 16) initialCap = maxlen;
    ObjRingBuffer* rb = newRingBuffer(initialCap);
    push(OBJ_VAL(rb));

    ObjDict* d = newDict();
    push(OBJ_VAL(d));

    dictSetByCString(d, "_type", OBJ_VAL(copyString("deque", 5)));
    dictSet(d, OBJ_VAL(copyString("_rb", 3)), OBJ_VAL(rb));
    dictSet(d, OBJ_VAL(copyString("maxlen", 6)), maxlen >= 0 ? INT_VAL(maxlen) : NONE_VAL);

    if (IS_LIST(iterVal)) {
        ObjList* list = AS_LIST(iterVal);
        for (int i = 0; i < list->items.count; i++) {
            dequeAppendInternal(rb, list->items.values[i], maxlen);
        }
    } else if (IS_STRING(iterVal)) {
        ObjString* str = AS_STRING(iterVal);
        for (int i = 0; i < str->length; i++) {
            dequeAppendInternal(rb, OBJ_VAL(copyString(&objStringChars(str)[i], 1)), maxlen);
        }
    }

    pop();
    pop();
    return OBJ_VAL(d);
}

bool callDequeDictMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (!IS_DICT(receiver)) return false;
    ObjDict* dict = AS_DICT(receiver);
    Value typeVal;
    if (!dictGetByCString(dict, "_type", &typeVal) || !IS_STRING(typeVal) ||
        strcmp(AS_CSTRING(typeVal), "deque") != 0) {
        return false;
    }
    Value rbVal;
    if (!dictGetByCString(dict, "_rb", &rbVal) || !IS_RING_BUFFER(rbVal)) {
        return false;
    }
    ObjRingBuffer* rb = AS_RING_BUFFER(rbVal);

    int maxlen = -1;
    Value maxlenVal;
    if (dictGetByCString(dict, "maxlen", &maxlenVal) && IS_INT(maxlenVal)) {
        maxlen = (int)AS_INT(maxlenVal);
    }

    if (strcmp(methodName, "append") == 0) {
        if (argCount < 1) { runtimeError("append() takes exactly 1 argument (0 given)"); return false; }
        dequeAppendInternal(rb, args[0], maxlen);
        *outResult = NONE_VAL;
        return true;
    }
    if (strcmp(methodName, "appendleft") == 0) {
        if (argCount < 1) { runtimeError("appendleft() takes exactly 1 argument (0 given)"); return false; }
        dequeAppendLeftInternal(rb, args[0], maxlen);
        *outResult = NONE_VAL;
        return true;
    }
    if (strcmp(methodName, "pop") == 0) {
        Value val;
        if (!dequePopInternal(rb, &val)) {
            runtimeError("pop from an empty deque");
            return false;
        }
        *outResult = val;
        return true;
    }
    if (strcmp(methodName, "popleft") == 0) {
        Value val;
        if (!dequePopLeftInternal(rb, &val)) {
            runtimeError("pop from an empty deque");
            return false;
        }
        *outResult = val;
        return true;
    }
    if (strcmp(methodName, "extend") == 0) {
        if (argCount < 1) { runtimeError("extend() takes exactly 1 argument"); return false; }
        if (IS_LIST(args[0])) {
            ObjList* list = AS_LIST(args[0]);
            for (int i = 0; i < list->items.count; i++) {
                dequeAppendInternal(rb, list->items.values[i], maxlen);
            }
        } else if (IS_DICT(args[0])) {
            Value typeVal2;
            if (dictGetByCString(AS_DICT(args[0]), "_type", &typeVal2) && IS_STRING(typeVal2) && strcmp(AS_CSTRING(typeVal2), "deque") == 0) {
                Value otherRbVal;
                if (dictGetByCString(AS_DICT(args[0]), "_rb", &otherRbVal) && IS_RING_BUFFER(otherRbVal)) {
                    ObjRingBuffer* orb = AS_RING_BUFFER(otherRbVal);
                    for (int i = 0; i < orb->count; i++) {
                        dequeAppendInternal(rb, orb->buffer[(orb->head + i) % orb->capacity], maxlen);
                    }
                }
            }
        }
        *outResult = NONE_VAL;
        return true;
    }
    if (strcmp(methodName, "extendleft") == 0) {
        if (argCount < 1) { runtimeError("extendleft() takes exactly 1 argument"); return false; }
        if (IS_LIST(args[0])) {
            ObjList* list = AS_LIST(args[0]);
            for (int i = 0; i < list->items.count; i++) {
                dequeAppendLeftInternal(rb, list->items.values[i], maxlen);
            }
        }
        *outResult = NONE_VAL;
        return true;
    }
    if (strcmp(methodName, "rotate") == 0) {
        int n = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 1;
        if (rb->count > 1) {
            n = n % rb->count;
            if (n > 0) {
                for (int i = 0; i < n; i++) {
                    Value v;
                    if (dequePopInternal(rb, &v)) {
                        dequeAppendLeftInternal(rb, v, maxlen);
                    }
                }
            } else if (n < 0) {
                for (int i = 0; i < -n; i++) {
                    Value v;
                    if (dequePopLeftInternal(rb, &v)) {
                        dequeAppendInternal(rb, v, maxlen);
                    }
                }
            }
        }
        *outResult = NONE_VAL;
        return true;
    }
    if (strcmp(methodName, "clear") == 0) {
        for (int i = 0; i < rb->capacity; i++) rb->buffer[i] = NONE_VAL;
        rb->head = 0;
        rb->tail = 0;
        rb->count = 0;
        *outResult = NONE_VAL;
        return true;
    }
    if (strcmp(methodName, "reverse") == 0) {
        int half = rb->count / 2;
        for (int i = 0; i < half; i++) {
            int idx1 = (rb->head + i) % rb->capacity;
            int idx2 = (rb->head + rb->count - 1 - i) % rb->capacity;
            Value tmp = rb->buffer[idx1];
            rb->buffer[idx1] = rb->buffer[idx2];
            rb->buffer[idx2] = tmp;
        }
        *outResult = NONE_VAL;
        return true;
    }
    if (strcmp(methodName, "count") == 0) {
        if (argCount < 1) { *outResult = INT_VAL(0); return true; }
        Value target = args[0];
        int matches = 0;
        for (int i = 0; i < rb->count; i++) {
            Value cur = rb->buffer[(rb->head + i) % rb->capacity];
            if (valuesEqual(cur, target)) matches++;
        }
        *outResult = INT_VAL(matches);
        return true;
    }
    if (strcmp(methodName, "index") == 0) {
        if (argCount < 1) { runtimeError("index() takes at least 1 argument"); return false; }
        Value target = args[0];
        for (int i = 0; i < rb->count; i++) {
            Value cur = rb->buffer[(rb->head + i) % rb->capacity];
            if (valuesEqual(cur, target)) {
                *outResult = INT_VAL(i);
                return true;
            }
        }
        runtimeError("ValueError: tuple.index(x): x not in deque");
        return false;
    }
    if (strcmp(methodName, "remove") == 0) {
        if (argCount < 1) { runtimeError("remove() takes exactly 1 argument"); return false; }
        Value target = args[0];
        int targetIdx = -1;
        for (int i = 0; i < rb->count; i++) {
            Value cur = rb->buffer[(rb->head + i) % rb->capacity];
            if (valuesEqual(cur, target)) {
                targetIdx = i;
                break;
            }
        }
        if (targetIdx == -1) {
            runtimeError("ValueError: deque.remove(x): x not in deque");
            return false;
        }
        for (int i = targetIdx; i < rb->count - 1; i++) {
            int curPhys = (rb->head + i) % rb->capacity;
            int nextPhys = (rb->head + i + 1) % rb->capacity;
            rb->buffer[curPhys] = rb->buffer[nextPhys];
        }
        rb->tail = (rb->tail - 1 + rb->capacity) % rb->capacity;
        rb->buffer[rb->tail] = NONE_VAL;
        rb->count--;
        *outResult = NONE_VAL;
        return true;
    }
    if (strcmp(methodName, "copy") == 0) {
        ObjRingBuffer* newRb = newRingBuffer(rb->capacity);
        push(OBJ_VAL(newRb));
        for (int i = 0; i < rb->count; i++) {
            newRb->buffer[i] = rb->buffer[(rb->head + i) % rb->capacity];
        }
        newRb->head = 0;
        newRb->tail = rb->count;
        newRb->count = rb->count;
        ObjDict* newD = newDict();
        push(OBJ_VAL(newD));
        dictSetByCString(newD, "_type", OBJ_VAL(copyString("deque", 5)));
        dictSet(newD, OBJ_VAL(copyString("_rb", 3)), OBJ_VAL(newRb));
        dictSet(newD, OBJ_VAL(copyString("maxlen", 6)), maxlen >= 0 ? INT_VAL(maxlen) : NONE_VAL);
        pop(); pop();
        *outResult = OBJ_VAL(newD);
        return true;
    }
    if (strcmp(methodName, "len") == 0) {
        *outResult = INT_VAL(rb->count);
        return true;
    }
    if (strcmp(methodName, "tolist") == 0 || strcmp(methodName, "to_list") == 0) {
        ObjList* list = newList();
        push(OBJ_VAL(list));
        for (int i = 0; i < rb->count; i++) {
            listAppend(list, rb->buffer[(rb->head + i) % rb->capacity]);
        }
        pop();
        *outResult = OBJ_VAL(list);
        return true;
    }
    return false;
}


// 67. cookies module
static Value cookiesSimpleCookie(int argCount, Value* args) {
    (void)argCount; (void)args;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "_type", OBJ_VAL(copyString("SimpleCookie", 12)));
    pop();
    return OBJ_VAL(d);
}

// 68. random.Random PRNG class
static Value randomRandomClass(int argCount, Value* args) {
    int64_t seed = (argCount >= 1 && IS_INT(args[0])) ? AS_INT(args[0]) : 123456789;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "_type", OBJ_VAL(copyString("Random", 6)));
    dictSet(d, OBJ_VAL(copyString("_seed", 5)), INT_VAL(seed));
    pop();
    return OBJ_VAL(d);
}

bool callRandomDictMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (!IS_DICT(receiver)) return false;
    ObjDict* dict = AS_DICT(receiver);
    Value randTypeVal;
    if (!dictGetByCString(dict, "_type", &randTypeVal) || !IS_STRING(randTypeVal) ||
        strcmp(AS_CSTRING(randTypeVal), "Random") != 0) {
        return false;
    }

    uint64_t state = 42;
    Value stVal;
    if (dictGetByCString(dict, "_seed", &stVal) && IS_INT(stVal)) {
        state = (uint64_t)AS_INT(stVal);
    }

    if (strcmp(methodName, "random") == 0) {
        state = (state * 6364136223846793005ULL) + 1442695040888963407ULL;
        dictSet(dict, OBJ_VAL(copyString("_seed", 5)), INT_VAL((int64_t)state));
        double r = (double)(state >> 11) * (1.0 / 9007199254740992.0);
        *outResult = FLOAT_VAL(r);
        return true;
    }
    if (strcmp(methodName, "randint") == 0) {
        int64_t a = (argCount >= 1 && IS_INT(args[0])) ? AS_INT(args[0]) : 0;
        int64_t b = (argCount >= 2 && IS_INT(args[1])) ? AS_INT(args[1]) : a;
        if (b < a) { int64_t tmp = a; a = b; b = tmp; }
        state = (state * 6364136223846793005ULL) + 1442695040888963407ULL;
        dictSet(dict, OBJ_VAL(copyString("_seed", 5)), INT_VAL((int64_t)state));
        uint64_t range = (uint64_t)(b - a + 1);
        int64_t res = a + (int64_t)(state % (range > 0 ? range : 1));
        *outResult = INT_VAL(res);
        return true;
    }
    if (strcmp(methodName, "choice") == 0) {
        if (argCount >= 1 && IS_LIST(args[0])) {
            ObjList* list = AS_LIST(args[0]);
            if (list->items.count > 0) {
                state = (state * 6364136223846793005ULL) + 1442695040888963407ULL;
                dictSet(dict, OBJ_VAL(copyString("_seed", 5)), INT_VAL((int64_t)state));
                int idx = (int)(state % (uint64_t)list->items.count);
                *outResult = list->items.values[idx];
                return true;
            }
        }
        *outResult = NONE_VAL;
        return true;
    }
    if (strcmp(methodName, "uniform") == 0) {
        double a = (argCount >= 1 && (IS_FLOAT(args[0]) || IS_INT(args[0]))) ? (IS_INT(args[0]) ? (double)AS_INT(args[0]) : AS_FLOAT(args[0])) : 0.0;
        double b = (argCount >= 2 && (IS_FLOAT(args[1]) || IS_INT(args[1]))) ? (IS_INT(args[1]) ? (double)AS_INT(args[1]) : AS_FLOAT(args[1])) : 1.0;
        state = (state * 6364136223846793005ULL) + 1442695040888963407ULL;
        dictSet(dict, OBJ_VAL(copyString("_seed", 5)), INT_VAL((int64_t)state));
        double r = (double)(state >> 11) * (1.0 / 9007199254740992.0);
        *outResult = FLOAT_VAL(a + r * (b - a));
        return true;
    }
    if (strcmp(methodName, "seed") == 0) {
        int64_t s = (argCount >= 1 && IS_INT(args[0])) ? AS_INT(args[0]) : 123456789;
        dictSet(dict, OBJ_VAL(copyString("_seed", 5)), INT_VAL(s));
        *outResult = NONE_VAL;
        return true;
    }
    if (strcmp(methodName, "shuffle") == 0) {
        if (argCount >= 1 && IS_LIST(args[0])) {
            ObjList* list = AS_LIST(args[0]);
            for (int i = list->items.count - 1; i > 0; i--) {
                state = (state * 6364136223846793005ULL) + 1442695040888963407ULL;
                int j = (int)(state % (uint64_t)(i + 1));
                Value tmp = list->items.values[i];
                list->items.values[i] = list->items.values[j];
                list->items.values[j] = tmp;
            }
            dictSet(dict, OBJ_VAL(copyString("_seed", 5)), INT_VAL((int64_t)state));
        }
        *outResult = NONE_VAL;
        return true;
    }
    return false;
}


void registerBuiltinStdlibData(void) {
    ObjModule* calMod = getOrCreateModule("calendar");
    defineNativeInTable(&calMod->globals, "isleap", calendarIsLeapNative, 1);
    defineNativeInTable(&calMod->globals, "weekday", calendarWeekdayNative, -1);

    ObjModule* fnMod = getOrCreateModule("fnmatch");
    defineNativeInTable(&fnMod->globals, "fnmatch", fnmatchFnmatchNative, 2);

    ObjModule* statMod = getOrCreateModule("statistics");
    defineNativeInTable(&statMod->globals, "mean", statisticsMeanNative, 1);
    defineNativeInTable(&statMod->globals, "median", statisticsMedianNative, 1);
    defineNativeInTable(&statMod->globals, "variance", statisticsVarianceNative, 1);
    defineNativeInTable(&statMod->globals, "pvariance", statisticsPvarianceNative, 1);
    defineNativeInTable(&statMod->globals, "stdev", statisticsStdevNative, 1);
    defineNativeInTable(&statMod->globals, "pstdev", statisticsPstdevNative, 1);
    defineNativeInTable(&statMod->globals, "mode", statisticsModeNative, 1);

    ObjModule* colMod = getOrCreateModule("colorsys");
    defineNativeInTable(&colMod->globals, "rgb_to_hsv", colorsysRgbToHsvNative, 3);

    ObjModule* graphMod = getOrCreateModule("graphlib");
    defineNativeInTable(&graphMod->globals, "TopologicalSorter", graphlibTopologicalSorterNative, 0);

    initHeapqModule();

    ObjModule* ipMod = getOrCreateModule("ipaddress");
    defineNativeInTable(&ipMod->globals, "ip_network", ipaddressIpNetworkNative, 1);
    defineNativeInTable(&ipMod->globals, "ip_address", ipaddressIpAddressNative, 1);

    ObjModule* dataMod = getOrCreateModule("dataclasses");
    defineNativeInTable(&dataMod->globals, "dataclass", dataclassDecoratorNative, 1);

    ObjModule* typeMod = getOrCreateModule("typing");
    defineNativeInTable(&typeMod->globals, "Union", typingUnionNative, -1);
    defineNativeInTable(&typeMod->globals, "Any", typingAnyNative, -1);
    defineNativeInTable(&typeMod->globals, "List", typingListNative, -1);
    defineNativeInTable(&typeMod->globals, "Dict", typingDictNative, -1);
    defineNativeInTable(&typeMod->globals, "Tuple", typingTupleNative, -1);
    defineNativeInTable(&typeMod->globals, "Set", typingSetNative, -1);
    defineNativeInTable(&typeMod->globals, "Optional", typingOptionalNative, -1);
    defineNativeInTable(&typeMod->globals, "Callable", typingCallableNative, -1);
    defineNativeInTable(&typeMod->globals, "TypeVar", typingTypeVarNative, -1);
    defineNativeInTable(&typeMod->globals, "Generic", typingGenericNative, -1);
    defineNativeInTable(&typeMod->globals, "Protocol", typingProtocolNative, -1);
    defineNativeInTable(&typeMod->globals, "Literal", typingLiteralNative, -1);
    defineNativeInTable(&typeMod->globals, "Final", typingFinalNative, -1);
    defineNativeInTable(&typeMod->globals, "Sequence", typingSequenceNative, -1);
    defineNativeInTable(&typeMod->globals, "Mapping", typingMappingNative, -1);
    defineNativeInTable(&typeMod->globals, "Iterable", typingIterableNative, -1);

    // Register top typing symbols in vm.globals so they can be used directly without import
    defineNativeInTable(&vm.globals, "Any", typingAnyNative, -1);
    defineNativeInTable(&vm.globals, "List", typingListNative, -1);
    defineNativeInTable(&vm.globals, "Dict", typingDictNative, -1);
    defineNativeInTable(&vm.globals, "Tuple", typingTupleNative, -1);
    defineNativeInTable(&vm.globals, "Optional", typingOptionalNative, -1);
    defineNativeInTable(&vm.globals, "Union", typingUnionNative, -1);
    defineNativeInTable(&vm.globals, "Callable", typingCallableNative, -1);
    defineNativeInTable(&vm.globals, "TypeVar", typingTypeVarNative, -1);

    initItertoolsModule();

    ObjModule* funcMod = getOrCreateModule("functools");
    defineNativeInTable(&funcMod->globals, "reduce", functoolsReduceNative, -1);
    defineNativeInTable(&funcMod->globals, "partial", functoolsPartial, -1);
    defineNativeInTable(&funcMod->globals, "wraps", functoolsWraps, 1);
    defineNativeInTable(&funcMod->globals, "lru_cache", functoolsLruCache, -1);
    defineNativeInTable(&funcMod->globals, "total_ordering", functoolsTotalOrdering, 1);

    ObjModule* collMod = getOrCreateModule("collections");
    defineNativeInTable(&collMod->globals, "Counter", collectionsCounter, 1);
    defineNativeInTable(&collMod->globals, "defaultdict", collectionsDefaultdict, -1);
    defineNativeInTable(&collMod->globals, "OrderedDict", collectionsOrderedDict, -1);
    defineNativeInTable(&collMod->globals, "deque", collectionsDeque, -1);
    defineNativeInTable(&collMod->globals, "namedtuple", collectionsNamedtuple, -1);
    defineNativeInTable(&vm.globals, "deque", collectionsDeque, -1);

    ObjModule* copyMod = getOrCreateModule("copy");
    defineNativeInTable(&copyMod->globals, "copy", copyCopyNative, 1);
    defineNativeInTable(&copyMod->globals, "deepcopy", copyDeepCopyNative, 1);

    ObjModule* ctxMod = getOrCreateModule("contextlib");
    defineNativeInTable(&ctxMod->globals, "closing", contextlibClosing, 1);
    defineNativeInTable(&ctxMod->globals, "nullcontext", contextlibNullContext, -1);
    defineNativeInTable(&ctxMod->globals, "suppress", contextlibSuppress, -1);
    defineNativeInTable(&ctxMod->globals, "contextmanager", contextlibContextManager, 1);

    ObjModule* cookMod = getOrCreateModule("cookies");
    defineNativeInTable(&cookMod->globals, "SimpleCookie", cookiesSimpleCookie, 0);

    ObjModule* randMod = getOrCreateModule("random");
    defineNativeInTable(&randMod->globals, "Random", randomRandomClass, -1);
}
