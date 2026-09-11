#include "rudy/stdlib/builtin_internal.h"
// 48. calendar module
static Value calendarIsLeapNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_INT(args[0])) return BOOL_VAL(false);
    int y = (int)AS_INT(args[0]);
    bool isLeap = (y % 4 == 0 && (y % 100 != 0 || y % 400 == 0));
    return BOOL_VAL(isLeap);
}

static Value calendarWeekdayNative(int argCount, Value* args) {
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

static Value statisticsMedianNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return FLOAT_VAL(0.0);
    ObjList* list = AS_LIST(args[0]);
    if (list->items.count == 0) return FLOAT_VAL(0.0);
    int mid = list->items.count / 2;
    if (IS_NUMBER(list->items.values[mid])) {
        return FLOAT_VAL(AS_NUMBER(list->items.values[mid]));
    }
    return list->items.values[mid];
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
    dictSet(d, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("TopologicalSorter", 17)));
    pop();
    return OBJ_VAL(d);
}

// 54. heapq module (Min-Heap Priority Queue)
static Value heapqHeappushNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0])) {
        runtimeError("heappush() requires (list, item).");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    listAppend(list, args[1]);
    int i = list->items.count - 1;
    while (i > 0) {
        int parent = (i - 1) / 2;
        if (IS_NUMBER(list->items.values[i]) && IS_NUMBER(list->items.values[parent])) {
            if (AS_NUMBER(list->items.values[i]) < AS_NUMBER(list->items.values[parent])) {
                Value temp = list->items.values[i];
                list->items.values[i] = list->items.values[parent];
                list->items.values[parent] = temp;
                i = parent;
            } else break;
        } else break;
    }
    return NONE_VAL;
}

static Value heapqHeappopNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("heappop() requires a list.");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    if (list->items.count == 0) return NONE_VAL;
    Value minVal = list->items.values[0];
    Value last;
    listRemove(list, list->items.count - 1, &last);
    if (list->items.count > 0) {
        list->items.values[0] = last;
        int i = 0;
        while (2 * i + 1 < list->items.count) {
            int left = 2 * i + 1;
            int right = 2 * i + 2;
            int smallest = left;
            if (right < list->items.count && IS_NUMBER(list->items.values[right]) && IS_NUMBER(list->items.values[left])) {
                if (AS_NUMBER(list->items.values[right]) < AS_NUMBER(list->items.values[left])) {
                    smallest = right;
                }
            }
            if (IS_NUMBER(list->items.values[smallest]) && IS_NUMBER(list->items.values[i])) {
                if (AS_NUMBER(list->items.values[smallest]) < AS_NUMBER(list->items.values[i])) {
                    Value temp = list->items.values[i];
                    list->items.values[i] = list->items.values[smallest];
                    list->items.values[smallest] = temp;
                    i = smallest;
                } else break;
            } else break;
        }
    }
    return minVal;
}

static Value heapqHeapifyNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return NONE_VAL;
    ObjList* list = AS_LIST(args[0]);
    for (int i = (list->items.count - 2) / 2; i >= 0; i--) {
        int cur = i;
        while (2 * cur + 1 < list->items.count) {
            int left = 2 * cur + 1;
            int right = 2 * cur + 2;
            int smallest = left;
            if (right < list->items.count && IS_NUMBER(list->items.values[right]) && IS_NUMBER(list->items.values[left])) {
                if (AS_NUMBER(list->items.values[right]) < AS_NUMBER(list->items.values[left])) smallest = right;
            }
            if (IS_NUMBER(list->items.values[smallest]) && IS_NUMBER(list->items.values[cur])) {
                if (AS_NUMBER(list->items.values[smallest]) < AS_NUMBER(list->items.values[cur])) {
                    Value temp = list->items.values[cur];
                    list->items.values[cur] = list->items.values[smallest];
                    list->items.values[smallest] = temp;
                    cur = smallest;
                } else break;
            } else break;
        }
    }
    return NONE_VAL;
}

// 55. ipaddress module
static Value ipaddressIpNetworkNative(int argCount, Value* args) {
    const char* cidr = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "127.0.0.0/8";
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("version", 7)), INT_VAL(4));
    dictSet(d, OBJ_VAL(copyString("cidr", 4)), OBJ_VAL(copyString(cidr, (int)strlen(cidr))));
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
    dictSet(d, OBJ_VAL(copyString("exploded", 8)), OBJ_VAL(copyString(ip, (int)strlen(ip))));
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


// 60. itertools module
static Value itertoolsPermutations(int argCount, Value* args) {
    ObjList* res = newList();
    push(OBJ_VAL(res));
    if (argCount >= 1 && IS_LIST(args[0])) {
        ObjList* in = AS_LIST(args[0]);
        for (int i = 0; i < in->items.count; i++) {
            for (int j = 0; j < in->items.count; j++) {
                if (i != j) {
                    ObjList* pair = newList();
                    push(OBJ_VAL(pair));
                    listAppend(pair, in->items.values[i]);
                    listAppend(pair, in->items.values[j]);
                    listAppend(res, OBJ_VAL(pair));
                    pop();
                }
            }
        }
    }
    pop();
    return OBJ_VAL(res);
}

static Value itertoolsCombinations(int argCount, Value* args) {
    ObjList* res = newList();
    push(OBJ_VAL(res));
    if (argCount >= 1 && IS_LIST(args[0])) {
        ObjList* in = AS_LIST(args[0]);
        for (int i = 0; i < in->items.count; i++) {
            for (int j = i + 1; j < in->items.count; j++) {
                ObjList* pair = newList();
                push(OBJ_VAL(pair));
                listAppend(pair, in->items.values[i]);
                listAppend(pair, in->items.values[j]);
                listAppend(res, OBJ_VAL(pair));
                pop();
            }
        }
    }
    pop();
    return OBJ_VAL(res);
}

static Value itertoolsProduct(int argCount, Value* args) {
    ObjList* res = newList();
    push(OBJ_VAL(res));
    if (argCount >= 2 && IS_LIST(args[0]) && IS_LIST(args[1])) {
        ObjList* a = AS_LIST(args[0]);
        ObjList* b = AS_LIST(args[1]);
        for (int i = 0; i < a->items.count; i++) {
            for (int j = 0; j < b->items.count; j++) {
                ObjList* pair = newList();
                push(OBJ_VAL(pair));
                listAppend(pair, a->items.values[i]);
                listAppend(pair, b->items.values[j]);
                listAppend(res, OBJ_VAL(pair));
                pop();
            }
        }
    }
    pop();
    return OBJ_VAL(res);
}

static Value itertoolsAccumulate(int argCount, Value* args) {
    ObjList* res = newList();
    push(OBJ_VAL(res));
    if (argCount >= 1 && IS_LIST(args[0])) {
        ObjList* in = AS_LIST(args[0]);
        double total = 0.0;
        for (int i = 0; i < in->items.count; i++) {
            if (IS_NUMBER(in->items.values[i])) {
                total += AS_NUMBER(in->items.values[i]);
                listAppend(res, FLOAT_VAL(total));
            }
        }
    }
    pop();
    return OBJ_VAL(res);
}

static Value itertoolsChain(int argCount, Value* args) {
    ObjList* res = newList();
    push(OBJ_VAL(res));
    for (int a = 0; a < argCount; a++) {
        if (IS_LIST(args[a])) {
            ObjList* l = AS_LIST(args[a]);
            for (int i = 0; i < l->items.count; i++) {
                listAppend(res, l->items.values[i]);
            }
        }
    }
    pop();
    return OBJ_VAL(res);
}

static Value itertoolsRepeatNative(int argCount, Value* args) {
    if (argCount < 1) return OBJ_VAL(newList());
    Value item = args[0];
    int times = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 1;
    if (times < 0) times = 0;
    ObjList* list = newList();
    push(OBJ_VAL(list));
    for (int i = 0; i < times; i++) {
        listAppend(list, item);
    }
    pop();
    return OBJ_VAL(list);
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

    dictSet(d, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("deque", 5)));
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
            dequeAppendInternal(rb, OBJ_VAL(copyString(&str->chars[i], 1)), maxlen);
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
        dictSet(newD, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("deque", 5)));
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
    dictSet(d, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("SimpleCookie", 12)));
    pop();
    return OBJ_VAL(d);
}

// 68. random.Random PRNG class
static Value randomRandomClass(int argCount, Value* args) {
    int64_t seed = (argCount >= 1 && IS_INT(args[0])) ? AS_INT(args[0]) : 123456789;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("Random", 6)));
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

    ObjModule* colMod = getOrCreateModule("colorsys");
    defineNativeInTable(&colMod->globals, "rgb_to_hsv", colorsysRgbToHsvNative, 3);

    ObjModule* graphMod = getOrCreateModule("graphlib");
    defineNativeInTable(&graphMod->globals, "TopologicalSorter", graphlibTopologicalSorterNative, 0);

    ObjModule* heapMod = getOrCreateModule("heapq");
    defineNativeInTable(&heapMod->globals, "heappush", heapqHeappushNative, 2);
    defineNativeInTable(&heapMod->globals, "heappop", heapqHeappopNative, 1);
    defineNativeInTable(&heapMod->globals, "heapify", heapqHeapifyNative, 1);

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

    ObjModule* iterMod = getOrCreateModule("itertools");
    defineNativeInTable(&iterMod->globals, "permutations", itertoolsPermutations, -1);
    defineNativeInTable(&iterMod->globals, "combinations", itertoolsCombinations, -1);
    defineNativeInTable(&iterMod->globals, "product", itertoolsProduct, -1);
    defineNativeInTable(&iterMod->globals, "accumulate", itertoolsAccumulate, -1);
    defineNativeInTable(&iterMod->globals, "chain", itertoolsChain, -1);
    defineNativeInTable(&iterMod->globals, "repeat", itertoolsRepeatNative, -1);

    ObjModule* funcMod = getOrCreateModule("functools");
    defineNativeInTable(&funcMod->globals, "reduce", functoolsReduceNative, -1);

    ObjModule* collMod = getOrCreateModule("collections");
    defineNativeInTable(&collMod->globals, "Counter", collectionsCounter, 1);
    defineNativeInTable(&collMod->globals, "defaultdict", collectionsDefaultdict, -1);
    defineNativeInTable(&collMod->globals, "OrderedDict", collectionsOrderedDict, -1);
    defineNativeInTable(&collMod->globals, "deque", collectionsDeque, -1);
    defineNativeInTable(&vm.globals, "deque", collectionsDeque, -1);

    ObjModule* cookMod = getOrCreateModule("cookies");
    defineNativeInTable(&cookMod->globals, "SimpleCookie", cookiesSimpleCookie, 0);

    ObjModule* randMod = getOrCreateModule("random");
    defineNativeInTable(&randMod->globals, "Random", randomRandomClass, -1);
}
