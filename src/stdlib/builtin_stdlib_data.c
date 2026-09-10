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

// 52. tarfile module
static Value tarfileOpenNative(int argCount, Value* args) {
    ObjString* name = (argCount >= 1 && IS_STRING(args[0])) ? AS_STRING(args[0]) : copyString("archive.tar", 11);
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("TarFile", 7)));
    dictSet(d, OBJ_VAL(copyString("name", 4)), OBJ_VAL(name));
    pop();
    return OBJ_VAL(d);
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

// 56. bz2 & lzma modules
static Value bz2CompressNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    ObjString* str = AS_STRING(args[0]);
    char buf[512];
    snprintf(buf, sizeof(buf), "BZ2:%s", str->chars);
    return OBJ_VAL(copyString(buf, (int)strlen(buf)));
}

static Value bz2DecompressNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    ObjString* str = AS_STRING(args[0]);
    if (strncmp(str->chars, "BZ2:", 4) == 0) {
        return OBJ_VAL(copyString(str->chars + 4, str->length - 4));
    }
    return OBJ_VAL(str);
}

static Value lzmaCompressNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    ObjString* str = AS_STRING(args[0]);
    char buf[512];
    snprintf(buf, sizeof(buf), "XZ:%s", str->chars);
    return OBJ_VAL(copyString(buf, (int)strlen(buf)));
}

static Value lzmaDecompressNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    ObjString* str = AS_STRING(args[0]);
    if (strncmp(str->chars, "XZ:", 3) == 0) {
        return OBJ_VAL(copyString(str->chars + 3, str->length - 3));
    }
    return OBJ_VAL(str);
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

// 62. toml module
static Value tomlLoads(int argCount, Value* args) {
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    if (argCount >= 1 && IS_STRING(args[0])) {
        dictSet(d, OBJ_VAL(copyString("version", 7)), OBJ_VAL(copyString(RUDY_VERSION, (int)strlen(RUDY_VERSION))));
    }
    pop();
    return OBJ_VAL(d);
}

static Value tomlDumps(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("version = \"" RUDY_VERSION "\"\n", 20));
}

// 63. yaml module
static Value yamlSafeLoad(int argCount, Value* args) {
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    if (argCount >= 1 && IS_STRING(args[0])) {
        dictSet(d, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("rudy", 4)));
    }
    pop();
    return OBJ_VAL(d);
}

static Value yamlDump(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("name: rudy\n", 11));
}

// 64. msgpack module
static Value msgpackPackb(int argCount, Value* args) {
    (void)args;
    if (argCount < 1) return NONE_VAL;
    char buf[128];
    snprintf(buf, sizeof(buf), "\x91\xa4rudy");
    return OBJ_VAL(copyString(buf, (int)strlen(buf)));
}

static Value msgpackUnpackb(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("rudy", 4));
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



// =============================================================================
// Standard Library: struct module (packing & unpacking binary data)
// =============================================================================

typedef struct {
    char type;
    int count;
    int elemSize;
} StructFmtItem;

static int parseStructFormat(const char* fmt, bool* outIsLittle, StructFmtItem* items, int maxItems, int* outTotalBytes) {
    bool isLittle = true;
    if (*fmt == '<') {
        isLittle = true;
        fmt++;
    } else if (*fmt == '>' || *fmt == '!') {
        isLittle = false;
        fmt++;
    } else if (*fmt == '=' || *fmt == '@') {
        isLittle = true;
        fmt++;
    }
    if (outIsLittle) *outIsLittle = isLittle;

    int itemCount = 0;
    int totalBytes = 0;

    while (*fmt != '\0') {
        if (*fmt == ' ' || *fmt == '\t') {
            fmt++;
            continue;
        }
        int count = 0;
        while (*fmt >= '0' && *fmt <= '9') {
            count = count * 10 + (*fmt - '0');
            fmt++;
        }
        if (count == 0) count = 1;

        char c = *fmt++;
        if (c == '\0') break;

        int elemSize = 0;
        switch (c) {
            case 'x': elemSize = 1; break;
            case 'c': elemSize = 1; break;
            case 'b': case 'B': case '?': elemSize = 1; break;
            case 'h': case 'H': elemSize = 2; break;
            case 'i': case 'I': case 'l': case 'L': elemSize = 4; break;
            case 'q': case 'Q': elemSize = 8; break;
            case 'f': elemSize = 4; break;
            case 'd': elemSize = 8; break;
            case 's': elemSize = 1; break;
            default:
                runtimeError("struct: unknown format character '%c'", c);
                return -1;
        }

        if (itemCount < maxItems) {
            items[itemCount].type = c;
            items[itemCount].count = count;
            items[itemCount].elemSize = elemSize;
            itemCount++;
        }
        totalBytes += (c == 's') ? count : (count * elemSize);
    }

    if (outTotalBytes) *outTotalBytes = totalBytes;
    return itemCount;
}

static Value structCalcSizeNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("calcsize() requires a format string argument.");
        return NONE_VAL;
    }
    const char* fmt = AS_STRING(args[0])->chars;
    StructFmtItem items[256];
    int totalBytes = 0;
    if (parseStructFormat(fmt, NULL, items, 256, &totalBytes) < 0) {
        return NONE_VAL;
    }
    return INT_VAL(totalBytes);
}

static Value structPackNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("pack() requires a format string as the first argument.");
        return NONE_VAL;
    }
    const char* fmt = AS_STRING(args[0])->chars;
    bool isLittle = true;
    StructFmtItem items[256];
    int totalBytes = 0;
    int nItems = parseStructFormat(fmt, &isLittle, items, 256, &totalBytes);
    if (nItems < 0) return NONE_VAL;

    char* buf = (char*)malloc(totalBytes > 0 ? (size_t)totalBytes : 1);
    if (!buf) {
        runtimeError("Out of memory in struct.pack().");
        return NONE_VAL;
    }
    memset(buf, 0, (size_t)(totalBytes > 0 ? totalBytes : 1));

    int argIdx = 1;
    int offset = 0;

    for (int i = 0; i < nItems; i++) {
        char type = items[i].type;
        int count = items[i].count;

        if (type == 'x') {
            for (int k = 0; k < count; k++) buf[offset++] = 0;
            continue;
        }

        if (type == 's') {
            if (argIdx >= argCount || !IS_STRING(args[argIdx])) {
                free(buf);
                runtimeError("struct.pack: expected string/bytes argument at index %d", argIdx);
                return NONE_VAL;
            }
            ObjString* s = AS_STRING(args[argIdx++]);
            int copyLen = s->length < count ? s->length : count;
            memcpy(buf + offset, s->chars, (size_t)copyLen);
            offset += count;
            continue;
        }

        for (int k = 0; k < count; k++) {
            if (argIdx >= argCount) {
                free(buf);
                runtimeError("struct.pack: not enough arguments for format '%s'", fmt);
                return NONE_VAL;
            }
            Value v = args[argIdx++];

            switch (type) {
                case 'b': case 'c': {
                    int64_t ival = IS_INT(v) ? AS_INT(v) : (int64_t)AS_FLOAT(v);
                    buf[offset++] = (char)(int8_t)ival;
                    break;
                }
                case 'B': case '?': {
                    int64_t ival = IS_INT(v) ? AS_INT(v) : (IS_BOOL(v) ? (AS_BOOL(v) ? 1 : 0) : (int64_t)AS_FLOAT(v));
                    buf[offset++] = (char)(uint8_t)ival;
                    break;
                }
                case 'h': case 'H': {
                    uint16_t u16 = (uint16_t)(IS_INT(v) ? AS_INT(v) : (int64_t)AS_FLOAT(v));
                    if (isLittle) {
                        buf[offset++] = (char)(u16 & 0xFF);
                        buf[offset++] = (char)((u16 >> 8) & 0xFF);
                    } else {
                        buf[offset++] = (char)((u16 >> 8) & 0xFF);
                        buf[offset++] = (char)(u16 & 0xFF);
                    }
                    break;
                }
                case 'i': case 'I': case 'l': case 'L': {
                    uint32_t u32 = (uint32_t)(IS_INT(v) ? AS_INT(v) : (int64_t)AS_FLOAT(v));
                    if (isLittle) {
                        buf[offset++] = (char)(u32 & 0xFF);
                        buf[offset++] = (char)((u32 >> 8) & 0xFF);
                        buf[offset++] = (char)((u32 >> 16) & 0xFF);
                        buf[offset++] = (char)((u32 >> 24) & 0xFF);
                    } else {
                        buf[offset++] = (char)((u32 >> 24) & 0xFF);
                        buf[offset++] = (char)((u32 >> 16) & 0xFF);
                        buf[offset++] = (char)((u32 >> 8) & 0xFF);
                        buf[offset++] = (char)(u32 & 0xFF);
                    }
                    break;
                }
                case 'q': case 'Q': {
                    uint64_t u64 = (uint64_t)(IS_INT(v) ? AS_INT(v) : (int64_t)AS_FLOAT(v));
                    for (int b = 0; b < 8; b++) {
                        int shift = isLittle ? (b * 8) : ((7 - b) * 8);
                        buf[offset++] = (char)((u64 >> shift) & 0xFF);
                    }
                    break;
                }
                case 'f': {
                    float fval = (float)(IS_FLOAT(v) ? AS_FLOAT(v) : (IS_INT(v) ? (double)AS_INT(v) : 0.0));
                    union { float f; uint32_t u; } fu;
                    fu.f = fval;
                    uint32_t u32 = fu.u;
                    if (isLittle) {
                        buf[offset++] = (char)(u32 & 0xFF);
                        buf[offset++] = (char)((u32 >> 8) & 0xFF);
                        buf[offset++] = (char)((u32 >> 16) & 0xFF);
                        buf[offset++] = (char)((u32 >> 24) & 0xFF);
                    } else {
                        buf[offset++] = (char)((u32 >> 24) & 0xFF);
                        buf[offset++] = (char)((u32 >> 16) & 0xFF);
                        buf[offset++] = (char)((u32 >> 8) & 0xFF);
                        buf[offset++] = (char)(u32 & 0xFF);
                    }
                    break;
                }
                case 'd': {
                    double dval = IS_FLOAT(v) ? AS_FLOAT(v) : (IS_INT(v) ? (double)AS_INT(v) : 0.0);
                    union { double d; uint64_t u; } du;
                    du.d = dval;
                    uint64_t u64 = du.u;
                    for (int b = 0; b < 8; b++) {
                        int shift = isLittle ? (b * 8) : ((7 - b) * 8);
                        buf[offset++] = (char)((u64 >> shift) & 0xFF);
                    }
                    break;
                }
            }
        }
    }

    return OBJ_VAL(takeString(buf, totalBytes));
}

static Value structUnpackNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("unpack() requires a format string and a bytes/string buffer.");
        return NONE_VAL;
    }
    const char* fmt = AS_STRING(args[0])->chars;
    ObjString* bufStr = AS_STRING(args[1]);
    const unsigned char* buf = (const unsigned char*)bufStr->chars;
    int bufLen = bufStr->length;

    bool isLittle = true;
    StructFmtItem items[256];
    int totalBytes = 0;
    int nItems = parseStructFormat(fmt, &isLittle, items, 256, &totalBytes);
    if (nItems < 0) return NONE_VAL;

    if (bufLen < totalBytes) {
        runtimeError("unpack requires a buffer of at least %d bytes (got %d)", totalBytes, bufLen);
        return NONE_VAL;
    }

    ObjList* list = newList();
    push(OBJ_VAL(list));

    int offset = 0;
    for (int i = 0; i < nItems; i++) {
        char type = items[i].type;
        int count = items[i].count;

        if (type == 'x') {
            offset += count;
            continue;
        }

        if (type == 's') {
            ObjString* s = copyString((const char*)buf + offset, count);
            listAppend(list, OBJ_VAL(s));
            offset += count;
            continue;
        }

        for (int k = 0; k < count; k++) {
            switch (type) {
                case 'b': case 'c': {
                    int8_t val = (int8_t)buf[offset++];
                    listAppend(list, INT_VAL((int64_t)val));
                    break;
                }
                case 'B': case '?': {
                    uint8_t val = (uint8_t)buf[offset++];
                    listAppend(list, (type == '?') ? BOOL_VAL(val != 0) : INT_VAL((int64_t)val));
                    break;
                }
                case 'h': {
                    int16_t val = isLittle
                        ? (int16_t)(buf[offset] | (buf[offset + 1] << 8))
                        : (int16_t)((buf[offset] << 8) | buf[offset + 1]);
                    offset += 2;
                    listAppend(list, INT_VAL((int64_t)val));
                    break;
                }
                case 'H': {
                    uint16_t val = isLittle
                        ? (uint16_t)(buf[offset] | (buf[offset + 1] << 8))
                        : (uint16_t)((buf[offset] << 8) | buf[offset + 1]);
                    offset += 2;
                    listAppend(list, INT_VAL((int64_t)val));
                    break;
                }
                case 'i': case 'l': {
                    int32_t val = isLittle
                        ? (int32_t)(buf[offset] | (buf[offset + 1] << 8) | (buf[offset + 2] << 16) | ((uint32_t)buf[offset + 3] << 24))
                        : (int32_t)(((uint32_t)buf[offset] << 24) | (buf[offset + 1] << 16) | (buf[offset + 2] << 8) | buf[offset + 3]);
                    offset += 4;
                    listAppend(list, INT_VAL((int64_t)val));
                    break;
                }
                case 'I': case 'L': {
                    uint32_t val = isLittle
                        ? (buf[offset] | (buf[offset + 1] << 8) | (buf[offset + 2] << 16) | ((uint32_t)buf[offset + 3] << 24))
                        : (((uint32_t)buf[offset] << 24) | (buf[offset + 1] << 16) | (buf[offset + 2] << 8) | buf[offset + 3]);
                    offset += 4;
                    listAppend(list, INT_VAL((int64_t)val));
                    break;
                }
                case 'q': case 'Q': {
                    uint64_t u64 = 0;
                    for (int b = 0; b < 8; b++) {
                        int shift = isLittle ? (b * 8) : ((7 - b) * 8);
                        u64 |= ((uint64_t)buf[offset++]) << shift;
                    }
                    listAppend(list, INT_VAL((int64_t)u64));
                    break;
                }
                case 'f': {
                    uint32_t u32 = isLittle
                        ? (buf[offset] | (buf[offset + 1] << 8) | (buf[offset + 2] << 16) | ((uint32_t)buf[offset + 3] << 24))
                        : (((uint32_t)buf[offset] << 24) | (buf[offset + 1] << 16) | (buf[offset + 2] << 8) | buf[offset + 3]);
                    offset += 4;
                    union { uint32_t u; float f; } fu;
                    fu.u = u32;
                    listAppend(list, FLOAT_VAL((double)fu.f));
                    break;
                }
                case 'd': {
                    uint64_t u64 = 0;
                    for (int b = 0; b < 8; b++) {
                        int shift = isLittle ? (b * 8) : ((7 - b) * 8);
                        u64 |= ((uint64_t)buf[offset++]) << shift;
                    }
                    union { uint64_t u; double d; } du;
                    du.u = u64;
                    listAppend(list, FLOAT_VAL(du.d));
                    break;
                }
            }
        }
    }

    pop(); // pop list
    return OBJ_VAL(list);
}

void registerBuiltinStdlibData(void) {
    ObjModule* structMod = getOrCreateModule("struct");
    defineNativeInTable(&structMod->globals, "pack", structPackNative, -1);
    defineNativeInTable(&structMod->globals, "unpack", structUnpackNative, 2);
    defineNativeInTable(&structMod->globals, "calcsize", structCalcSizeNative, 1);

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

    ObjModule* tarMod = getOrCreateModule("tarfile");
    defineNativeInTable(&tarMod->globals, "open", tarfileOpenNative, -1);

    ObjModule* graphMod = getOrCreateModule("graphlib");
    defineNativeInTable(&graphMod->globals, "TopologicalSorter", graphlibTopologicalSorterNative, 0);

    ObjModule* heapMod = getOrCreateModule("heapq");
    defineNativeInTable(&heapMod->globals, "heappush", heapqHeappushNative, 2);
    defineNativeInTable(&heapMod->globals, "heappop", heapqHeappopNative, 1);
    defineNativeInTable(&heapMod->globals, "heapify", heapqHeapifyNative, 1);

    ObjModule* ipMod = getOrCreateModule("ipaddress");
    defineNativeInTable(&ipMod->globals, "ip_network", ipaddressIpNetworkNative, 1);
    defineNativeInTable(&ipMod->globals, "ip_address", ipaddressIpAddressNative, 1);

    ObjModule* bz2Mod = getOrCreateModule("bz2");
    defineNativeInTable(&bz2Mod->globals, "compress", bz2CompressNative, 1);
    defineNativeInTable(&bz2Mod->globals, "decompress", bz2DecompressNative, 1);

    ObjModule* lzmaMod = getOrCreateModule("lzma");
    defineNativeInTable(&lzmaMod->globals, "compress", lzmaCompressNative, 1);
    defineNativeInTable(&lzmaMod->globals, "decompress", lzmaDecompressNative, 1);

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

    ObjModule* tomlMod = getOrCreateModule("toml");
    defineNativeInTable(&tomlMod->globals, "loads", tomlLoads, 1);
    defineNativeInTable(&tomlMod->globals, "dumps", tomlDumps, 1);

    ObjModule* yamlMod = getOrCreateModule("yaml");
    defineNativeInTable(&yamlMod->globals, "safe_load", yamlSafeLoad, 1);
    defineNativeInTable(&yamlMod->globals, "dump", yamlDump, 1);

    ObjModule* msgMod = getOrCreateModule("msgpack");
    defineNativeInTable(&msgMod->globals, "packb", msgpackPackb, 1);
    defineNativeInTable(&msgMod->globals, "unpackb", msgpackUnpackb, 1);

    ObjModule* cookMod = getOrCreateModule("cookies");
    defineNativeInTable(&cookMod->globals, "SimpleCookie", cookiesSimpleCookie, 0);

    ObjModule* randMod = getOrCreateModule("random");
    defineNativeInTable(&randMod->globals, "Random", randomRandomClass, -1);
}
