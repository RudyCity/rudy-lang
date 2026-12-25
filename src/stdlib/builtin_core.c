#include "rudy/stdlib/builtin_internal.h"
#include "rudy/core/bigint.h"
#include "rudy/core/utf8.h"
#include "rudy/runtime/vm_internal.h"
#include "rudy/frontend/compiler.h"
#include "rudy/polyglot/python_bridge.h"
#include "rudy/core/exceptions.h"
static Value builtinPrint(int argCount, Value* args) {
    for (int i = 0; i < argCount; i++) {
        printValue(args[i]);
        if (vm.exceptionRaised || vm.frameCount == 0) return NONE_VAL;
        if (i < argCount - 1) printf(" ");
    }
    printf("\n");
    return NONE_VAL;
}

static Value builtinInput(int argCount, Value* args) {
    if (argCount > 0) {
        printValue(args[0]);
        if (vm.exceptionRaised || vm.frameCount == 0) return NONE_VAL;
        fflush(stdout);
    }

    char buffer[4096];
    if (fgets(buffer, sizeof(buffer), stdin) == NULL) {
        return OBJ_VAL(copyString("", 0));
    }

    size_t len = strlen(buffer);
    while (len > 0 && (buffer[len - 1] == '\r' || buffer[len - 1] == '\n')) {
        buffer[--len] = '\0';
    }

    return OBJ_VAL(copyString(buffer, (int)len));
}

static Value builtinLen(int argCount, Value* args) {
    if (argCount != 1) { runtimeError("len() takes exactly 1 argument (%d given).", argCount); return NONE_VAL; }
    Value val = args[0];
    if (IS_STRING(val)) { ObjString* s = AS_STRING(val); return INT_VAL(rudyUtf8Count(objStringChars(s), s->length)); }
    if (IS_BYTES(val)) return INT_VAL(AS_BYTES(val)->length);
    if (IS_BYTEARRAY(val)) return INT_VAL(AS_BYTEARRAY(val)->count);
    if (IS_LIST(val)) return INT_VAL(AS_LIST(val)->items.count);
    if (IS_TUPLE(val)) return INT_VAL(AS_TUPLE(val)->items.count);
    if (IS_SET(val)) return INT_VAL(AS_SET(val)->count);
    if (IS_DICT(val)) {
        ObjDict* d = AS_DICT(val);
        if (d->isPyHandle) {
            int64_t sz = pythonSizeNative(val);
            if (sz >= 0) return INT_VAL(sz);
        }
        Value typeVal;
        if (dictGetByCString(d, "_type", &typeVal) && IS_STRING(typeVal)) {
            const char* ts = AS_CSTRING(typeVal);
            if (strcmp(ts, "Set") == 0) {
                Value elemVal;
                if (dictGetByCString(d, "elements", &elemVal) && IS_DICT(elemVal)) return INT_VAL(AS_DICT(elemVal)->count);
            } else if (strcmp(ts, "deque") == 0) {
                Value rbVal;
                if (dictGetByCString(d, "_rb", &rbVal) && IS_RING_BUFFER(rbVal)) return INT_VAL(AS_RING_BUFFER(rbVal)->count);
            }
        }
        return INT_VAL(d->count);
    }
    if (IS_TENSOR(val)) return INT_VAL(AS_TENSOR(val)->shape[0]);
    if (IS_RECORD(val)) return INT_VAL(AS_RECORD(val)->def->fieldCount);
    if (IS_INSTANCE(val)) {
        int framesBefore = vm.frameCount;
        Value lenRes;
        if (vmInvokeDunder0(val, "__len__", &lenRes)) return lenRes;
        if (vm.exceptionRaised || vm.frameCount < framesBefore) return NONE_VAL;
    }

    runtimeError("Object of this type has no len().");
    return NONE_VAL;
}

/* BigInt-backed Python ints must still satisfy integer-index protocols. */
static bool rangeIndexInt64(Value val, int64_t* out) {
    if (IS_BIGINT(val)) return bigIntToInt64(AS_BIGINT(val), out);
    if (IS_INT(val) || IS_FLOAT(val)) {
        *out = (int64_t)AS_NUMBER(val);
        return true;
    }
    return false;
}

static Value builtinRange(int argCount, Value* args) {
    int64_t start = 0;
    int64_t stop = 0;
    int64_t step = 1;

    if (argCount == 1) {
        if (!rangeIndexInt64(args[0], &stop)) {
            runtimeError("range() stop argument must be a supported integer.");
            return NONE_VAL;
        }
    } else if (argCount == 2) {
        if (!rangeIndexInt64(args[0], &start) || !rangeIndexInt64(args[1], &stop)) {
            runtimeError("range() arguments must be supported integers.");
            return NONE_VAL;
        }
    } else if (argCount == 3) {
        if (!rangeIndexInt64(args[0], &start) || !rangeIndexInt64(args[1], &stop) || !rangeIndexInt64(args[2], &step)) {
            runtimeError("range() arguments must be supported integers.");
            return NONE_VAL;
        }
        if (step == 0) {
            runtimeError("range() step must not be zero.");
            return NONE_VAL;
        }
    } else {
        runtimeError("range() expected 1 to 3 arguments, got %d.", argCount);
        return NONE_VAL;
    }

    ObjList* list = newList();
    push(OBJ_VAL(list));

    int64_t numElements = 0;
    if (step > 0 && start < stop) {
        numElements = (stop - start + step - 1) / step;
    } else if (step < 0 && start > stop) {
        numElements = (start - stop - step - 1) / (-step);
    }

    if (numElements > 0) {
        if (numElements > 100000000) numElements = 100000000;
        list->items.capacity = (int)numElements;
        list->items.values = ALLOCATE(Value, list->items.capacity);
        list->items.count = 0;
        if (step > 0) {
            for (int64_t i = start; i < stop; i += step) {
                list->items.values[list->items.count++] = INT_VAL(i);
            }
        } else {
            for (int64_t i = start; i > stop; i += step) {
                list->items.values[list->items.count++] = INT_VAL(i);
            }
        }
    }

    pop();
    return OBJ_VAL(list);
}

static Value builtinMakeTypeAlias(int argCount, Value* args) {
    if (argCount != 2 || !IS_STRING(args[0]) ||
        (!IS_CLOSURE(args[1]) && !IS_FUNCTION(args[1]))) {
        runtimeError("TypeError: internal type alias factory requires name and resolver.");
        return NONE_VAL;
    }
    return OBJ_VAL(newTypeAlias(AS_STRING(args[0]), args[1]));
}

static Value builtinSentinel(int argCount, Value* args) {
    if (argCount != 1 || !IS_STRING(args[0])) {
        runtimeError("TypeError: sentinel() requires a string name.");
        return NONE_VAL;
    }
    return OBJ_VAL(newSentinel(AS_STRING(args[0])));
}

static Value builtinType(int argCount, Value* args) {
    if (argCount != 1) {
        runtimeError("type() takes exactly 1 argument.");
        return NONE_VAL;
    }

    Value val = args[0];
    const char* typeName = "unknown";

    switch (val.type) {
        case VAL_NONE:  typeName = "NoneType"; break;
        case VAL_UNBOUND: typeName = "unbound"; break;
        case VAL_BOOL:  typeName = "bool"; break;
        case VAL_INT:   typeName = "int"; break;
        case VAL_FLOAT: typeName = "float"; break;
        case VAL_OBJ: {
            switch (OBJ_TYPE(val)) {
                case OBJ_BIGINT:       typeName = "int"; break;
                case OBJ_SENTINEL:     typeName = "sentinel"; break;
                case OBJ_TYPE_ALIAS:   typeName = "TypeAliasType"; break;
                case OBJ_LAZY_MODULE:  typeName = "module"; break;
                case OBJ_STRING:       typeName = "str"; break;
                case OBJ_LIST:         typeName = "list"; break;
                case OBJ_TUPLE:        typeName = "tuple"; break;
                case OBJ_DICT:         typeName = AS_DICT(val)->isFrozen ? "frozendict" : "dict"; break;
                case OBJ_SET:          typeName = "set"; break;
                case OBJ_FUNCTION:
                case OBJ_CLOSURE:      typeName = "function"; break;
                case OBJ_NATIVE:       typeName = "builtin_function"; break;
                case OBJ_FILE:         typeName = "file"; break;
                case OBJ_CLASS:        typeName = "type"; break;
                case OBJ_INSTANCE:     typeName = objStringChars(AS_INSTANCE(val)->klass->name); break;
                case OBJ_BOUND_METHOD: typeName = "method"; break;
                case OBJ_MODULE:       typeName = "module"; break;
                case OBJ_TENSOR:       typeName = "tensor"; break;
                case OBJ_BYTES:        typeName = "bytes"; break;
                case OBJ_BYTEARRAY:    typeName = "bytearray"; break;
                case OBJ_ITERATOR: {
                    ObjIterator* it = AS_ITERATOR(val);
                    typeName = it->kind == RUDY_ITER_ENUMERATE ? "enumerate" :
                               it->kind == RUDY_ITER_ZIP ? "zip" :
                               it->kind == RUDY_ITER_MAP ? "map" :
                               it->kind == RUDY_ITER_FILTER ? "filter" : "list_iterator";
                    break;
                }
                default:               typeName = "object"; break;
            }
            break;
        }
    }

    return OBJ_VAL(copyString(typeName, (int)strlen(typeName)));
}

static Value builtinStr(int argCount, Value* args) {
    if (argCount != 1) {
        runtimeError("str() takes exactly 1 argument.");
        return NONE_VAL;
    }
    Value val = args[0];
    if (IS_INT(val)) {
        int64_t num = AS_INT(val);
        if (num >= 0 && num < SMALL_INT_CACHE_MAX) {
            return OBJ_VAL(vm.smallIntStrs[num]);
        }
        char buf[32];
        int len = fastIntToStr(num, buf);
        return OBJ_VAL(copyDynamicString(buf, len));
    }
    if (IS_STRING(val)) {
        return val;
    }
    if (IS_BOOL(val)) {
        return AS_BOOL(val) ? OBJ_VAL(copyString("True", 4)) : OBJ_VAL(copyString("False", 5));
    }
    if (IS_FLOAT(val)) {
        char buf[64];
        int len = snprintf(buf, sizeof(buf), "%g", AS_FLOAT(val));
        return OBJ_VAL(copyDynamicString(buf, len));
    }
    if (IS_NONE(val)) {
        return OBJ_VAL(copyString("None", 4));
    }

    // Check for __str__ dunder method on class instances
    if (IS_INSTANCE(val)) {
        int framesBefore = vm.frameCount;
        Value strRes = NONE_VAL;
        if (vmInvokeDunder0(val, "__str__", &strRes)) {
            if (vm.exceptionRaised) return NONE_VAL;
            if (!IS_STRING(strRes)) {
                runtimeError("TypeError: __str__ returned non-string");
                return NONE_VAL;
            }
            return strRes;
        }
        if (vm.exceptionRaised || vm.frameCount < framesBefore) return NONE_VAL;
        if (vmInvokeDunder0(val, "__repr__", &strRes)) {
            if (vm.exceptionRaised) return NONE_VAL;
            if (!IS_STRING(strRes)) {
                runtimeError("TypeError: __repr__ returned non-string");
                return NONE_VAL;
            }
            return strRes;
        }
        if (vm.exceptionRaised || vm.frameCount < framesBefore) return NONE_VAL;
    }

    char* str = valueToStringAlloc(val);
    ObjString* objStr = copyDynamicString(str, (int)strlen(str));
    free(str);
    return OBJ_VAL(objStr);
}

/* Defined below for the pair-iterator API; also needed to preserve
 * CPython identity of freshly created, non-cached Python integer objects. */
static bool builtinStrictPython(void);

static Value pythonIntObjectFromBigInt(ObjBigInt* bi) {
    if (!builtinStrictPython()) return bigIntToCanonicalValue(bi);
    int64_t n;
    /* Pinned CPython 3.15.2 caches singleton integers -5 through
       1024 (confirmed experimentally against the official oracle). Other int(str) allocations remain distinct objects even when
       numerically equal. The BigInt object's value semantics, hash, and
       numeric operators are already implemented for any signed int64. */
    if (bigIntToInt64(bi, &n) && n >= -5 && n <= 1024) return INT_VAL(n);
    return OBJ_VAL(bi);
}

static Value builtinInt(int argCount, Value* args) {
    if (argCount != 1) { runtimeError("int() takes exactly 1 argument."); return NONE_VAL; }
    Value val = args[0];
    if (IS_INT(val)) return val;
    if (IS_BIGINT(val)) return val;
    if (IS_FLOAT(val)) {
        int64_t value = (int64_t)AS_FLOAT(val);
        if (!builtinStrictPython() || (value >= -5 && value <= 1024)) return INT_VAL(value);
        return OBJ_VAL(bigIntFromInt64(value));
    }
    if (IS_BOOL(val)) return INT_VAL(AS_BOOL(val) ? 1 : 0);
    if (IS_STRING(val)) {
        ObjBigInt* bi = bigIntFromString(AS_CSTRING(val), -1, 0);
        return pythonIntObjectFromBigInt(bi);
    }
    runtimeError("Cannot convert object to int.");
    return NONE_VAL;
}

static Value builtinFloat(int argCount, Value* args) {
    if (argCount != 1) { runtimeError("float() takes exactly 1 argument."); return NONE_VAL; }
    Value val = args[0];
    if (IS_FLOAT(val)) return val;
    if (IS_BIGINT(val)) return FLOAT_VAL(bigIntToDouble(AS_BIGINT(val)));
    if (IS_INT(val)) return FLOAT_VAL((double)AS_INT(val));
    if (IS_BOOL(val)) return FLOAT_VAL(AS_BOOL(val) ? 1.0 : 0.0);
    if (IS_STRING(val)) return FLOAT_VAL(strtod(AS_CSTRING(val), NULL));
    runtimeError("Cannot convert object to float.");
    return NONE_VAL;
}

static Value builtinBool(int argCount, Value* args) {
    if (argCount != 1) { runtimeError("bool() takes exactly 1 argument."); return NONE_VAL; }
    return BOOL_VAL(isTruthy(args[0]));
}

static Value builtinAbs(int argCount, Value* args) {
    if (argCount != 1) { runtimeError("abs() takes exactly 1 argument."); return NONE_VAL; }
    if (IS_BIGINT(args[0])) return bigIntToCanonicalValue(bigIntAbs(AS_BIGINT(args[0])));
    if (IS_INT(args[0])) {
        int64_t n = AS_INT(args[0]);
        if (n == INT64_MIN) return bigIntToCanonicalValue(bigIntAbs(bigIntFromInt64(INT64_MIN)));
        return INT_VAL(n < 0 ? -n : n);
    }
    if (IS_FLOAT(args[0])) return FLOAT_VAL(fabs(AS_FLOAT(args[0])));
    runtimeError("abs() argument must be a number.");
    return NONE_VAL;
}

/* Expression-iterator adapter for the language's built-in collections and
 * suspended generators. Generator callers keep source GC-protected for the
 * lifetime of iteration. An exhausted generator is distinct from yielded None.
 * Container iteration is snapshot-free; callers must not mutate the source. */
/* M5: concrete native collection/zip/enumerate iterator state.
 * It is GC-traced (ObjIterator.sources) and preserves cursor across next().
 * False denotes exhaustion, NOT a yielded None. */
static bool nativeIteratorRead(ObjIterator* iterator, Value* out);

static bool nativeIteratorReadValue(Value value, Value* out) {
    if (IS_ITERATOR(value)) return nativeIteratorRead(AS_ITERATOR(value), out);
    if (IS_GENERATOR(value)) {
        ObjGenerator* gen = AS_GENERATOR(value);
        if (gen->isCompleted) return false;
        Value callArgs[2] = {value, NONE_VAL};
        Value item = builtinNext(2, callArgs);
        if (vm.exceptionRaised || vm.frameCount == 0 || gen->isCompleted) return false;
        *out = item;
        return true;
    }
    /* User instances implementing __next__ are handled by builtinNext
       directly until the user-defined iterator protocol is generalized. */
    return false;
}

static bool nativeIteratorRead(ObjIterator* iterator, Value* out) {
    if (iterator->completed) return false;
    if (iterator->kind == RUDY_ITER_MAP || iterator->kind == RUDY_ITER_FILTER) {
        if (iterator->sources.count != 2) {
            iterator->completed = true;
            return false;
        }
        Value func = iterator->sources.values[0];
        Value source = iterator->sources.values[1];
        for (;;) {
            Value item;
            if (!nativeIteratorReadValue(source, &item)) {
                if (!vm.exceptionRaised) iterator->completed = true;
                return false;
            }
            /* A yielded value may be new and only held in a C local.
             * Keep it live until vmInvokeCallable and result dispatch end. */
            gcProtectTemp(item);
            Value transformed = IS_NONE(func) && iterator->kind == RUDY_ITER_FILTER
                ? item : vmInvokeCallable(func, 1, &item);
            if (vm.exceptionRaised) {
                gcPopTemps(1);
                return false;
            }
            if (iterator->kind == RUDY_ITER_MAP) {
                *out = transformed;
                gcPopTemps(1);
                return true;
            }
            bool keep = isTruthy(transformed);
            gcPopTemps(1);
            if (keep) {
                *out = item;
                return true;
            }
        }
    }
    if (iterator->kind == RUDY_ITER_ENUMERATE) {
        Value item;
        if (!nativeIteratorReadValue(iterator->sources.values[0], &item)) {
            iterator->completed = true;
            return false;
        }
        /* The input may be a freshly yielded object, not rooted outside C. */
        gcProtectTemp(item);
        ObjTuple* pair = newTuple(2);
        push(OBJ_VAL(pair));
        pair->items.values[0] = INT_VAL(iterator->ordinal++);
        pair->items.values[1] = item;
        *out = OBJ_VAL(pair);
        pop();
        gcPopTemps(1);
        return true;
    }
    if (iterator->kind == RUDY_ITER_ZIP) {
        int n = iterator->sources.count;
        if (n == 0) { iterator->completed = true; return false; }
        ObjTuple* row = newTuple(n);
        push(OBJ_VAL(row));
        for (int i = 0; i < n; ++i) {
            Value value;
            if (!nativeIteratorReadValue(iterator->sources.values[i], &value)) {
                if (vm.exceptionRaised) {
                    /* An exception may already have unwound the VM operand
                       stack into the caller's try handler. Do not pop a
                       stale rooted tuple after this point. */
                    return false;
                }
                if (iterator->ordinal != 0) {
                    if (i != 0) {
                        pop();
                        runtimeError("ValueError: zip() argument %d is shorter than argument 1", i + 1);
                        return false;
                    }
                    /* zip(strict=True) tests remaining sources when the
                       first one is exhausted. Detect longer iterables, while
                       propagating errors thrown by any source iterator. */
                    for (int j = 1; j < n; ++j) {
                        Value surplus;
                        if (nativeIteratorReadValue(iterator->sources.values[j], &surplus)) {
                            pop();
                            runtimeError("ValueError: zip() argument %d is longer than argument 1", j + 1);
                            return false;
                        }
                        if (vm.exceptionRaised) {
                            return false;
                        }
                    }
                }
                iterator->completed = true;
                pop();
                return false;
            }
            row->items.values[i] = value;
        }
        *out = OBJ_VAL(row);
        pop();
        return true;
    }
    if (iterator->sources.count != 1) {
        iterator->completed = true; return false;
    }
    Value source = iterator->sources.values[0];
    if (IS_LIST(source)) {
        ObjList* list = AS_LIST(source);
        if (iterator->cursor >= list->items.count) goto exhausted;
        *out = list->items.values[iterator->cursor++];
        return true;
    }
    if (IS_TUPLE(source)) {
        ObjTuple* tuple = AS_TUPLE(source);
        if (iterator->cursor >= tuple->items.count) goto exhausted;
        *out = tuple->items.values[iterator->cursor++];
        return true;
    }
    if (IS_DICT(source)) {
        ObjDict* dict = AS_DICT(source);
        /* CPython dict iterators capture the initial dictionary size. A
           changed size is a RuntimeError, not exhaustion or another key. */
        if ((int64_t)dict->count != iterator->ordinal) {
            runtimeError("RuntimeError: dictionary changed size during iteration");
            return false;
        }
        while (iterator->cursor < dict->capacity) {
            int idx = (int)iterator->cursor++;
            if (dict->entries[idx].isOccupied && !dict->entries[idx].isTombstone) {
                *out = dict->entries[idx].key;
                return true;
            }
        }
        goto exhausted;
    }
    if (IS_SET(source)) {
        ObjSet* set = AS_SET(source);
        if ((int64_t)set->count != iterator->ordinal) {
            runtimeError("RuntimeError: Set changed size during iteration");
            return false;
        }
        while (iterator->cursor < set->capacity) {
            int idx = (int)iterator->cursor++;
            if (set->entries[idx].isOccupied && !set->entries[idx].isTombstone) {
                *out = set->entries[idx].key;
                return true;
            }
        }
        goto exhausted;
    }
    if (IS_STRING(source)) {
        ObjString* str = AS_STRING(source);
        int pos = (int)iterator->cursor;
        if (pos >= str->length) goto exhausted;
        const char* raw = objStringChars(str);
        int length = rudyUtf8Span(raw + pos, str->length - pos);
        *out = OBJ_VAL(copyString(raw + pos, length));
        iterator->cursor += length;
        return true;
    }
exhausted:
    iterator->completed = true;
    return false;
}

typedef struct {
    Value source;
    int cursor;
} RudyExpressionIterator;

static bool expressionIterSupported(Value source) {
    return IS_GENERATOR(source) || IS_ITERATOR(source) || IS_LIST(source) ||
           IS_TUPLE(source) || IS_SET(source) || IS_DICT(source) || IS_STRING(source);
}

static bool expressionIterNext(RudyExpressionIterator* it, Value* out) {
    Value source = it->source;
    if (IS_ITERATOR(source)) return nativeIteratorRead(AS_ITERATOR(source), out);
    if (IS_GENERATOR(source)) {
        ObjGenerator* gen = AS_GENERATOR(source);
        if (gen->isCompleted) return false;
        Value nextArgs[2] = {source, NONE_VAL};
        Value item = builtinNext(2, nextArgs);
        if (vm.exceptionRaised || vm.frameCount == 0 || gen->isCompleted) return false;
        *out = item;
        return true;
    }
    if (IS_LIST(source)) {
        ObjList* list = AS_LIST(source);
        if (it->cursor >= list->items.count) return false;
        *out = list->items.values[it->cursor++];
        return true;
    }
    if (IS_TUPLE(source)) {
        ObjTuple* tuple = AS_TUPLE(source);
        if (it->cursor >= tuple->items.count) return false;
        *out = tuple->items.values[it->cursor++];
        return true;
    }
    if (IS_SET(source)) {
        ObjSet* set = AS_SET(source);
        while (it->cursor < set->capacity) {
            int i = it->cursor++;
            if (set->entries[i].isOccupied && !set->entries[i].isTombstone) {
                *out = set->entries[i].key;
                return true;
            }
        }
        return false;
    }
    if (IS_DICT(source)) {
        ObjDict* dict = AS_DICT(source);
        while (it->cursor < dict->capacity) {
            int i = it->cursor++;
            if (dict->entries[i].isOccupied && !dict->entries[i].isTombstone) {
                *out = dict->entries[i].key;
                return true;
            }
        }
        return false;
    }
    if (IS_STRING(source)) {
        ObjString* str = AS_STRING(source);
        if (it->cursor >= str->length) return false;
        *out = OBJ_VAL(copyString(&objStringChars(str)[it->cursor++], 1));
        return true;
    }
    return false;
}

static int minMaxOrderCompare(Value left, Value right, bool* comparable) {
    *comparable = true;
    if (IS_NUMBER(left) && IS_NUMBER(right)) {
        double a = AS_NUMBER(left);
        double b = AS_NUMBER(right);
        if (a < b) return -1;
        if (a > b) return 1;
        return 0;
    }
    if (IS_STRING(left) && IS_STRING(right)) {
        ObjString* a = AS_STRING(left);
        ObjString* b = AS_STRING(right);
        int limit = a->length < b->length ? a->length : b->length;
        int cmp = limit > 0 ? memcmp(objStringChars(a), objStringChars(b), (size_t)limit) : 0;
        if (cmp == 0) cmp = (a->length > b->length) - (a->length < b->length);
        return (cmp > 0) - (cmp < 0);
    }
    *comparable = false;
    return 0;
}

static bool minMaxConsider(Value item, Value key, bool useKey, bool wantMax,
                           Value* best, Value* bestKey, bool* hasBest, bool* anchored) {
    if (!*hasBest) {
        *best = item;
        *bestKey = key;
        *hasBest = true;
        push(item);
        push(key);
        *anchored = true;
        return true;
    }
    bool better;
    if (useKey) {
        bool comparable = false;
        int cmp = minMaxOrderCompare(key, *bestKey, &comparable);
        if (!comparable) {
            runtimeError("TypeError: min()/max() key values are not comparable.");
            return false;
        }
        better = wantMax ? cmp > 0 : cmp < 0;
    } else {
        double candidate = AS_NUMBER(key);
        double incumbent = AS_NUMBER(*bestKey);
        better = wantMax ? candidate > incumbent : candidate < incumbent;
    }
    if (better) {
        *best = item;
        *bestKey = key;
        vm.stackTop[-2] = item;
        vm.stackTop[-1] = key;
    }
    return true;
}

Value builtinNumericExtremeWithOptions(int argCount, Value* args, Value keyFn,
                                       bool hasDefault, Value defaultValue, bool wantMax) {
    if (argCount == 0) {
        runtimeError(wantMax ? "max() requires an argument." :
                               "min() requires an argument.");
        return NONE_VAL;
    }
    int framesBefore = vm.frameCount;
    bool useKey = !IS_NONE(keyFn);
    if (useKey && !IS_CLOSURE(keyFn) && !IS_FUNCTION(keyFn) &&
        !IS_NATIVE(keyFn) && !IS_BOUND_METHOD(keyFn)) {
        runtimeError("TypeError: min()/max() key must be callable or None.");
        return NONE_VAL;
    }
    bool iterableMode = argCount == 1 && expressionIterSupported(args[0]);
    if (hasDefault && !iterableMode) {
        runtimeError("TypeError: min()/max() default is only valid with a single iterable.");
        return NONE_VAL;
    }
    int tempRoots = 0;
    if (useKey) {
        gcProtectTemp(keyFn);
        tempRoots++;
    }
    if (hasDefault) {
        gcProtectTemp(defaultValue);
        tempRoots++;
    }
    Value best = NONE_VAL;
    Value bestKey = NONE_VAL;
    bool hasBest = false;
    bool anchored = false;
    if (iterableMode) {
        RudyExpressionIterator it = {.source = args[0], .cursor = 0};
        bool rooted = IS_GENERATOR(args[0]) || IS_STRING(args[0]);
        if (rooted) gcProtectTemp(args[0]);
        Value item;
        while (expressionIterNext(&it, &item)) {
            Value key = item;
            if (useKey) {
                key = vmInvokeCallable(keyFn, 1, &item);
                if (vm.exceptionRaised || vm.frameCount < framesBefore) {
                    if (rooted) gcPopTemps(1);
                    gcPopTemps(tempRoots);
                    return NONE_VAL;
                }
            } else if (!IS_NUMBER(item)) {
                if (rooted) gcPopTemps(1);
                gcPopTemps(tempRoots);
                runtimeError("min/max expects numeric elements.");
                return NONE_VAL;
            }
            if (!minMaxConsider(item, key, useKey, wantMax, &best, &bestKey,
                                &hasBest, &anchored)) {
                if (rooted) gcPopTemps(1);
                gcPopTemps(tempRoots);
                return NONE_VAL;
            }
        }
        if (rooted) gcPopTemps(1);
        if (vm.exceptionRaised || vm.frameCount < framesBefore) {
            gcPopTemps(tempRoots);
            return NONE_VAL;
        }
    } else {
        for (int i = 0; i < argCount; ++i) {
            Value key = args[i];
            if (useKey) {
                key = vmInvokeCallable(keyFn, 1, &args[i]);
                if (vm.exceptionRaised || vm.frameCount < framesBefore) {
                    gcPopTemps(tempRoots);
                    return NONE_VAL;
                }
            } else if (!IS_NUMBER(args[i])) {
                gcPopTemps(tempRoots);
                runtimeError("min/max expects numeric arguments or an iterable.");
                return NONE_VAL;
            }
            if (!minMaxConsider(args[i], key, useKey, wantMax, &best, &bestKey,
                                &hasBest, &anchored)) {
                gcPopTemps(tempRoots);
                return NONE_VAL;
            }
        }
    }
    if (!hasBest && !hasDefault) {
        gcPopTemps(tempRoots);
        runtimeError(wantMax ? "max() arg is an empty sequence." :
                               "min() arg is an empty sequence.");
        return NONE_VAL;
    }
    Value result = hasBest ? best : defaultValue;
    if (anchored) {
        pop();
        pop();
    }
    gcPopTemps(tempRoots);
    return result;
}

static Value builtinNumericExtreme(int argCount, Value* args, bool wantMax) {
    return builtinNumericExtremeWithOptions(argCount, args, NONE_VAL, false, NONE_VAL, wantMax);
}

static Value builtinMin(int argCount, Value* args) {
    return builtinNumericExtreme(argCount, args, false);
}

static Value builtinMax(int argCount, Value* args) {
    return builtinNumericExtreme(argCount, args, true);
}

static Value builtinSum(int argCount, Value* args) {
    if (argCount < 1 || argCount > 2 || !expressionIterSupported(args[0])) {
        runtimeError("sum() expects an iterable and an optional numeric start.");
        return NONE_VAL;
    }
    Value start = (argCount == 2) ? args[1] : INT_VAL(0);
    if (!IS_NUMBER(start)) {
        runtimeError("sum() start must be numeric.");
        return NONE_VAL;
    }
    bool isFloat = IS_FLOAT(start);
    double sumFloat = isFloat ? AS_FLOAT(start) : 0.0;
    int64_t sumInt = isFloat ? 0 : AS_INT(start);
    RudyExpressionIterator it = {.source = args[0], .cursor = 0};
    bool rooted = IS_GENERATOR(args[0]) || IS_STRING(args[0]);
    if (rooted) gcProtectTemp(args[0]);
    Value item;
    while (expressionIterNext(&it, &item)) {
        if (!IS_NUMBER(item)) {
            if (rooted) gcPopTemps(1);
            runtimeError("sum() requires numeric items.");
            return NONE_VAL;
        }
        if (IS_FLOAT(item)) {
            if (!isFloat) { sumFloat = (double)sumInt; isFloat = true; }
            sumFloat += AS_FLOAT(item);
        } else if (isFloat) {
            sumFloat += (double)AS_INT(item);
        } else {
            /* Integer summation uses explicit 2's-complement wrap, avoiding
             * signed-overflow UB. Future checked-arithmetic is out of scope. */
            sumInt = (int64_t)((uint64_t)sumInt + (uint64_t)AS_INT(item));
        }
    }
    if (rooted) gcPopTemps(1);
    return isFloat ? FLOAT_VAL(sumFloat) : INT_VAL(sumInt);
}

static Value builtinRound(int argCount, Value* args) {
    if (argCount < 1 || argCount > 2) { runtimeError("round() takes 1 or 2 arguments."); return NONE_VAL; }
    double val = AS_NUMBER(args[0]);
    int digits = (argCount == 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 0;
    if (digits == 0) return INT_VAL((int64_t)round(val));
    double factor = pow(10.0, digits);
    return FLOAT_VAL(round(val * factor) / factor);
}

Value builtinClock(int argCount, Value* args) {
    (void)argCount; (void)args;
#ifdef _WIN32
    static LARGE_INTEGER freq; static int init = 0;
    if (!init) { QueryPerformanceFrequency(&freq); init = 1; }
    LARGE_INTEGER count; QueryPerformanceCounter(&count);
    return FLOAT_VAL((double)count.QuadPart / (double)freq.QuadPart);
#elif defined(__APPLE__) || defined(__linux__)
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return FLOAT_VAL((double)ts.tv_sec + (double)ts.tv_nsec * 1e-9);
#else
    return FLOAT_VAL((double)clock() / CLOCKS_PER_SEC);
#endif
}

Value builtinTime(int argCount, Value* args) {
    (void)argCount; (void)args;
#ifdef _WIN32
    FILETIME ft; GetSystemTimeAsFileTime(&ft);
    ULARGE_INTEGER u; u.LowPart = ft.dwLowDateTime; u.HighPart = ft.dwHighDateTime;
    return FLOAT_VAL((double)(u.QuadPart - 116444736000000000ULL) / 1e7);
#elif defined(__APPLE__) || defined(__linux__)
    struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts);
    return FLOAT_VAL((double)ts.tv_sec + (double)ts.tv_nsec * 1e-9);
#else
    return FLOAT_VAL((double)time(NULL));
#endif
}

static Value builtinOpen(int argCount, Value* args) {
    if (argCount < 1) { runtimeError("open() requires at least 1 argument."); return NONE_VAL; }
    if (!IS_STRING(args[0])) { runtimeError("open() path must be a string."); return NONE_VAL; }
    const char* path = AS_CSTRING(args[0]);
    const char* mode = "r";
    const char* encoding = NULL;

    if (argCount >= 2 && IS_STRING(args[1])) {
        mode = AS_CSTRING(args[1]);
    }
    if (argCount >= 4 && IS_STRING(args[3])) {
        encoding = AS_CSTRING(args[3]);
    } else if (argCount >= 3 && IS_STRING(args[2])) {
        encoding = AS_CSTRING(args[2]);
    }

    // Validate mode to prevent MSVC CRT invalid parameter crash
    const char* validModes[] = {
        "r", "w", "a", "x",
        "rb", "wb", "ab", "xb",
        "r+", "w+", "a+", "x+",
        "rb+", "wb+", "ab+", "xb+", "r+b", "w+b", "a+b", "x+b",
        "rt", "wt", "at", "xt",
        "rt+", "wt+", "at+", "xt+", "r+t", "w+t", "a+t", "x+t",
        NULL
    };
    bool valid = false;
    for (int i = 0; validModes[i] != NULL; i++) {
        if (strcmp(mode, validModes[i]) == 0) {
            valid = true;
            break;
        }
    }
    if (!valid) {
        runtimeError("ValueError: invalid mode: '%s'", mode);
        return NONE_VAL;
    }

    FILE* file = fopen(path, mode);
    if (file == NULL) {
        runtimeError("Could not open file '%s'.", path);
        return NONE_VAL;
    }
    setvbuf(file, NULL, _IOFBF, 65536);
    ObjFile* objFile = newFile(file, path, mode);
    if (encoding != NULL) {
        if (objFile->encoding) free(objFile->encoding);
        objFile->encoding = _strdup(encoding);
    }
    return OBJ_VAL(objFile);
}

static Value builtinReadFile(int argCount, Value* args) {
    if (argCount != 1 || !IS_STRING(args[0])) {
        runtimeError("readFile() takes 1 string argument.");
        return NONE_VAL;
    }
    const char* path = AS_CSTRING(args[0]);

#ifdef _WIN32
    HANDLE hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (hFile != INVALID_HANDLE_VALUE) {
        LARGE_INTEGER liSize;
        if (GetFileSizeEx(hFile, &liSize) && liSize.QuadPart >= 0) {
            DWORD size = (DWORD)liSize.QuadPart;
            char* buffer = ALLOCATE(char, size + 1);
            DWORD bytesRead = 0;
            if (ReadFile(hFile, buffer, size, &bytesRead, NULL)) {
                buffer[bytesRead] = '\0';
                CloseHandle(hFile);
                return OBJ_VAL(takeDynamicString(buffer, (int)bytesRead));
            }
            FREE_ARRAY(char, buffer, size + 1);
        }
        CloseHandle(hFile);
    }
#endif

    FILE* file = fopen(path, "rb");
    if (file == NULL) {
        runtimeError("Could not open file '%s'.", path);
        return NONE_VAL;
    }
    fseek(file, 0L, SEEK_END);
    long sizeSigned = ftell(file);
    rewind(file);
    if (sizeSigned < 0) {
        fclose(file);
        return OBJ_VAL(copyString("", 0));
    }
    size_t size = (size_t)sizeSigned;

    char* buffer = ALLOCATE(char, size + 1);
    size_t bytes = fread(buffer, sizeof(char), size, file);
    buffer[bytes] = '\0';
    fclose(file);
    return OBJ_VAL(takeDynamicString(buffer, (int)bytes));
}

static Value builtinWriteFile(int argCount, Value* args) {
    if (argCount != 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("writeFile() takes 2 string arguments.");
        return NONE_VAL;
    }
    const char* path = AS_CSTRING(args[0]);
    ObjString* content = AS_STRING(args[1]);

#ifdef _WIN32
    HANDLE hFile = CreateFileA(path, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hFile != INVALID_HANDLE_VALUE) {
        DWORD bytesWritten = 0;
        WriteFile(hFile, objStringChars(content), (DWORD)content->length, &bytesWritten, NULL);
        CloseHandle(hFile);
        return BOOL_VAL(true);
    }
#endif

    FILE* file = fopen(path, "wb");
    if (file == NULL) {
        runtimeError("Could not open file '%s' for writing.", path);
        return NONE_VAL;
    }
    setvbuf(file, NULL, _IOFBF, 65536);
    fwrite(objStringChars(content), sizeof(char), content->length, file);
    fclose(file);
    return BOOL_VAL(true);
}

static Value builtinAppendFile(int argCount, Value* args) {
    if (argCount != 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("appendFile() takes 2 string arguments.");
        return NONE_VAL;
    }
    const char* path = AS_CSTRING(args[0]);
    ObjString* content = AS_STRING(args[1]);

#ifdef _WIN32
    HANDLE hFile = CreateFileA(path, FILE_APPEND_DATA, FILE_SHARE_READ, NULL, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hFile != INVALID_HANDLE_VALUE) {
        SetFilePointer(hFile, 0, NULL, FILE_END);
        DWORD bytesWritten = 0;
        WriteFile(hFile, objStringChars(content), (DWORD)content->length, &bytesWritten, NULL);
        CloseHandle(hFile);
        return BOOL_VAL(true);
    }
#endif

    FILE* file = fopen(path, "ab");
    if (file == NULL) {
        runtimeError("Could not open file '%s' for appending.", path);
        return NONE_VAL;
    }
    setvbuf(file, NULL, _IOFBF, 65536);
    fwrite(objStringChars(content), sizeof(char), content->length, file);
    fclose(file);
    return BOOL_VAL(true);
}

static Value builtinExit(int argCount, Value* args) {
    int code = 0;
    if (argCount >= 1 && IS_INT(args[0])) code = (int)AS_INT(args[0]);
    exit(code);
#if !defined(_MSC_VER)
    return NONE_VAL;
#endif
}

/* Resume a suspended native generator with the value of the previous
 * yield expression. next() sends None. send(value) supplies value. */
static Value resumeNativeGenerator(ObjGenerator* gen, Value receiver,
                                   Value sendValue, bool hasDefault, Value defaultValue) {
    if (gen->isCompleted) {
        if (hasDefault) return defaultValue;
        runtimeError("StopIteration: generator is exhausted.");
        return NONE_VAL;
    }
    if (vm.frameCount == FRAMES_MAX) {
        runtimeError("Stack overflow while resuming generator.");
        return NONE_VAL;
    }
    CallFrame* frame = &vm.frames[vm.frameCount++];
    frame->closure = gen->closure;
    frame->generator = gen;
    frame->ip = gen->closure->function->chunk.code + gen->ipOffset;
    frame->slots = vm.stackTop;
    frame->globals = (gen->closure->module != NULL) ? &gen->closure->module->globals : &vm.globals;
    gcProtectTemp(receiver); /* KI-27 (T33): the generator may live in an unrooted
                               * C local (builtinList loop); OP_YIELD growth
                               * would free frameSlots mid-realloc */
    if (gen->frameSlots != NULL) {
        for (int i = 0; i < gen->slotCount; i++) push(gen->frameSlots[i]);
    } else {
        push(OBJ_VAL(gen));
        for (int i = 1; i < gen->closure->function->arity; i++) push(NONE_VAL);
    }
    if (gen->ipOffset != 0) push(sendValue);
    InterpretResult res = run();
    gcPopTemps(1); /* KI-27 (T33) */
    if (res == INTERPRET_OK) {
        Value yielded = pop();
        if (!gen->isCompleted) return yielded;
        if (hasDefault) return defaultValue;
        runtimeError("StopIteration: generator is exhausted.");
        return NONE_VAL;
    }
    if (hasDefault) return defaultValue;
    return NONE_VAL;
}

Value builtinNext(int argc, Value* args) {
    if (argc < 1 || argc > 2) {
        runtimeError("TypeError: next() takes 1 or 2 arguments.");
        return NONE_VAL;
    }
    if (IS_ITERATOR(args[0])) {
        Value item = NONE_VAL;
        if (nativeIteratorRead(AS_ITERATOR(args[0]), &item)) return item;
        if (vm.exceptionRaised) return NONE_VAL;
        if (argc == 2) return args[1];
        runtimeError("StopIteration: iterator is exhausted.");
        return NONE_VAL;
    }
    if (IS_INSTANCE(args[0])) {
        ObjInstance* inst = AS_INSTANCE(args[0]);
        ObjString* nextName = copyString("__next__", 8);
        Value m = NONE_VAL;
        for (int _i = 0; _i < inst->klass->mroCount; _i++) {
            ObjClass* k = inst->klass->mro[_i];
            if (tableGet(&k->methods, nextName, &m)) {
                Value* before = vm.stackTop;
                int savedHandlers = vm.tryHandlerCount;
                bool tempInstalled = false;
                if (vm.tryHandlerCount < TRY_HANDLERS_MAX) {
                    TryHandler* h = &vm.tryHandlers[vm.tryHandlerCount++];
                    h->frameIndex = vm.frameCount;
                    h->catchIp = NULL;
                    h->stackTop = before;
                    h->activeExceptionCount = vm.activeExceptionCount;
                    h->exType = copyString("StopIteration", 13);
                    tempInstalled = true;
                }
                Value res = NONE_VAL;
                bool ok = false;
                if (IS_NATIVE(m)) {
                    ok = vmInvokeDunder0(args[0], "__next__", &res);
                } else {
                    push(args[0]);
                    ok = callValue(m, 0) && run() == INTERPRET_OK;
                    if (ok) res = pop();
                }
                bool consumedStopIteration =
                    tempInstalled && vm.exceptionRaised && vm.frameCount > 0 &&
                    vm.tryHandlerCount == savedHandlers;
                if (vm.tryHandlerCount > savedHandlers) vm.tryHandlerCount = savedHandlers;
                if (ok && !vm.exceptionRaised) return res;
                if (vm.exceptionRaised && !consumedStopIteration) {
                    /* The exception belongs to an enclosing handler (or was
                     * already reported as unhandled). Its frame, stack and
                     * handler state must be left untouched. */
                    return NONE_VAL;
                }
                if (!ok && vm.frameCount == 0) return NONE_VAL;
                if (!consumedStopIteration) return NONE_VAL;
                while (vm.stackTop > before) pop();
                vm.exceptionRaised = false;
                if (argc >= 2) return args[1];
                runtimeError("StopIteration: iterator is exhausted.");
                return NONE_VAL;
            }
        }
    }
    if (!IS_GENERATOR(args[0])) {
        runtimeError("next() requires a generator or iterator object.");
        return NONE_VAL;
    }
    Value defaultValue = argc == 2 ? args[1] : NONE_VAL;
    return resumeNativeGenerator(AS_GENERATOR(args[0]), args[0], NONE_VAL,
                                 argc == 2, defaultValue);
}

Value builtinGeneratorSend(int argc, Value* args) {
    if (argc != 2 || !IS_GENERATOR(args[0])) {
        runtimeError("TypeError: generator.send() requires a generator and a value.");
        return NONE_VAL;
    }
    ObjGenerator* gen = AS_GENERATOR(args[0]);
    if (gen->ipOffset == 0 && !IS_NONE(args[1]) && !gen->isCompleted) {
        runtimeError("TypeError: can't send non-None value to a just-started generator");
        return NONE_VAL;
    }
    return resumeNativeGenerator(gen, args[0], args[1], false, NONE_VAL);
}

static Value builtinIter(int argc, Value* args) {
    if (argc != 1) {
        runtimeError("TypeError: iter() requires exactly 1 argument.");
        return NONE_VAL;
    }
    Value v = args[0];
    if (IS_GENERATOR(v) || IS_ITERATOR(v)) return v;
    if (IS_INSTANCE(v)) {
        Value it = NONE_VAL;
        if (vmInvokeDunder0(v, "__iter__", &it)) return it;
        if (vm.exceptionRaised) return NONE_VAL;
        runtimeError("TypeError: object is not iterable.");
        return NONE_VAL;
    }
    if (IS_LIST(v) || IS_TUPLE(v) || IS_DICT(v) || IS_SET(v) || IS_STRING(v)) {
        ObjIterator* it = newIterator(RUDY_ITER_COLLECTION);
        push(OBJ_VAL(it));
        writeValueArray(&it->sources, v);
        /* ordinal is only used by RUDY_ITER_ENUMERATE outside collection
           mode, so reuse it to capture the expected collection size. */
        if (IS_DICT(v)) it->ordinal = AS_DICT(v)->count;
        else if (IS_SET(v)) it->ordinal = AS_SET(v)->count;
        pop();
        return OBJ_VAL(it);
    }
    runtimeError("TypeError: object is not iterable.");
    return NONE_VAL;
}

Value builtinBytes(int argCount, Value* args) {
    if (argCount == 0) {
        return OBJ_VAL(allocateBytes(NULL, 0));
    }
    Value arg = args[0];
    if (IS_INT(arg)) {
        int length = (int)AS_NUMBER(arg);
        if (length < 0) { runtimeError("ValueError: negative count"); return NONE_VAL; }
        return OBJ_VAL(allocateBytes(NULL, length));
    } else if (IS_STRING(arg)) {
        ObjString* str = AS_STRING(arg);
        return OBJ_VAL(allocateBytes((const uint8_t*)objStringChars(str), str->length));
    } else if (IS_BYTES(arg)) {
        ObjBytes* src = AS_BYTES(arg);
        return OBJ_VAL(allocateBytes(src->bytes, src->length));
    } else if (IS_BYTEARRAY(arg)) {
        ObjByteArray* src = AS_BYTEARRAY(arg);
        return OBJ_VAL(allocateBytes(src->bytes, src->count));
    } else if (IS_LIST(arg)) {
        ObjList* list = AS_LIST(arg);
        ObjBytes* b = allocateBytes(NULL, list->items.count);
        for (int i = 0; i < list->items.count; i++) {
            b->bytes[i] = (uint8_t)AS_NUMBER(list->items.values[i]);
        }
        return OBJ_VAL(b);
    }
    { runtimeError("TypeError: cannot convert argument to bytes"); return NONE_VAL; }
}


Value builtinComplex(int argCount, Value* args) {
    if (argCount == 0) return OBJ_VAL(allocateComplex(0.0, 0.0));
    if (argCount == 1) {
        if (IS_NUMBER(args[0])) return OBJ_VAL(allocateComplex(AS_NUMBER(args[0]), 0.0));
        if (IS_COMPLEX(args[0])) return args[0];
        runtimeError("complex() arg must be a string or a number");
        return NONE_VAL;
    }
    if (argCount == 2) {
        if (IS_NUMBER(args[0]) && IS_NUMBER(args[1])) return OBJ_VAL(allocateComplex(AS_NUMBER(args[0]), AS_NUMBER(args[1])));
        runtimeError("complex() args must be numbers");
        return NONE_VAL;
    }
    runtimeError("complex() takes at most 2 arguments");
    return NONE_VAL;
}

Value builtinByteArray(int argCount, Value* args) {
    if (argCount == 0) {
        return OBJ_VAL(allocateByteArray(0));
    }
    Value arg = args[0];
    if (IS_INT(arg)) {
        int length = (int)AS_NUMBER(arg);
        if (length < 0) { runtimeError("ValueError: negative count"); return NONE_VAL; }
        ObjByteArray* ba = allocateByteArray(length);
        ba->count = length;
        return OBJ_VAL(ba);
    } else if (IS_STRING(arg)) {
        ObjString* str = AS_STRING(arg);
        ObjByteArray* ba = allocateByteArray(str->length);
        ba->count = str->length;
        memcpy(ba->bytes, objStringChars(str), str->length);
        return OBJ_VAL(ba);
    } else if (IS_BYTES(arg)) {
        ObjBytes* src = AS_BYTES(arg);
        ObjByteArray* ba = allocateByteArray(src->length);
        ba->count = src->length;
        if (src->length > 0) memcpy(ba->bytes, src->bytes, src->length);
        return OBJ_VAL(ba);
    } else if (IS_BYTEARRAY(arg)) {
        ObjByteArray* src = AS_BYTEARRAY(arg);
        ObjByteArray* ba = allocateByteArray(src->count);
        ba->count = src->count;
        if (src->count > 0) memcpy(ba->bytes, src->bytes, src->count);
        return OBJ_VAL(ba);
    } else if (IS_LIST(arg)) {
        ObjList* list = AS_LIST(arg);
        ObjByteArray* ba = allocateByteArray(list->items.count);
        ba->count = list->items.count;
        for (int i = 0; i < list->items.count; i++) {
            ba->bytes[i] = (uint8_t)AS_NUMBER(list->items.values[i]);
        }
        return OBJ_VAL(ba);
    }
    { runtimeError("TypeError: cannot convert argument to bytearray"); return NONE_VAL; }
}

Value builtinList(int argCount, Value* args) {
    ObjList* list = newList();
    push(OBJ_VAL(list));
    if (argCount >= 1) {
        Value v = args[0];
        if (IS_LIST(v)) {
            ObjList* src = AS_LIST(v);
            for (int i = 0; i < src->items.count; i++) listAppend(list, src->items.values[i]);
        } else if (IS_STRING(v)) {
            ObjString* s = AS_STRING(v);
            for (int i = 0; i < s->length; i++) listAppend(list, OBJ_VAL(copyString(&objStringChars(s)[i], 1)));
        } else if (IS_DICT(v)) {
            ObjDict* d = AS_DICT(v);
            for (int i = 0; i < d->capacity; i++) {
                if (d->entries[i].isOccupied && !d->entries[i].isTombstone) listAppend(list, d->entries[i].key);
            }
        } else if (IS_SET(v)) {
            /* Set bitwise operators already yield proper sets; list(set)
               must iterate occupied keys instead of returning []. */
            ObjSet* source = AS_SET(v);
            for (int i = 0; i < source->capacity; ++i) {
                if (source->entries[i].isOccupied && !source->entries[i].isTombstone) {
                    listAppend(list, source->entries[i].key);
                }
            }
        } else if (IS_ITERATOR(v)) {
            ObjIterator* it = AS_ITERATOR(v);
            Value item = NONE_VAL;
            while (nativeIteratorRead(it, &item)) {
                gcProtectTemp(item);
                listAppend(list, item);
                gcPopTemps(1);
            }
            if (vm.exceptionRaised || vm.frameCount == 0) {
                /* The error handler has already restored the operand stack;
                   do not pop the previously rooted output list. */
                return NONE_VAL;
            }
        } else if (IS_GENERATOR(v)) {
            ObjGenerator* gen = AS_GENERATOR(v);
            while (!gen->isCompleted) {
                Value nextArgs[2] = {v, NONE_VAL};
                Value item = builtinNext(2, nextArgs);
                if (vm.exceptionRaised || vm.frameCount == 0) return NONE_VAL;
                if (!gen->isCompleted) listAppend(list, item);
            }
        } else if (IS_INSTANCE(v)) {
            Value it = builtinIter(1, &v);
            if (vm.exceptionRaised || vm.frameCount == 0) return NONE_VAL;
            if (IS_GENERATOR(it)) {
                push(it); /* KI-27 (T33): root the iterator across listAppend growths */
                ObjGenerator* gen = AS_GENERATOR(it);
                while (!gen->isCompleted) {
                    Value nextArgs[2] = {it, NONE_VAL};
                    Value item = builtinNext(2, nextArgs);
                    if (vm.exceptionRaised || vm.frameCount == 0) return NONE_VAL;
                    if (!gen->isCompleted) listAppend(list, item);
                }
                pop();
            } else if (IS_LIST(it) && it.as.obj != (Obj*)list) {
                ObjList* src = AS_LIST(it);
                for (int i = 0; i < src->items.count; i++) listAppend(list, src->items.values[i]);
            } else if (IS_INSTANCE(it)) {
                Value sentinel = OBJ_VAL(copyString("__STOP__", 8));
                push(sentinel);
                push(it); /* KI-27 (T33): root the iterator across the loop */
                for (;;) {
                    Value callArgs[2] = { it, sentinel };
                    Value item = builtinNext(2, callArgs);
                    if (vm.exceptionRaised || vm.frameCount == 0) return NONE_VAL;
                    if (valuesEqual(item, sentinel)) break;
                    listAppend(list, item);
                }
                pop();
                pop();
            }
        }
    }
    pop();
    return OBJ_VAL(list);
}

static Value builtinDict(int argCount, Value* args);
static Value builtinFrozendict(int argCount, Value* args) {
    if (argCount > 1) {
        runtimeError("TypeError: frozendict() accepts at most one positional argument.");
        return NONE_VAL;
    }
    if (argCount == 1 && !IS_DICT(args[0]) && !IS_LIST(args[0]) && !IS_TUPLE(args[0])) {
        runtimeError("TypeError: frozendict() expects a mapping or sequence of pairs.");
        return NONE_VAL;
    }
    Value result = builtinDict(argCount, args);
    if (vm.exceptionRaised || !IS_DICT(result)) return NONE_VAL;
    push(result);
    AS_DICT(result)->isFrozen = true;
    pop();
    return result;
}

static Value builtinDict(int argCount, Value* args) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    if (argCount >= 1) {
        Value v = args[0];
        if (IS_DICT(v)) {
            ObjDict* src = AS_DICT(v);
            for (int i = 0; i < src->capacity; i++) {
                if (src->entries[i].isOccupied && !src->entries[i].isTombstone) dictSet(dict, src->entries[i].key, src->entries[i].value);
            }
        } else if (IS_LIST(v) || IS_TUPLE(v) || IS_GENERATOR(v)) {
            if (IS_GENERATOR(v)) gcProtectTemp(v);
            ObjList* src = IS_LIST(v) ? AS_LIST(v) : NULL;
            ObjTuple* tup = IS_TUPLE(v) ? AS_TUPLE(v) : NULL;
            int index = 0;
            for (;;) {
                Value item;
                if (src || tup) {
                    ValueArray* items = src ? &src->items : &tup->items;
                    if (index >= items->count) break;
                    item = items->values[index++];
                } else {
                    if (AS_GENERATOR(v)->isCompleted) break;
                    Value nextArgs[2] = {v, NONE_VAL};
                    item = builtinNext(2, nextArgs);
                    if (vm.exceptionRaised || vm.frameCount == 0) {
                        gcPopTemps(1);
                        return NONE_VAL;
                    }
                    if (AS_GENERATOR(v)->isCompleted) break;
                }
                if (IS_LIST(item)) {
                    ObjList* pair = AS_LIST(item);
                    if (pair->items.count >= 2) dictSet(dict, pair->items.values[0], pair->items.values[1]);
                } else if (IS_TUPLE(item)) {
                    ObjTuple* pair = AS_TUPLE(item);
                    if (pair->items.count >= 2) dictSet(dict, pair->items.values[0], pair->items.values[1]);
                }
            }
            if (IS_GENERATOR(v)) gcPopTemps(1);
        }
    }
    pop();
    return OBJ_VAL(dict);
}

static Value builtinTuple(int argCount, Value* args) {
    if (argCount == 0) {
        return OBJ_VAL(newTuple(0));
    }
    if (argCount == 1) {
        if (IS_LIST(args[0])) {
            ObjList* list = AS_LIST(args[0]);
            ObjTuple* tuple = newTuple(list->items.count);
            for (int i = 0; i < list->items.count; i++) {
                tuple->items.values[i] = list->items.values[i];
            }
            return OBJ_VAL(tuple);
        }
        if (IS_TUPLE(args[0])) {
            return args[0];
        }
        if (IS_SET(args[0])) {
            ObjSet* set = AS_SET(args[0]);
            ObjTuple* tuple = newTuple(set->count);
            int idx = 0;
            for (int i = 0; i < set->capacity; i++) {
                if (set->entries[i].isOccupied && !set->entries[i].isTombstone) {
                    tuple->items.values[idx++] = set->entries[i].key;
                }
            }
            return OBJ_VAL(tuple);
        }
        if (IS_STRING(args[0])) {
            ObjString* str = AS_STRING(args[0]);
            ObjTuple* tuple = newTuple(str->length);
            for (int i = 0; i < str->length; i++) {
                tuple->items.values[i] = OBJ_VAL(copyString(&objStringChars(str)[i], 1));
            }
            return OBJ_VAL(tuple);
        }
    }
    return OBJ_VAL(newTuple(0));
}

static Value builtinSet(int argCount, Value* args) {
    ObjSet* set = newSet();
    push(OBJ_VAL(set));

    if (argCount >= 1) {
        if (IS_LIST(args[0])) {
            ObjList* list = AS_LIST(args[0]);
            for (int i = 0; i < list->items.count; i++) setSet(set, list->items.values[i]);
        } else if (IS_TUPLE(args[0])) {
            ObjTuple* tuple = AS_TUPLE(args[0]);
            for (int i = 0; i < tuple->items.count; i++) setSet(set, tuple->items.values[i]);
        } else if (IS_GENERATOR(args[0])) {
            Value genVal = args[0];
            ObjGenerator* gen = AS_GENERATOR(genVal);
            gcProtectTemp(genVal);
            while (!gen->isCompleted) {
                Value nextArgs[2] = {genVal, NONE_VAL};
                Value item = builtinNext(2, nextArgs);
                if (vm.exceptionRaised || vm.frameCount == 0) {
                    gcPopTemps(1);
                    return NONE_VAL;
                }
                if (!gen->isCompleted) setSet(set, item);
            }
            gcPopTemps(1);
        } else if (IS_SET(args[0])) {
            ObjSet* src = AS_SET(args[0]);
            for (int i = 0; i < src->capacity; i++) {
                if (src->entries[i].isOccupied && !src->entries[i].isTombstone) {
                    setSet(set, src->entries[i].key);
                }
            }
        } else if (IS_STRING(args[0])) {
            ObjString* str = AS_STRING(args[0]);
            for (int i = 0; i < str->length; i++) setSet(set, OBJ_VAL(copyString(&objStringChars(str)[i], 1)));
        }
    }
    pop(); // set
    return OBJ_VAL(set);
}

/* Preserve the public Rudy .rdy API: historically enumerate/zip produce
 * lists of list rows. Strict Python (.py/--python) gets a stateful iterator. */
static bool builtinStrictPython(void) {
    return vm.frameCount > 0 && vm.frames[vm.frameCount - 1].closure != NULL &&
           vm.frames[vm.frameCount - 1].closure->function->isPythonDialect;
}

static Value legacyPairIteratorToList(Value iteratorValue) {
    gcProtectTemp(iteratorValue);
    ObjList* result = newList();
    push(OBJ_VAL(result));
    Value element;
    while (nativeIteratorRead(AS_ITERATOR(iteratorValue), &element)) {
        gcProtectTemp(element);
        ObjTuple* tuple = AS_TUPLE(element);
        ObjList* row = newList();
        push(OBJ_VAL(row));
        for (int i = 0; i < tuple->items.count; ++i) {
            listAppend(row, tuple->items.values[i]);
        }
        listAppend(result, OBJ_VAL(row));
        pop();
        gcPopTemps(1);
    }
    pop();
    gcPopTemps(1);
    return vm.exceptionRaised ? NONE_VAL : OBJ_VAL(result);
}

static Value builtinEnumerate(int argCount, Value* args) {
    if (argCount < 1 || argCount > 2 ||
        (argCount == 2 && !IS_INT(args[1]))) {
        runtimeError("TypeError: enumerate() requires iterable and optional integer start.");
        return NONE_VAL;
    }
    Value source = builtinIter(1, args);
    if (vm.exceptionRaised) return NONE_VAL;
    gcProtectTemp(source);
    ObjIterator* result = newIterator(RUDY_ITER_ENUMERATE);
    push(OBJ_VAL(result));
    writeValueArray(&result->sources, source);
    result->ordinal = argCount == 2 ? AS_INT(args[1]) : 0;
    pop();
    gcPopTemps(1);
    Value value = OBJ_VAL(result);
    return builtinStrictPython() ? value : legacyPairIteratorToList(value);
}

static Value builtinZip(int argCount, Value* args) {
    if (argCount > 32) {
        runtimeError("TypeError: zip() supports up to 32 iterables.");
        return NONE_VAL;
    }
    ObjIterator* result = newIterator(RUDY_ITER_ZIP);
    push(OBJ_VAL(result));
    for (int i = 0; i < argCount; ++i) {
        Value source = builtinIter(1, &args[i]);
        if (vm.exceptionRaised) {
            pop();
            return NONE_VAL;
        }
        writeValueArray(&result->sources, source);
    }
    pop();
    Value value = OBJ_VAL(result);
    return builtinStrictPython() ? value : legacyPairIteratorToList(value);
}

static Value builtinAny(int argCount, Value* args) {
    if (argCount != 1 || !expressionIterSupported(args[0])) {
        runtimeError("any() expects one iterable.");
        return NONE_VAL;
    }
    RudyExpressionIterator it = {.source = args[0], .cursor = 0};
    bool rooted = IS_GENERATOR(args[0]) || IS_STRING(args[0]);
    if (rooted) gcProtectTemp(args[0]);
    Value item;
    while (expressionIterNext(&it, &item)) {
        if (isTruthy(item)) {
            if (rooted) gcPopTemps(1);
            return BOOL_VAL(true);
        }
    }
    if (rooted) gcPopTemps(1);
    return BOOL_VAL(false);
}

static Value builtinAll(int argCount, Value* args) {
    if (argCount != 1 || !expressionIterSupported(args[0])) {
        runtimeError("all() expects one iterable.");
        return NONE_VAL;
    }
    RudyExpressionIterator it = {.source = args[0], .cursor = 0};
    bool rooted = IS_GENERATOR(args[0]) || IS_STRING(args[0]);
    if (rooted) gcProtectTemp(args[0]);
    Value item;
    while (expressionIterNext(&it, &item)) {
        if (!isTruthy(item)) {
            if (rooted) gcPopTemps(1);
            return BOOL_VAL(false);
        }
    }
    if (rooted) gcPopTemps(1);
    return BOOL_VAL(true);
}

static bool checkIsInstance(Value val, Value typeVal) {
    // Handle tuple-as-type-union: isinstance(x, (int, str)) where typeVal is OBJ_TUPLE
    if (IS_TUPLE(typeVal)) {
        ObjTuple* typeTup = AS_TUPLE(typeVal);
        for (int i = 0; i < typeTup->items.count; i++) {
            if (checkIsInstance(val, typeTup->items.values[i])) {
                return true;
            }
        }
        return false;
    }
    if (IS_LIST(typeVal)) {
        ObjList* typeList = AS_LIST(typeVal);
        // Direct candidate match (list / union of types)
        for (int i = 0; i < typeList->items.count; i++) {
            if (checkIsInstance(val, typeList->items.values[i])) {
                return true;
            }
        }
        // If val is a list or tuple, check element type specification (e.g. [int], [[int]])
        ObjList* valItems = NULL;
        if (IS_LIST(val)) valItems = AS_LIST(val);
        else if (IS_TUPLE(val)) valItems = (ObjList*)AS_TUPLE(val); // ObjTuple has items first
        if (valItems != NULL && typeList->items.count > 0) {
            bool allMatch = true;
            for (int j = 0; j < valItems->items.count; j++) {
                bool itemMatch = false;
                for (int i = 0; i < typeList->items.count; i++) {
                    if (checkIsInstance(valItems->items.values[j], typeList->items.values[i])) {
                        itemMatch = true;
                        break;
                    }
                }
                if (!itemMatch) {
                    allMatch = false;
                    break;
                }
            }
            if (allMatch) return true;
        }
        return false;
    }

    if (IS_STRING(typeVal)) {
        const char* t = AS_CSTRING(typeVal);
        if (strcmp(t, "int") == 0) return IS_INT(val) || IS_BOOL(val) || IS_BIGINT(val);
        if (strcmp(t, "float") == 0) return IS_FLOAT(val);
        if (strcmp(t, "number") == 0) return IS_INT(val) || IS_FLOAT(val) || IS_BOOL(val) || IS_BIGINT(val);
        if (strcmp(t, "str") == 0 || strcmp(t, "string") == 0) return IS_STRING(val);
        if (strcmp(t, "bool") == 0) return IS_BOOL(val);
        if (strcmp(t, "list") == 0 || strcmp(t, "List") == 0 || strncmp(t, "List[", 5) == 0) return IS_LIST(val);
        if (strcmp(t, "tuple") == 0 || strcmp(t, "Tuple") == 0 || strncmp(t, "Tuple[", 6) == 0) return IS_TUPLE(val) || IS_LIST(val);
        if (strcmp(t, "dict") == 0 || strcmp(t, "Dict") == 0 || strncmp(t, "Dict[", 5) == 0) return IS_DICT(val);
        if (strcmp(t, "set") == 0 || strcmp(t, "Set") == 0) return IS_SET(val);
        if (strcmp(t, "tensor") == 0) return IS_TENSOR(val);
        if (strcmp(t, "none") == 0 || strcmp(t, "NoneType") == 0) return IS_NONE(val);
        if (strcmp(t, "function") == 0) return IS_CLOSURE(val) || IS_NATIVE(val) || IS_FUNCTION(val);
        if (strcmp(t, "object") == 0) return IS_INSTANCE(val);
        return false;
    }

    if (IS_NATIVE(typeVal)) {
        ObjNative* nat = AS_NATIVE(typeVal);
        const char* name = nat->name ? objStringChars(nat->name) : "";
        if (strcmp(name, "int") == 0) return IS_INT(val) || IS_BOOL(val) || IS_BIGINT(val);
        if (strcmp(name, "float") == 0) return IS_FLOAT(val);
        if (strcmp(name, "str") == 0) return IS_STRING(val);
        if (strcmp(name, "bool") == 0) return IS_BOOL(val);
        if (strcmp(name, "list") == 0 || strcmp(name, "List") == 0) return IS_LIST(val);
        if (strcmp(name, "tuple") == 0 || strcmp(name, "Tuple") == 0) return IS_TUPLE(val) || IS_LIST(val);
        if (strcmp(name, "dict") == 0 || strcmp(name, "Dict") == 0) return IS_DICT(val);
        if (strcmp(name, "set") == 0 || strcmp(name, "Set") == 0) return IS_SET(val);
        if (strcmp(name, "Any") == 0) return true;
        if (strcmp(name, "tensor") == 0) return IS_TENSOR(val);
        return false;
    }

    if (IS_CLASS(typeVal) && IS_INSTANCE(val)) {
        ObjClass* targetClass = AS_CLASS(typeVal);
        ObjClass* _kstart = AS_INSTANCE(val)->klass;
        for (int _i = 0; _i < _kstart->mroCount; _i++) {
            ObjClass* k = _kstart->mro[_i];
            if (k == targetClass) return true;
        }
        return false;
    }

    return false;
}

static Value builtinIsinstance(int argCount, Value* args) {
    if (argCount < 2) return BOOL_VAL(false);
    return BOOL_VAL(checkIsInstance(args[0], args[1]));
}

/* Stable O(n log n) sort shared by sorted() and list.sort().
 * Decorate once so key() is never rerun during comparisons; keep all key
 * objects anchored in a Rudy list while the VM garbage collector can run. */
typedef struct {
    Value item;
    Value key;
} RudySortEntry;

static bool rudySortKeyCompare(Value a, Value b, int* cmp) {
    if ((IS_NUMBER(a) || IS_BOOL(a)) && (IS_NUMBER(b) || IS_BOOL(b))) {
        double x=IS_BOOL(a)?(AS_BOOL(a)?1.0:0.0):AS_NUMBER(a);
        double y=IS_BOOL(b)?(AS_BOOL(b)?1.0:0.0):AS_NUMBER(b);
        *cmp=(x>y)-(x<y);
        return true;
    }
    if (IS_STRING(a) && IS_STRING(b)) {
        ObjString* x=AS_STRING(a);
        ObjString* y=AS_STRING(b);
        size_t limit=(size_t)(x->length<y->length?x->length:y->length);
        int result=memcmp(x->chars,y->chars,limit);
        if (result==0) result=(x->length>y->length)-(x->length<y->length);
        *cmp=(result>0)-(result<0);
        return true;
    }
    runtimeError("TypeError: sort keys are not mutually comparable.");
    return false;
}

static bool rudyStableMergeSort(RudySortEntry* data, RudySortEntry* tmp, int lo, int hi, bool reverse) {
    if (hi-lo<2) return true;
    int mid=lo+(hi-lo)/2;
    if (!rudyStableMergeSort(data,tmp,lo,mid,reverse) ||
        !rudyStableMergeSort(data,tmp,mid,hi,reverse)) return false;
    int left=lo,right=mid;
    for (int out=lo;out<hi;out++) {
        if (left==mid) tmp[out]=data[right++];
        else if (right==hi) tmp[out]=data[left++];
        else {
            int cmp=0;
            if (!rudySortKeyCompare(data[left].key,data[right].key,&cmp)) return false;
            if (reverse) cmp=-cmp;
            tmp[out]=(cmp<=0)?data[left++]:data[right++];
        }
    }
    memcpy(data+lo,tmp+lo,(size_t)(hi-lo)*sizeof(RudySortEntry));
    return true;
}

bool rudySortList(ObjList* list, Value keyFn, bool reverse) {
    int n=list->items.count;
    if (!IS_NONE(keyFn) && !IS_NATIVE(keyFn) && !IS_CLOSURE(keyFn) && !IS_FUNCTION(keyFn)) {
        runtimeError("TypeError: sort key must be callable or None.");
        return false;
    }
    if (n<1) return true;
    RudySortEntry* items=(RudySortEntry*)malloc((size_t)n*sizeof(RudySortEntry));
    RudySortEntry* scratch=(RudySortEntry*)malloc((size_t)n*sizeof(RudySortEntry));
    if (!items || !scratch) {
        free(items);free(scratch);
        runtimeError("MemoryError: could not allocate sort scratch space.");
        return false;
    }
    ObjList* keys=newList();
    push(OBJ_VAL(keys));
    bool ok=true;
    for(int i=0;i<n;i++) {
        Value item=list->items.values[i];
        Value sortKey=item;
        if (!IS_NONE(keyFn)) {
            sortKey=callRudyFunction(keyFn,1,&item);
            if (vm.exceptionRaised) {ok=false;break;}
        }
        items[i].item=item;
        items[i].key=sortKey;
        listAppend(keys,sortKey);
    }
    if (ok && list->items.count!=n) {
        runtimeError("ValueError: list modified during sort key evaluation.");
        ok=false;
    }
    if (ok) ok=rudyStableMergeSort(items,scratch,0,n,reverse);
    if (ok) {
        for (int i=0;i<n;i++) list->items.values[i]=items[i].item;
    }
    if (vm.exceptionRaised) {
        /* GFI-08: the raise unwound the operand stack into the caller's
         * try handler, wiping everything above handler->stackTop - the
         * rooted keys list included. Same discipline as the zip() row
         * tuple: do not pop a stale anchor after the unwind. */
        free(items);
        free(scratch);
        return false;
    }
    pop();
    free(items);
    free(scratch);
    return ok;
}

static Value builtinSorted(int argCount, Value* args) {
    if (argCount<1 || argCount>3 || !IS_LIST(args[0])) {
        runtimeError("TypeError: sorted() requires a list and optional key/reverse.");
        return NONE_VAL;
    }
    Value key=NONE_VAL;
    bool reverse=false;
    if (argCount>=2) {
        if (IS_BOOL(args[1])) reverse=AS_BOOL(args[1]); /* Rudy legacy API */
        else key=args[1];
    }
    if (argCount==3) {
        if (!IS_BOOL(args[2])) {
            runtimeError("TypeError: sorted() reverse must be bool.");
            return NONE_VAL;
        }
        reverse=AS_BOOL(args[2]);
    }
    ObjList* source=AS_LIST(args[0]);
    ObjList* result=newList();
    push(OBJ_VAL(result));
    for(int i=0;i<source->items.count;i++) listAppend(result,source->items.values[i]);
    if (!rudySortList(result,key,reverse)) {
        /* GFI-08: rudySortList only fails through a raise, and the unwind
         * into the caller's try handler already wiped everything above
         * handler->stackTop - the anchored result copy included. Popping
         * here would consume the exception instance the handler is about
         * to match (the "RuntimeError: <function script>" re-raise). */
        if (!vm.exceptionRaised) pop();
        return NONE_VAL;
    }
    pop();
    return OBJ_VAL(result);
}

static Value builtinReversed(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return OBJ_VAL(newList());
    ObjList* src = AS_LIST(args[0]);
    ObjList* res = newList();
    push(OBJ_VAL(res));
    for (int i = src->items.count - 1; i >= 0; i--) listAppend(res, src->items.values[i]);
    pop();
    return OBJ_VAL(res);
}

static Value nativeMapFilter(int argc, Value* args, RudyIteratorKind kind) {
    if (argc != 2 || (kind == RUDY_ITER_MAP && IS_NONE(args[0]))) {
        runtimeError("TypeError: map/filter expects a callable and an iterable.");
        return NONE_VAL;
    }
    Value source = builtinIter(1, &args[1]);
    if (vm.exceptionRaised) return NONE_VAL;
    gcProtectTemp(source);
    ObjIterator* iterator = newIterator(kind);
    push(OBJ_VAL(iterator));
    writeValueArray(&iterator->sources, args[0]);
    writeValueArray(&iterator->sources, source);
    pop();
    gcPopTemps(1);
    Value value = OBJ_VAL(iterator);
    if (builtinStrictPython()) return value;
    gcProtectTemp(value);
    Value materialized = builtinList(1, &value);
    gcPopTemps(1);
    return materialized;
}

static Value builtinMap(int argCount, Value* args) {
    return nativeMapFilter(argCount, args, RUDY_ITER_MAP);
}

static Value builtinFilter(int argCount, Value* args) {
    return nativeMapFilter(argCount, args, RUDY_ITER_FILTER);
}
static Value builtinUnwrapOr(int argCount, Value* args) {
    if (argCount != 2) return NONE_VAL;
    if (!IS_DICT(args[0])) return args[0];
    ObjDict* d = AS_DICT(args[0]);
    Value variant;
    if (dictGetByCString(d, "__variant__", &variant) && IS_STRING(variant)) {
        const char* varStr = AS_CSTRING(variant);
        if (strcmp(varStr, "Ok") == 0 || strcmp(varStr, "Some") == 0) {
            Value val;
            if (dictGetByCString(d, "value", &val)) return val;
        }
        if (strcmp(varStr, "Err") == 0 || strcmp(varStr, "None") == 0) {
            return args[1];
        }
    }
    return args[0];
}

static Value builtinUnwrapOrElse(int argCount, Value* args) {
    if (argCount != 2) return NONE_VAL;
    if (!IS_DICT(args[0])) return args[0];
    ObjDict* d = AS_DICT(args[0]);
    Value variant;
    if (dictGetByCString(d, "__variant__", &variant) && IS_STRING(variant)) {
        const char* varStr = AS_CSTRING(variant);
        if (strcmp(varStr, "Ok") == 0 || strcmp(varStr, "Some") == 0) {
            Value val;
            if (dictGetByCString(d, "value", &val)) return val;
        }
        if (strcmp(varStr, "Err") == 0 || strcmp(varStr, "None") == 0) {
            Value fn = args[1];
            if (IS_NATIVE(fn)) {
                return AS_NATIVE(fn)->function(0, NULL);
            } else {
                push(fn);
                if (callValue(fn, 0) && run() == INTERPRET_OK) {
                    return pop();
                } else {
                    return NONE_VAL;
                }
            }
        }
    }
    return args[0];
}

static Value builtinPanic(int argCount, Value* args) {
    if (argCount > 0 && IS_STRING(args[0])) {
        runtimeError("panic: %s", AS_CSTRING(args[0]));
    } else {
        runtimeError("panic: explicit panic called");
    }
    return NONE_VAL;
}


static Value builtinOk(int argCount, Value* args) {
    if (argCount != 1) return NONE_VAL;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "__variant__", OBJ_VAL(copyString("Ok", 2)));
    dictSetByCString(d, "value", args[0]);
    dictSetByCString(d, "is_ok", TRUE_VAL);
    dictSetByCString(d, "is_err", FALSE_VAL);
    pop();
    return OBJ_VAL(d);
}

static Value builtinErr(int argCount, Value* args) {
    if (argCount != 1) return NONE_VAL;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "__variant__", OBJ_VAL(copyString("Err", 3)));
    dictSetByCString(d, "error", args[0]);
    dictSetByCString(d, "is_ok", FALSE_VAL);
    dictSetByCString(d, "is_err", TRUE_VAL);
    pop();
    return OBJ_VAL(d);
}

static Value builtinSome(int argCount, Value* args) {
    if (argCount != 1) return NONE_VAL;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "__variant__", OBJ_VAL(copyString("Some", 4)));
    dictSetByCString(d, "value", args[0]);
    dictSetByCString(d, "is_some", TRUE_VAL);
    dictSetByCString(d, "is_none", FALSE_VAL);
    pop();
    return OBJ_VAL(d);
}

static Value builtinUnwrap(int argCount, Value* args) {
    if (argCount != 1) return NONE_VAL;
    if (!IS_DICT(args[0])) return args[0];
    ObjDict* d = AS_DICT(args[0]);
    Value variant;
    if (dictGetByCString(d, "__variant__", &variant) && IS_STRING(variant)) {
        const char* varStr = AS_CSTRING(variant);
        if (strcmp(varStr, "Ok") == 0 || strcmp(varStr, "Some") == 0) {
            Value val;
            if (dictGetByCString(d, "value", &val)) return val;
        }
        if (strcmp(varStr, "Err") == 0) {
            Value errVal;
            if (dictGetByCString(d, "error", &errVal) && IS_STRING(errVal)) {
                runtimeError("unwrap() called on Err: %s", AS_CSTRING(errVal));
            } else {
                runtimeError("unwrap() called on Err value.");
            }
            return NONE_VAL;
        }
    }
    return args[0];
}


Value builtinEval(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("eval() requires a string argument.");
        return NONE_VAL;
    }
    const char* source = AS_CSTRING(args[0]);
    
    ObjFunction* function = compileExpression(source);
    if (function == NULL) {
        runtimeError("eval() failed to compile expression.");
        return NONE_VAL;
    }
    
    push(OBJ_VAL(function));
    ObjClosure* closure = newClosure(function);
    pop(); // function
    
    push(OBJ_VAL(closure));
    if (!vmCall(closure, 0)) {
        return NONE_VAL;
    }
    
    // We expect run() to return exactly when targetFrameCount is reached.
    if (run() != INTERPRET_OK) {
        return NONE_VAL;
    }
    
    // The result is left on the stack at slots[0].
    return pop();
}

static Value builtinExec(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("exec() requires a string argument.");
        return NONE_VAL;
    }
    const char* source = AS_CSTRING(args[0]);
    
    ObjFunction* function = compile(source);
    if (function == NULL) {
        runtimeError("exec() failed to compile source.");
        return NONE_VAL;
    }
    
    push(OBJ_VAL(function));
    ObjClosure* closure = newClosure(function);
    pop(); // function
    
    push(OBJ_VAL(closure));
    if (!vmCall(closure, 0)) {
        return NONE_VAL;
    }
    
    if (run() != INTERPRET_OK) {
        return NONE_VAL;
    }
    
    // Discard the script's implicit NONE_VAL return.
    pop();
    return NONE_VAL;
}


// --- NEW BUILT-INS (divmod, help, compile, frozenset, memoryview) ---
#include "rudy/frontend/compiler.h"

static Value builtinDivmod(int argCount, Value* args) {
    if (argCount != 2) { runtimeError("divmod() takes exactly 2 arguments"); return NONE_VAL; }
    Value v0 = args[0], v1 = args[1];
    if ((!IS_NUMBER(v0) && !IS_BOOL(v0) && !IS_BIGINT(v0)) ||
        (!IS_NUMBER(v1) && !IS_BOOL(v1) && !IS_BIGINT(v1))) {
        runtimeError("TypeError: divmod() requires numeric arguments");
        return NONE_VAL;
    }
    if ((IS_BIGINT(v0) || IS_INT(v0) || IS_BOOL(v0)) && (IS_BIGINT(v1) || IS_INT(v1) || IS_BOOL(v1))) {
        if (!IS_BIGINT(v0) && !IS_BIGINT(v1)) {
            int64_t a = IS_INT(v0) ? AS_INT(v0) : (int64_t)(AS_BOOL(v0) ? 1 : 0);
            int64_t b = IS_INT(v1) ? AS_INT(v1) : (int64_t)(AS_BOOL(v1) ? 1 : 0);
            if (b == 0) {
                runtimeError("ZeroDivisionError: integer division or modulo by zero");
                return NONE_VAL;
            }
            if (!(a == INT64_MIN && b == -1)) {
                int64_t q = a / b;
                int64_t r = a % b;
                if ((r != 0) && ((r < 0) != (b < 0))) {
                    q--;
                    r += b;
                }
                ObjTuple* tuple = newTuple(2);
                push(OBJ_VAL(tuple));
                tuple->items.values[0] = INT_VAL(q);
                tuple->items.values[1] = INT_VAL(r);
                pop();
                return OBJ_VAL(tuple);
            }
        }
        ObjBigInt* bia = IS_BIGINT(v0) ? AS_BIGINT(v0) : bigIntFromInt64(IS_INT(v0) ? AS_INT(v0) : (AS_BOOL(v0) ? 1 : 0));
        push(OBJ_VAL(bia));
        ObjBigInt* bib = IS_BIGINT(v1) ? AS_BIGINT(v1) : bigIntFromInt64(IS_INT(v1) ? AS_INT(v1) : (AS_BOOL(v1) ? 1 : 0));
        push(OBJ_VAL(bib));
        if (bib->size == 0) {
            pop(); pop();
            runtimeError("ZeroDivisionError: integer division or modulo by zero");
            return NONE_VAL;
        }
        ObjBigInt* qBi = bigIntFloorDiv(bia, bib);
        push(OBJ_VAL(qBi));
        ObjBigInt* rBi = bigIntMod(bia, bib);
        push(OBJ_VAL(rBi));
        ObjTuple* tuple = newTuple(2);
        push(OBJ_VAL(tuple));
        tuple->items.values[0] = bigIntToCanonicalValue(qBi);
        tuple->items.values[1] = bigIntToCanonicalValue(rBi);
        pop(); pop(); pop(); pop(); pop();
        return OBJ_VAL(tuple);
    } else {
        double a = IS_BIGINT(v0) ? bigIntToDouble(AS_BIGINT(v0)) : (IS_BOOL(v0) ? (AS_BOOL(v0) ? 1.0 : 0.0) : AS_NUMBER(v0));
        double b = IS_BIGINT(v1) ? bigIntToDouble(AS_BIGINT(v1)) : (IS_BOOL(v1) ? (AS_BOOL(v1) ? 1.0 : 0.0) : AS_NUMBER(v1));
        if (b == 0.0) {
            runtimeError("ZeroDivisionError: float divmod()");
            return NONE_VAL;
        }
        double q = floor(a / b);
        double r = a - q * b;
        ObjTuple* tuple = newTuple(2);
        push(OBJ_VAL(tuple));
        tuple->items.values[0] = NUMBER_VAL(q);
        tuple->items.values[1] = NUMBER_VAL(r);
        pop();
        return OBJ_VAL(tuple);
    }
}

static Value builtinCompile(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) { runtimeError("compile() requires source string"); return NONE_VAL; }
    ObjString* source = AS_STRING(args[0]);
    ObjString* mode = (argCount >= 3 && IS_STRING(args[2])) ? AS_STRING(args[2]) : copyString("exec", 4);
    if (strcmp(objStringChars(mode), "eval") == 0) {
        ObjFunction* fn = compileExpression(objStringChars(source));
        return fn ? OBJ_VAL(fn) : NONE_VAL;
    } else {
        ObjFunction* fn = compile(objStringChars(source));
        return fn ? OBJ_VAL(fn) : NONE_VAL;
    }
}

static Value builtinHelp(int argCount, Value* args) {
    if (argCount == 0) {
        printf("Welcome to Rudy interactive help utility!\n");
        return NONE_VAL;
    }
    Value target = args[0];
    if (IS_CLASS(target)) {
        printf("Help on class %s:\n", objStringChars(AS_CLASS(target)->name));
    } else if (IS_FUNCTION(target)) {
        printf("Help on function %s:\n", objStringChars(AS_FUNCTION(target)->name));
    } else if (IS_NATIVE(target)) {
        printf("Help on built-in function %s:\n", objStringChars(AS_NATIVE(target)->name));
    } else {
        Value typeVal = builtinType(1, &target);
        printf("Help on object of type %s\n", AS_CSTRING(typeVal));
    }
    return NONE_VAL;
}

static Value builtinFrozenset(int argCount, Value* args) {
    Value setVal = builtinSet(argCount, args);
    return setVal;
}

static Value builtinMemoryview(int argCount, Value* args) {
    if (argCount != 1 || (!IS_BYTES(args[0]) && !IS_BYTEARRAY(args[0]))) {
        runtimeError("memoryview() requires bytes or bytearray"); return NONE_VAL;
    }
    return args[0];
}

void registerBuiltinCore(void) {
    /* Stable root class required for Python MRO and explicit inheritance.
       Keep it in globals so GC traces it through the VM lifetime.
       Rudy .rdy subclasses retain their historical default behavior. */
    ObjString* rootName = copyString("object", 6);
    push(OBJ_VAL(rootName));
    ObjClass* root = newClass(rootName);
    push(OBJ_VAL(root));
    tableSet(&vm.globals, rootName, OBJ_VAL(root));
    pop();
    pop();
    defineNativeInTable(&vm.globals, "print", builtinPrint, -1);
    defineNativeInTable(&vm.globals, "input", builtinInput, -1);
    defineNativeInTable(&vm.globals, "len", builtinLen, 1);
    defineNativeInTable(&vm.globals, "range", builtinRange, -1);
    defineNativeInTable(&vm.globals, "type", builtinType, 1);
    defineNativeInTable(&vm.globals, "sentinel", builtinSentinel, 1);
    defineNativeInTable(&vm.globals, "__rudy_make_type_alias__", builtinMakeTypeAlias, 2);
    defineNativeInTable(&vm.globals, "str", builtinStr, 1);
    defineNativeInTable(&vm.globals, "int", builtinInt, 1);
    defineNativeInTable(&vm.globals, "float", builtinFloat, 1);
    defineNativeInTable(&vm.globals, "bool", builtinBool, 1);
    defineNativeInTable(&vm.globals, "abs", builtinAbs, 1);
    defineNativeInTable(&vm.globals, "min", builtinMin, -1);
    defineNativeInTable(&vm.globals, "max", builtinMax, -1);
    defineNativeInTable(&vm.globals, "sum", builtinSum, -1);
    defineNativeInTable(&vm.globals, "round", builtinRound, -1);
    defineNativeInTable(&vm.globals, "clock", builtinClock, 0);
    defineNativeInTable(&vm.globals, "time", builtinTime, 0);
    defineNativeInTable(&vm.globals, "open", builtinOpen, -1);
    defineNativeInTable(&vm.globals, "readFile", builtinReadFile, 1);
    defineNativeInTable(&vm.globals, "writeFile", builtinWriteFile, 2);
    defineNativeInTable(&vm.globals, "appendFile", builtinAppendFile, 2);
    defineNativeInTable(&vm.globals, "next", builtinNext, -1);
    defineNativeInTable(&vm.globals, "exit", builtinExit, -1);
    defineNativeInTable(&vm.globals, "list", builtinList, -1);
    defineNativeInTable(&vm.globals, "bytes", builtinBytes, -1);
    defineNativeInTable(&vm.globals, "bytearray", builtinByteArray, -1);
    defineNativeInTable(&vm.globals, "complex", builtinComplex, -1);
    defineNativeInTable(&vm.globals, "tuple", builtinTuple, -1);
    defineNativeInTable(&vm.globals, "iter", builtinIter, -1);
    defineNativeInTable(&vm.globals, "dict", builtinDict, -1);
    defineNativeInTable(&vm.globals, "frozendict", builtinFrozendict, -1);
    defineNativeInTable(&vm.globals, "set", builtinSet, -1);
    defineNativeInTable(&vm.globals, "enumerate", builtinEnumerate, -1);
    defineNativeInTable(&vm.globals, "zip", builtinZip, -1);
    defineNativeInTable(&vm.globals, "any", builtinAny, 1);
    defineNativeInTable(&vm.globals, "all", builtinAll, 1);
    defineNativeInTable(&vm.globals, "isinstance", builtinIsinstance, 2);
    defineNativeInTable(&vm.globals, "sorted", builtinSorted, -1);
    defineNativeInTable(&vm.globals, "reversed", builtinReversed, 1);
    defineNativeInTable(&vm.globals, "map", builtinMap, -1);
    defineNativeInTable(&vm.globals, "filter", builtinFilter, -1);
    defineNativeInTable(&vm.globals, "Ok", builtinOk, 1);
    defineNativeInTable(&vm.globals, "Err", builtinErr, 1);
    defineNativeInTable(&vm.globals, "Some", builtinSome, 1);
    defineNativeInTable(&vm.globals, "unwrap", builtinUnwrap, 1);
    defineNativeInTable(&vm.globals, "unwrap_or", builtinUnwrapOr, 2);
    defineNativeInTable(&vm.globals, "unwrap_or_else", builtinUnwrapOrElse, 2);
    defineNativeInTable(&vm.globals, "panic", builtinPanic, 1);
    defineNativeInTable(&vm.globals, "eval", builtinEval, -1);
    defineNativeInTable(&vm.globals, "exec", builtinExec, -1);
    defineNativeInTable(&vm.globals, "divmod", builtinDivmod, 2);
    defineNativeInTable(&vm.globals, "help", builtinHelp, -1);
    defineNativeInTable(&vm.globals, "compile", builtinCompile, -1);
    defineNativeInTable(&vm.globals, "frozenset", builtinFrozenset, -1);
    defineNativeInTable(&vm.globals, "memoryview", builtinMemoryview, 1);

}
