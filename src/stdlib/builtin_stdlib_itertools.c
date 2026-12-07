#include "rudy/stdlib/builtin_stdlib_itertools.h"
#include "rudy/stdlib/builtin_internal.h"
#include "rudy/runtime/vm_internal.h"
#include "rudy/core/exceptions.h"

static ObjClass* countClass = NULL;
static ObjClass* cycleClass = NULL;
static ObjClass* repeatClass = NULL;

static ObjList* toList(Value v) {
    if (IS_LIST(v)) return AS_LIST(v);
    Value listVal = builtinList(1, &v);
    if (IS_LIST(listVal)) return AS_LIST(listVal);
    return newList();
}

// -----------------------------------------------------------------------------
// count(start=0, step=1)
// -----------------------------------------------------------------------------
static Value countNextNative(int argCount, Value* args) {
    (void)argCount;
    Value receiver = args[0];
    if (!IS_INSTANCE(receiver)) return NONE_VAL;
    ObjInstance* inst = AS_INSTANCE(receiver);
    Value currVal = NONE_VAL;
    Value stepVal = INT_VAL(1);
    for (int i = 0; i < inst->fieldCount; i++) {
        if (strcmp(objStringChars(inst->fieldKeys[i]), "current") == 0) currVal = inst->fieldVals[i];
        if (strcmp(objStringChars(inst->fieldKeys[i]), "step") == 0) stepVal = inst->fieldVals[i];
    }
    Value ret = currVal;
    if (IS_INT(currVal) && IS_INT(stepVal)) {
        Value nextVal = INT_VAL(AS_INT(currVal) + AS_INT(stepVal));
        for (int i = 0; i < inst->fieldCount; i++) {
            if (strcmp(objStringChars(inst->fieldKeys[i]), "current") == 0) inst->fieldVals[i] = nextVal;
        }
    } else {
        Value nextVal = FLOAT_VAL(AS_NUMBER(currVal) + AS_NUMBER(stepVal));
        for (int i = 0; i < inst->fieldCount; i++) {
            if (strcmp(objStringChars(inst->fieldKeys[i]), "current") == 0) inst->fieldVals[i] = nextVal;
        }
    }
    return ret;
}

static Value iteratorSelfNative(int argCount, Value* args) {
    (void)argCount;
    return args[0];
}

static Value itertoolsCount(int argCount, Value* args) {
    Value start = (argCount >= 1 && IS_NUMBER(args[0])) ? args[0] : INT_VAL(0);
    Value step = (argCount >= 2 && IS_NUMBER(args[1])) ? args[1] : INT_VAL(1);

    ObjInstance* inst = newInstance(countClass);
    push(OBJ_VAL(inst));
    /* P1-4 adaptation: fieldKeys starts NULL (exact-fit heap storage);
     * the helper grows it on demand and maintains fieldCount. */
    { ObjString* _fk = copyString("current", 7); push(OBJ_VAL(_fk)); /* KI-27 (T33): root fresh instance field keys */ Value _fv = start; push(_fv); instanceDefineField(inst, _fk, _fv); pop(); pop(); }
    { ObjString* _fk = copyString("step", 4); push(OBJ_VAL(_fk)); /* KI-27 (T33): root fresh instance field keys */ Value _fv = step; push(_fv); instanceDefineField(inst, _fk, _fv); pop(); pop(); }
    pop();
    return OBJ_VAL(inst);
}

// -----------------------------------------------------------------------------
// cycle(iterable)
// -----------------------------------------------------------------------------
static Value cycleNextNative(int argCount, Value* args) {
    (void)argCount;
    Value receiver = args[0];
    if (!IS_INSTANCE(receiver)) return NONE_VAL;
    ObjInstance* inst = AS_INSTANCE(receiver);
    ObjList* list = NULL;
    int idx = 0;
    for (int i = 0; i < inst->fieldCount; i++) {
        if (strcmp(objStringChars(inst->fieldKeys[i]), "list") == 0 && IS_LIST(inst->fieldVals[i])) {
            list = AS_LIST(inst->fieldVals[i]);
        }
        if (strcmp(objStringChars(inst->fieldKeys[i]), "index") == 0 && IS_INT(inst->fieldVals[i])) {
            idx = (int)AS_INT(inst->fieldVals[i]);
        }
    }
    if (list == NULL || list->items.count == 0) {
        ObjClass* stClass = getExceptionClass("StopIteration");
        if (stClass) raiseException(OBJ_VAL(stClass));
        return NONE_VAL;
    }
    Value item = list->items.values[idx % list->items.count];
    idx++;
    for (int i = 0; i < inst->fieldCount; i++) {
        if (strcmp(objStringChars(inst->fieldKeys[i]), "index") == 0) inst->fieldVals[i] = INT_VAL(idx);
    }
    return item;
}

static Value itertoolsCycle(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("cycle() requires an iterable.");
        return NONE_VAL;
    }
    ObjList* list = toList(args[0]);
    push(OBJ_VAL(list));

    ObjInstance* inst = newInstance(cycleClass);
    push(OBJ_VAL(inst));
    /* P1-4 adaptation: fieldKeys starts NULL (exact-fit heap storage);
     * the helper grows it on demand and maintains fieldCount. */
    { ObjString* _fk = copyString("list", 4); push(OBJ_VAL(_fk)); /* KI-27 (T33): root fresh instance field keys */ Value _fv = OBJ_VAL(list); push(_fv); instanceDefineField(inst, _fk, _fv); pop(); pop(); }
    { ObjString* _fk = copyString("index", 5); push(OBJ_VAL(_fk)); /* KI-27 (T33): root fresh instance field keys */ Value _fv = INT_VAL(0); push(_fv); instanceDefineField(inst, _fk, _fv); pop(); pop(); }
    pop(); // inst
    pop(); // list
    return OBJ_VAL(inst);
}

// -----------------------------------------------------------------------------
// repeat(object, times=None)
// -----------------------------------------------------------------------------
static Value repeatNextNative(int argCount, Value* args) {
    (void)argCount;
    Value receiver = args[0];
    if (!IS_INSTANCE(receiver)) return NONE_VAL;
    ObjInstance* inst = AS_INSTANCE(receiver);
    Value val = NONE_VAL;
    int64_t rem = -1;
    for (int i = 0; i < inst->fieldCount; i++) {
        if (strcmp(objStringChars(inst->fieldKeys[i]), "val") == 0) val = inst->fieldVals[i];
        if (strcmp(objStringChars(inst->fieldKeys[i]), "rem") == 0 && IS_INT(inst->fieldVals[i])) {
            rem = AS_INT(inst->fieldVals[i]);
        }
    }
    if (rem == 0) {
        ObjClass* stClass = getExceptionClass("StopIteration");
        if (stClass) raiseException(OBJ_VAL(stClass));
        return NONE_VAL;
    }
    if (rem > 0) {
        rem--;
        for (int i = 0; i < inst->fieldCount; i++) {
            if (strcmp(objStringChars(inst->fieldKeys[i]), "rem") == 0) inst->fieldVals[i] = INT_VAL(rem);
        }
    }
    return val;
}

static Value itertoolsRepeat(int argCount, Value* args) {
    if (argCount < 1) return OBJ_VAL(newList());
    Value val = args[0];
    int64_t rem = (argCount >= 2 && IS_INT(args[1])) ? AS_INT(args[1]) : -1;

    ObjInstance* inst = newInstance(repeatClass);
    push(OBJ_VAL(inst));
    /* P1-4 adaptation: fieldKeys starts NULL (exact-fit heap storage);
     * the helper grows it on demand and maintains fieldCount. */
    { ObjString* _fk = copyString("val", 3); push(OBJ_VAL(_fk)); /* KI-27 (T33): root fresh instance field keys */ Value _fv = val; push(_fv); instanceDefineField(inst, _fk, _fv); pop(); pop(); }
    { ObjString* _fk = copyString("rem", 3); push(OBJ_VAL(_fk)); /* KI-27 (T33): root fresh instance field keys */ Value _fv = INT_VAL(rem); push(_fv); instanceDefineField(inst, _fk, _fv); pop(); pop(); }
    pop();
    return OBJ_VAL(inst);
}

// -----------------------------------------------------------------------------
// chain(*iterables)
// -----------------------------------------------------------------------------
static Value itertoolsChain(int argCount, Value* args) {
    ObjList* res = newList();
    push(OBJ_VAL(res));
    for (int a = 0; a < argCount; a++) {
        ObjList* l = toList(args[a]);
        for (int i = 0; i < l->items.count; i++) {
            listAppend(res, l->items.values[i]);
        }
    }
    pop();
    return OBJ_VAL(res);
}

// -----------------------------------------------------------------------------
// islice(iterable, [start], stop, [step])
// -----------------------------------------------------------------------------
static Value itertoolsIslice(int argCount, Value* args) {
    if (argCount < 2) {
        runtimeError("islice() requires at least 2 arguments.");
        return OBJ_VAL(newList());
    }
    ObjList* src = toList(args[0]);
    int64_t start = 0;
    int64_t stop = 0;
    int64_t step = 1;

    if (argCount == 2) {
        if (!IS_INT(args[1])) return OBJ_VAL(newList());
        stop = AS_INT(args[1]);
    } else {
        if (IS_INT(args[1])) start = AS_INT(args[1]);
        if (IS_INT(args[2])) stop = AS_INT(args[2]);
        else if (IS_NONE(args[2])) stop = src->items.count;
        if (argCount >= 4 && IS_INT(args[3])) step = AS_INT(args[3]);
    }
    if (step <= 0) step = 1;
    if (start < 0) start = 0;
    if (stop > src->items.count) stop = src->items.count;

    ObjList* res = newList();
    push(OBJ_VAL(res));
    for (int64_t i = start; i < stop; i += step) {
        listAppend(res, src->items.values[i]);
    }
    pop();
    return OBJ_VAL(res);
}

// -----------------------------------------------------------------------------
// accumulate(iterable, [func])
// -----------------------------------------------------------------------------
static Value itertoolsAccumulate(int argCount, Value* args) {
    if (argCount < 1) return OBJ_VAL(newList());
    ObjList* src = toList(args[0]);
    if (src->items.count == 0) return OBJ_VAL(newList());

    Value func = (argCount >= 2) ? args[1] : NONE_VAL;
    ObjList* res = newList();
    push(OBJ_VAL(res));

    Value total = src->items.values[0];
    listAppend(res, total);

    for (int i = 1; i < src->items.count; i++) {
        Value val = src->items.values[i];
        if (IS_NONE(func)) {
            if (IS_INT(total) && IS_INT(val)) {
                total = INT_VAL(AS_INT(total) + AS_INT(val));
            } else if (IS_NUMBER(total) && IS_NUMBER(val)) {
                total = FLOAT_VAL(AS_NUMBER(total) + AS_NUMBER(val));
            } else if (IS_STRING(total) && IS_STRING(val)) {
                ObjString* s1 = AS_STRING(total);
                ObjString* s2 = AS_STRING(val);
                int len = s1->length + s2->length;
                char* buf = (char*)malloc(len + 1);
                memcpy(buf, objStringChars(s1), s1->length);
                memcpy(buf + s1->length, objStringChars(s2), s2->length);
                buf[len] = '\0';
                total = OBJ_VAL(copyDynamicString(buf, len));
                free(buf);
            }
        } else {
            Value fargs[2] = { total, val };
            total = callRudyFunction(func, 2, fargs);
        }
        listAppend(res, total);
    }
    pop();
    return OBJ_VAL(res);
}

// -----------------------------------------------------------------------------
// compress(data, selectors)
// -----------------------------------------------------------------------------
static Value itertoolsCompress(int argCount, Value* args) {
    if (argCount < 2) return OBJ_VAL(newList());
    ObjList* data = toList(args[0]);
    ObjList* selectors = toList(args[1]);

    int minLen = data->items.count < selectors->items.count ? data->items.count : selectors->items.count;
    ObjList* res = newList();
    push(OBJ_VAL(res));
    for (int i = 0; i < minLen; i++) {
        if (isTruthy(selectors->items.values[i])) {
            listAppend(res, data->items.values[i]);
        }
    }
    pop();
    return OBJ_VAL(res);
}

// -----------------------------------------------------------------------------
// filterfalse(predicate, iterable)
// -----------------------------------------------------------------------------
static Value itertoolsFilterfalse(int argCount, Value* args) {
    if (argCount < 2) return OBJ_VAL(newList());
    Value pred = args[0];
    ObjList* src = toList(args[1]);

    ObjList* res = newList();
    push(OBJ_VAL(res));
    for (int i = 0; i < src->items.count; i++) {
        Value val = src->items.values[i];
        bool keep = false;
        if (IS_NONE(pred)) {
            keep = !isTruthy(val);
        } else {
            Value r = callRudyFunction(pred, 1, &val);
            keep = !isTruthy(r);
        }
        if (keep) listAppend(res, val);
    }
    pop();
    return OBJ_VAL(res);
}

// -----------------------------------------------------------------------------
// product(*iterables)
// -----------------------------------------------------------------------------
static Value itertoolsProduct(int argCount, Value* args) {
    if (argCount == 0) return OBJ_VAL(newList());

    int n = argCount;
    ObjList** pools = (ObjList**)malloc(sizeof(ObjList*) * n);
    int* indices = (int*)calloc(n, sizeof(int));
    int* lens = (int*)malloc(sizeof(int) * n);
    bool anyEmpty = false;

    for (int i = 0; i < n; i++) {
        pools[i] = toList(args[i]);
        lens[i] = pools[i]->items.count;
        if (lens[i] == 0) anyEmpty = true;
    }

    ObjList* res = newList();
    push(OBJ_VAL(res));

    if (!anyEmpty) {
        for (;;) {
            ObjTuple* elem = newTuple(n);
            push(OBJ_VAL(elem));
            for (int i = 0; i < n; i++) {
                elem->items.values[i] = pools[i]->items.values[indices[i]];
            }
            listAppend(res, OBJ_VAL(elem));
            pop(); // elem

            int i = n - 1;
            while (i >= 0) {
                indices[i]++;
                if (indices[i] < lens[i]) break;
                indices[i] = 0;
                i--;
            }
            if (i < 0) break;
        }
    }

    free(pools);
    free(indices);
    free(lens);
    pop();
    return OBJ_VAL(res);
}

// -----------------------------------------------------------------------------
// permutations(iterable, r=None)
// -----------------------------------------------------------------------------
static void permuteHelper(ObjList* pool, int r, bool* used, ObjList* current, ObjList* result) {
    if (current->items.count == r) {
        ObjTuple* copy = newTuple(r);
        push(OBJ_VAL(copy));
        for (int i = 0; i < r; i++) copy->items.values[i] = current->items.values[i];
        listAppend(result, OBJ_VAL(copy));
        pop();
        return;
    }
    for (int i = 0; i < pool->items.count; i++) {
        if (!used[i]) {
            used[i] = true;
            listAppend(current, pool->items.values[i]);
            permuteHelper(pool, r, used, current, result);
            Value dummy;
            listRemove(current, current->items.count - 1, &dummy);
            used[i] = false;
        }
    }
}

static Value itertoolsPermutations(int argCount, Value* args) {
    if (argCount < 1) return OBJ_VAL(newList());
    ObjList* pool = toList(args[0]);
    int r = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : pool->items.count;
    if (r < 0 || r > pool->items.count) return OBJ_VAL(newList());

    ObjList* result = newList();
    push(OBJ_VAL(result));
    ObjList* current = newList();
    push(OBJ_VAL(current));

    bool* used = (bool*)calloc(pool->items.count > 0 ? pool->items.count : 1, sizeof(bool));
    permuteHelper(pool, r, used, current, result);
    free(used);

    pop(); // current
    pop(); // result
    return OBJ_VAL(result);
}

// -----------------------------------------------------------------------------
// combinations(iterable, r)
// -----------------------------------------------------------------------------
static void combineHelper(ObjList* pool, int r, int start, ObjList* current, ObjList* result) {
    if (current->items.count == r) {
        ObjTuple* copy = newTuple(r);
        push(OBJ_VAL(copy));
        for (int i = 0; i < r; i++) copy->items.values[i] = current->items.values[i];
        listAppend(result, OBJ_VAL(copy));
        pop();
        return;
    }
    for (int i = start; i < pool->items.count; i++) {
        listAppend(current, pool->items.values[i]);
        combineHelper(pool, r, i + 1, current, result);
        Value dummy;
        listRemove(current, current->items.count - 1, &dummy);
    }
}

static Value itertoolsCombinations(int argCount, Value* args) {
    if (argCount < 1) return OBJ_VAL(newList());
    ObjList* pool = toList(args[0]);
    int r = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 2;
    if (r < 0 || r > pool->items.count) return OBJ_VAL(newList());

    ObjList* result = newList();
    push(OBJ_VAL(result));
    ObjList* current = newList();
    push(OBJ_VAL(current));

    combineHelper(pool, r, 0, current, result);

    pop(); // current
    pop(); // result
    return OBJ_VAL(result);
}

// -----------------------------------------------------------------------------
// Module Initialization
// -----------------------------------------------------------------------------
void initItertoolsModule(void) {
    ObjModule* iterMod = getOrCreateModule("itertools");

    ObjString* countName = copyString("CountIterator", 13);
    countClass = newClass(countName);
    defineNativeInTable(&countClass->methods, "__iter__", iteratorSelfNative, 0);
    defineNativeInTable(&countClass->methods, "__next__", countNextNative, 0);
    tableSet(&iterMod->globals, countName, OBJ_VAL(countClass));

    ObjString* cycleName = copyString("CycleIterator", 13);
    cycleClass = newClass(cycleName);
    defineNativeInTable(&cycleClass->methods, "__iter__", iteratorSelfNative, 0);
    defineNativeInTable(&cycleClass->methods, "__next__", cycleNextNative, 0);
    tableSet(&iterMod->globals, cycleName, OBJ_VAL(cycleClass));

    ObjString* repeatName = copyString("RepeatIterator", 14);
    repeatClass = newClass(repeatName);
    defineNativeInTable(&repeatClass->methods, "__iter__", iteratorSelfNative, 0);
    defineNativeInTable(&repeatClass->methods, "__next__", repeatNextNative, 0);
    tableSet(&iterMod->globals, repeatName, OBJ_VAL(repeatClass));

    defineNativeInTable(&iterMod->globals, "count", itertoolsCount, -1);
    defineNativeInTable(&iterMod->globals, "cycle", itertoolsCycle, 1);
    defineNativeInTable(&iterMod->globals, "repeat", itertoolsRepeat, -1);
    defineNativeInTable(&iterMod->globals, "chain", itertoolsChain, -1);
    defineNativeInTable(&iterMod->globals, "islice", itertoolsIslice, -1);
    defineNativeInTable(&iterMod->globals, "accumulate", itertoolsAccumulate, -1);
    defineNativeInTable(&iterMod->globals, "compress", itertoolsCompress, 2);
    defineNativeInTable(&iterMod->globals, "filterfalse", itertoolsFilterfalse, 2);
    defineNativeInTable(&iterMod->globals, "product", itertoolsProduct, -1);
    defineNativeInTable(&iterMod->globals, "permutations", itertoolsPermutations, -1);
    defineNativeInTable(&iterMod->globals, "combinations", itertoolsCombinations, -1);
}
