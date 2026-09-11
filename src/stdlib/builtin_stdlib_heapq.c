#include "rudy/stdlib/builtin_stdlib_heapq.h"
#include "rudy/stdlib/builtin_internal.h"
#include "rudy/runtime/vm_internal.h"

static bool heapCompare(Value a, Value b) {
    if (IS_NUMBER(a) && IS_NUMBER(b)) {
        return AS_NUMBER(a) < AS_NUMBER(b);
    }
    if (IS_STRING(a) && IS_STRING(b)) {
        return strcmp(AS_CSTRING(a), AS_CSTRING(b)) < 0;
    }
    if (IS_LIST(a) && IS_LIST(b)) {
        ObjList* la = AS_LIST(a);
        ObjList* lb = AS_LIST(b);
        int minCount = la->items.count < lb->items.count ? la->items.count : lb->items.count;
        for (int i = 0; i < minCount; i++) {
            if (heapCompare(la->items.values[i], lb->items.values[i])) return true;
            if (heapCompare(lb->items.values[i], la->items.values[i])) return false;
        }
        return la->items.count < lb->items.count;
    }
    if (IS_INSTANCE(a)) {
        Value res = NONE_VAL;
        if (vmInvokeDunder1(a, "__lt__", b, &res)) {
            return isTruthy(res);
        }
    }
    return false;
}

static void siftUp(ObjList* list, int i) {
    while (i > 0) {
        int parent = (i - 1) / 2;
        if (heapCompare(list->items.values[i], list->items.values[parent])) {
            Value temp = list->items.values[i];
            list->items.values[i] = list->items.values[parent];
            list->items.values[parent] = temp;
            i = parent;
        } else {
            break;
        }
    }
}

static void siftDown(ObjList* list, int i) {
    int count = list->items.count;
    while (2 * i + 1 < count) {
        int left = 2 * i + 1;
        int right = 2 * i + 2;
        int smallest = left;
        if (right < count && heapCompare(list->items.values[right], list->items.values[left])) {
            smallest = right;
        }
        if (heapCompare(list->items.values[smallest], list->items.values[i])) {
            Value temp = list->items.values[i];
            list->items.values[i] = list->items.values[smallest];
            list->items.values[smallest] = temp;
            i = smallest;
        } else {
            break;
        }
    }
}

static Value heapqHeappush(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0])) {
        runtimeError("heappush() requires (list, item).");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    listAppend(list, args[1]);
    siftUp(list, list->items.count - 1);
    return NONE_VAL;
}

static Value heapqHeappop(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("heappop() requires a list.");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    if (list->items.count == 0) {
        runtimeError("IndexError: index out of range (heappop from empty heap).");
        return NONE_VAL;
    }
    Value minVal = list->items.values[0];
    Value last;
    listRemove(list, list->items.count - 1, &last);
    if (list->items.count > 0) {
        list->items.values[0] = last;
        siftDown(list, 0);
    }
    return minVal;
}

static Value heapqHeapify(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("heapify() requires a list.");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    for (int i = (list->items.count - 2) / 2; i >= 0; i--) {
        siftDown(list, i);
    }
    return NONE_VAL;
}

static Value heapqHeappushpop(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0])) {
        runtimeError("heappushpop() requires (list, item).");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    Value item = args[1];
    if (list->items.count > 0 && heapCompare(list->items.values[0], item)) {
        Value minVal = list->items.values[0];
        list->items.values[0] = item;
        siftDown(list, 0);
        return minVal;
    }
    return item;
}

static Value heapqHeapreplace(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0])) {
        runtimeError("heapreplace() requires (list, item).");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    if (list->items.count == 0) {
        runtimeError("IndexError: index out of range (heapreplace on empty heap).");
        return NONE_VAL;
    }
    Value minVal = list->items.values[0];
    list->items.values[0] = args[1];
    siftDown(list, 0);
    return minVal;
}

static Value heapqNsmallest(int argCount, Value* args) {
    if (argCount < 2 || !IS_INT(args[0])) {
        runtimeError("nsmallest() requires (int, iterable).");
        return NONE_VAL;
    }
    int64_t n = AS_INT(args[0]);
    if (n <= 0) return OBJ_VAL(newList());

    ObjList* list = NULL;
    if (IS_LIST(args[1])) {
        list = AS_LIST(args[1]);
    } else {
        Value itVal = args[1];
        Value listVal = builtinList(1, &itVal);
        if (IS_LIST(listVal)) list = AS_LIST(listVal);
    }
    if (list == NULL || list->items.count == 0) return OBJ_VAL(newList());

    // Create a working heap copy
    ObjList* copy = newList();
    push(OBJ_VAL(copy));
    for (int i = 0; i < list->items.count; i++) {
        listAppend(copy, list->items.values[i]);
    }
    for (int i = (copy->items.count - 2) / 2; i >= 0; i--) {
        siftDown(copy, i);
    }

    ObjList* result = newList();
    push(OBJ_VAL(result));
    int limit = (n < copy->items.count) ? (int)n : copy->items.count;
    for (int i = 0; i < limit; i++) {
        Value minVal = copy->items.values[0];
        listAppend(result, minVal);
        Value last;
        listRemove(copy, copy->items.count - 1, &last);
        if (copy->items.count > 0) {
            copy->items.values[0] = last;
            siftDown(copy, 0);
        }
    }
    pop(); // result
    pop(); // copy
    return OBJ_VAL(result);
}

static Value heapqNlargest(int argCount, Value* args) {
    if (argCount < 2 || !IS_INT(args[0])) {
        runtimeError("nlargest() requires (int, iterable).");
        return NONE_VAL;
    }
    int64_t n = AS_INT(args[0]);
    if (n <= 0) return OBJ_VAL(newList());

    ObjList* list = NULL;
    if (IS_LIST(args[1])) {
        list = AS_LIST(args[1]);
    } else {
        Value itVal = args[1];
        Value listVal = builtinList(1, &itVal);
        if (IS_LIST(listVal)) list = AS_LIST(listVal);
    }
    if (list == NULL || list->items.count == 0) return OBJ_VAL(newList());

    // Sort descending by simple insertion sort or max-selection
    ObjList* copy = newList();
    push(OBJ_VAL(copy));
    for (int i = 0; i < list->items.count; i++) {
        listAppend(copy, list->items.values[i]);
    }

    // Sort copy descending
    for (int i = 0; i < copy->items.count - 1; i++) {
        int best = i;
        for (int j = i + 1; j < copy->items.count; j++) {
            if (heapCompare(copy->items.values[best], copy->items.values[j])) {
                best = j;
            }
        }
        if (best != i) {
            Value tmp = copy->items.values[i];
            copy->items.values[i] = copy->items.values[best];
            copy->items.values[best] = tmp;
        }
    }

    ObjList* result = newList();
    push(OBJ_VAL(result));
    int limit = (n < copy->items.count) ? (int)n : copy->items.count;
    for (int i = 0; i < limit; i++) {
        listAppend(result, copy->items.values[i]);
    }
    pop(); // result
    pop(); // copy
    return OBJ_VAL(result);
}

void initHeapqModule(void) {
    ObjModule* heapMod = getOrCreateModule("heapq");
    defineNativeInTable(&heapMod->globals, "heappush", heapqHeappush, 2);
    defineNativeInTable(&heapMod->globals, "heappop", heapqHeappop, 1);
    defineNativeInTable(&heapMod->globals, "heapify", heapqHeapify, 1);
    defineNativeInTable(&heapMod->globals, "heappushpop", heapqHeappushpop, 2);
    defineNativeInTable(&heapMod->globals, "heapreplace", heapqHeapreplace, 2);
    defineNativeInTable(&heapMod->globals, "nsmallest", heapqNsmallest, -1);
    defineNativeInTable(&heapMod->globals, "nlargest", heapqNlargest, -1);
}
