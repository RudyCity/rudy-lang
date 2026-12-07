#include "rudy/core/value.h"
#include "rudy/core/bigint.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/runtime/vm.h"

void initValueArray(ValueArray* array) {
    array->values = NULL;
    array->capacity = 0;
    array->count = 0;
}

void writeValueArray(ValueArray* array, Value value) {
    if (array->capacity < array->count + 1) {
        /* KI-27 (T31): the growth reallocates through the GC-aware
         * allocator while the caller's value has not landed yet - the
         * compiler's makeConstant() passes fresh strings straight in
         * (dangling fn->chunk.constants entries crashed the jsx suites
         * under stress). */
        push(value);
        int oldCapacity = array->capacity;
        array->capacity = GROW_CAPACITY(oldCapacity);
        array->values = GROW_ARRAY(Value, array->values, oldCapacity, array->capacity);
        pop();
    }
    array->values[array->count] = value;
    array->count++;
}

void freeValueArray(ValueArray* array) {
    FREE_ARRAY(Value, array->values, array->capacity);
    initValueArray(array);
}

bool valuesEqual(Value a, Value b) {
    if (a.type != b.type) {
        // Allow cross int-float comparison like Python: 2 == 2.0
        if (IS_NUMBER(a) && IS_NUMBER(b)) {
            return AS_NUMBER(a) == AS_NUMBER(b);
        }
        // Cross bool-int / bool-float comparison in Python numeric semantics:
        // True == 1, True == 1.0, False == 0, False == 0.0
        if (IS_BOOL(a) && IS_INT(b)) {
            return (int64_t)(AS_BOOL(a) ? 1 : 0) == AS_INT(b);
        }
        if (IS_INT(a) && IS_BOOL(b)) {
            return AS_INT(a) == (int64_t)(AS_BOOL(b) ? 1 : 0);
        }
        if (IS_BOOL(a) && IS_FLOAT(b)) {
            return (double)(AS_BOOL(a) ? 1.0 : 0.0) == AS_FLOAT(b);
        }
        if (IS_FLOAT(a) && IS_BOOL(b)) {
            return AS_FLOAT(a) == (double)(AS_BOOL(b) ? 1.0 : 0.0);
        }
        if (IS_BIGINT(a)) {
            if (IS_INT(b)) return bigIntEqualsInt64(AS_BIGINT(a), AS_INT(b));
            if (IS_BOOL(b)) return bigIntEqualsInt64(AS_BIGINT(a), AS_BOOL(b) ? 1 : 0);
            if (IS_FLOAT(b)) {
                double fb = AS_FLOAT(b);
                if (isnan(fb) || isinf(fb)) return false;
                return bigIntToDouble(AS_BIGINT(a)) == fb;
            }
        }
        if (IS_BIGINT(b)) {
            if (IS_INT(a)) return bigIntEqualsInt64(AS_BIGINT(b), AS_INT(a));
            if (IS_BOOL(a)) return bigIntEqualsInt64(AS_BIGINT(b), AS_BOOL(a) ? 1 : 0);
            if (IS_FLOAT(a)) {
                double fa = AS_FLOAT(a);
                if (isnan(fa) || isinf(fa)) return false;
                return fa == bigIntToDouble(AS_BIGINT(b));
            }
        }
        return false;
    }

    switch (a.type) {
        case VAL_NONE: return true;
        case VAL_UNBOUND: return false;
        case VAL_BOOL: return AS_BOOL(a) == AS_BOOL(b);
        case VAL_INT: return AS_INT(a) == AS_INT(b);
        case VAL_FLOAT: return AS_FLOAT(a) == AS_FLOAT(b);
        case VAL_OBJ: {
            Obj* objA = AS_OBJ(a);
            Obj* objB = AS_OBJ(b);
            if (objA == objB) return true;
            /* CPython: bytearray(b"a") == b"a" compares byte content across the
               two mutable/immutable byte containers. Handle it before the
               object-type mismatch check below. */
            if ((objA->type == OBJ_BYTES || objA->type == OBJ_BYTEARRAY) &&
                (objB->type == OBJ_BYTES || objB->type == OBJ_BYTEARRAY)) {
                const uint8_t* da = objA->type == OBJ_BYTES ? ((ObjBytes*)objA)->bytes
                                                           : ((ObjByteArray*)objA)->bytes;
                int la = objA->type == OBJ_BYTES ? ((ObjBytes*)objA)->length
                                                : ((ObjByteArray*)objA)->count;
                const uint8_t* db = objB->type == OBJ_BYTES ? ((ObjBytes*)objB)->bytes
                                                           : ((ObjByteArray*)objB)->bytes;
                int lb = objB->type == OBJ_BYTES ? ((ObjBytes*)objB)->length
                                                : ((ObjByteArray*)objB)->count;
                if (la != lb) return false;
                if (la == 0) return true;
                return memcmp(da, db, (size_t)la) == 0;
            }
            if (objA->type != objB->type) return false;

            if (objA->type == OBJ_BIGINT) {
                return bigIntCompare((ObjBigInt*)objA, (ObjBigInt*)objB) == 0;
            }
            if (objA->type == OBJ_STRING) {
                ObjString* strA = (ObjString*)objA;
                ObjString* strB = (ObjString*)objB;
                if (strA == strB) return true;
                if (strA->length != strB->length) return false;
                if (strA->hash == 0 || strB->hash == 0) {
                    /* P1-7: lazily-hashed dynamic strings - resolve before comparing */
                    if (objStringHash(strA) != objStringHash(strB)) return false;
                } else if (strA->hash != strB->hash) {
                    return false;
                }
                return memcmp(objStringChars(strA), objStringChars(strB), strA->length) == 0;
            }

            if (objA->type == OBJ_BYTES) {
                ObjBytes* bA = (ObjBytes*)objA;
                ObjBytes* bB = (ObjBytes*)objB;
                if (bA->length != bB->length) return false;
                if (bA->length == 0) return true;
                return memcmp(bA->bytes, bB->bytes, bA->length) == 0;
            }
            if (objA->type == OBJ_BYTEARRAY) {
                ObjByteArray* bA = (ObjByteArray*)objA;
                ObjByteArray* bB = (ObjByteArray*)objB;
                if (bA->count != bB->count) return false;
                if (bA->count == 0) return true;
                return memcmp(bA->bytes, bB->bytes, bA->count) == 0;
            }
            if (objA->type == OBJ_COMPLEX) {
                ObjComplex* cA = (ObjComplex*)objA;
                ObjComplex* cB = (ObjComplex*)objB;
                return cA->real == cB->real && cA->imag == cB->imag;
            }
            if (objA->type == OBJ_LIST) {
                ObjList* listA = (ObjList*)objA;
                ObjList* listB = (ObjList*)objB;
                if (listA->items.count != listB->items.count) return false;
                for (int i = 0; i < listA->items.count; i++) {
                    if (!valuesEqual(listA->items.values[i], listB->items.values[i])) {
                        return false;
                    }
                }
                return true;
            }

            if (objA->type == OBJ_DICT) {
                ObjDict* dictA = (ObjDict*)objA;
                ObjDict* dictB = (ObjDict*)objB;
                if (dictA->count != dictB->count) return false;
                for (int i = 0; i < dictA->capacity; i++) {
                    if (dictA->entries[i].isOccupied && !dictA->entries[i].isTombstone) {
                        Value valB;
                        if (!dictGet(dictB, dictA->entries[i].key, &valB)) return false;
                        if (!valuesEqual(dictA->entries[i].value, valB)) return false;
                    }
                }
                return true;
            }

            if (objA->type == OBJ_TUPLE) {
                ObjTuple* tupleA = (ObjTuple*)objA;
                ObjTuple* tupleB = (ObjTuple*)objB;
                if (tupleA->items.count != tupleB->items.count) return false;
                for (int i = 0; i < tupleA->items.count; i++) {
                    if (!valuesEqual(tupleA->items.values[i], tupleB->items.values[i])) return false;
                }
                return true;
            }

            if (objA->type == OBJ_SET) {
                ObjSet* setA = (ObjSet*)objA;
                ObjSet* setB = (ObjSet*)objB;
                if (setA->count != setB->count) return false;
                for (int i = 0; i < setA->capacity; i++) {
                    if (setA->entries[i].isOccupied && !setA->entries[i].isTombstone) {
                        if (!setGet(setB, setA->entries[i].key)) return false;
                    }
                }
                return true;
            }

            if (objA->type == OBJ_INSTANCE) {
                ObjInstance* instance = (ObjInstance*)objA;
                Value eqMethod;
                if (vm.eqStringDunder != NULL && tableGet(&instance->klass->methods, vm.eqStringDunder, &eqMethod)) {
                    if (IS_CLOSURE(eqMethod)) {
                        ObjBoundMethod* bound = newBoundMethod(a, AS_CLOSURE(eqMethod));
                        Value args[1] = { b };
                        Value result = vmInvokeCallable(OBJ_VAL(bound), 1, args);
                        return IS_BOOL(result) && AS_BOOL(result);
                    }
                }
            }

            return false;
        }
        default: return false;
    }
}

bool isTruthy(Value value) {
    switch (value.type) {
        case VAL_NONE: return false;
        case VAL_UNBOUND: return false;
        case VAL_BOOL: return AS_BOOL(value);
        case VAL_INT: return AS_INT(value) != 0;
        case VAL_FLOAT: return AS_FLOAT(value) != 0.0;
        case VAL_OBJ: {
            Obj* obj = AS_OBJ(value);
            if (obj->type == OBJ_BIGINT) {
                return ((ObjBigInt*)obj)->size != 0;
            }
            if (obj->type == OBJ_STRING) {
                return ((ObjString*)obj)->length > 0;
            }
            if (obj->type == OBJ_BYTES) {
                return ((ObjBytes*)obj)->length > 0;
            }
            if (obj->type == OBJ_BYTEARRAY) {
                return ((ObjByteArray*)obj)->count > 0;
            }
            if (obj->type == OBJ_MEMORYVIEW) {
                ObjMemoryView* mv = (ObjMemoryView*)obj;
                return !mv->released && mv->nbytes > 0;
            }
            if (obj->type == OBJ_COMPLEX) {
                ObjComplex* c = (ObjComplex*)obj;
                return c->real != 0.0 || c->imag != 0.0;
            }
            if (obj->type == OBJ_LIST) {
                return ((ObjList*)obj)->items.count > 0;
            }
            if (obj->type == OBJ_TUPLE) {
                return ((ObjTuple*)obj)->items.count > 0;
            }
            if (obj->type == OBJ_DICT) {
                return ((ObjDict*)obj)->count > 0;
            }
            if (obj->type == OBJ_SET) {
                return ((ObjSet*)obj)->count > 0;
            }
            return true;
        }
        default: return true;
    }
}

void printValue(Value value) {
    switch (value.type) {
        case VAL_UNBOUND:
            printf("<unbound>");
            break;
        case VAL_NONE:
            printf("None");
            break;
        case VAL_BOOL:
            printf(AS_BOOL(value) ? "True" : "False");
            break;
        case VAL_INT:
            printf("%lld", (long long)AS_INT(value));
            break;
        case VAL_FLOAT: {
            double num = AS_FLOAT(value);
            char buffer[64];
            snprintf(buffer, sizeof(buffer), "%.14g", num);
            // If there is no decimal point or exponent, append .0
            if (strchr(buffer, '.') == NULL && strchr(buffer, 'e') == NULL && strchr(buffer, 'E') == NULL) {
                strcat(buffer, ".0");
            }
            printf("%s", buffer);
            break;
        }
        case VAL_OBJ:
            printObject(value);
            break;
    }
}

char* valueToStringAlloc(Value value) {
    char buffer[128];
    switch (value.type) {
        case VAL_UNBOUND: {
            char* str = (char*)malloc(10);
            if (str) strcpy(str, "<unbound>");
            return str;
        }
        case VAL_NONE: {
            char* str = (char*)malloc(5);
            strcpy(str, "None");
            return str;
        }
        case VAL_BOOL: {
            const char* b = AS_BOOL(value) ? "True" : "False";
            char* str = (char*)malloc(strlen(b) + 1);
            strcpy(str, b);
            return str;
        }
        case VAL_INT: {
            snprintf(buffer, sizeof(buffer), "%lld", (long long)AS_INT(value));
            char* str = (char*)malloc(strlen(buffer) + 1);
            strcpy(str, buffer);
            return str;
        }
        case VAL_FLOAT: {
            double num = AS_FLOAT(value);
            snprintf(buffer, sizeof(buffer), "%.14g", num);
            if (strchr(buffer, '.') == NULL && strchr(buffer, 'e') == NULL && strchr(buffer, 'E') == NULL) {
                strcat(buffer, ".0");
            }
            char* str = (char*)malloc(strlen(buffer) + 1);
            strcpy(str, buffer);
            return str;
        }
        case VAL_OBJ:
            return objectToStringAlloc(value);
        default: {
            char* str = (char*)malloc(8);
            strcpy(str, "<value>");
            return str;
        }
    }
}
