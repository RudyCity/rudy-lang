#include "rudy/runtime/vm_internal.h"
#include "rudy/core/bigint.h"

static int compareNumericValues(Value a, Value b, bool* ok) {
    *ok = true;
    if (IS_BIGINT(a) || IS_BIGINT(b)) {
        if ((IS_BIGINT(a) || IS_INT(a) || IS_BOOL(a)) && (IS_BIGINT(b) || IS_INT(b) || IS_BOOL(b))) {
            if (IS_BIGINT(a) && IS_BIGINT(b)) {
                return bigIntCompare(AS_BIGINT(a), AS_BIGINT(b));
            } else if (IS_BIGINT(a)) {
                int64_t vb = IS_INT(b) ? AS_INT(b) : (int64_t)(AS_BOOL(b) ? 1 : 0);
                return bigIntCompareInt64(AS_BIGINT(a), vb);
            } else {
                int64_t va = IS_INT(a) ? AS_INT(a) : (int64_t)(AS_BOOL(a) ? 1 : 0);
                return -bigIntCompareInt64(AS_BIGINT(b), va);
            }
        }
        if (IS_FLOAT(a) || IS_FLOAT(b)) {
            double da = IS_BIGINT(a) ? bigIntToDouble(AS_BIGINT(a)) : (IS_BOOL(a) ? (AS_BOOL(a) ? 1.0 : 0.0) : AS_NUMBER(a));
            double db = IS_BIGINT(b) ? bigIntToDouble(AS_BIGINT(b)) : (IS_BOOL(b) ? (AS_BOOL(b) ? 1.0 : 0.0) : AS_NUMBER(b));
            if (isnan(da) || isnan(db)) {
                *ok = false;
                return 0;
            }
            return (da > db) ? 1 : ((da < db) ? -1 : 0);
        }
    }
    *ok = false;
    return 0;
}
static bool isNumberOrComplex(Value v);
static void getComplex(Value v, double* r, double* i);

#include "rudy/stdlib/builtin_internal.h"

/* Lexicographic comparison of two byte sequences (bytes/bytearray). */
static int compareByteSequences(Value a, Value b) {
    const uint8_t* da = IS_BYTES(a) ? AS_BYTES(a)->bytes : AS_BYTEARRAY(a)->bytes;
    int la = IS_BYTES(a) ? AS_BYTES(a)->length : AS_BYTEARRAY(a)->count;
    const uint8_t* db = IS_BYTES(b) ? AS_BYTES(b)->bytes : AS_BYTEARRAY(b)->bytes;
    int lb = IS_BYTES(b) ? AS_BYTES(b)->length : AS_BYTEARRAY(b)->count;
    int common = la < lb ? la : lb;
    if (common > 0) {
        int cmp = memcmp(da, db, (size_t)common);
        if (cmp != 0) return cmp < 0 ? -1 : 1;
    }
    if (la == lb) return 0;
    return la < lb ? -1 : 1;
}

static bool isBytePair(Value a, Value b) {
    return (IS_BYTES(a) || IS_BYTEARRAY(a)) && (IS_BYTES(b) || IS_BYTEARRAY(b));
}


bool vmExecuteEqual(void) {
    Value b = pop();
    Value a = pop();
    if (IS_INSTANCE(a)) {
        Value res;
        if (vmInvokeDunder1(a, "__eq__", b, &res)) {
            push(res);
            return true;
        }
    }
    if (IS_INSTANCE(b)) {
        Value res;
        if (vmInvokeDunder1(b, "__eq__", a, &res)) {
            push(res);
            return true;
        }
    }
    push(BOOL_VAL(valuesEqual(a, b)));
    return true;
}

bool vmExecuteNotEqual(void) {
    Value b = pop();
    Value a = pop();
    if (IS_INSTANCE(a)) {
        Value res;
        if (vmInvokeDunder1(a, "__ne__", b, &res)) {
            push(res);
            return true;
        }
        if (vmInvokeDunder1(a, "__eq__", b, &res)) {
            push(BOOL_VAL(!isTruthy(res)));
            return true;
        }
    }
    if (IS_INSTANCE(b)) {
        Value res;
        if (vmInvokeDunder1(b, "__ne__", a, &res)) {
            push(res);
            return true;
        }
        if (vmInvokeDunder1(b, "__eq__", a, &res)) {
            push(BOOL_VAL(!isTruthy(res)));
            return true;
        }
    }
    push(BOOL_VAL(!valuesEqual(a, b)));
    return true;
}

bool vmExecuteGreater(void) {
    Value b = pop();
    Value a = pop();
    bool cmpOk;
    int cmp = compareNumericValues(a, b, &cmpOk);
    if (cmpOk) {
        push(BOOL_VAL(cmp > 0));
        return true;
    }
    if (IS_INSTANCE(a)) {
        Value res;
        if (vmInvokeDunder1(a, "__gt__", b, &res)) {
            push(res);
            return true;
        }
    }
    if ((IS_INT(a) || IS_BOOL(a)) && (IS_INT(b) || IS_BOOL(b))) {
        int64_t va = IS_INT(a) ? AS_INT(a) : (int64_t)(AS_BOOL(a) ? 1 : 0);
        int64_t vb = IS_INT(b) ? AS_INT(b) : (int64_t)(AS_BOOL(b) ? 1 : 0);
        push(BOOL_VAL(va > vb));
    } else if ((IS_NUMBER(a) || IS_BOOL(a)) && (IS_NUMBER(b) || IS_BOOL(b))) {
        double da = IS_BOOL(a) ? (AS_BOOL(a) ? 1.0 : 0.0) : AS_NUMBER(a);
        double db = IS_BOOL(b) ? (AS_BOOL(b) ? 1.0 : 0.0) : AS_NUMBER(b);
        push(BOOL_VAL(da > db));
    } else if (IS_STRING(a) && IS_STRING(b)) {
        /* KI-13: Python compares strings lexicographically by code point;
         * UTF-8 byte order (strcmp) preserves code-point order. */
        push(BOOL_VAL(strcmp(AS_CSTRING(a), AS_CSTRING(b)) > 0));
    } else if (isBytePair(a, b)) {
        push(BOOL_VAL(compareByteSequences(a, b) > 0));
    } else {
        runtimeError("Operands must be numbers.");
        return false;
    }
    return true;
}

bool vmExecuteGreaterEqual(void) {
    Value b = pop();
    Value a = pop();
    bool cmpOk;
    int cmp = compareNumericValues(a, b, &cmpOk);
    if (cmpOk) {
        push(BOOL_VAL(cmp >= 0));
        return true;
    }
    if (IS_INSTANCE(a)) {
        Value res;
        if (vmInvokeDunder1(a, "__ge__", b, &res)) {
            push(res);
            return true;
        }
    }
    if ((IS_INT(a) || IS_BOOL(a)) && (IS_INT(b) || IS_BOOL(b))) {
        int64_t va = IS_INT(a) ? AS_INT(a) : (int64_t)(AS_BOOL(a) ? 1 : 0);
        int64_t vb = IS_INT(b) ? AS_INT(b) : (int64_t)(AS_BOOL(b) ? 1 : 0);
        push(BOOL_VAL(va >= vb));
    } else if ((IS_NUMBER(a) || IS_BOOL(a)) && (IS_NUMBER(b) || IS_BOOL(b))) {
        double da = IS_BOOL(a) ? (AS_BOOL(a) ? 1.0 : 0.0) : AS_NUMBER(a);
        double db = IS_BOOL(b) ? (AS_BOOL(b) ? 1.0 : 0.0) : AS_NUMBER(b);
        push(BOOL_VAL(da >= db));
    } else if (IS_STRING(a) && IS_STRING(b)) {
        /* KI-13: lexicographic <= */
        push(BOOL_VAL(strcmp(AS_CSTRING(a), AS_CSTRING(b)) >= 0));
    } else if (isBytePair(a, b)) {
        push(BOOL_VAL(compareByteSequences(a, b) >= 0));
    } else {
        runtimeError("Operands must be numbers.");
        return false;
    }
    return true;
}

bool vmExecuteLess(void) {
    Value b = pop();
    Value a = pop();
    bool cmpOk;
    int cmp = compareNumericValues(a, b, &cmpOk);
    if (cmpOk) {
        push(BOOL_VAL(cmp < 0));
        return true;
    }
    if (IS_INSTANCE(a)) {
        Value res;
        if (vmInvokeDunder1(a, "__lt__", b, &res)) {
            push(res);
            return true;
        }
    }
    if ((IS_INT(a) || IS_BOOL(a)) && (IS_INT(b) || IS_BOOL(b))) {
        int64_t va = IS_INT(a) ? AS_INT(a) : (int64_t)(AS_BOOL(a) ? 1 : 0);
        int64_t vb = IS_INT(b) ? AS_INT(b) : (int64_t)(AS_BOOL(b) ? 1 : 0);
        push(BOOL_VAL(va < vb));
    } else if ((IS_NUMBER(a) || IS_BOOL(a)) && (IS_NUMBER(b) || IS_BOOL(b))) {
        double da = IS_BOOL(a) ? (AS_BOOL(a) ? 1.0 : 0.0) : AS_NUMBER(a);
        double db = IS_BOOL(b) ? (AS_BOOL(b) ? 1.0 : 0.0) : AS_NUMBER(b);
        push(BOOL_VAL(da < db));
    } else if (IS_STRING(a) && IS_STRING(b)) {
        /* KI-13: lexicographic < */
        push(BOOL_VAL(strcmp(AS_CSTRING(a), AS_CSTRING(b)) < 0));
    } else if (isBytePair(a, b)) {
        push(BOOL_VAL(compareByteSequences(a, b) < 0));
    } else {
        runtimeError("Operands must be numbers.");
        return false;
    }
    return true;
}

bool vmExecuteLessEqual(void) {
    Value b = pop();
    Value a = pop();
    bool cmpOk;
    int cmp = compareNumericValues(a, b, &cmpOk);
    if (cmpOk) {
        push(BOOL_VAL(cmp <= 0));
        return true;
    }
    if (IS_INSTANCE(a)) {
        Value res;
        if (vmInvokeDunder1(a, "__le__", b, &res)) {
            push(res);
            return true;
        }
    }
    if ((IS_INT(a) || IS_BOOL(a)) && (IS_INT(b) || IS_BOOL(b))) {
        int64_t va = IS_INT(a) ? AS_INT(a) : (int64_t)(AS_BOOL(a) ? 1 : 0);
        int64_t vb = IS_INT(b) ? AS_INT(b) : (int64_t)(AS_BOOL(b) ? 1 : 0);
        push(BOOL_VAL(va <= vb));
    } else if ((IS_NUMBER(a) || IS_BOOL(a)) && (IS_NUMBER(b) || IS_BOOL(b))) {
        double da = IS_BOOL(a) ? (AS_BOOL(a) ? 1.0 : 0.0) : AS_NUMBER(a);
        double db = IS_BOOL(b) ? (AS_BOOL(b) ? 1.0 : 0.0) : AS_NUMBER(b);
        push(BOOL_VAL(da <= db));
    } else if (IS_STRING(a) && IS_STRING(b)) {
        /* KI-13: lexicographic <= on the flipped pair */
        push(BOOL_VAL(strcmp(AS_CSTRING(a), AS_CSTRING(b)) <= 0));
    } else if (isBytePair(a, b)) {
        push(BOOL_VAL(compareByteSequences(a, b) <= 0));
    } else {
        runtimeError("Operands must be numbers.");
        return false;
    }
    return true;
}

static bool isNumberOrComplex(Value v) {
    return IS_NUMBER(v) || IS_COMPLEX(v);
}
static void getComplex(Value v, double* r, double* i) {
    if (IS_COMPLEX(v)) {
        ObjComplex* c = AS_COMPLEX(v);
        *r = c->real;
        *i = c->imag;
    } else {
        *r = AS_NUMBER(v);
        *i = 0.0;
    }
}
bool vmExecuteAdd(void) {
    Value b = vm.stackTop[-1];
    Value a = vm.stackTop[-2];

    if (IS_INSTANCE(a)) {
        Value res;
        if (vmInvokeDunder1(a, "__add__", b, &res)) {
            vm.stackTop[-2] = res;
            vm.stackTop--;
            return true;
        }
    }
    if (IS_INSTANCE(b)) {
        Value res;
        if (vmInvokeDunder1(b, "__radd__", a, &res)) {
            vm.stackTop[-2] = res;
            vm.stackTop--;
            return true;
        }
    }

    if (IS_LIST(a) && IS_LIST(b)) {
        ObjList* listA = AS_LIST(a);
        ObjList* listB = AS_LIST(b);
        int totalCount = listA->items.count + listB->items.count;
        ObjList* res = newList();
        push(OBJ_VAL(res));
        if (totalCount > 0) {
            res->items.values = ALLOCATE(Value, totalCount);
            res->items.capacity = totalCount;
            res->items.count = totalCount;
            if (listA->items.count > 0) {
                memcpy(res->items.values, listA->items.values, (size_t)listA->items.count * sizeof(Value));
            }
            if (listB->items.count > 0) {
                memcpy(res->items.values + listA->items.count, listB->items.values, (size_t)listB->items.count * sizeof(Value));
            }
        }
        pop();
        vm.stackTop[-2] = OBJ_VAL(res);
        vm.stackTop--;
        return true;
    } else if ((IS_BYTES(a) || IS_BYTEARRAY(a)) && (IS_BYTES(b) || IS_BYTEARRAY(b))) {
        /* Raw byte concatenation. Produces bytes for bytes operands; a
           bytearray left operand also yields bytes (values are copies). */
        const uint8_t* da = IS_BYTES(a) ? AS_BYTES(a)->bytes : AS_BYTEARRAY(a)->bytes;
        int la = IS_BYTES(a) ? AS_BYTES(a)->length : AS_BYTEARRAY(a)->count;
        const uint8_t* db = IS_BYTES(b) ? AS_BYTES(b)->bytes : AS_BYTEARRAY(b)->bytes;
        int lb = IS_BYTES(b) ? AS_BYTES(b)->length : AS_BYTEARRAY(b)->count;
        int total = la + lb;
        uint8_t* buffer = (uint8_t*)malloc((size_t)(total > 0 ? total : 1));
        if (buffer == NULL) {
            runtimeError("Out of memory while concatenating bytes.");
            return false;
        }
        if (la > 0) memcpy(buffer, da, (size_t)la);
        if (lb > 0) memcpy(buffer + la, db, (size_t)lb);
        ObjBytes* result = allocateBytes(buffer, total);
        free(buffer);
        vm.stackTop[-2] = OBJ_VAL(result);
        vm.stackTop--;
        return true;
    } else if ((IS_COMPLEX(a) && isNumberOrComplex(b)) || (isNumberOrComplex(a) && IS_COMPLEX(b))) {
        double r1, i1, r2, i2;
        getComplex(a, &r1, &i1);
        getComplex(b, &r2, &i2);
        vm.stackTop[-2] = OBJ_VAL(allocateComplex(r1 + r2, i1 + i2));
        vm.stackTop--;
        return true;
    } else if (IS_BIGINT(a) || IS_BIGINT(b)) {
        if ((IS_BIGINT(a) || IS_INT(a) || IS_BOOL(a)) && (IS_BIGINT(b) || IS_INT(b) || IS_BOOL(b))) {
            ObjBigInt* bia = IS_BIGINT(a) ? AS_BIGINT(a) : bigIntFromInt64(IS_INT(a) ? AS_INT(a) : (AS_BOOL(a) ? 1 : 0));
            push(OBJ_VAL(bia));
            ObjBigInt* bib = IS_BIGINT(b) ? AS_BIGINT(b) : bigIntFromInt64(IS_INT(b) ? AS_INT(b) : (AS_BOOL(b) ? 1 : 0));
            push(OBJ_VAL(bib));
            ObjBigInt* res = bigIntAdd(bia, bib);
            pop(); pop();
            vm.stackTop[-2] = bigIntToCanonicalValue(res);
            vm.stackTop--;
            return true;
        } else if (IS_FLOAT(a) || IS_FLOAT(b)) {
            double da = IS_BIGINT(a) ? bigIntToDouble(AS_BIGINT(a)) : (IS_BOOL(a) ? (AS_BOOL(a) ? 1.0 : 0.0) : AS_NUMBER(a));
            double db = IS_BIGINT(b) ? bigIntToDouble(AS_BIGINT(b)) : (IS_BOOL(b) ? (AS_BOOL(b) ? 1.0 : 0.0) : AS_NUMBER(b));
            vm.stackTop[-2] = FLOAT_VAL(da + db);
            vm.stackTop--;
            return true;
        }
    } else if ((a.type == VAL_INT || a.type == VAL_BOOL) && (b.type == VAL_INT || b.type == VAL_BOOL)) {
        int64_t va = (a.type == VAL_INT) ? a.as.integer : (int64_t)(a.as.boolean ? 1 : 0);
        int64_t vb = (b.type == VAL_INT) ? b.as.integer : (int64_t)(b.as.boolean ? 1 : 0);
        int64_t sum;
        if (!addInt64Overflow(va, vb, &sum)) {
            vm.stackTop--;
            vm.stackTop[-1] = INT_VAL(sum);
        } else {
            ObjBigInt* bia = bigIntFromInt64(va);
            push(OBJ_VAL(bia));
            ObjBigInt* bib = bigIntFromInt64(vb);
            push(OBJ_VAL(bib));
            ObjBigInt* res = bigIntAdd(bia, bib);
            pop(); pop();
            vm.stackTop[-2] = bigIntToCanonicalValue(res);
            vm.stackTop--;
        }
        return true;
    } else if ((IS_NUMBER(a) || IS_BOOL(a)) && (IS_NUMBER(b) || IS_BOOL(b))) {
        double da = IS_BOOL(a) ? (a.as.boolean ? 1.0 : 0.0) : AS_NUMBER(a);
        double db = IS_BOOL(b) ? (b.as.boolean ? 1.0 : 0.0) : AS_NUMBER(b);
        vm.stackTop--;
        vm.stackTop[-1] = FLOAT_VAL(da + db);
    } else if (IS_STRING(a) && IS_STRING(b)) {
        /* KI-3 (P1-7 full): small results materialize eagerly (flat, identical
           to the historical code); larger results become an immutable cons
           cell flattened lazily on first byte access. Observational behavior
           of flat strings is unchanged; aliasing stays safe because nothing
           is ever mutated. strA/strB stay rooted on the VM stack. */
        ObjString* strA = AS_STRING(a);
        ObjString* strB = AS_STRING(b);
        ObjString* result = newConsString(strA, strB);
        if (result == NULL) {
            runtimeError("String result too long.");
            return false;
        }
        vm.stackTop--;
        vm.stackTop[-1] = OBJ_VAL(result);
    } else if (IS_STRING(a) && IS_INT(b)) {
        ObjString* strA = AS_STRING(a);
        char buf[32];
        int bLen = fastIntToStr(AS_INT(b), buf);
        int length = strA->length + bLen;
        if (length <= RUDY_SSO_MAX) {
            char ssoBuf[16];
            if (strA->length > 0) memcpy(ssoBuf, objStringChars(strA), strA->length);
            if (bLen > 0) memcpy(ssoBuf + strA->length, buf, bLen);
            ssoBuf[length] = '\0';
            ObjString* result = copyDynamicString(ssoBuf, length);
            vm.stackTop--;
            vm.stackTop[-1] = OBJ_VAL(result);
        } else {
            char* chars = ALLOCATE(char, length + 1);
            memcpy(chars, objStringChars(strA), strA->length);
            memcpy(chars + strA->length, buf, bLen);
            chars[length] = '\0';
            ObjString* result = takeDynamicString(chars, length);
            vm.stackTop--;
            vm.stackTop[-1] = OBJ_VAL(result);
        }
    } else if (IS_STRING(a)) {
        char* strB = valueToStringAlloc(b);
        int bLen = (int)strlen(strB);
        ObjString* strA = AS_STRING(a);
        int length = strA->length + bLen;
        char* chars = ALLOCATE(char, length + 1);
        memcpy(chars, objStringChars(strA), strA->length);
        memcpy(chars + strA->length, strB, bLen);
        chars[length] = '\0';
        free(strB);
        ObjString* result = takeDynamicString(chars, length);
        vm.stackTop--;
        vm.stackTop[-1] = OBJ_VAL(result);
    } else if (IS_STRING(b)) {
        char* strA = valueToStringAlloc(a);
        int aLen = (int)strlen(strA);
        ObjString* strB = AS_STRING(b);
        int length = aLen + strB->length;
        char* chars = ALLOCATE(char, length + 1);
        memcpy(chars, strA, aLen);
        memcpy(chars + aLen, objStringChars(strB), strB->length);
        chars[length] = '\0';
        free(strA);
        ObjString* result = takeDynamicString(chars, length);
        vm.stackTop--;
        vm.stackTop[-1] = OBJ_VAL(result);
    } else if (IS_TENSOR(a) && IS_TENSOR(b)) {
        ObjTensor* res = autogradAdd(AS_TENSOR(a), AS_TENSOR(b));
        if (res == NULL) return false;
        vm.stackTop[-2] = OBJ_VAL(res);
        vm.stackTop--;
    } else if (IS_TENSOR(a) && IS_NUMBER(b)) {
        ObjTensor* res = autogradScalarAdd(AS_TENSOR(a), AS_NUMBER(b), false);
        vm.stackTop[-2] = OBJ_VAL(res);
        vm.stackTop--;
    } else if (IS_NUMBER(a) && IS_TENSOR(b)) {
        ObjTensor* res = autogradScalarAdd(AS_TENSOR(b), AS_NUMBER(a), true);
        vm.stackTop[-2] = OBJ_VAL(res);
        vm.stackTop--;
    } else {
        runtimeError("Unsupported operand type(s) for +.");
        return false;
    }
    return true;
}

bool vmExecuteSubtract(void) {
    Value b = vm.stackTop[-1];
    Value a = vm.stackTop[-2];

    if (IS_INSTANCE(a)) {
        Value res;
        if (vmInvokeDunder1(a, "__sub__", b, &res)) {
            vm.stackTop[-2] = res;
            vm.stackTop--;
            return true;
        }
    }
    if (IS_INSTANCE(b)) {
        Value res;
        if (vmInvokeDunder1(b, "__rsub__", a, &res)) {
            vm.stackTop[-2] = res;
            vm.stackTop--;
            return true;
        }
    }

    if (IS_BIGINT(a) || IS_BIGINT(b)) {
        if ((IS_BIGINT(a) || IS_INT(a) || IS_BOOL(a)) && (IS_BIGINT(b) || IS_INT(b) || IS_BOOL(b))) {
            ObjBigInt* bia = IS_BIGINT(a) ? AS_BIGINT(a) : bigIntFromInt64(IS_INT(a) ? AS_INT(a) : (AS_BOOL(a) ? 1 : 0));
            push(OBJ_VAL(bia));
            ObjBigInt* bib = IS_BIGINT(b) ? AS_BIGINT(b) : bigIntFromInt64(IS_INT(b) ? AS_INT(b) : (AS_BOOL(b) ? 1 : 0));
            push(OBJ_VAL(bib));
            ObjBigInt* res = bigIntSub(bia, bib);
            pop(); pop();
            vm.stackTop[-2] = bigIntToCanonicalValue(res);
            vm.stackTop--;
            return true;
        } else if (IS_FLOAT(a) || IS_FLOAT(b)) {
            double da = IS_BIGINT(a) ? bigIntToDouble(AS_BIGINT(a)) : (IS_BOOL(a) ? (AS_BOOL(a) ? 1.0 : 0.0) : AS_NUMBER(a));
            double db = IS_BIGINT(b) ? bigIntToDouble(AS_BIGINT(b)) : (IS_BOOL(b) ? (AS_BOOL(b) ? 1.0 : 0.0) : AS_NUMBER(b));
            vm.stackTop[-2] = FLOAT_VAL(da - db);
            vm.stackTop--;
            return true;
        }
    }
    if ((a.type == VAL_INT || a.type == VAL_BOOL) && (b.type == VAL_INT || b.type == VAL_BOOL)) {
        int64_t va = (a.type == VAL_INT) ? a.as.integer : (int64_t)(a.as.boolean ? 1 : 0);
        int64_t vb = (b.type == VAL_INT) ? b.as.integer : (int64_t)(b.as.boolean ? 1 : 0);
        int64_t diff;
        if (!subInt64Overflow(va, vb, &diff)) {
            vm.stackTop--;
            vm.stackTop[-1] = INT_VAL(diff);
        } else {
            ObjBigInt* bia = bigIntFromInt64(va);
            push(OBJ_VAL(bia));
            ObjBigInt* bib = bigIntFromInt64(vb);
            push(OBJ_VAL(bib));
            ObjBigInt* res = bigIntSub(bia, bib);
            pop(); pop();
            vm.stackTop[-2] = bigIntToCanonicalValue(res);
            vm.stackTop--;
        }
        return true;
    } else if ((IS_COMPLEX(a) && isNumberOrComplex(b)) || (isNumberOrComplex(a) && IS_COMPLEX(b))) {
        double r1, i1, r2, i2;
        getComplex(a, &r1, &i1);
        getComplex(b, &r2, &i2);
        vm.stackTop[-2] = OBJ_VAL(allocateComplex(r1 - r2, i1 - i2));
        vm.stackTop--;
        return true;
    } else if ((IS_NUMBER(a) || IS_BOOL(a)) && (IS_NUMBER(b) || IS_BOOL(b))) {
        double da = IS_BOOL(a) ? (a.as.boolean ? 1.0 : 0.0) : AS_NUMBER(a);
        double db = IS_BOOL(b) ? (b.as.boolean ? 1.0 : 0.0) : AS_NUMBER(b);
        vm.stackTop--;
        vm.stackTop[-1] = FLOAT_VAL(da - db);
    } else if (IS_TENSOR(a) && IS_TENSOR(b)) {
        ObjTensor* res = autogradSub(AS_TENSOR(a), AS_TENSOR(b));
        if (res == NULL) return false;
        vm.stackTop[-2] = OBJ_VAL(res);
        vm.stackTop--;
    } else if (IS_TENSOR(a) && IS_NUMBER(b)) {
        ObjTensor* res = autogradScalarSub(AS_TENSOR(a), AS_NUMBER(b), false);
        vm.stackTop[-2] = OBJ_VAL(res);
        vm.stackTop--;
    } else if (IS_NUMBER(a) && IS_TENSOR(b)) {
        ObjTensor* res = autogradScalarSub(AS_TENSOR(b), AS_NUMBER(a), true);
        vm.stackTop[-2] = OBJ_VAL(res);
        vm.stackTop--;
    } else {
        runtimeError("Operands must be numbers or tensors for -.");
        return false;
    }
    return true;
}

bool vmExecuteMultiply(void) {
    Value b = vm.stackTop[-1];
    Value a = vm.stackTop[-2];

    if ((IS_COMPLEX(a) && isNumberOrComplex(b)) || (isNumberOrComplex(a) && IS_COMPLEX(b))) {
        double r1, i1, r2, i2;
        getComplex(a, &r1, &i1);
        getComplex(b, &r2, &i2);
        vm.stackTop[-2] = OBJ_VAL(allocateComplex(r1*r2 - i1*i2, r1*i2 + i1*r2));
        vm.stackTop--;
        return true;
    }

    if (IS_INSTANCE(a)) {
        Value res;
        if (vmInvokeDunder1(a, "__mul__", b, &res)) {
            vm.stackTop[-2] = res;
            vm.stackTop--;
            return true;
        }
    }
    if (IS_INSTANCE(b)) {
        Value res;
        if (vmInvokeDunder1(b, "__rmul__", a, &res)) {
            vm.stackTop[-2] = res;
            vm.stackTop--;
            return true;
        }
    }

    if (IS_BIGINT(a) || IS_BIGINT(b)) {
        if ((IS_BIGINT(a) || IS_INT(a) || IS_BOOL(a)) && (IS_BIGINT(b) || IS_INT(b) || IS_BOOL(b))) {
            ObjBigInt* bia = IS_BIGINT(a) ? AS_BIGINT(a) : bigIntFromInt64(IS_INT(a) ? AS_INT(a) : (AS_BOOL(a) ? 1 : 0));
            push(OBJ_VAL(bia));
            ObjBigInt* bib = IS_BIGINT(b) ? AS_BIGINT(b) : bigIntFromInt64(IS_INT(b) ? AS_INT(b) : (AS_BOOL(b) ? 1 : 0));
            push(OBJ_VAL(bib));
            ObjBigInt* res = bigIntMul(bia, bib);
            pop(); pop();
            vm.stackTop[-2] = bigIntToCanonicalValue(res);
            vm.stackTop--;
            return true;
        } else if (IS_FLOAT(a) || IS_FLOAT(b)) {
            double da = IS_BIGINT(a) ? bigIntToDouble(AS_BIGINT(a)) : (IS_BOOL(a) ? (AS_BOOL(a) ? 1.0 : 0.0) : AS_NUMBER(a));
            double db = IS_BIGINT(b) ? bigIntToDouble(AS_BIGINT(b)) : (IS_BOOL(b) ? (AS_BOOL(b) ? 1.0 : 0.0) : AS_NUMBER(b));
            vm.stackTop[-2] = FLOAT_VAL(da * db);
            vm.stackTop--;
            return true;
        }
    }
    if ((a.type == VAL_INT || a.type == VAL_BOOL) && (b.type == VAL_INT || b.type == VAL_BOOL)) {
        int64_t va = (a.type == VAL_INT) ? a.as.integer : (int64_t)(a.as.boolean ? 1 : 0);
        int64_t vb = (b.type == VAL_INT) ? b.as.integer : (int64_t)(b.as.boolean ? 1 : 0);
        int64_t prod;
        if (!mulInt64Overflow(va, vb, &prod)) {
            vm.stackTop--;
            vm.stackTop[-1] = INT_VAL(prod);
        } else {
            ObjBigInt* bia = bigIntFromInt64(va);
            push(OBJ_VAL(bia));
            ObjBigInt* bib = bigIntFromInt64(vb);
            push(OBJ_VAL(bib));
            ObjBigInt* res = bigIntMul(bia, bib);
            pop(); pop();
            vm.stackTop[-2] = bigIntToCanonicalValue(res);
            vm.stackTop--;
        }
        return true;
    } else if ((IS_NUMBER(a) || IS_BOOL(a)) && (IS_NUMBER(b) || IS_BOOL(b))) {
        double da = IS_BOOL(a) ? (a.as.boolean ? 1.0 : 0.0) : AS_NUMBER(a);
        double db = IS_BOOL(b) ? (b.as.boolean ? 1.0 : 0.0) : AS_NUMBER(b);
        vm.stackTop--;
        vm.stackTop[-1] = FLOAT_VAL(da * db);
    } else if (IS_STRING(a) && IS_INT(b)) {
        ObjString* str = AS_STRING(a);
        int64_t count = AS_INT(b);
        if (count <= 0) {
            vm.stackTop--;
            vm.stackTop[-1] = OBJ_VAL(copyString("", 0));
        } else {
            if (str->length > 0 && count > 2147483647 / (int64_t)str->length) {
                runtimeError("String repetition result too large.");
                return false;
            }
            int length = (int)(str->length * count);
            char* chars = ALLOCATE(char, length + 1);
            for (int64_t i = 0; i < count; i++) {
                memcpy(chars + (i * str->length), objStringChars(str), str->length);
            }
            chars[length] = '\0';
            ObjString* result = takeDynamicString(chars, length);
            vm.stackTop--;
            vm.stackTop[-1] = OBJ_VAL(result);
        }
    } else if (IS_INT(a) && IS_STRING(b)) {
        /* KI-10: Python accepts int * str in both operand orders. */
        ObjString* str = AS_STRING(b);
        int64_t count = AS_INT(a);
        if (count <= 0) {
            vm.stackTop--;
            vm.stackTop[-1] = OBJ_VAL(copyString("", 0));
        } else {
            if (str->length > 0 && count > 2147483647 / (int64_t)str->length) {
                runtimeError("String repetition result too large.");
                return false;
            }
            int length = (int)(str->length * count);
            char* chars = ALLOCATE(char, length + 1);
            for (int64_t i = 0; i < count; i++) {
                memcpy(chars + (i * str->length), objStringChars(str), str->length);
            }
            chars[length] = '\0';
            ObjString* result = takeDynamicString(chars, length);
            vm.stackTop--;
            vm.stackTop[-1] = OBJ_VAL(result);
        }
    } else if (IS_LIST(a) && IS_INT(b)) {
        ObjList* list = AS_LIST(a);
        int64_t count = AS_INT(b);
        ObjList* res = newList();
        push(OBJ_VAL(res));
        for (int64_t c = 0; c < count; c++) {
            for (int i = 0; i < list->items.count; i++) {
                listAppend(res, list->items.values[i]);
            }
        }
        pop();
        vm.stackTop -= 2;
        *vm.stackTop++ = OBJ_VAL(res);
    } else if (IS_TENSOR(a) && IS_TENSOR(b)) {
        ObjTensor* res = autogradMul(AS_TENSOR(a), AS_TENSOR(b));
        if (res == NULL) return false;
        vm.stackTop[-2] = OBJ_VAL(res);
        vm.stackTop--;
    } else if (IS_TENSOR(a) && IS_NUMBER(b)) {
        ObjTensor* res = autogradScalarMul(AS_TENSOR(a), AS_NUMBER(b));
        vm.stackTop[-2] = OBJ_VAL(res);
        vm.stackTop--;
    } else if (IS_NUMBER(a) && IS_TENSOR(b)) {
        ObjTensor* res = autogradScalarMul(AS_TENSOR(b), AS_NUMBER(a));
        vm.stackTop[-2] = OBJ_VAL(res);
        vm.stackTop--;
    } else {
        runtimeError("Operands must be numbers, strings, or tensors.");
        return false;
    }
    return true;
}

bool vmExecuteDivide(void) {
    Value b = vm.stackTop[-1];
    Value a = vm.stackTop[-2];

    if ((IS_COMPLEX(a) && isNumberOrComplex(b)) || (isNumberOrComplex(a) && IS_COMPLEX(b))) {
        double r1, i1, r2, i2;
        getComplex(a, &r1, &i1);
        getComplex(b, &r2, &i2);
        double denom = r2*r2 + i2*i2;
        if (denom == 0.0) {
            runtimeError("ZeroDivisionError: complex division by zero");
            return false;
        }
        vm.stackTop[-2] = OBJ_VAL(allocateComplex((r1*r2 + i1*i2)/denom, (i1*r2 - r1*i2)/denom));
        vm.stackTop--;
        return true;
    }

    if (IS_INSTANCE(a)) {
        Value res;
        if (vmInvokeDunder1(a, "__truediv__", b, &res)) {
            vm.stackTop[-2] = res;
            vm.stackTop--;
            return true;
        }
    }
    if (IS_INSTANCE(b)) {
        Value res;
        if (vmInvokeDunder1(b, "__rtruediv__", a, &res)) {
            vm.stackTop[-2] = res;
            vm.stackTop--;
            return true;
        }
    }
    if (IS_BIGINT(a) || IS_BIGINT(b)) {
        double da = IS_BIGINT(a) ? bigIntToDouble(AS_BIGINT(a)) : (IS_BOOL(a) ? (AS_BOOL(a) ? 1.0 : 0.0) : AS_NUMBER(a));
        double db = IS_BIGINT(b) ? bigIntToDouble(AS_BIGINT(b)) : (IS_BOOL(b) ? (AS_BOOL(b) ? 1.0 : 0.0) : AS_NUMBER(b));
        if (db == 0.0) {
            runtimeError("ZeroDivisionError: division by zero");
            return false;
        }
        vm.stackTop[-2] = FLOAT_VAL(da / db);
        vm.stackTop--;
        return true;
    }

    if (IS_DICT(a)) {
        Value typeVal;
        if (dictGetByCString(AS_DICT(a), "_type", &typeVal) && IS_STRING(typeVal) && strcmp(AS_CSTRING(typeVal), "Path") == 0) {
            Value pVal;
            if (dictGetByCString(AS_DICT(a), "path", &pVal) && IS_STRING(pVal)) {
                const char* baseP = AS_CSTRING(pVal);
                const char* subP = NULL;
                if (IS_STRING(b)) {
                    subP = AS_CSTRING(b);
                } else if (IS_DICT(b)) {
                    Value subPVal;
                    if (dictGetByCString(AS_DICT(b), "path", &subPVal) && IS_STRING(subPVal)) {
                        subP = AS_CSTRING(subPVal);
                    }
                }
                if (subP != NULL) {
                    char buf[2048];
                    int blen = (int)strlen(baseP);
                    if (blen > 0 && (baseP[blen - 1] == '/' || baseP[blen - 1] == '\\')) {
                        snprintf(buf, sizeof(buf), "%s%s", baseP, subP);
                    } else {
                        snprintf(buf, sizeof(buf), "%s/%s", baseP, subP);
                    }
                    vm.stackTop -= 2;
                    push(makePathObj(copyString(buf, (int)strlen(buf))));
                    return true;
                }
            }
        }
    }

    if (IS_NUMBER(b) && AS_NUMBER(b) == 0) {
        runtimeError("ZeroDivisionError: division by zero");
        return false;
    }

    if ((IS_NUMBER(a) || IS_BOOL(a)) && (IS_NUMBER(b) || IS_BOOL(b))) {
        double da = IS_BOOL(a) ? (AS_BOOL(a) ? 1.0 : 0.0) : AS_NUMBER(a);
        double db = IS_BOOL(b) ? (AS_BOOL(b) ? 1.0 : 0.0) : AS_NUMBER(b);
        if (db == 0.0) {
            runtimeError("ZeroDivisionError: division by zero");
            return false;
        }
        vm.stackTop--;
        vm.stackTop[-1] = FLOAT_VAL(da / db);
    } else if (IS_TENSOR(a) && IS_TENSOR(b)) {
        ObjTensor* res = autogradDiv(AS_TENSOR(a), AS_TENSOR(b));
        if (res == NULL) return false;
        vm.stackTop[-2] = OBJ_VAL(res);
        vm.stackTop--;
    } else if (IS_TENSOR(a) && IS_NUMBER(b)) {
        ObjTensor* res = autogradScalarDiv(AS_TENSOR(a), AS_NUMBER(b), false);
        vm.stackTop[-2] = OBJ_VAL(res);
        vm.stackTop--;
    } else if (IS_NUMBER(a) && IS_TENSOR(b)) {
        /* P2-2e: scalar / tensor (rdiv) - mirrors the scalar-sub dispatch
         * and makes the kernel's scalar_rdiv op reachable. */
        ObjTensor* res = autogradScalarDiv(AS_TENSOR(b), AS_NUMBER(a), true);
        if (res == NULL) return false;
        vm.stackTop[-2] = OBJ_VAL(res);
        vm.stackTop--;
    } else {
        runtimeError("Operands must be numbers or tensors for /.");
        return false;
    }
    return true;
}

/* printf-style `%` formatting for str operands (the common conversions:
 * %% %s %r %d %i %x %X %o %c %f %e %g with flags/width/precision). */
static bool stringPercentFormat(Value fmtValue, Value args) {
    ObjString* fmt = AS_STRING(fmtValue);
    const char* f = objStringChars(fmt);
    int len = fmt->length;
    Value* argv = &args;
    int argCount = 1;
    if (IS_TUPLE(args)) { argv = AS_TUPLE(args)->items.values; argCount = AS_TUPLE(args)->items.count; }
    else if (IS_LIST(args)) { argv = AS_LIST(args)->items.values; argCount = AS_LIST(args)->items.count; }

    size_t capacity = (size_t)len * 2 + 64;
    char* out = (char*)malloc(capacity);
    if (out == NULL) { runtimeError("Out of memory in % formatting."); return false; }
    size_t used = 0;
    int argIdx = 0;

    for (int i = 0; i < len; i++) {
        char c = f[i];
        if (c != '%') {
            if (used + 2 > capacity) { capacity *= 2; out = (char*)realloc(out, capacity); if (!out) { runtimeError("Out of memory in % formatting."); return false; } }
            out[used++] = c;
            continue;
        }
        i++;
        if (i >= len) { free(out); runtimeError("ValueError: incomplete format specifier."); return false; }
        if (f[i] == '%') {
            if (used + 2 > capacity) { capacity *= 2; out = (char*)realloc(out, capacity); if (!out) { runtimeError("Out of memory in % formatting."); return false; } }
            out[used++] = '%';
            continue;
        }
        char mapKey[128];
        bool hasMapKey = false;
        if (f[i] == '(') {
            i++;
            int klen = 0;
            while (i < len && f[i] != ')' && klen < 127) mapKey[klen++] = f[i++];
            mapKey[klen] = '\0';
            if (i < len && f[i] == ')') i++;
            hasMapKey = true;
        }
        if (i >= len) { free(out); runtimeError("ValueError: incomplete format specifier."); return false; }
        char spec[32];
        int sp = 0;
        while (i < len && strchr("-+ 0#", f[i]) != NULL && sp < 24) spec[sp++] = f[i++];
        while (i < len && f[i] >= '0' && f[i] <= '9' && sp < 28) spec[sp++] = f[i++];
        if (i < len && f[i] == '.') {
            spec[sp++] = f[i++];
            while (i < len && f[i] >= '0' && f[i] <= '9' && sp < 30) spec[sp++] = f[i++];
        }
        if (i >= len) { free(out); runtimeError("ValueError: incomplete format specifier."); return false; }
        char type = f[i];
        Value arg;
        if (hasMapKey) {
            if (!IS_DICT(args) || !dictGetByCString(AS_DICT(args), mapKey, &arg)) {
                free(out);
                runtimeError("KeyError: '%s'", mapKey);
                return false;
            }
        } else {
            if (argIdx >= argCount) { free(out); runtimeError("TypeError: not enough arguments for format string."); return false; }
            arg = argv[argIdx++];
        }

        if (type == 'r') {
            Value reprFn;
            ObjString* reprName = copyString("repr", 4);
            if (tableGet(&vm.globals, reprName, &reprFn) && IS_NATIVE(reprFn)) {
                Value one = arg;
                Value rep = AS_NATIVE(reprFn)->function(1, &one);
                if (vm.exceptionRaised) { free(out); return false; }
                arg = rep;
            }
            type = 's';
        } else if (type == 'a') {
            Value reprFn;
            ObjString* reprName = copyString("repr", 4);
            if (tableGet(&vm.globals, reprName, &reprFn) && IS_NATIVE(reprFn)) {
                Value one = arg;
                Value rep = AS_NATIVE(reprFn)->function(1, &one);
                if (vm.exceptionRaised) { free(out); return false; }
                char* escaped = asciiEscapeAlloc(IS_STRING(rep) ? AS_CSTRING(rep) : "");
                if (escaped == NULL) { free(out); runtimeError("Out of memory in % formatting."); return false; }
                arg = OBJ_VAL(copyString(escaped, (int)strlen(escaped)));
                free(escaped);
            }
            type = 's';
        }
        if ((type == 'd' || type == 'i' || type == 'u' || type == 'x' || type == 'X' ||
             type == 'o' || type == 'c') && IS_FLOAT(arg)) {
            arg = INT_VAL((int64_t)AS_FLOAT(arg));
        }
        char mapped = type;
        if (mapped == 'i' || mapped == 'u') mapped = 'd';
        if (type == '%') {
            free(out);
            runtimeError("ValueError: unsupported format character '%%'.");
            return false;
        }
        spec[sp++] = mapped;
        spec[sp] = '\0';
        gcProtectTemp(arg);
        Value text = formatValueWithSpec(arg, spec);
        gcPopTemps(1);
        if (!IS_STRING(text)) { free(out); return false; }
        const char* t = objStringChars(AS_STRING(text));
        size_t tlen = strlen(t);
        while (used + tlen + 2 > capacity) {
            capacity *= 2;
            char* grown = (char*)realloc(out, capacity);
            if (grown == NULL) { free(out); runtimeError("Out of memory in % formatting."); return false; }
            out = grown;
        }
        memcpy(out + used, t, tlen);
        used += tlen;
    }
    out[used] = '\0';
    Value result = OBJ_VAL(copyString(out, (int)used));
    free(out);
    push(result);
    return true;
}

bool vmExecuteModulo(void) {
    Value b = pop();
    Value a = pop();
    if (IS_STRING(a)) {
        gcProtectTemp(a);
        gcProtectTemp(b);
        bool ok = stringPercentFormat(a, b);
        gcPopTemps(2);
        return ok;
    }
    if (IS_BIGINT(a) || IS_BIGINT(b)) {
        if ((IS_BIGINT(a) || IS_INT(a) || IS_BOOL(a)) && (IS_BIGINT(b) || IS_INT(b) || IS_BOOL(b))) {
            ObjBigInt* bia = IS_BIGINT(a) ? AS_BIGINT(a) : bigIntFromInt64(IS_INT(a) ? AS_INT(a) : (AS_BOOL(a) ? 1 : 0));
            push(OBJ_VAL(bia));
            ObjBigInt* bib = IS_BIGINT(b) ? AS_BIGINT(b) : bigIntFromInt64(IS_INT(b) ? AS_INT(b) : (AS_BOOL(b) ? 1 : 0));
            push(OBJ_VAL(bib));
            if (bib->size == 0) {
                pop(); pop();
                runtimeError("ZeroDivisionError: integer modulo by zero");
                return false;
            }
            ObjBigInt* res = bigIntMod(bia, bib);
            pop(); pop();
            push(bigIntToCanonicalValue(res));
            return true;
        } else if (IS_FLOAT(a) || IS_FLOAT(b)) {
            double da = IS_BIGINT(a) ? bigIntToDouble(AS_BIGINT(a)) : (IS_BOOL(a) ? (AS_BOOL(a) ? 1.0 : 0.0) : AS_NUMBER(a));
            double db = IS_BIGINT(b) ? bigIntToDouble(AS_BIGINT(b)) : (IS_BOOL(b) ? (AS_BOOL(b) ? 1.0 : 0.0) : AS_NUMBER(b));
            if (db == 0.0) {
                runtimeError("ZeroDivisionError: float modulo by zero");
                return false;
            }
            double m = fmod(da, db);
            if (m != 0.0 && ((m < 0.0) != (db < 0.0))) m += db;
            push(FLOAT_VAL(m));
            return true;
        }
    }
    if ((IS_INT(a) || IS_BOOL(a)) && (IS_INT(b) || IS_BOOL(b))) {
        int64_t av = IS_INT(a) ? AS_INT(a) : (int64_t)(AS_BOOL(a) ? 1 : 0);
        int64_t bv = IS_INT(b) ? AS_INT(b) : (int64_t)(AS_BOOL(b) ? 1 : 0);
        if (bv == 0) {
            runtimeError("ZeroDivisionError: integer modulo by zero");
            return false;
        }
        int64_t m = (av == INT64_MIN && bv == -1) ? 0 : av % bv;
        if (m != 0 && ((m < 0) != (bv < 0))) m += bv;
        push(INT_VAL(m));
    } else if ((IS_NUMBER(a) || IS_BOOL(a)) && (IS_NUMBER(b) || IS_BOOL(b))) {
        double da = IS_BOOL(a) ? (AS_BOOL(a) ? 1.0 : 0.0) : AS_NUMBER(a);
        double db = IS_BOOL(b) ? (AS_BOOL(b) ? 1.0 : 0.0) : AS_NUMBER(b);
        if (db == 0.0) {
            runtimeError("ZeroDivisionError: float modulo by zero");
            return false;
        }
        double m = fmod(da, db);
        if (m != 0.0 && ((m < 0.0) != (db < 0.0))) m += db;
        push(FLOAT_VAL(m));
    } else {
        runtimeError("Operands must be numbers for %%.");
        return false;
    }
    return true;
}

bool vmExecutePower(void) {
    Value b = pop();
    Value a = pop();
    if ((IS_INT(a) || IS_BOOL(a) || IS_BIGINT(a)) && (IS_INT(b) || IS_BOOL(b) || IS_BIGINT(b))) {
        int64_t exp = 0;
        bool expIsBig = false;
        if (IS_BIGINT(b)) {
            if (!bigIntToInt64(AS_BIGINT(b), &exp)) {
                expIsBig = true;
            }
        } else {
            exp = IS_INT(b) ? AS_INT(b) : (int64_t)(AS_BOOL(b) ? 1 : 0);
        }
        if (expIsBig) {
            if (AS_BIGINT(b)->size < 0) {
                push(FLOAT_VAL(0.0));
                return true;
            }
            runtimeError("OverflowError: power exponent too large");
            return false;
        }
        if (exp < 0) {
            double da = IS_BIGINT(a) ? bigIntToDouble(AS_BIGINT(a)) : (IS_INT(a) ? (double)AS_INT(a) : (AS_BOOL(a) ? 1.0 : 0.0));
            push(FLOAT_VAL(pow(da, (double)exp)));
            return true;
        }
        ObjBigInt* bia = IS_BIGINT(a) ? AS_BIGINT(a) : bigIntFromInt64(IS_INT(a) ? AS_INT(a) : (AS_BOOL(a) ? 1 : 0));
        push(OBJ_VAL(bia));
        ObjBigInt* bib = IS_BIGINT(b) ? AS_BIGINT(b) : bigIntFromInt64(exp);
        push(OBJ_VAL(bib));
        ObjBigInt* res = bigIntPow(bia, bib);
        pop(); pop();
        push(bigIntToCanonicalValue(res));
        return true;
    } else if ((IS_NUMBER(a) || IS_BOOL(a) || IS_BIGINT(a)) && (IS_NUMBER(b) || IS_BOOL(b) || IS_BIGINT(b))) {
        double da = IS_BIGINT(a) ? bigIntToDouble(AS_BIGINT(a)) : (IS_BOOL(a) ? (AS_BOOL(a) ? 1.0 : 0.0) : AS_NUMBER(a));
        double db = IS_BIGINT(b) ? bigIntToDouble(AS_BIGINT(b)) : (IS_BOOL(b) ? (AS_BOOL(b) ? 1.0 : 0.0) : AS_NUMBER(b));
        push(FLOAT_VAL(pow(da, db)));
        return true;
    } else {
        runtimeError("Operands must be numbers for **.");
        return false;
    }
}

static bool callDunderBinary(Value a, Value b, const char* name) {
    if (IS_INSTANCE(a)) {
        ObjInstance* inst = AS_INSTANCE(a);
        ObjString* mName = copyString(name, (int)strlen(name));
        push(OBJ_VAL(mName));
        Value method = NONE_VAL;
        bool found = false;
        for (int _i = 0; _i < inst->klass->mroCount; _i++) {
            ObjClass* klass = inst->klass->mro[_i];
            if (tableGet(&klass->methods, mName, &method)) {
                found = true;
                break;
            }
        }
        pop();
        if (found) {
            push(a);
            push(b);
            if (callValue(method, 1)) {
                if (run() == INTERPRET_OK) {
                    return true;
                }
            }
            return false;
        }
    }
    return false;
}

bool vmExecuteMatmul(void) {
    Value b = pop();
    Value a = pop();
    if (IS_TENSOR(a) && IS_TENSOR(b)) {
        ObjTensor* res = autogradMatMul(AS_TENSOR(a), AS_TENSOR(b));
        if (res == NULL) return false;
        push(OBJ_VAL(res));
    } else if (callDunderBinary(a, b, "__matmul__")) {
        return true;
    } else {
        runtimeError("Operands for @ must be tensors or implement __matmul__.");
        return false;
    }
    return true;
}

bool vmExecuteFloorDivide(void) {
    Value b = pop();
    Value a = pop();
    if (IS_BIGINT(a) || IS_BIGINT(b)) {
        if ((IS_BIGINT(a) || IS_INT(a) || IS_BOOL(a)) && (IS_BIGINT(b) || IS_INT(b) || IS_BOOL(b))) {
            ObjBigInt* bia = IS_BIGINT(a) ? AS_BIGINT(a) : bigIntFromInt64(IS_INT(a) ? AS_INT(a) : (AS_BOOL(a) ? 1 : 0));
            push(OBJ_VAL(bia));
            ObjBigInt* bib = IS_BIGINT(b) ? AS_BIGINT(b) : bigIntFromInt64(IS_INT(b) ? AS_INT(b) : (AS_BOOL(b) ? 1 : 0));
            push(OBJ_VAL(bib));
            if (bib->size == 0) {
                pop(); pop();
                runtimeError("ZeroDivisionError: floor division by zero");
                return false;
            }
            ObjBigInt* res = bigIntFloorDiv(bia, bib);
            pop(); pop();
            push(bigIntToCanonicalValue(res));
            return true;
        } else if (IS_FLOAT(a) || IS_FLOAT(b)) {
            double da = IS_BIGINT(a) ? bigIntToDouble(AS_BIGINT(a)) : (IS_BOOL(a) ? (AS_BOOL(a) ? 1.0 : 0.0) : AS_NUMBER(a));
            double db = IS_BIGINT(b) ? bigIntToDouble(AS_BIGINT(b)) : (IS_BOOL(b) ? (AS_BOOL(b) ? 1.0 : 0.0) : AS_NUMBER(b));
            if (db == 0.0) {
                runtimeError("ZeroDivisionError: floor division by zero");
                return false;
            }
            push(FLOAT_VAL(floor(da / db)));
            return true;
        }
    }
    if (IS_INT(a) && IS_INT(b)) {
        int64_t bv = AS_INT(b);
        if (bv == 0) { runtimeError("ZeroDivisionError: floor division by zero"); return false; }
        int64_t av = AS_INT(a);
        if (av == INT64_MIN && bv == -1) {
            ObjBigInt* bia = bigIntFromInt64(av);
            push(OBJ_VAL(bia));
            ObjBigInt* bib = bigIntFromInt64(bv);
            push(OBJ_VAL(bib));
            ObjBigInt* resBi = bigIntFloorDiv(bia, bib);
            pop(); pop();
            push(bigIntToCanonicalValue(resBi));
            return true;
        }
        int64_t res = av / bv;
        int64_t rem = av % bv;
        if ((av ^ bv) < 0 && rem != 0) res--;
        push(INT_VAL(res));
    } else if (IS_NUMBER(a) && IS_NUMBER(b)) {
        double bv = AS_NUMBER(b);
        if (bv == 0) { runtimeError("ZeroDivisionError: floor division by zero"); return false; }
        push(FLOAT_VAL(floor(AS_NUMBER(a) / bv)));
    } else if (callDunderBinary(a, b, "__floordiv__")) {
        return true;
    } else {
        runtimeError("Operands must be numbers for //.");
        return false;
    }
    return true;
}

bool vmExecuteBitAnd(void) {
    Value b = pop();
    Value a = pop();
    if (IS_BIGINT(a) || IS_BIGINT(b)) {
        if ((IS_BIGINT(a) || IS_INT(a) || IS_BOOL(a)) && (IS_BIGINT(b) || IS_INT(b) || IS_BOOL(b))) {
            ObjBigInt* bia = IS_BIGINT(a) ? AS_BIGINT(a) : bigIntFromInt64(IS_INT(a) ? AS_INT(a) : (AS_BOOL(a) ? 1 : 0));
            push(OBJ_VAL(bia));
            ObjBigInt* bib = IS_BIGINT(b) ? AS_BIGINT(b) : bigIntFromInt64(IS_INT(b) ? AS_INT(b) : (AS_BOOL(b) ? 1 : 0));
            push(OBJ_VAL(bib));
            ObjBigInt* res = bigIntBitAnd(bia, bib);
            pop(); pop();
            push(bigIntToCanonicalValue(res));
            return true;
        }
    } else if (IS_INT(a) && IS_INT(b)) {
        push(INT_VAL(AS_INT(a) & AS_INT(b)));
    } else if (IS_DICT(a) && IS_DICT(b)) {
        ObjDict* da = AS_DICT(a); ObjDict* db = AS_DICT(b);
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        for (int i = 0; i < da->capacity; i++) {
            if (da->entries[i].isOccupied && !da->entries[i].isTombstone) {
                Value dummy;
                if (dictGet(db, da->entries[i].key, &dummy)) {
                    dictSet(res, da->entries[i].key, BOOL_VAL(true));
                }
            }
        }
        pop(); vm.stackTop[0] = OBJ_VAL(res); vm.stackTop++;
    } else if (IS_SET(a) && IS_SET(b)) {
        ObjSet* sa = AS_SET(a); ObjSet* sb = AS_SET(b);
        ObjSet* res = newSet();
        push(OBJ_VAL(res));
        for (int i = 0; i < sa->capacity; i++) {
            if (sa->entries[i].isOccupied && !sa->entries[i].isTombstone) {
                if (setGet(sb, sa->entries[i].key)) {
                    setSet(res, sa->entries[i].key);
                }
            }
        }
        pop(); vm.stackTop[0] = OBJ_VAL(res); vm.stackTop++;
    } else {
        runtimeError("Operands must be integers or sets for &.");
        return false;
    }
    return true;
}

bool vmExecuteBitOr(void) {
    Value b = pop();
    Value a = pop();
    if (IS_BIGINT(a) || IS_BIGINT(b)) {
        if ((IS_BIGINT(a) || IS_INT(a) || IS_BOOL(a)) && (IS_BIGINT(b) || IS_INT(b) || IS_BOOL(b))) {
            ObjBigInt* bia = IS_BIGINT(a) ? AS_BIGINT(a) : bigIntFromInt64(IS_INT(a) ? AS_INT(a) : (AS_BOOL(a) ? 1 : 0));
            push(OBJ_VAL(bia));
            ObjBigInt* bib = IS_BIGINT(b) ? AS_BIGINT(b) : bigIntFromInt64(IS_INT(b) ? AS_INT(b) : (AS_BOOL(b) ? 1 : 0));
            push(OBJ_VAL(bib));
            ObjBigInt* res = bigIntBitOr(bia, bib);
            pop(); pop();
            push(bigIntToCanonicalValue(res));
            return true;
        }
    } else if (IS_INT(a) && IS_INT(b)) {
        push(INT_VAL(AS_INT(a) | AS_INT(b)));
    } else if (IS_DICT(a) && IS_DICT(b)) {
        ObjDict* da = AS_DICT(a); ObjDict* db = AS_DICT(b);
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        /* PEP 584: merge values, with the right-hand dict overriding. */
        for (int i = 0; i < da->capacity; i++) {
            if (da->entries[i].isOccupied && !da->entries[i].isTombstone)
                dictSet(res, da->entries[i].key, da->entries[i].value);
        }
        for (int i = 0; i < db->capacity; i++) {
            if (db->entries[i].isOccupied && !db->entries[i].isTombstone)
                dictSet(res, db->entries[i].key, db->entries[i].value);
        }
        pop(); vm.stackTop[0] = OBJ_VAL(res); vm.stackTop++;
    } else if (IS_SET(a) && IS_SET(b)) {
        ObjSet* sa = AS_SET(a); ObjSet* sb = AS_SET(b);
        ObjSet* res = newSet();
        push(OBJ_VAL(res));
        for (int i = 0; i < sa->capacity; i++) {
            if (sa->entries[i].isOccupied && !sa->entries[i].isTombstone)
                setSet(res, sa->entries[i].key);
        }
        for (int i = 0; i < sb->capacity; i++) {
            if (sb->entries[i].isOccupied && !sb->entries[i].isTombstone)
                setSet(res, sb->entries[i].key);
        }
        pop(); vm.stackTop[0] = OBJ_VAL(res); vm.stackTop++;
    } else {
        runtimeError("Operands must be integers or sets for |.");
        return false;
    }
    return true;
}

bool vmExecuteBitXor(void) {
    Value b = pop();
    Value a = pop();
    if (IS_BIGINT(a) || IS_BIGINT(b)) {
        if ((IS_BIGINT(a) || IS_INT(a) || IS_BOOL(a)) && (IS_BIGINT(b) || IS_INT(b) || IS_BOOL(b))) {
            ObjBigInt* bia = IS_BIGINT(a) ? AS_BIGINT(a) : bigIntFromInt64(IS_INT(a) ? AS_INT(a) : (AS_BOOL(a) ? 1 : 0));
            push(OBJ_VAL(bia));
            ObjBigInt* bib = IS_BIGINT(b) ? AS_BIGINT(b) : bigIntFromInt64(IS_INT(b) ? AS_INT(b) : (AS_BOOL(b) ? 1 : 0));
            push(OBJ_VAL(bib));
            ObjBigInt* res = bigIntBitXor(bia, bib);
            pop(); pop();
            push(bigIntToCanonicalValue(res));
            return true;
        }
    } else if (IS_INT(a) && IS_INT(b)) {
        push(INT_VAL(AS_INT(a) ^ AS_INT(b)));
    } else if (IS_DICT(a) && IS_DICT(b)) {
        ObjDict* da = AS_DICT(a); ObjDict* db = AS_DICT(b);
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        for (int i = 0; i < da->capacity; i++) {
            if (da->entries[i].isOccupied && !da->entries[i].isTombstone) {
                Value dummy;
                if (!dictGet(db, da->entries[i].key, &dummy))
                    dictSet(res, da->entries[i].key, BOOL_VAL(true));
            }
        }
        for (int i = 0; i < db->capacity; i++) {
            if (db->entries[i].isOccupied && !db->entries[i].isTombstone) {
                Value dummy;
                if (!dictGet(da, db->entries[i].key, &dummy))
                    dictSet(res, db->entries[i].key, BOOL_VAL(true));
            }
        }
        pop(); vm.stackTop[0] = OBJ_VAL(res); vm.stackTop++;
    } else if (IS_SET(a) && IS_SET(b)) {
        ObjSet* sa = AS_SET(a); ObjSet* sb = AS_SET(b);
        ObjSet* res = newSet();
        push(OBJ_VAL(res));
        for (int i = 0; i < sa->capacity; i++) {
            if (sa->entries[i].isOccupied && !sa->entries[i].isTombstone) {
                if (!setGet(sb, sa->entries[i].key))
                    setSet(res, sa->entries[i].key);
            }
        }
        for (int i = 0; i < sb->capacity; i++) {
            if (sb->entries[i].isOccupied && !sb->entries[i].isTombstone) {
                if (!setGet(sa, sb->entries[i].key))
                    setSet(res, sb->entries[i].key);
            }
        }
        pop(); vm.stackTop[0] = OBJ_VAL(res); vm.stackTop++;
    } else {
        runtimeError("Operands must be integers or sets for ^.");
        return false;
    }
    return true;
}

bool vmExecuteBitNot(void) {
    Value a = pop();
    if (IS_BIGINT(a)) {
        push(bigIntToCanonicalValue(bigIntBitNot(AS_BIGINT(a))));
        return true;
    } else if (IS_INT(a)) {
        push(INT_VAL(~AS_INT(a)));
        return true;
    } else if (IS_BOOL(a)) {
        push(INT_VAL(~(int64_t)(AS_BOOL(a) ? 1 : 0)));
        return true;
    } else {
        runtimeError("Operand must be an integer for ~.");
        return false;
    }
}

bool vmExecuteShiftLeft(void) {
    Value b = pop();
    Value a = pop();
    if ((IS_INT(a) || IS_BIGINT(a)) && (IS_INT(b) || IS_BIGINT(b))) {
        int64_t shift = 0;
        if (IS_BIGINT(b)) {
            if (AS_BIGINT(b)->size < 0) { runtimeError("ValueError: negative shift count"); return false; }
            if (!bigIntToInt64(AS_BIGINT(b), &shift)) {
                runtimeError("OverflowError: shift count too large");
                return false;
            }
        } else {
            shift = AS_INT(b);
            if (shift < 0) { runtimeError("ValueError: negative shift count"); return false; }
        }
        if (shift > 1000000) {
            runtimeError("OverflowError: shift count too large");
            return false;
        }
        ObjBigInt* bia = IS_BIGINT(a) ? AS_BIGINT(a) : bigIntFromInt64(AS_INT(a));
        push(OBJ_VAL(bia));
        ObjBigInt* res = bigIntShiftLeft(bia, (uint64_t)shift);
        pop();
        push(bigIntToCanonicalValue(res));
        return true;
    } else {
        runtimeError("Operands must be integers for <<.");
        return false;
    }
}

bool vmExecuteShiftRight(void) {
    Value b = pop();
    Value a = pop();
    if ((IS_INT(a) || IS_BIGINT(a)) && (IS_INT(b) || IS_BIGINT(b))) {
        int64_t shift = 0;
        if (IS_BIGINT(b)) {
            if (AS_BIGINT(b)->size < 0) { runtimeError("ValueError: negative shift count"); return false; }
            if (!bigIntToInt64(AS_BIGINT(b), &shift)) {
                bool isNeg = IS_BIGINT(a) ? (AS_BIGINT(a)->size < 0) : (AS_INT(a) < 0);
                push(INT_VAL(isNeg ? -1 : 0));
                return true;
            }
        } else {
            shift = AS_INT(b);
            if (shift < 0) { runtimeError("ValueError: negative shift count"); return false; }
        }
        ObjBigInt* bia = IS_BIGINT(a) ? AS_BIGINT(a) : bigIntFromInt64(AS_INT(a));
        push(OBJ_VAL(bia));
        ObjBigInt* res = bigIntShiftRight(bia, (uint64_t)shift);
        pop();
        push(bigIntToCanonicalValue(res));
        return true;
    } else {
        runtimeError("Operands must be integers for >>.");
        return false;
    }
}

/* ---- P1-7: fused string-concat chain ------------------------------------
 * Runtime for OP_CONCAT_LOCAL (slot, count): the compiler fused
 * `local = local + p1 + ... + pN` (or `local += ...`). The parts sit on the
 * VM stack; the chain's left operand is read from the frame slot.
 *
 * Fast path: left is a string and every part is a string / int / plain
 * value -> ONE buffer allocation and the growing prefix is copied ONCE
 * (the unfused chain copied it once per intermediate). Non-string parts
 * convert through valueToStringAlloc exactly like the OP_ADD generic
 * branch; int parts format through fastIntToStr exactly like the OP_ADD
 * string+int branch. Instance parts (possible __radd__) and non-string
 * lefts fall back to running the real vmExecuteAdd per part in the
 * original order, which reproduces unfused semantics bit-for-bit.
 * GC: left is rooted in the frame slot, parts are on the stack, conv/buf
 * are plain malloc memory invisible to the GC. */
bool vmExecuteConcatLocal(Value left, int count) {
    if (count <= 0 || count > 255) {
        runtimeError("Internal: invalid concat chain length.");
        return false;
    }
    Value* parts = vm.stackTop - count;

    if (!IS_STRING(left)) goto fallback;

    {
        ObjString* acc = AS_STRING(left);
        int64_t total = acc->length;
        char* conv[256];
        int j;

        for (j = 0; j < count; j++) conv[j] = NULL;

        for (j = 0; j < count; j++) {
            Value p = parts[j];
            if (IS_STRING(p)) {
                total += AS_STRING(p)->length;
            } else if (IS_INT(p)) {
                char scratch[40];
                total += fastIntToStr(AS_INT(p), scratch);
            } else if (IS_INSTANCE(p)) {
                int k;
                for (k = 0; k < count; k++) { free(conv[k]); conv[k] = NULL; }
                goto fallback; /* __radd__ dispatch must stay exact */
            } else {
                conv[j] = valueToStringAlloc(p);
                total += (int64_t)strlen(conv[j]);
            }
        }
        if (total > 2147483647LL) {
            runtimeError("String result too long.");
            return false;
        }

        /* KI-3 (P1-7 full): linear fold. If the accumulator or any string part
           is a cons cell, or the result exceeds the eager threshold, build an
           immutable cons tree instead of one big buffer. Each step is O(1), so
           repeated concat chains accumulate in linear total time. Every
           intermediate stays rooted on the VM stack across allocations. */
        {
            bool consPath = acc->isCons || total > RUDY_CONS_EAGER_MAX;
            if (!consPath) {
                for (j = 0; j < count; j++) {
                    Value p = parts[j];
                    if (IS_STRING(p) && AS_STRING(p)->isCons) { consPath = true; break; }
                }
            }
            if (consPath) {
                ObjString* head = acc;
                ObjString* part;
                push(OBJ_VAL(head)); /* root the chain head; parts stays valid (fixed stack array) */
                for (j = 0; j < count; j++) {
                    Value p = parts[j];
                    if (IS_STRING(p)) {
                        part = AS_STRING(p);
                    } else if (IS_INT(p)) {
                        char scratch[40];
                        int pLen = fastIntToStr(AS_INT(p), scratch);
                        part = copyDynamicString(scratch, pLen);
                        push(OBJ_VAL(part)); /* root the fresh leaf before the next allocation */
                    } else {
                        part = takeDynamicString(conv[j], (int)strlen(conv[j]));
                        conv[j] = NULL;
                        push(OBJ_VAL(part));
                    }
                    head = newConsString(AS_STRING(vm.stackTop[-2]), part);
                    if (head == NULL) {
                        int k;
                        for (k = 0; k < count; k++) free(conv[k]);
                        runtimeError("String result too long.");
                        return false; /* runtimeError resets the stack */
                    }
                    vm.stackTop[-2] = OBJ_VAL(head); /* replace the stale head slot */
                    vm.stackTop--;                   /* drop the leaf slot */
                }
                vm.stackTop[-1 - count] = vm.stackTop[-1]; /* move head over parts[0] */
                vm.stackTop -= count;
                return true;
            }
        }

        char* buf = ALLOCATE(char, (size_t)total + 1);
        int64_t off = 0;
        if (acc->length > 0) {
            memcpy(buf, objStringChars(acc), (size_t)acc->length);
            off = acc->length;
        }
        for (j = 0; j < count; j++) {
            Value p = parts[j];
            if (IS_STRING(p)) {
                ObjString* sp = AS_STRING(p);
                if (sp->length > 0) {
                    memcpy(buf + off, objStringChars(sp), (size_t)sp->length);
                    off += sp->length;
                }
            } else if (IS_INT(p)) {
                off += fastIntToStr(AS_INT(p), buf + off);
            } else {
                size_t l = strlen(conv[j]);
                if (l > 0) memcpy(buf + off, conv[j], l);
                off += (int64_t)l;
                free(conv[j]);
                conv[j] = NULL;
            }
        }
        buf[total] = '\0';

        ObjString* result = takeDynamicString(buf, (int)total);
        vm.stackTop -= (count - 1);
        vm.stackTop[-1] = OBJ_VAL(result);
        return true;
    }

fallback:
    /* Exact replication of the unfused chain: push the left operand, then
       run the same arithmetic vm.c's OP_ADD performs once per part (int
       and float fast paths first, then the full vmExecuteAdd). Part j sits
       at stackTop[-1 - count + j] because each round restores the layout.
       Afterwards the stack holds [p0..pN-1, T]; T is copied down over p0
       and the N original parts are dropped, leaving exactly [T]. */
    {
        int j;
        push(left);
        for (j = 0; j < count; j++) {
            Value p = vm.stackTop[-1 - count + j];
            push(p);
            Value b = vm.stackTop[-1];
            Value a = vm.stackTop[-2];
            /* mirror src/runtime/vm.c OP_ADD numeric fast paths exactly */
            if (LIKELY(a.type == VAL_INT && b.type == VAL_INT)) {
                vm.stackTop[-2].as.integer = (int64_t)((uint64_t)a.as.integer + (uint64_t)b.as.integer); /* KI-12: wrap */
                vm.stackTop--;
            } else if (a.type == VAL_FLOAT && b.type == VAL_FLOAT) {
                vm.stackTop[-2] = FLOAT_VAL(a.as.number + b.as.number);
                vm.stackTop--;
            } else if (IS_NUMBER(a) && IS_NUMBER(b)) {
                vm.stackTop[-2] = FLOAT_VAL(AS_NUMBER(a) + AS_NUMBER(b));
                vm.stackTop--;
            } else if (!vmExecuteAdd()) {
                return false;
            }
        }
        vm.stackTop[-1 - count] = vm.stackTop[-1];
        vm.stackTop -= count;
        return true;
    }
}
