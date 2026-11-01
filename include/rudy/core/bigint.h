#ifndef RUDY_BIGINT_H
#define RUDY_BIGINT_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

typedef uint32_t mp_digit;
typedef uint64_t mp_word;

#define MP_DIGIT_BITS 30
#define MP_DIGIT_MASK ((mp_digit)0x3FFFFFFF)
#define MP_BASE       (((mp_word)1) << MP_DIGIT_BITS)
#define MP_INLINE_CAP 4

struct ObjBigInt {
    Obj obj;
    int32_t size;       // Number of limbs; sign encoded in sign of size (< 0 is negative, > 0 is positive, 0 is zero)
    int32_t capacity;   // Allocated limb capacity
    mp_digit* digits;   // Pointer to limbs (least significant first); points to inlineBuffer if capacity <= MP_INLINE_CAP
    mp_digit inlineBuffer[MP_INLINE_CAP]; // 120 bits inline (covers up to 1.3e36 with zero secondary heap alloc)
};

// Lifecycle & constructors
ObjBigInt* newBigInt(int capacity);
ObjBigInt* bigIntCopy(ObjBigInt* src);
void       bigIntNormalize(ObjBigInt* bi);
ObjBigInt* bigIntFromInt64(int64_t value);
ObjBigInt* bigIntFromUint64(uint64_t value, bool isNegative);
ObjBigInt* bigIntFromDouble(double value);
ObjBigInt* bigIntFromString(const char* str, int length, int base);

// Conversions & formatting
bool   bigIntToInt64(ObjBigInt* bi, int64_t* outValue);
double bigIntToDouble(ObjBigInt* bi);
char*  bigIntToString(ObjBigInt* bi, int base);
Value  bigIntToCanonicalValue(ObjBigInt* bi);

// Arithmetic (returning ObjBigInt*)
ObjBigInt* bigIntAdd(ObjBigInt* a, ObjBigInt* b);
ObjBigInt* bigIntSub(ObjBigInt* a, ObjBigInt* b);
ObjBigInt* bigIntMul(ObjBigInt* a, ObjBigInt* b);
ObjBigInt* bigIntFloorDiv(ObjBigInt* a, ObjBigInt* b);
ObjBigInt* bigIntMod(ObjBigInt* a, ObjBigInt* b);
ObjBigInt* bigIntPow(ObjBigInt* base, ObjBigInt* exp);
ObjBigInt* bigIntNegate(ObjBigInt* a);
ObjBigInt* bigIntAbs(ObjBigInt* a);
ObjBigInt* bigIntShiftLeft(ObjBigInt* a, int64_t shift);
ObjBigInt* bigIntShiftRight(ObjBigInt* a, int64_t shift);
ObjBigInt* bigIntBitAnd(ObjBigInt* a, ObjBigInt* b);
ObjBigInt* bigIntBitOr(ObjBigInt* a, ObjBigInt* b);
ObjBigInt* bigIntBitXor(ObjBigInt* a, ObjBigInt* b);
ObjBigInt* bigIntBitNot(ObjBigInt* a);

// Comparison & Hash
int      bigIntCompare(ObjBigInt* a, ObjBigInt* b); // <0, 0, >0
bool     bigIntEqualsInt64(ObjBigInt* a, int64_t b);
int      bigIntCompareInt64(ObjBigInt* a, int64_t b);
uint32_t bigIntHash(ObjBigInt* bi);

// Portable 64-bit overflow-checked arithmetic helpers
static inline bool addInt64Overflow(int64_t a, int64_t b, int64_t* result) {
#if defined(__has_builtin)
  #if __has_builtin(__builtin_add_overflow)
    return __builtin_add_overflow(a, b, result);
  #endif
#endif
    if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) {
        return true;
    }
    *result = a + b;
    return false;
}

static inline bool subInt64Overflow(int64_t a, int64_t b, int64_t* result) {
#if defined(__has_builtin)
  #if __has_builtin(__builtin_sub_overflow)
    return __builtin_sub_overflow(a, b, result);
  #endif
#endif
    if ((b > 0 && a < INT64_MIN + b) || (b < 0 && a > INT64_MAX + b)) {
        return true;
    }
    *result = a - b;
    return false;
}

static inline bool mulInt64Overflow(int64_t a, int64_t b, int64_t* result) {
#if defined(__has_builtin)
  #if __has_builtin(__builtin_mul_overflow)
    return __builtin_mul_overflow(a, b, result);
  #endif
#endif
    if (a == 0 || b == 0) {
        *result = 0;
        return false;
    }
    if (a > 0) {
        if (b > 0) {
            if (a > INT64_MAX / b) return true;
        } else {
            if (b < INT64_MIN / a) return true;
        }
    } else {
        if (b > 0) {
            if (a < INT64_MIN / b) return true;
        } else {
            if (a == -1 && b == INT64_MIN) return true;
            if (b == -1 && a == INT64_MIN) return true;
            if (a < INT64_MAX / b) return true;
        }
    }
    *result = a * b;
    return false;
}

#endif // RUDY_BIGINT_H
