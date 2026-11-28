#include "rudy/core/bigint.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"
#include <ctype.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* =========================================================================
 * Rudy Native Arbitrary-Precision Integer (BigInt) Implementation
 * 30-bit limbs stored in uint32_t (mp_digit); inline short buffer optimization.
 * ========================================================================= */

// Normalize: remove leading zeros and ensure 0 has size 0
void bigIntNormalize(ObjBigInt* bi) {
    if (bi == NULL) return;
    int sign = bi->size < 0 ? -1 : (bi->size > 0 ? 1 : 0);
    int count = bi->size < 0 ? -bi->size : bi->size;
    while (count > 0 && bi->digits[count - 1] == 0) {
        count--;
    }
    bi->size = (count == 0) ? 0 : sign * count;
}

// Allocate a new BigInt with given limb capacity
ObjBigInt* newBigInt(int capacity) {
    if (capacity < MP_INLINE_CAP) capacity = MP_INLINE_CAP;
    ObjBigInt* bi = ALLOCATE_OBJ(ObjBigInt, OBJ_BIGINT);
    bi->capacity = capacity;
    bi->size = 0;
    if (capacity <= MP_INLINE_CAP) {
        bi->digits = bi->inlineBuffer;
    } else {
        bi->digits = ALLOCATE(mp_digit, capacity);
    }
    memset(bi->digits, 0, capacity * sizeof(mp_digit));
    return bi;
}

// Deep copy of BigInt
ObjBigInt* bigIntCopy(ObjBigInt* src) {
    if (src == NULL) return newBigInt(MP_INLINE_CAP);
    int n = src->size < 0 ? -src->size : src->size;
    int cap = n > MP_INLINE_CAP ? n : MP_INLINE_CAP;
    ObjBigInt* copy = newBigInt(cap);
    copy->size = src->size;
    if (n > 0) {
        memcpy(copy->digits, src->digits, n * sizeof(mp_digit));
    }
    return copy;
}

// Construct from int64_t
ObjBigInt* bigIntFromInt64(int64_t value) {
    if (value == 0) return newBigInt(MP_INLINE_CAP);
    bool isNeg = (value < 0);
    uint64_t uval = isNeg ? (0 - (uint64_t)value) : (uint64_t)value;
    ObjBigInt* bi = newBigInt(3);
    int count = 0;
    while (uval > 0) {
        bi->digits[count++] = (mp_digit)(uval & MP_DIGIT_MASK);
        uval >>= MP_DIGIT_BITS;
    }
    bi->size = isNeg ? -count : count;
    bigIntNormalize(bi);
    return bi;
}

// Construct from uint64_t with sign
ObjBigInt* bigIntFromUint64(uint64_t value, bool isNegative) {
    if (value == 0) return newBigInt(MP_INLINE_CAP);
    ObjBigInt* bi = newBigInt(3);
    int count = 0;
    while (value > 0) {
        bi->digits[count++] = (mp_digit)(value & MP_DIGIT_MASK);
        value >>= MP_DIGIT_BITS;
    }
    bi->size = isNegative ? -count : count;
    bigIntNormalize(bi);
    return bi;
}

// Construct from double
ObjBigInt* bigIntFromDouble(double value) {
    if (isnan(value) || isinf(value) || value == 0.0) {
        return newBigInt(MP_INLINE_CAP);
    }
    bool isNeg = (value < 0);
    double d = isNeg ? -value : value;
    int cap = 8;
    ObjBigInt* bi = newBigInt(cap);
    double base = (double)MP_BASE;
    int count = 0;
    while (d >= 1.0) {
        double rem = fmod(d, base);
        if (count >= bi->capacity) {
            int oldCap = bi->capacity;
            int newCap = oldCap * 2;
            mp_digit* newDigits = ALLOCATE(mp_digit, newCap);
            memcpy(newDigits, bi->digits, count * sizeof(mp_digit));
            if (bi->digits != bi->inlineBuffer) {
                FREE_ARRAY(mp_digit, bi->digits, oldCap);
            }
            bi->digits = newDigits;
            bi->capacity = newCap;
        }
        bi->digits[count++] = (mp_digit)rem;
        d = floor(d / base);
    }
    bi->size = isNeg ? -count : count;
    bigIntNormalize(bi);
    return bi;
}

// Try converting to int64_t; returns false if out of range
bool bigIntToInt64(ObjBigInt* bi, int64_t* outValue) {
    if (bi == NULL || bi->size == 0) {
        *outValue = 0;
        return true;
    }
    int sa = bi->size < 0 ? -bi->size : bi->size;
    if (sa > 3) return false;
    if (sa == 3) {
        if (bi->size > 0) {
            if (bi->digits[2] > 7) return false;
        } else {
            if (bi->digits[2] > 8) return false;
            if (bi->digits[2] == 8 && (bi->digits[1] != 0 || bi->digits[0] != 0)) return false;
            if (bi->digits[2] == 8) {
                *outValue = INT64_MIN;
                return true;
            }
        }
        uint64_t uval = ((uint64_t)bi->digits[2] << 60) |
                        ((uint64_t)bi->digits[1] << 30) |
                        (uint64_t)bi->digits[0];
        *outValue = (bi->size < 0) ? (int64_t)(0 - uval) : (int64_t)uval;
        return true;
    }
    uint64_t uval = 0;
    if (sa == 2) {
        uval = ((uint64_t)bi->digits[1] << 30) | (uint64_t)bi->digits[0];
    } else if (sa == 1) {
        uval = (uint64_t)bi->digits[0];
    }
    *outValue = (bi->size < 0) ? (int64_t)(0 - uval) : (int64_t)uval;
    return true;
}

// Convert to double
double bigIntToDouble(ObjBigInt* bi) {
    if (bi == NULL || bi->size == 0) return 0.0;
    int sa = bi->size < 0 ? -bi->size : bi->size;
    double d = 0.0;
    double base = (double)MP_BASE;
    for (int i = sa - 1; i >= 0; i--) {
        d = d * base + (double)bi->digits[i];
    }
    return bi->size < 0 ? -d : d;
}

// Canonical value helper: demotes to INT_VAL if fits in int64_t, otherwise OBJ_VAL
Value bigIntToCanonicalValue(ObjBigInt* bi) {
    if (bi == NULL) return INT_VAL(0);
    int64_t iv;
    if (bigIntToInt64(bi, &iv)) {
        return INT_VAL(iv);
    }
    return OBJ_VAL(bi);
}

// Compare magnitudes: returns 1 if |a| > |b|, -1 if |a| < |b|, 0 if |a| == |b|
static int compareMagnitudes(ObjBigInt* a, ObjBigInt* b) {
    int sa = a->size < 0 ? -a->size : a->size;
    int sb = b->size < 0 ? -b->size : b->size;
    if (sa != sb) return sa > sb ? 1 : -1;
    for (int i = sa - 1; i >= 0; i--) {
        if (a->digits[i] != b->digits[i]) {
            return a->digits[i] > b->digits[i] ? 1 : -1;
        }
    }
    return 0;
}

// Signed comparison: returns <0, 0, or >0
int bigIntCompare(ObjBigInt* a, ObjBigInt* b) {
    if (a == b) return 0;
    if (a->size != b->size) {
        if (a->size < 0 && b->size >= 0) return -1;
        if (a->size >= 0 && b->size < 0) return 1;
        if (a->size < 0) return a->size < b->size ? -1 : 1;
        return a->size > b->size ? 1 : -1;
    }
    if (a->size == 0) return 0;
    int mag = compareMagnitudes(a, b);
    return a->size < 0 ? -mag : mag;
}

bool bigIntEqualsInt64(ObjBigInt* a, int64_t b) {
    int64_t val;
    if (!bigIntToInt64(a, &val)) return false;
    return val == b;
}

int bigIntCompareInt64(ObjBigInt* a, int64_t b) {
    if (a == NULL || a->size == 0) {
        return (0 > b) ? 1 : ((0 < b) ? -1 : 0);
    }
    int64_t va;
    if (bigIntToInt64(a, &va)) {
        return (va > b) ? 1 : ((va < b) ? -1 : 0);
    }
    return (a->size > 0) ? 1 : -1;
}

// Magnitude addition: |a| + |b|
static ObjBigInt* addMagnitudes(ObjBigInt* a, ObjBigInt* b) {
    int sa = a->size < 0 ? -a->size : a->size;
    int sb = b->size < 0 ? -b->size : b->size;
    int maxLimbs = (sa > sb ? sa : sb) + 1;
    ObjBigInt* res = newBigInt(maxLimbs);
    uint64_t carry = 0;
    for (int i = 0; i < maxLimbs; i++) {
        uint64_t sum = carry;
        if (i < sa) sum += (uint64_t)a->digits[i];
        if (i < sb) sum += (uint64_t)b->digits[i];
        res->digits[i] = (mp_digit)(sum & MP_DIGIT_MASK);
        carry = sum >> MP_DIGIT_BITS;
    }
    res->size = maxLimbs;
    bigIntNormalize(res);
    return res;
}

// Magnitude subtraction: |a| - |b| (assumes |a| >= |b|)
static ObjBigInt* subMagnitudes(ObjBigInt* a, ObjBigInt* b) {
    int sa = a->size < 0 ? -a->size : a->size;
    int sb = b->size < 0 ? -b->size : b->size;
    ObjBigInt* res = newBigInt(sa);
    int64_t borrow = 0;
    for (int i = 0; i < sa; i++) {
        int64_t diff = (int64_t)a->digits[i] - borrow;
        if (i < sb) diff -= (int64_t)b->digits[i];
        if (diff < 0) {
            diff += (int64_t)MP_BASE;
            borrow = 1;
        } else {
            borrow = 0;
        }
        res->digits[i] = (mp_digit)diff;
    }
    res->size = sa;
    bigIntNormalize(res);
    return res;
}

// Signed addition
ObjBigInt* bigIntAdd(ObjBigInt* a, ObjBigInt* b) {
    if (a->size == 0) return bigIntCopy(b);
    if (b->size == 0) return bigIntCopy(a);
    bool aNeg = (a->size < 0);
    bool bNeg = (b->size < 0);
    ObjBigInt* res;
    if (aNeg == bNeg) {
        res = addMagnitudes(a, b);
        res->size = aNeg ? -res->size : res->size;
    } else {
        int cmp = compareMagnitudes(a, b);
        if (cmp >= 0) {
            res = subMagnitudes(a, b);
            res->size = aNeg ? -res->size : res->size;
        } else {
            res = subMagnitudes(b, a);
            res->size = bNeg ? -res->size : res->size;
        }
    }
    return res;
}

// Signed subtraction
ObjBigInt* bigIntSub(ObjBigInt* a, ObjBigInt* b) {
    if (b->size == 0) return bigIntCopy(a);
    if (a->size == 0) {
        ObjBigInt* res = bigIntCopy(b);
        res->size = -res->size;
        return res;
    }
    bool aNeg = (a->size < 0);
    bool bNeg = !(b->size < 0); // negated b sign
    ObjBigInt* res;
    if (aNeg == bNeg) {
        res = addMagnitudes(a, b);
        res->size = aNeg ? -res->size : res->size;
    } else {
        int cmp = compareMagnitudes(a, b);
        if (cmp >= 0) {
            res = subMagnitudes(a, b);
            res->size = aNeg ? -res->size : res->size;
        } else {
            res = subMagnitudes(b, a);
            res->size = bNeg ? -res->size : res->size;
        }
    }
    return res;
}

// Signed multiplication
ObjBigInt* bigIntMul(ObjBigInt* a, ObjBigInt* b) {
    if (a->size == 0 || b->size == 0) return newBigInt(MP_INLINE_CAP);
    int sa = a->size < 0 ? -a->size : a->size;
    int sb = b->size < 0 ? -b->size : b->size;
    ObjBigInt* res = newBigInt(sa + sb);
    for (int i = 0; i < sa; i++) {
        uint64_t carry = 0;
        uint64_t da = (uint64_t)a->digits[i];
        for (int j = 0; j < sb; j++) {
            uint64_t prod = (uint64_t)res->digits[i + j] + da * (uint64_t)b->digits[j] + carry;
            res->digits[i + j] = (mp_digit)(prod & MP_DIGIT_MASK);
            carry = prod >> MP_DIGIT_BITS;
        }
        res->digits[i + sb] += (mp_digit)carry;
    }
    res->size = ((a->size < 0) ^ (b->size < 0)) ? -(sa + sb) : (sa + sb);
    bigIntNormalize(res);
    return res;
}

// Single-limb helper for base conversion and repeated squaring
static ObjBigInt* bigIntMulSingleLimb(ObjBigInt* a, mp_digit factor) {
    if (a->size == 0 || factor == 0) return newBigInt(MP_INLINE_CAP);
    int sa = a->size < 0 ? -a->size : a->size;
    ObjBigInt* res = newBigInt(sa + 1);
    uint64_t carry = 0;
    uint64_t f = (uint64_t)factor;
    for (int i = 0; i < sa; i++) {
        uint64_t prod = (uint64_t)a->digits[i] * f + carry;
        res->digits[i] = (mp_digit)(prod & MP_DIGIT_MASK);
        carry = prod >> MP_DIGIT_BITS;
    }
    if (carry > 0) {
        res->digits[sa] = (mp_digit)carry;
        res->size = (a->size < 0) ? -(sa + 1) : (sa + 1);
    } else {
        res->size = (a->size < 0) ? -sa : sa;
    }
    bigIntNormalize(res);
    return res;
}

static ObjBigInt* bigIntAddSingleLimb(ObjBigInt* a, mp_digit addend) {
    if (addend == 0) return bigIntCopy(a);
    if (a->size == 0) {
        ObjBigInt* res = newBigInt(1);
        res->digits[0] = addend;
        res->size = 1;
        return res;
    }
    int sa = a->size < 0 ? -a->size : a->size;
    ObjBigInt* res = newBigInt(sa + 1);
    uint64_t carry = (uint64_t)addend;
    for (int i = 0; i < sa; i++) {
        uint64_t sum = (uint64_t)a->digits[i] + carry;
        res->digits[i] = (mp_digit)(sum & MP_DIGIT_MASK);
        carry = sum >> MP_DIGIT_BITS;
    }
    if (carry > 0) {
        res->digits[sa] = (mp_digit)carry;
        res->size = sa + 1;
    } else {
        res->size = sa;
    }
    if (a->size < 0) res->size = -res->size;
    bigIntNormalize(res);
    return res;
}

// Shift left: a << shift
ObjBigInt* bigIntShiftLeft(ObjBigInt* a, int64_t shift) {
    if (shift < 0) return bigIntShiftRight(a, -shift);
    if (shift == 0 || a->size == 0) return bigIntCopy(a);
    int limb_shift = (int)(shift / MP_DIGIT_BITS);
    int bit_shift = (int)(shift % MP_DIGIT_BITS);
    int sa = a->size < 0 ? -a->size : a->size;
    int totalLimbs = sa + limb_shift + 1;
    ObjBigInt* res = newBigInt(totalLimbs);
    uint64_t carry = 0;
    for (int i = 0; i < sa; i++) {
        uint64_t val = ((uint64_t)a->digits[i] << bit_shift) | carry;
        res->digits[i + limb_shift] = (mp_digit)(val & MP_DIGIT_MASK);
        carry = val >> MP_DIGIT_BITS;
    }
    if (carry > 0) {
        res->digits[sa + limb_shift] = (mp_digit)carry;
        res->size = sa + limb_shift + 1;
    } else {
        res->size = sa + limb_shift;
    }
    if (a->size < 0) res->size = -res->size;
    bigIntNormalize(res);
    return res;
}

// Shift right: a >> shift (arithmetic shift, rounding toward -infinity for negatives)
ObjBigInt* bigIntShiftRight(ObjBigInt* a, int64_t shift) {
    if (shift < 0) return bigIntShiftLeft(a, -shift);
    if (shift == 0 || a->size == 0) return bigIntCopy(a);
    int limb_shift = (int)(shift / MP_DIGIT_BITS);
    int bit_shift = (int)(shift % MP_DIGIT_BITS);
    int sa = a->size < 0 ? -a->size : a->size;
    if (limb_shift >= sa) {
        return a->size < 0 ? bigIntFromInt64(-1) : newBigInt(MP_INLINE_CAP);
    }
    ObjBigInt* res = newBigInt(sa - limb_shift);
    for (int i = limb_shift; i < sa; i++) {
        uint64_t low = (uint64_t)a->digits[i] >> bit_shift;
        uint64_t high = 0;
        if (i + 1 < sa && bit_shift > 0) {
            high = ((uint64_t)a->digits[i + 1] << (MP_DIGIT_BITS - bit_shift)) & MP_DIGIT_MASK;
        }
        res->digits[i - limb_shift] = (mp_digit)(low | high);
    }
    res->size = sa - limb_shift;
    if (a->size < 0) {
        res->size = -res->size;
        bool hadDiscarded = false;
        for (int i = 0; i < limb_shift; i++) {
            if (a->digits[i] != 0) { hadDiscarded = true; break; }
        }
        if (!hadDiscarded && bit_shift > 0) {
            if ((a->digits[limb_shift] & (((mp_digit)1 << bit_shift) - 1)) != 0) {
                hadDiscarded = true;
            }
        }
        if (hadDiscarded) {
            ObjBigInt* one = bigIntFromInt64(1);
            res = bigIntSub(res, one);
        }
    }
    bigIntNormalize(res);
    return res;
}

// Exponentiation by squaring: base ** exp
ObjBigInt* bigIntPow(ObjBigInt* base, ObjBigInt* exp) {
    if (exp->size <= 0) {
        return (exp->size == 0) ? bigIntFromInt64(1) : newBigInt(MP_INLINE_CAP);
    }
    if (base->size == 0) return newBigInt(MP_INLINE_CAP);
    if (base->size == 1 && base->digits[0] == 1) return bigIntFromInt64(1);
    if (base->size == -1 && base->digits[0] == 1) {
        bool isOdd = (exp->digits[0] & 1) != 0;
        return bigIntFromInt64(isOdd ? -1 : 1);
    }
    // Base 2 fast path (shift left)
    if (base->size == 1 && base->digits[0] == 2) {
        int64_t expInt;
        if (bigIntToInt64(exp, &expInt) && expInt > 0 && expInt <= 1000000) {
            return bigIntShiftLeft(bigIntFromInt64(1), expInt);
        }
    }
    if (base->size == -1 && base->digits[0] == 2) {
        int64_t expInt;
        if (bigIntToInt64(exp, &expInt) && expInt > 0 && expInt <= 1000000) {
            ObjBigInt* p = bigIntShiftLeft(bigIntFromInt64(1), expInt);
            if ((expInt & 1) != 0) {
                p->size = -p->size;
            }
            return p;
        }
    }
    int64_t expVal;
    if (!bigIntToInt64(exp, &expVal) || expVal > 1000000) {
        runtimeError("ValueError: Exceeds the limit for integer power conversion");
        return newBigInt(MP_INLINE_CAP);
    }
    // General repeated squaring with GC protection
    ObjBigInt* res = bigIntFromInt64(1);
    push(OBJ_VAL(res));
    ObjBigInt* cur = bigIntCopy(base);
    push(OBJ_VAL(cur));

    int64_t e = expVal;
    while (e > 0) {
        if (e & 1) {
            res = bigIntMul(res, cur);
            vm.stackTop[-2] = OBJ_VAL(res);
        }
        e >>= 1;
        if (e > 0) {
            cur = bigIntMul(cur, cur);
            vm.stackTop[-1] = OBJ_VAL(cur);
        }
    }
    pop(); pop();
    bigIntNormalize(res);
    return res;
}

// Single-limb division on magnitudes
static ObjBigInt* divRemSingleLimb(ObjBigInt* a, mp_digit divisor, mp_digit* outRem) {
    int sa = a->size < 0 ? -a->size : a->size;
    ObjBigInt* q = newBigInt(sa);
    uint64_t rem = 0;
    uint64_t div = (uint64_t)divisor;
    for (int i = sa - 1; i >= 0; i--) {
        uint64_t cur = (rem << MP_DIGIT_BITS) | (uint64_t)a->digits[i];
        q->digits[i] = (mp_digit)(cur / div);
        rem = cur % div;
    }
    q->size = sa;
    bigIntNormalize(q);
    if (outRem) *outRem = (mp_digit)rem;
    return q;
}

// General magnitude division: |a| = q * |b| + r via binary search per bit/limb
static void divModMagnitudes(ObjBigInt* a, ObjBigInt* b, ObjBigInt** outQ, ObjBigInt** outR) {
    int sa = a->size < 0 ? -a->size : a->size;
    int sb = b->size < 0 ? -b->size : b->size;
    if (sb == 0) {
        *outQ = newBigInt(MP_INLINE_CAP);
        *outR = newBigInt(MP_INLINE_CAP);
        return;
    }
    if (compareMagnitudes(a, b) < 0) {
        *outQ = newBigInt(MP_INLINE_CAP);
        *outR = bigIntCopy(a);
        if ((*outR)->size < 0) (*outR)->size = -(*outR)->size;
        return;
    }
    if (sb == 1) {
        mp_digit rem = 0;
        ObjBigInt* q = divRemSingleLimb(a, b->digits[0], &rem);
        ObjBigInt* r = newBigInt(1);
        r->digits[0] = rem;
        r->size = (rem > 0) ? 1 : 0;
        *outQ = q;
        *outR = r;
        return;
    }

    // Binary shift-and-subtract division on limbs
    int bitLenA = (sa - 1) * MP_DIGIT_BITS;
    mp_digit topA = a->digits[sa - 1];
    while (topA > 0) { bitLenA++; topA >>= 1; }

    int bitLenB = (sb - 1) * MP_DIGIT_BITS;
    mp_digit topB = b->digits[sb - 1];
    while (topB > 0) { bitLenB++; topB >>= 1; }

    int shift = bitLenA - bitLenB;
    ObjBigInt* rem = bigIntCopy(a);
    if (rem->size < 0) rem->size = -rem->size;
    push(OBJ_VAL(rem));

    ObjBigInt* q = newBigInt((shift / MP_DIGIT_BITS) + 2);
    push(OBJ_VAL(q));

    ObjBigInt* bShift = bigIntShiftLeft(b, shift);
    if (bShift->size < 0) bShift->size = -bShift->size;
    push(OBJ_VAL(bShift));

    for (int i = shift; i >= 0; i--) {
        if (compareMagnitudes(rem, bShift) >= 0) {
            rem = subMagnitudes(rem, bShift);
            vm.stackTop[-3] = OBJ_VAL(rem);
            int limb = i / MP_DIGIT_BITS;
            int bit = i % MP_DIGIT_BITS;
            q->digits[limb] |= ((mp_digit)1 << bit);
            if (limb + 1 > q->size) q->size = limb + 1;
        }
        bShift = bigIntShiftRight(bShift, 1);
        vm.stackTop[-1] = OBJ_VAL(bShift);
    }
    pop(); pop(); pop();
    bigIntNormalize(q);
    bigIntNormalize(rem);
    *outQ = q;
    *outR = rem;
}

// Floor division (//): matching Python sign semantics (floors toward -infinity)
ObjBigInt* bigIntFloorDiv(ObjBigInt* a, ObjBigInt* b) {
    if (b->size == 0) {
        runtimeError("ZeroDivisionError: integer division by zero");
        return newBigInt(MP_INLINE_CAP);
    }
    ObjBigInt* qMag = NULL;
    ObjBigInt* rMag = NULL;
    divModMagnitudes(a, b, &qMag, &rMag);
    bool aNeg = (a->size < 0);
    bool bNeg = (b->size < 0);
    bool rIsZero = (rMag->size == 0);
    ObjBigInt* finalQ = NULL;
    if (!aNeg && !bNeg) {
        finalQ = qMag;
    } else if (aNeg && bNeg) {
        finalQ = qMag;
    } else if (!aNeg && bNeg) {
        if (rIsZero) {
            finalQ = qMag;
            if (finalQ->size > 0) finalQ->size = -finalQ->size;
        } else {
            ObjBigInt* one = bigIntFromInt64(1);
            ObjBigInt* qPlus1 = addMagnitudes(qMag, one);
            qPlus1->size = -qPlus1->size;
            finalQ = qPlus1;
        }
    } else {
        if (rIsZero) {
            finalQ = qMag;
            if (finalQ->size > 0) finalQ->size = -finalQ->size;
        } else {
            ObjBigInt* one = bigIntFromInt64(1);
            ObjBigInt* qPlus1 = addMagnitudes(qMag, one);
            qPlus1->size = -qPlus1->size;
            finalQ = qPlus1;
        }
    }
    bigIntNormalize(finalQ);
    return finalQ;
}

// Modulo (%): matching Python sign semantics (takes sign of divisor b)
ObjBigInt* bigIntMod(ObjBigInt* a, ObjBigInt* b) {
    if (b->size == 0) {
        runtimeError("ZeroDivisionError: integer modulo by zero");
        return newBigInt(MP_INLINE_CAP);
    }
    ObjBigInt* qMag = NULL;
    ObjBigInt* rMag = NULL;
    divModMagnitudes(a, b, &qMag, &rMag);
    bool aNeg = (a->size < 0);
    bool bNeg = (b->size < 0);
    bool rIsZero = (rMag->size == 0);
    ObjBigInt* finalR = NULL;
    if (!aNeg && !bNeg) {
        finalR = rMag;
    } else if (aNeg && bNeg) {
        finalR = rMag;
        if (!rIsZero) finalR->size = -finalR->size;
    } else if (!aNeg && bNeg) {
        if (rIsZero) {
            finalR = rMag;
        } else {
            ObjBigInt* bMag = bigIntCopy(b);
            bMag->size = -bMag->size;
            ObjBigInt* rAdjust = subMagnitudes(bMag, rMag);
            rAdjust->size = -rAdjust->size;
            finalR = rAdjust;
        }
    } else {
        if (rIsZero) {
            finalR = rMag;
        } else {
            finalR = subMagnitudes(b, rMag);
        }
    }
    bigIntNormalize(finalR);
    return finalR;
}

ObjBigInt* bigIntNegate(ObjBigInt* a) {
    if (a->size == 0) return newBigInt(MP_INLINE_CAP);
    ObjBigInt* res = bigIntCopy(a);
    res->size = -res->size;
    return res;
}

ObjBigInt* bigIntAbs(ObjBigInt* a) {
    if (a->size >= 0) return bigIntCopy(a);
    ObjBigInt* res = bigIntCopy(a);
    res->size = -res->size;
    return res;
}

// Bitwise NOT: ~a = -a - 1
ObjBigInt* bigIntBitNot(ObjBigInt* a) {
    ObjBigInt* one = bigIntFromInt64(1);
    push(OBJ_VAL(one));
    ObjBigInt* aPlus1 = bigIntAdd(a, one);
    push(OBJ_VAL(aPlus1));
    ObjBigInt* res = bigIntNegate(aPlus1);
    pop(); pop();
    return res;
}

// Magnitude bitwise helper functions
static ObjBigInt* bitAndMagnitudes(ObjBigInt* a, ObjBigInt* b) {
    int sa = a->size < 0 ? -a->size : a->size;
    int sb = b->size < 0 ? -b->size : b->size;
    int minLimbs = sa < sb ? sa : sb;
    ObjBigInt* res = newBigInt(minLimbs);
    for (int i = 0; i < minLimbs; i++) {
        res->digits[i] = a->digits[i] & b->digits[i];
    }
    res->size = minLimbs;
    bigIntNormalize(res);
    return res;
}

static ObjBigInt* bitOrMagnitudes(ObjBigInt* a, ObjBigInt* b) {
    int sa = a->size < 0 ? -a->size : a->size;
    int sb = b->size < 0 ? -b->size : b->size;
    int maxLimbs = sa > sb ? sa : sb;
    ObjBigInt* res = newBigInt(maxLimbs);
    for (int i = 0; i < maxLimbs; i++) {
        mp_digit da = (i < sa) ? a->digits[i] : 0;
        mp_digit db = (i < sb) ? b->digits[i] : 0;
        res->digits[i] = da | db;
    }
    res->size = maxLimbs;
    bigIntNormalize(res);
    return res;
}

static ObjBigInt* bitXorMagnitudes(ObjBigInt* a, ObjBigInt* b) {
    int sa = a->size < 0 ? -a->size : a->size;
    int sb = b->size < 0 ? -b->size : b->size;
    int maxLimbs = sa > sb ? sa : sb;
    ObjBigInt* res = newBigInt(maxLimbs);
    for (int i = 0; i < maxLimbs; i++) {
        mp_digit da = (i < sa) ? a->digits[i] : 0;
        mp_digit db = (i < sb) ? b->digits[i] : 0;
        res->digits[i] = da ^ db;
    }
    res->size = maxLimbs;
    bigIntNormalize(res);
    return res;
}

static ObjBigInt* bitAndNotMagnitudes(ObjBigInt* a, ObjBigInt* b) {
    // a & ~b on non-negative magnitudes (bit-level a & ~b)
    int sa = a->size < 0 ? -a->size : a->size;
    int sb = b->size < 0 ? -b->size : b->size;
    ObjBigInt* res = newBigInt(sa);
    for (int i = 0; i < sa; i++) {
        mp_digit db = (i < sb) ? b->digits[i] : 0;
        res->digits[i] = a->digits[i] & (~db & MP_DIGIT_MASK);
    }
    res->size = sa;
    bigIntNormalize(res);
    return res;
}

// Two's complement bitwise AND, OR, XOR
ObjBigInt* bigIntBitAnd(ObjBigInt* a, ObjBigInt* b) {
    bool aNeg = a->size < 0;
    bool bNeg = b->size < 0;
    if (!aNeg && !bNeg) {
        return bitAndMagnitudes(a, b);
    }
    if (aNeg && bNeg) {
        // a & b = ~ ( (~a) | (~b) )
        ObjBigInt* notA = bigIntBitNot(a);
        push(OBJ_VAL(notA));
        ObjBigInt* notB = bigIntBitNot(b);
        push(OBJ_VAL(notB));
        ObjBigInt* orRes = bitOrMagnitudes(notA, notB);
        push(OBJ_VAL(orRes));
        ObjBigInt* res = bigIntBitNot(orRes);
        pop(); pop(); pop();
        return res;
    }
    if (!aNeg && bNeg) {
        // a >= 0, b < 0: a & b = a & ~(~b) = bitAndNot(a, ~b)
        ObjBigInt* notB = bigIntBitNot(b);
        push(OBJ_VAL(notB));
        ObjBigInt* res = bitAndNotMagnitudes(a, notB);
        pop();
        return res;
    }
    // a < 0, b >= 0: a & b = b & a = bitAndNot(b, ~a)
    ObjBigInt* notA = bigIntBitNot(a);
    push(OBJ_VAL(notA));
    ObjBigInt* res = bitAndNotMagnitudes(b, notA);
    pop();
    return res;
}

ObjBigInt* bigIntBitOr(ObjBigInt* a, ObjBigInt* b) {
    bool aNeg = a->size < 0;
    bool bNeg = b->size < 0;
    if (!aNeg && !bNeg) {
        return bitOrMagnitudes(a, b);
    }
    if (aNeg && bNeg) {
        // a | b = ~ ( (~a) & (~b) )
        ObjBigInt* notA = bigIntBitNot(a);
        push(OBJ_VAL(notA));
        ObjBigInt* notB = bigIntBitNot(b);
        push(OBJ_VAL(notB));
        ObjBigInt* andRes = bitAndMagnitudes(notA, notB);
        push(OBJ_VAL(andRes));
        ObjBigInt* res = bigIntBitNot(andRes);
        pop(); pop(); pop();
        return res;
    }
    if (!aNeg && bNeg) {
        // a >= 0, b < 0: ~(a | b) = ~a & ~b = (~b) & ~a = bitAndNot(~b, a)
        ObjBigInt* notB = bigIntBitNot(b);
        push(OBJ_VAL(notB));
        ObjBigInt* r = bitAndNotMagnitudes(notB, a);
        push(OBJ_VAL(r));
        ObjBigInt* res = bigIntBitNot(r);
        pop(); pop();
        return res;
    }
    // a < 0, b >= 0:
    ObjBigInt* notA = bigIntBitNot(a);
    push(OBJ_VAL(notA));
    ObjBigInt* r = bitAndNotMagnitudes(notA, b);
    push(OBJ_VAL(r));
    ObjBigInt* res = bigIntBitNot(r);
    pop(); pop();
    return res;
}

ObjBigInt* bigIntBitXor(ObjBigInt* a, ObjBigInt* b) {
    bool aNeg = a->size < 0;
    bool bNeg = b->size < 0;
    if (!aNeg && !bNeg) {
        return bitXorMagnitudes(a, b);
    }
    if (aNeg && bNeg) {
        // -x ^ -y == (~x) ^ (~y)
        ObjBigInt* notA = bigIntBitNot(a);
        push(OBJ_VAL(notA));
        ObjBigInt* notB = bigIntBitNot(b);
        push(OBJ_VAL(notB));
        ObjBigInt* res = bitXorMagnitudes(notA, notB);
        pop(); pop();
        return res;
    }
    if (!aNeg && bNeg) {
        // a >= 0, b < 0: a ^ b = ~(a ^ ~b)
        ObjBigInt* notB = bigIntBitNot(b);
        push(OBJ_VAL(notB));
        ObjBigInt* r = bitXorMagnitudes(a, notB);
        push(OBJ_VAL(r));
        ObjBigInt* res = bigIntBitNot(r);
        pop(); pop();
        return res;
    }
    // a < 0, b >= 0:
    ObjBigInt* notA = bigIntBitNot(a);
    push(OBJ_VAL(notA));
    ObjBigInt* r = bitXorMagnitudes(b, notA);
    push(OBJ_VAL(r));
    ObjBigInt* res = bigIntBitNot(r);
    pop(); pop();
    return res;
}

// Convert BigInt to string in base 10, 16, 8, 2
char* bigIntToString(ObjBigInt* bi, int base) {
    if (bi == NULL || bi->size == 0) {
        char* zero = (char*)malloc(2);
        if (zero) { zero[0] = '0'; zero[1] = '\0'; }
        return zero;
    }
    if (base != 10 && base != 16 && base != 8 && base != 2) {
        base = 10;
    }
    bool isNeg = (bi->size < 0);
    ObjBigInt* cur = bigIntCopy(bi);
    if (cur->size < 0) cur->size = -cur->size;
    push(OBJ_VAL(cur));

    if (base == 10) {
        // Decimal conversion using base 10^9 chunks
        const mp_digit CHUNK_RADIX = 1000000000U;
        int chunkCap = 16;
        mp_digit* chunks = (mp_digit*)malloc(chunkCap * sizeof(mp_digit));
        int chunkCount = 0;
        while (cur->size > 0) {
            mp_digit rem = 0;
            cur = divRemSingleLimb(cur, CHUNK_RADIX, &rem);
            vm.stackTop[-1] = OBJ_VAL(cur);
            if (chunkCount >= chunkCap) {
                chunkCap *= 2;
                chunks = (mp_digit*)realloc(chunks, chunkCap * sizeof(mp_digit));
            }
            chunks[chunkCount++] = rem;
        }
        pop(); // cur
        if (chunkCount == 0) {
            free(chunks);
            char* z = (char*)malloc(2);
            if (z) { z[0] = '0'; z[1] = '\0'; }
            return z;
        }
        // Allocate formatted decimal string
        int strCap = (isNeg ? 1 : 0) + chunkCount * 9 + 4;
        char* out = (char*)malloc(strCap);
        int outLen = 0;
        if (isNeg) out[outLen++] = '-';
        outLen += sprintf(out + outLen, "%u", chunks[chunkCount - 1]);
        for (int i = chunkCount - 2; i >= 0; i--) {
            outLen += sprintf(out + outLen, "%09u", chunks[i]);
        }
        free(chunks);
        return out;
    } else {
        // Base 16, 8, 2
        pop(); // cur
        int sa = bi->size < 0 ? -bi->size : bi->size;
        int bitsPerDigit = (base == 16) ? 4 : ((base == 8) ? 3 : 1);
        int maxChars = (sa * MP_DIGIT_BITS / bitsPerDigit) + 4;
        char* out = (char*)malloc(maxChars);
        int pos = 0;
        if (isNeg) out[pos++] = '-';

        // Extract digits by bit shifting
        ObjBigInt* temp = bigIntCopy(bi);
        if (temp->size < 0) temp->size = -temp->size;
        push(OBJ_VAL(temp));
        mp_digit mask = (1 << bitsPerDigit) - 1;
        char* revDigits = (char*)malloc(maxChars);
        int rCount = 0;
        while (temp->size > 0) {
            mp_digit d = temp->digits[0] & mask;
            revDigits[rCount++] = (char)((d < 10) ? ('0' + (char)d) : ('a' + (char)d - 10));
            temp = bigIntShiftRight(temp, bitsPerDigit);
            vm.stackTop[-1] = OBJ_VAL(temp);
        }
        pop();
        if (rCount == 0) {
            revDigits[rCount++] = '0';
        }
        for (int i = rCount - 1; i >= 0; i--) {
            out[pos++] = revDigits[i];
        }
        out[pos] = '\0';
        free(revDigits);
        return out;
    }
}

// Parse string to BigInt
ObjBigInt* bigIntFromString(const char* str, int length, int base) {
    if (str == NULL) return newBigInt(MP_INLINE_CAP);
    if (length < 0) length = (int)strlen(str);

    while (length > 0 && isspace((unsigned char)*str)) {
        str++;
        length--;
    }
    while (length > 0 && isspace((unsigned char)str[length - 1])) {
        length--;
    }
    if (length == 0) return newBigInt(MP_INLINE_CAP);

    bool isNeg = false;
    if (*str == '-') {
        isNeg = true;
        str++;
        length--;
    } else if (*str == '+') {
        str++;
        length--;
    }

    if (base == 0) {
        if (length >= 2 && str[0] == '0') {
            char p = str[1];
            if (p == 'x' || p == 'X') { base = 16; str += 2; length -= 2; }
            else if (p == 'o' || p == 'O') { base = 8; str += 2; length -= 2; }
            else if (p == 'b' || p == 'B') { base = 2; str += 2; length -= 2; }
            else { base = 10; }
        } else {
            base = 10;
        }
    } else if (base == 16) {
        if (length >= 2 && str[0] == '0' && (str[1] == 'x' || str[1] == 'X')) {
            str += 2;
            length -= 2;
        }
    } else if (base == 8) {
        if (length >= 2 && str[0] == '0' && (str[1] == 'o' || str[1] == 'O')) {
            str += 2;
            length -= 2;
        }
    } else if (base == 2) {
        if (length >= 2 && str[0] == '0' && (str[1] == 'b' || str[1] == 'B')) {
            str += 2;
            length -= 2;
        }
    }

    // Clean underscores
    char* clean = (char*)malloc(length + 1);
    if (!clean) return newBigInt(MP_INLINE_CAP);
    int cleanLen = 0;
    for (int i = 0; i < length; i++) {
        if (str[i] != '_') {
            clean[cleanLen++] = str[i];
        }
    }
    clean[cleanLen] = '\0';

    if (cleanLen == 0) {
        free(clean);
        return newBigInt(MP_INLINE_CAP);
    }

    ObjBigInt* bi = newBigInt(MP_INLINE_CAP);
    push(OBJ_VAL(bi));

    if (base == 10) {
        // Process in 9-digit chunks: bi = bi * 10^9 + chunk
        int p = 0;
        while (p < cleanLen) {
            int chunkLen = (cleanLen - p) % 9;
            if (chunkLen == 0) chunkLen = 9;
            char chunkBuf[16];
            memcpy(chunkBuf, clean + p, chunkLen);
            chunkBuf[chunkLen] = '\0';
            p += chunkLen;

            mp_digit chunkVal = (mp_digit)strtoul(chunkBuf, NULL, 10);
            mp_digit factor = 1;
            for (int k = 0; k < chunkLen; k++) factor *= 10;

            bi = bigIntMulSingleLimb(bi, factor);
            vm.stackTop[-1] = OBJ_VAL(bi);

            bi = bigIntAddSingleLimb(bi, chunkVal);
            vm.stackTop[-1] = OBJ_VAL(bi);
        }
    } else if (base == 16) {
        for (int i = 0; i < cleanLen; i++) {
            char c = clean[i];
            mp_digit digit = 0;
            if (c >= '0' && c <= '9') digit = c - '0';
            else if (c >= 'a' && c <= 'f') digit = c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') digit = c - 'A' + 10;
            bi = bigIntShiftLeft(bi, 4);
            vm.stackTop[-1] = OBJ_VAL(bi);
            bi = bigIntAddSingleLimb(bi, digit);
            vm.stackTop[-1] = OBJ_VAL(bi);
        }
    } else if (base == 8) {
        for (int i = 0; i < cleanLen; i++) {
            char c = clean[i];
            mp_digit digit = 0;
            if (c >= '0' && c <= '7') digit = c - '0';
            bi = bigIntShiftLeft(bi, 3);
            vm.stackTop[-1] = OBJ_VAL(bi);
            bi = bigIntAddSingleLimb(bi, digit);
            vm.stackTop[-1] = OBJ_VAL(bi);
        }
    } else if (base == 2) {
        for (int i = 0; i < cleanLen; i++) {
            char c = clean[i];
            mp_digit digit = (c == '1') ? 1 : 0;
            bi = bigIntShiftLeft(bi, 1);
            vm.stackTop[-1] = OBJ_VAL(bi);
            bi = bigIntAddSingleLimb(bi, digit);
            vm.stackTop[-1] = OBJ_VAL(bi);
        }
    }

    free(clean);
    pop(); // bi
    if (isNeg) bi->size = -bi->size;
    bigIntNormalize(bi);
    return bi;
}

// BigInt hash function: compatible with hashValue(VAL_INT)
uint32_t bigIntHash(ObjBigInt* bi) {
    if (bi == NULL || bi->size == 0) return 0;
    int64_t iv;
    if (bigIntToInt64(bi, &iv)) {
        uint64_t v = (uint64_t)iv;
        return (uint32_t)(v ^ (v >> 32));
    }
    // FNV-1a 32-bit hash across limbs and sign
    uint32_t hash = 2166136261u;
    int sa = bi->size < 0 ? -bi->size : bi->size;
    for (int i = 0; i < sa; i++) {
        mp_digit d = bi->digits[i];
        hash ^= (d & 0xFF); hash *= 16777619u;
        hash ^= ((d >> 8) & 0xFF); hash *= 16777619u;
        hash ^= ((d >> 16) & 0xFF); hash *= 16777619u;
        hash ^= ((d >> 24) & 0xFF); hash *= 16777619u;
    }
    if (bi->size < 0) {
        hash ^= 0xFF;
        hash *= 16777619u;
    }
    return hash == 0 ? 1 : hash;
}
