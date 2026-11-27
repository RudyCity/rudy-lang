#ifndef RUDY_CORE_SAFE_ARITH_H
#define RUDY_CORE_SAFE_ARITH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

/* Overflow-checked size arithmetic for lengths that come from files, sockets,
 * or command lines.
 *
 * House rule: a length read from an untrusted container must pass through one
 * of these helpers before it reaches malloc/calloc/memcpy or before it is used
 * as a loop bound over a heap table. "The count looked small" is not a check.
 */

static inline bool rudy_ck_add(size_t a, size_t b, size_t* out) {
    if (a > SIZE_MAX - b) return false;
    *out = a + b;
    return true;
}

static inline bool rudy_ck_mul(size_t a, size_t b, size_t* out) {
    if (a != 0 && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

static inline bool rudy_ck_mul_u64(uint64_t a, uint64_t b, uint64_t* out) {
    if (a != 0 && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

/* True when `declared` elements of `elem` bytes each are plausible: non-zero,
 * representable in size_t, and actually backed by `remaining` bytes of input. */
static inline bool rudy_count_ok(uint64_t declared, size_t remaining, size_t elem) {
    if (declared == 0 || elem == 0) return false;
    if (declared > (uint64_t)(SIZE_MAX / elem)) return false;
    return declared <= (uint64_t)(remaining / elem);
}

/* calloc() that reports overflow as NULL instead of wrapping the product. */
static inline void* rudy_ck_calloc(size_t count, size_t elem) {
    size_t bytes = 0;
    if (!rudy_ck_mul(count, elem, &bytes)) return NULL;
    return calloc(1, bytes);
}

#endif /* RUDY_CORE_SAFE_ARITH_H */
