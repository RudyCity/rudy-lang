#!/usr/bin/env python3
"""patch_p1_alloc.py - P1-7 step-2b: large-block reuse cache in reallocate().

Diagnosis (string_build N=10k, post GC-policy fixes): GC collections dropped
1312+55 -> 39+82 yet time went UP (~365ms -> ~465ms). The remaining cost is
the Windows heap itself: ~30k malloc/free round-trips of 16KB-100KB buffers
(commit/decommit + page zeroing per block).

Fix: park recently freed large blocks in exact pow2 size classes inside
reallocate() (the single allocator choke point) and re-serve them for the
next request in the same class. Fresh large allocations are rounded up to
their class so parking is always honest about capacity; growth across the
class threshold copies into a class block so realloc() never produces a
large block with unknown capacity. Kill switch: RUDY_NO_BLOCK_CACHE=1.

Idempotent, line-ending tolerant.
"""
import sys
from pathlib import Path

TARGET = Path(__file__).resolve().parents[2] / "src" / "core" / "memory.c"

INCLUDE_ANCHOR = '#include "rudy/polyglot/python_bridge.h"'

INCLUDE_NEW = """\
#include "rudy/polyglot/python_bridge.h"
#include <stdlib.h>
#include <string.h>
"""

FN_ANCHOR = "void* reallocate(void* pointer, size_t oldSize, size_t newSize) {"

INFRA = """\
/* P1-7 step-2: large-block reuse cache.
   String/tensor churn allocates and frees the same pow2-ish sizes over and
   over; on Windows each large malloc/free round-trips through heap
   commit/decommit (page faults + zeroing), which dominated string-heavy
   benchmarks. Recently freed large blocks are parked in exact pow2 size
   classes and re-served for the next request in the same class, keeping
   the pages alive and turning churn into O(1) pointer swaps.

   Invariants:
   - every block in a class has capacity exactly (1 << (class + 13)); fresh
     large allocations are rounded up to their class so parking is honest;
   - growth across the class threshold copies into a class block, so
     realloc() never yields a large block with unknown capacity;
   - parked blocks are raw memory: untraced by the GC and uncounted by
     vm.bytesAllocated while parked (bounded by the total cap below);
   - guarded by a static lock (rudy has worker threads: concurrency
     stdlib, http server, GEMM helpers).
   Kill switch: set RUDY_NO_BLOCK_CACHE=1 to bypass entirely. */
#define RUDY_BLOCK_CACHE_MIN 8192
#define RUDY_BLOCK_CACHE_MAX (8 * 1024 * 1024)
#define RUDY_BLOCK_CACHE_FIRST_SHIFT 13
#define RUDY_BLOCK_CACHE_CLASSES 11 /* 8 KiB .. 8 MiB */
#define RUDY_BLOCK_CACHE_SLOTS 8
#define RUDY_BLOCK_CACHE_TOTAL_CAP (64 * 1024 * 1024)

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
static SRWLOCK s_blockCacheLock = SRWLOCK_INIT;
#define BLOCK_CACHE_LOCK() AcquireSRWLockExclusive(&s_blockCacheLock)
#define BLOCK_CACHE_UNLOCK() ReleaseSRWLockExclusive(&s_blockCacheLock)
#else
#include <pthread.h>
static pthread_mutex_t s_blockCacheLock = PTHREAD_MUTEX_INITIALIZER;
#define BLOCK_CACHE_LOCK() pthread_mutex_lock(&s_blockCacheLock)
#define BLOCK_CACHE_UNLOCK() pthread_mutex_unlock(&s_blockCacheLock)
#endif

static void* s_blockCacheBlocks[RUDY_BLOCK_CACHE_CLASSES][RUDY_BLOCK_CACHE_SLOTS];
static int s_blockCacheCounts[RUDY_BLOCK_CACHE_CLASSES];
static size_t s_blockCacheParked = 0;
static int s_blockCacheDisabled = -1; /* lazily read from RUDY_NO_BLOCK_CACHE */

static int blockCacheEnabled(void) {
    if (s_blockCacheDisabled < 0) {
        s_blockCacheDisabled = (getenv("RUDY_NO_BLOCK_CACHE") != NULL) ? 1 : 0;
    }
    return s_blockCacheDisabled == 0;
}

static int blockCacheClassOf(size_t size) {
    int shift = RUDY_BLOCK_CACHE_FIRST_SHIFT;
    while (shift < RUDY_BLOCK_CACHE_FIRST_SHIFT + RUDY_BLOCK_CACHE_CLASSES - 1 &&
           ((size_t)1 << shift) < size) {
        shift++;
    }
    if (((size_t)1 << shift) < size) return -1; /* above RUDY_BLOCK_CACHE_MAX */
    return shift - RUDY_BLOCK_CACHE_FIRST_SHIFT;
}

static void* blockCacheTake(size_t size) {
    int cls = blockCacheClassOf(size);
    void* block = NULL;
    if (cls < 0) return NULL;
    BLOCK_CACHE_LOCK();
    if (s_blockCacheCounts[cls] > 0) {
        block = s_blockCacheBlocks[cls][--s_blockCacheCounts[cls]];
        s_blockCacheParked -= (size_t)1 << (cls + RUDY_BLOCK_CACHE_FIRST_SHIFT);
    }
    BLOCK_CACHE_UNLOCK();
    return block;
}

/* Returns 1 when the pointer was parked instead of freed. */
static int blockCachePark(void* pointer, size_t size) {
    int cls = blockCacheClassOf(size);
    size_t classBytes;
    if (cls < 0) return 0;
    classBytes = (size_t)1 << (cls + RUDY_BLOCK_CACHE_FIRST_SHIFT);
    BLOCK_CACHE_LOCK();
    if (s_blockCacheCounts[cls] < RUDY_BLOCK_CACHE_SLOTS &&
        s_blockCacheParked + classBytes <= RUDY_BLOCK_CACHE_TOTAL_CAP) {
        s_blockCacheBlocks[cls][s_blockCacheCounts[cls]++] = pointer;
        s_blockCacheParked += classBytes;
        BLOCK_CACHE_UNLOCK();
        return 1;
    }
    BLOCK_CACHE_UNLOCK();
    return 0;
}

"""

OLD_TAIL = """\
    if (newSize == 0) {
        if (pointer != NULL && vm.nurseryArena != NULL &&
            (uint8_t*)pointer >= vm.nurseryArena &&
            (uint8_t*)pointer < vm.nurseryArena + vm.nurseryCap) {
            return NULL;
        }
        free(pointer);
        return NULL;
    }

    void* result = realloc(pointer, newSize);
    if (result == NULL) {
        fprintf(stderr, "Out of memory in Rudy runtime!\\n");
        exit(1);
    }
    return result;
}
"""

NEW_TAIL = """\
    if (newSize == 0) {
        if (pointer != NULL && vm.nurseryArena != NULL &&
            (uint8_t*)pointer >= vm.nurseryArena &&
            (uint8_t*)pointer < vm.nurseryArena + vm.nurseryCap) {
            return NULL;
        }
        /* P1-7 step-2: park large blocks instead of freeing them (see the
           block-cache note above). */
        if (pointer != NULL && blockCacheEnabled() &&
            oldSize >= RUDY_BLOCK_CACHE_MIN && oldSize <= RUDY_BLOCK_CACHE_MAX &&
            blockCachePark(pointer, oldSize)) {
            return NULL;
        }
        free(pointer);
        return NULL;
    }

    /* P1-7 step-2: route large sizes through the pow2 size-class block
       cache (see the note above the cache). Plain realloc() still handles
       everything below the class threshold. */
    if (blockCacheEnabled() &&
        (newSize >= RUDY_BLOCK_CACHE_MIN ||
         (pointer != NULL && oldSize >= RUDY_BLOCK_CACHE_MIN))) {
        int cls = blockCacheClassOf((size_t)newSize); /* -1 when above MAX */
        void* fresh = NULL;
        if (cls >= 0) {
            size_t classBytes =
                (size_t)1 << (cls + RUDY_BLOCK_CACHE_FIRST_SHIFT);
            fresh = blockCacheTake((size_t)newSize);
            if (fresh == NULL) {
                fresh = malloc(classBytes);
            }
            if (fresh == NULL) {
                fprintf(stderr, "Out of memory in Rudy runtime!\\n");
                exit(1);
            }
            if (pointer != NULL && oldSize > 0) {
                memcpy(fresh, pointer,
                       (oldSize < (size_t)newSize) ? oldSize : (size_t)newSize);
            }
        }
        if (pointer != NULL) {
            if (oldSize >= RUDY_BLOCK_CACHE_MIN && oldSize <= RUDY_BLOCK_CACHE_MAX) {
                if (!blockCachePark(pointer, oldSize)) {
                    free(pointer);
                }
            } else {
                free(pointer);
            }
        }
        if (cls >= 0) {
            return fresh;
        }
        /* newSize exceeded the cache max and the old block was already
           released; finish with a plain large allocation. */
        pointer = NULL;
    }

    void* result = realloc(pointer, newSize);
    if (result == NULL) {
        fprintf(stderr, "Out of memory in Rudy runtime!\\n");
        exit(1);
    }
    return result;
}
"""


def main() -> int:
    if not TARGET.exists():
        print(f"[alloc] FAIL: target not found: {TARGET}")
        return 2
    if "RUDY_BLOCK_CACHE_MIN" in TARGET.read_text(encoding="utf-8", errors="replace"):
        print("[alloc] SKIP: block cache already present (idempotent)")
        return 0

    raw = TARGET.read_bytes()
    crlf = b"\r\n" in raw
    text = raw.decode("utf-8")
    nl = "\r\n" if crlf else "\n"

    def nat(s):
        return s.replace("\n", nl)

    if text.count(INCLUDE_ANCHOR) != 1:
        print("[alloc] FAIL: include anchor not unique")
        return 2
    text = text.replace(INCLUDE_ANCHOR, nat(INCLUDE_NEW), 1)

    if text.count(FN_ANCHOR) != 1:
        print("[alloc] FAIL: reallocate anchor not unique")
        return 2
    text = text.replace(FN_ANCHOR, nat(INFRA) + FN_ANCHOR, 1)

    old_tail = nat(OLD_TAIL)
    if text.count(old_tail) != 1:
        print(f"[alloc] FAIL: tail anchor matched {text.count(old_tail)} times (need 1) "
              "- was memory.c changed upstream?")
        return 2
    text = text.replace(old_tail, nat(NEW_TAIL), 1)

    TARGET.write_bytes(text.encode("utf-8"))
    print(f"[alloc] OK: block cache installed ({'CRLF' if crlf else 'LF'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
