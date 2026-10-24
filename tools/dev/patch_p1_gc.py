#!/usr/bin/env python3
"""patch_p1_gc.py - P1-7 step-2: GC policy tuning for allocation-heavy workloads.

Diagnosis (string_build bench, N=10k): ~250MB of concat churn is accounted as
nursery pressure even though reallocate() serves every buffer from the system
heap (realloc). With adaptiveMinor clamped to 1MB, that is ~250 minor GCs per
run, each doing markRoots()+traceReferences() on the whole VM heap. On top,
GC_HEAP_GROW_FACTOR=2 with a tiny live heap (the accumulator string) fires
dozens of full mark-sweep collections. The memcpy work itself is ~15-30ms.

Stages (independent, idempotent, marker-gated):
  instrument - opt-in per-collection stderr trace when RUDY_GC_DEBUG is set
  policy     - (B) exempt large realloc growth from nursery accounting
               (C) GC_HEAP_GROW_FACTOR 2 -> 4

Usage: python patch_p1_gc.py [instrument|policy|all]
"""
import sys
from pathlib import Path

TARGET = Path(__file__).resolve().parents[2] / "src" / "core" / "memory.c"

# ---------------------------------------------------------------- Stage A
DEBUG_HELPER = """\
/* P1-7 step-2 diagnostics (opt-in): set RUDY_GC_DEBUG=1 to print one line
   per collection to stderr. Always compiled so release builds can be
   traced without a special debug build. */
static int gcDebugEnabled(void) {
    static int cached = -1;
    if (cached < 0) cached = (getenv("RUDY_GC_DEBUG") != NULL) ? 1 : 0;
    return cached;
}

"""

MINOR_ANCHOR = """\
#ifdef DEBUG_LOG_GC
    printf("-- minor gc end, collected %zu bytes\\n", before - vm.bytesAllocated);
#endif
"""

MINOR_NEW = """\
    if (gcDebugEnabled()) {
        fprintf(stderr, "[gc] minor #%d bytes=%zu nextMinor=%zu\\n",
                vm.minorGCCollections, (size_t)vm.bytesAllocated,
                (size_t)vm.nextMinorGC);
    }

#ifdef DEBUG_LOG_GC
    printf("-- minor gc end, collected %zu bytes\\n", before - vm.bytesAllocated);
#endif
"""

MAJOR_ANCHOR = """\
#ifdef DEBUG_LOG_GC
    printf("-- major gc end\\n");
"""

MAJOR_NEW = """\
    if (gcDebugEnabled()) {
        fprintf(stderr, "[gc] major #%d bytes=%zu nextGC=%zu\\n",
                vm.majorGCCollections, (size_t)vm.bytesAllocated,
                (size_t)vm.nextGC);
    }

#ifdef DEBUG_LOG_GC
    printf("-- major gc end\\n");
"""

# ---------------------------------------------------------------- Stage B
OLD_TAX = """\
void* reallocate(void* pointer, size_t oldSize, size_t newSize) {
    vm.bytesAllocated += newSize - oldSize;
    if (newSize > oldSize) {
        vm.nurseryAllocated += (newSize - oldSize);
    }
"""

NEW_TAX = """\
void* reallocate(void* pointer, size_t oldSize, size_t newSize) {
    vm.bytesAllocated += newSize - oldSize;
    if (newSize > oldSize) {
        /* P1-7 step-2: large system-heap buffers (string concat churn,
           tensor staging) are served by realloc(), not the nursery arena,
           so they must not pay the minor-GC tax: counting them here made
           string-heavy workloads trigger a minor GC every few allocations.
           Major-GC accounting (vm.bytesAllocated above) is unchanged. */
        size_t growth = (size_t)(newSize - oldSize);
        if (growth < RUDY_LARGE_ALLOC_NURSERY_EXEMPT) {
            vm.nurseryAllocated += (size_t)(newSize - oldSize);
        }
    }
"""

# ---------------------------------------------------------------- Stage C
OLD_FACTOR = "#define GC_HEAP_GROW_FACTOR 2"
NEW_FACTOR = ("#define GC_HEAP_GROW_FACTOR 4 /* P1-7 step-2: 2 fired dozens of "
              "full mark-sweep GCs during string-heavy churn (live heap is "
              "tiny; nextGC = live*2 re-armed immediately) */")

EXEMPT_DEFINE = """\
#define RUDY_LARGE_ALLOC_NURSERY_EXEMPT (32 * 1024) /* P1-7 step-2 */

"""

# ---------------------------------------------------------------- Stage D
# The 4MB nextGC / 1MB nextMinorGC floors are far below the allocation rate
# of string-heavy workloads whose live heap is tiny: majors fired 370x during
# one 10k-iteration concat loop. 16MB / 4MB cut the count ~6x with no
# semantic effect (write barrier keeps young->old refs safe between GCs).
OLD_MINOR_FLOOR = """\
    size_t adaptiveMinor = vm.bytesAllocated / 4;
    if (adaptiveMinor < 1024 * 1024) adaptiveMinor = 1024 * 1024;"""

NEW_MINOR_FLOOR = """\
    size_t adaptiveMinor = vm.bytesAllocated / 4;
    if (adaptiveMinor < 4 * 1024 * 1024) adaptiveMinor = 4 * 1024 * 1024; /* P1-7 step-2: was 1MB */"""

OLD_MAJOR_FLOOR = """\
    vm.nextGC = vm.bytesAllocated * GC_HEAP_GROW_FACTOR;
    if (vm.nextGC < 4 * 1024 * 1024) {
        vm.nextGC = 4 * 1024 * 1024;
    }"""

NEW_MAJOR_FLOOR = """\
    vm.nextGC = vm.bytesAllocated * GC_HEAP_GROW_FACTOR;
    if (vm.nextGC < 16 * 1024 * 1024) { /* P1-7 step-2: was 4MB */
        vm.nextGC = 16 * 1024 * 1024;
    }"""


def patch(text, old, new, label, expect=1):
    n = text.count(old)
    if n == 0:
        if new in text or (label == "factor" and NEW_FACTOR.split(" /*")[0] in text):
            print(f"[gc] SKIP {label}: already applied")
            return text, False
        print(f"[gc] FAIL {label}: anchor not found")
        sys.exit(2)
    if n != expect:
        print(f"[gc] FAIL {label}: {n} matches (need {expect})")
        sys.exit(2)
    print(f"[gc] OK {label}")
    return text.replace(old, new, expect), True


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if not TARGET.exists():
        print(f"[gc] FAIL: target not found: {TARGET}")
        return 2

    raw = TARGET.read_bytes()
    crlf = b"\r\n" in raw
    text = raw.decode("utf-8")
    nl = "\r\n" if crlf else "\n"
    changed = False

    if mode in ("instrument", "all"):
        if "gcDebugEnabled" in text:
            print("[gc] SKIP instrument: already present")
        else:
            def to_native(s):
                return s.replace("\n", nl)
            helper = to_native(DEBUG_HELPER)
            anchor_fn = "void collectNursery(void) {"
            if text.count(anchor_fn) != 1:
                print("[gc] FAIL: collectNursery anchor not unique")
                return 2
            text = text.replace(anchor_fn, helper + anchor_fn, 1)
            text, c2 = patch(text, to_native(MINOR_ANCHOR), to_native(MINOR_NEW), "instrument-minor")
            text, c3 = patch(text, to_native(MAJOR_ANCHOR), to_native(MAJOR_NEW), "instrument-major")
            if not (c2 and c3):
                return 2
            changed = True
            print("[gc] instrument applied")

    if mode in ("policy", "all"):
        # define for the exempt constant sits next to GC_HEAP_GROW_FACTOR
        t2 = text
        if "RUDY_LARGE_ALLOC_NURSERY_EXEMPT" in t2:
            print("[gc] SKIP policy-B: already present")
        else:
            old_tax = OLD_TAX.replace("\n", nl)
            new_tax = NEW_TAX.replace("\n", nl)
            t2, c = patch(t2, old_tax, new_tax, "policy-B")
            # add define next to grow factor
            old_factor_line = OLD_FACTOR.replace("\n", nl)
            if old_factor_line not in t2 and NEW_FACTOR not in t2 and \
               "#define GC_HEAP_GROW_FACTOR 4" not in t2:
                print("[gc] FAIL policy-C: factor anchor missing")
                return 2
            new_factor_line = NEW_FACTOR.replace("\n", nl)
            t2 = t2.replace(old_factor_line,
                            new_factor_line + nl + EXEMPT_DEFINE.rstrip("\n").replace("\n", nl), 1)
            print("[gc] OK policy-C (factor 2 -> 4 + exempt define)")
            text, changed = t2, True

    if mode in ("floors", "all"):
        if "was 4MB */" in text or "P1-7 step-2: was 1MB" in text:
            print("[gc] SKIP floors: already present")
        else:
            minor_old = OLD_MINOR_FLOOR.replace("\n", nl)
            minor_new = NEW_MINOR_FLOOR.replace("\n", nl)
            major_old = OLD_MAJOR_FLOOR.replace("\n", nl)
            major_new = NEW_MAJOR_FLOOR.replace("\n", nl)
            n_minor = text.count(minor_old)
            if n_minor != 2:
                print(f"[gc] FAIL floors-minor: {n_minor} matches (need 2)")
                return 2
            text = text.replace(minor_old, minor_new)
            text, c = patch(text, major_old, major_new, "floors-major")
            if not c:
                return 2
            changed = True
            print("[gc] floors applied (nextGC 4->16MB, nextMinor 1->4MB)")

    if changed:
        TARGET.write_bytes(text.encode("utf-8"))
        print(f"[gc] WROTE {TARGET.name} ({'CRLF' if crlf else 'LF'})")
    else:
        print("[gc] no changes written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
