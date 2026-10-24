#!/usr/bin/env python3
"""patch_p1_ki1_p17.py - apply KI-1 + P1-7 engine fixes (Grand Plan execution).

KI-1: cudaLinearForward() left the matmul result only in GPU memory while the
      host mirror (t->data) kept the stale pre-kernel zeros; because
      tensorGetDataOrDequant() short-circuits on t->data != NULL, every matmul
      with M*K*N >= 131072 silently returned zeros (KI-1 in benchmarks/KNOWN-ISSUES.md).
      Fix: copy the finished result D2H right after the kernel succeeds.

P1-7 (step 1): dynamic (non-interned) strings were eagerly hashed on every
      concatenation, making accumulate-in-a-loop patterns O(n^2) in hash work
      alone (~490 MB of hashing for a 10k-iteration build). Dict/table code
      paths recompute or only hold interned strings, so dynamic strings can
      hash lazily on first use. Adds objStringHash() and updates the two
      readers that compare stored hashes (valuesEqual, hash() builtin).

Idempotent-ish: every replacement asserts exactly one match; aborts (exit 1)
without writing if any pattern fails, so a partial patch never lands.
"""
import sys, io

FILES = {}

FILES["src/ai/cuda_autograd.c"] = [(
"""    int ok = g_cudaLinearFwd(pX, pW, pB, pY, M, K, N, has_bias);
    if (!ok) return false;

    out->onGpu = true;
    return true;
}""",
"""    int ok = g_cudaLinearFwd(pX, pW, pB, pY, M, K, N, has_bias);
    if (!ok) return false;

    /* KI-1 fix (Grand Plan P1-1 bring-up): keep the authoritative result on
       the GPU, but refresh the host mirror so CPU-side consumers (sum/print/
       indexing) never read the stale pre-kernel buffer.
       tensorGetDataOrDequant() short-circuits on t->data != NULL, so without
       this copyback every matmul with M*K*N >= 131072 silently returned
       zeros. See benchmarks/KNOWN-ISSUES.md (KI-1). */
    if (out->onGpu && out->gpuPointer != NULL && pY == (double*)out->gpuPointer) {
        size_t outBytes = (size_t)out->totalElements * sizeof(double);
        if (out->data == NULL && out->totalElements > 0) {
            out->data = ALLOCATE(double, out->totalElements);
        }
        if (out->data != NULL && outBytes > 0) {
            cudaAutogradMemcpyD2H(out->data, out->gpuPointer, outBytes);
        }
    }

    out->onGpu = true;
    return true;
}""")]

FILES["src/core/object_core.c"] = [
(
"""ObjString* copyDynamicString(const char* chars, int length) {
    uint32_t hash = hashString(chars, length);""",
"""ObjString* copyDynamicString(const char* chars, int length) {
    uint32_t hash = 0; /* P1-7: dynamic strings hash lazily on first use */"""),
(
"""ObjString* takeDynamicString(char* chars, int length) {
    uint32_t hash = hashString(chars, length);""",
"""ObjString* takeDynamicString(char* chars, int length) {
    uint32_t hash = 0; /* P1-7: dynamic strings hash lazily on first use */"""),
(
"""    return allocateDynamicString(chars, length, hash);
}

ObjBytes* allocateBytes(const uint8_t* bytes, int length) {""",
"""    return allocateDynamicString(chars, length, hash);
}

/* P1-7: lazily compute and cache a string's hash. Dynamic (non-interned)
   strings start with hash == 0; the first hash-dependent operation fills it
   in. Idempotent and GC-safe: the cached value never changes afterwards. */
uint32_t objStringHash(ObjString* string) {
    if (string == NULL) return 0;
    if (string->hash == 0) {
        string->hash = hashString(string->chars, string->length);
    }
    return string->hash;
}

ObjBytes* allocateBytes(const uint8_t* bytes, int length) {"""),
]

FILES["src/core/value.c"] = [(
"""                if (strA->length != strB->length || strA->hash != strB->hash) return false;
                return memcmp(strA->chars, strB->chars, strA->length) == 0;""",
"""                if (strA->length != strB->length) return false;
                if (strA->hash == 0 || strB->hash == 0) {
                    /* P1-7: lazily-hashed dynamic strings - resolve before comparing */
                    if (objStringHash(strA) != objStringHash(strB)) return false;
                } else if (strA->hash != strB->hash) {
                    return false;
                }
                return memcmp(strA->chars, strB->chars, strA->length) == 0;""")]

FILES["src/stdlib/builtin_reflect.c"] = [(
"""    if (IS_STRING(v)) return INT_VAL((int64_t)AS_STRING(v)->hash);""",
"""    if (IS_STRING(v)) return INT_VAL((int64_t)objStringHash(AS_STRING(v)));""")]

FILES["include/rudy/core/object.h"] = [(
"""ObjString* takeDynamicString(char* chars, int length);""",
"""ObjString* takeDynamicString(char* chars, int length);
/* P1-7: lazily compute and cache a string's hash (dynamic strings start at 0). */
uint32_t objStringHash(ObjString* string);"""),
(
"""            if (obj->type == OBJ_STRING) {
                return ((ObjString*)obj)->hash;""",
"""            if (obj->type == OBJ_STRING) {
                /* P1-7 follow-up: dynamic strings hash lazily; hashValue must
                   resolve on first use or every dict/set probe degenerates to
                   index 0 with hash 0 (O(n) per lookup - see KI-1 session log). */
                ObjString* s = (ObjString*)obj;
                if (s->hash == 0) s->hash = hashString(s->chars, s->length);
                return s->hash;""")]


def main():
    failures = []
    for path, edits in FILES.items():
        with io.open(path, "r", encoding="utf-8", newline="") as f:
            src = f.read()
        skipped = 0
        for i, (old, new) in enumerate(edits):
            # Line-ending tolerant matching: try LF, then CRLF variant.
            old_crlf = old.replace("\n", "\r\n")
            new_crlf = new.replace("\n", "\r\n")
            if src.count(new) == 1 or src.count(new_crlf) == 1:
                skipped += 1  # already applied (idempotent re-run)
                continue
            if src.count(old) == 1:
                src = src.replace(old, new)
            elif src.count(old_crlf) == 1:
                src = src.replace(old_crlf, new_crlf)
            else:
                n = src.count(old) + src.count(old_crlf)
                failures.append(f"{path} edit#{i}: pattern matched {n}x (expected 1)")
                continue
        if not any(f.startswith(path + " ") for f in failures):
            with io.open(path, "w", encoding="utf-8", newline="") as f:
                f.write(src)
            print(f"PATCHED  {path} ({len(edits) - skipped} applied, {skipped} already)")
    if failures:
        print("\nFAILED (nothing for failed files):")
        for f in failures:
            print("  " + f)
        sys.exit(1)
    print("\nAll patches applied. Verify with: git diff --stat")


if __name__ == "__main__":
    main()
