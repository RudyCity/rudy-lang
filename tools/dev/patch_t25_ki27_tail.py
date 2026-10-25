#!/usr/bin/env python3
"""KI-27 long tail (Task 25): fix the remaining 6 stress-battery failures.

156  newNative: name interning allocates -> GC frees the unrooted native
     before the name write lands (UAF write, goChannelNative path).
207  optimAdamNative: m is created unrooted; v = tensorZeros() triggers GC
     which sweeps m; mList then stores a dangling tensor (markRoots UAF).
209  blackenObject: newRingBuffer sets capacity before allocating buffer;
     GC inside that allocation sees buffer == NULL -> marks NULL[i] (SEGV).
80/90/212  LSan reports CPython-runtime caches (libpython3.12 interned
     strings / module dicts) - immortal by design, not rudy leaks.
     Suppress module libpython3 via __lsan_default_suppressions().

CRLF-aware + idempotent. Prints OK/ALREADY per edit; exits 1 on any miss.
"""
import re
import sys

EDITS = [
    # (path, marker-for-already, old, new)
    ("src/core/object_core.c",
     "KI-27 (T25): name interning allocates",
     """ObjNative* newNative(NativeFn function, const char* name, int arity) {
    ObjNative* native = ALLOCATE_OBJ(ObjNative, OBJ_NATIVE);
    native->function = function;
    native->name = copyString(name, (int)strlen(name));
    native->arity = arity;
    return native;
}""",
     """ObjNative* newNative(NativeFn function, const char* name, int arity) {
    ObjNative* native = ALLOCATE_OBJ(ObjNative, OBJ_NATIVE);
    push(OBJ_VAL(native)); /* KI-27 (T25): name interning allocates -> GC may run */
    native->function = function;
    native->name = copyString(name, (int)strlen(name));
    native->arity = arity;
    pop();
    return native;
}"""),
    ("src/ai/nn.c",
     "KI-27 (T25): m unrooted while v allocates",
     """            ObjTensor* m = (p->onGpu && cudaAutogradIsAvailable()) ? tensorZerosGpu(p->ndim, p->shape) : tensorZeros(p->ndim, p->shape);
            ObjTensor* v = (p->onGpu && cudaAutogradIsAvailable()) ? tensorZerosGpu(p->ndim, p->shape) : tensorZeros(p->ndim, p->shape);
            listAppend(mList, OBJ_VAL(m));
            listAppend(vList, OBJ_VAL(v));""",
     """            ObjTensor* m = (p->onGpu && cudaAutogradIsAvailable()) ? tensorZerosGpu(p->ndim, p->shape) : tensorZeros(p->ndim, p->shape);
            push(OBJ_VAL(m)); /* KI-27 (T25): m unrooted while v allocates -> GC */
            ObjTensor* v = (p->onGpu && cudaAutogradIsAvailable()) ? tensorZerosGpu(p->ndim, p->shape) : tensorZeros(p->ndim, p->shape);
            push(OBJ_VAL(v)); /* KI-27 (T25): v unrooted until appended */
            listAppend(mList, OBJ_VAL(m));
            listAppend(vList, OBJ_VAL(v));
            pop();
            pop();"""),
    ("src/core/memory.c",
     "KI-27 (T25): capacity is set before the buffer",
     """        case OBJ_RING_BUFFER: {
            ObjRingBuffer* rb = (ObjRingBuffer*)object;
            for (int i = 0; i < rb->capacity; i++) {
                markValue(rb->buffer[i]);
            }
            break;
        }""",
     """        case OBJ_RING_BUFFER: {
            ObjRingBuffer* rb = (ObjRingBuffer*)object;
            /* KI-27 (T25): capacity is set before the buffer allocation;
             * GC inside that allocation must not mark a NULL buffer. */
            if (rb->buffer != NULL) {
                for (int i = 0; i < rb->capacity; i++) {
                    markValue(rb->buffer[i]);
                }
            }
            break;
        }"""),
]

FIX_BLOCK = """#if defined(__SANITIZE_ADDRESS__)
#define RUDY_T25_LSAN 1
#endif
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define RUDY_T25_LSAN 1
#endif
#endif
#ifdef RUDY_T25_LSAN
const char* __lsan_default_suppressions(void) {
    return "leak:libpython3\\n";
}
#endif"""

EDITS = EDITS + [
    ("tests/test_runner.c",
     "RUDY_T25_LSAN",
     """#if defined(__SANITIZE_ADDRESS__) || \\
    (defined(__has_feature) && __has_feature(address_sanitizer))
const char* __lsan_default_suppressions(void) {
    return "leak:libpython3\\n";
}
#endif""",
     FIX_BLOCK),
]

LSAN_BLOCK = """
/* KI-27 (T25): CPython runtime caches (interned strings, module dicts)
 * are immortal by design; when the python bridge loads libpython, LSan
 * reports them as leaks and drowns rudy-side findings. Suppress the
 * libpython module so real leaks stay visible. No-op without ASan. */
#if defined(__SANITIZE_ADDRESS__) || \\
    (defined(__has_feature) && __has_feature(address_sanitizer))
const char* __lsan_default_suppressions(void) {
    return "leak:libpython3\\n";
}
#endif
"""

def apply(path, already, old, new, binary=False):
    data = open(path, "rb").read().decode("utf-8")
    if already in data:
        print(f"ALREADY {path}")
        return True
    crlf = "\r\n" in data
    if crlf:
        old = old.replace("\n", "\r\n")
        new = new.replace("\n", "\r\n")
    if old in data:
        data = data.replace(old, new, 1)
    else:
        print(f"MISS {path} (pattern not found)")
        return False
    open(path, "wb").write(data.encode("utf-8"))
    print(f"OK{'(crlf)' if crlf else ''} {path}")
    return True

def main():
    ok = True
    for path, marker, old, new in EDITS:
        ok &= apply(path, marker, old, new)
    # test_runner.c: append the LSan suppression block
    p = "tests/test_runner.c"
    data = open(p, "rb").read().decode("utf-8")
    if "__lsan_default_suppressions" in data:
        print(f"ALREADY {p}")
    else:
        crlf = "\r\n" in data
        block = LSAN_BLOCK.replace("\n", "\r\n") if crlf else LSAN_BLOCK
        block = block.replace('\\\\\n', '\\\\\r\n') if crlf else block
        if not data.endswith("\n"):
            data += "\r\n" if crlf else "\n"
        open(p, "wb").write((data + block).encode("utf-8"))
        print(f"OK{'(crlf)' if crlf else ''} {p} (appended)")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
