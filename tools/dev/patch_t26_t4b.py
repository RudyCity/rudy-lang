#!/usr/bin/env python3
"""KI-27 tranche 4b (Task 26): autogradAdd/Mul entry protection + record
blacken array-pointer guards.

Companion to patch_t26_t4a.py (memory.c gcProtectTemp stack + matmul/sub/
pow/relu/transpose protection, applied on top of Task 32's committed
tranche 9387dde).

  - autogradAdd / autogradMul: same disease as autogradSub (194) - the
    newTensor allocation inside the op can collect the caller's unrooted
    input tensors (previous ops' outputs held in C locals).
  - blackenObject OBJ_RECORD_DEF: the SEGV moved to the guarded element
    line because the fieldNames ARRAY POINTER itself is NULL mid-
    construction; guard the array, not just the elements. Same defensive
    treatment for OBJ_RECORD (def pointer + fields array).

CRLF-aware + idempotent. Prints OK/ALREADY per edit; exits 1 on any miss.
"""
import sys

EDITS = [
    ("src/ai/autograd_ops.c",
     "KI-27 (T26): add protect inputs across newTensor",
     """    const int64_t* shape = a->ndim >= b->ndim ? a->shape : b->shape;

    ObjTensor* out = newTensor(ndim, shape);
    if (count > 0 && a->totalElements == b->totalElements &&
        cudaAutogradIsAvailable() &&
        ((a->onGpu && a->gpuPointer) || (b->onGpu && b->gpuPointer)) &&
        cudaElemBinaryForward(a, b, out, 8)) {""",
     """    const int64_t* shape = a->ndim >= b->ndim ? a->shape : b->shape;

    gcProtectTemp(OBJ_VAL(a)); /* KI-27 (T26): stress-GC inside newTensor may
                                * collect the caller's unrooted tensors */
    gcProtectTemp(OBJ_VAL(b));
    ObjTensor* out = newTensor(ndim, shape);
    gcProtectTemp(OBJ_VAL(out));
    if (count > 0 && a->totalElements == b->totalElements &&
        cudaAutogradIsAvailable() &&
        ((a->onGpu && a->gpuPointer) || (b->onGpu && b->gpuPointer)) &&
        cudaElemBinaryForward(a, b, out, 8)) {"""),

    ("src/ai/autograd_ops.c",
     "KI-27 (T26): add pop at tail return",
     """    if (a->requiresGrad || b->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_ADD;
        out->prev1 = a;
        out->prev2 = b;
    }
    return out;
}""",
     """    if (a->requiresGrad || b->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_ADD;
        out->prev1 = a;
        out->prev2 = b;
    }
    gcPopTemps(3);
    return out;
}"""),

    ("src/ai/autograd_ops.c",
     "KI-27 (T26): mul protect inputs across newTensor",
     """    const int64_t* shape = a->ndim >= b->ndim ? a->shape : b->shape;

    ObjTensor* out = newTensor(ndim, shape);
    if (count > 0 && a->totalElements == b->totalElements &&
        cudaAutogradIsAvailable() &&
        ((a->onGpu && a->gpuPointer) || (b->onGpu && b->gpuPointer)) &&
        cudaElemBinaryForward(a, b, out, 10)) {""",
     """    const int64_t* shape = a->ndim >= b->ndim ? a->shape : b->shape;

    gcProtectTemp(OBJ_VAL(a)); /* KI-27 (T26): stress-GC inside newTensor may
                                * collect the caller's unrooted tensors */
    gcProtectTemp(OBJ_VAL(b));
    ObjTensor* out = newTensor(ndim, shape);
    gcProtectTemp(OBJ_VAL(out));
    if (count > 0 && a->totalElements == b->totalElements &&
        cudaAutogradIsAvailable() &&
        ((a->onGpu && a->gpuPointer) || (b->onGpu && b->gpuPointer)) &&
        cudaElemBinaryForward(a, b, out, 10)) {"""),

    ("src/ai/autograd_ops.c",
     "KI-27 (T26): mul pop at tail return",
     """    if (a->requiresGrad || b->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_MUL;
        out->prev1 = a;
        out->prev2 = b;
    }
    return out;
}""",
     """    if (a->requiresGrad || b->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_MUL;
        out->prev1 = a;
        out->prev2 = b;
    }
    gcPopTemps(3);
    return out;
}"""),

    ("src/core/memory.c",
     "KI-27 (T26): record-def blacken array guard",
     """            /* KI-27 (T26): the def can be reached by the remembered set
             * mid-construction (fieldNames allocated before being filled);
             * a stress collection then walks NULL slots (SEGV). */
            for (int i = 0; i < def->fieldCount; i++) {
                if (def->fieldNames[i] != NULL) markObject((Obj*)def->fieldNames[i]);
            }
            break;
        }
        case OBJ_RECORD: {
            ObjRecord* rec = (ObjRecord*)object;
            markObject((Obj*)rec->def);
            for (int i = 0; i < rec->fieldCount; i++) {
                markValue(rec->fields[i]);
            }
            break;
        }""",
     """            /* KI-27 (T26): the def can be reached by the remembered set
             * mid-construction (fieldCount may be set while the fieldNames
             * array is still NULL or partially filled); a stress collection
             * then walks NULL/garbage slots (SEGV). */
            if (def->fieldNames != NULL) {
                for (int i = 0; i < def->fieldCount; i++) {
                    if (def->fieldNames[i] != NULL) markObject((Obj*)def->fieldNames[i]);
                }
            }
            break;
        }
        case OBJ_RECORD: {
            ObjRecord* rec = (ObjRecord*)object;
            if (rec->def != NULL) markObject((Obj*)rec->def);
            if (rec->fields != NULL) {
                for (int i = 0; i < rec->fieldCount; i++) {
                    markValue(rec->fields[i]);
                }
            }
            break;
        }"""),
]


def apply(path, already, old, new):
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
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
