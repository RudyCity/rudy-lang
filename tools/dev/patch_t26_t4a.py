#!/usr/bin/env python3
"""KI-27 tranche 4a (Task 26): stress-GC rooting for the autograd/tensor
family + GC temp-protection stack + record-def blacken guard.

Suites addressed (stress battery, ASan+DEBUG_STRESS_GC):
  193  autogradMatMul: newTensor's collection sweeps the caller's unrooted
       input tensors (= the previous op's output held in a C local) ->
       cudaAutogradResidentPin1 UAF. Fix: protect a/b/out across the window.
  194  autogradSub: same disease.
  217  tensorTranspose: same disease.
  46/48 blackenObject OBJ_RECORD_DEF: a record def reached by the
       remembered set mid-construction has NULL fieldNames slots ->
       markObject(NULL) SEGV. Fix: skip NULL slots (same pattern as the
       T25 ring-buffer guard).
Plus: memory.c gains gcProtectTemp()/gcPopTemps() - a growable temporary
GC-protection stack traced by markRoots (no VM-stack depth limit), which
the container/bridge tranches can adopt incrementally.

CRLF-aware + idempotent. Prints OK/ALREADY per edit; exits 1 on any miss.
"""
import sys

EDITS = [
    # ---- memory.h: declarations -------------------------------------------
    ("include/rudy/core/memory.h",
     "KI-27 (T26): gcProtectTemp declaration",
     """void gcWriteBarrierSlow(Obj* container, Value stored);""",
     """void gcProtectTemp(Value value); /* KI-27 (T26): temporary GC-protection stack */
void gcPopTemps(int count);      /* KI-27 (T26): release n protected values */

void gcWriteBarrierSlow(Obj* container, Value stored);"""),

    # ---- memory.c: temp-protection stack -----------------------------------
    ("src/core/memory.c",
     "KI-27 (T26): gcProtectTemp implementation",
     """static void markRoots(void) {""",
     """/* KI-27 (T26): temporary GC-protection stack. Native/bridge code holds
 * freshly-built objects in plain C locals; any allocation below can run a
 * (stress-)collection and sweep them mid-construction. gcProtectTemp pins a
 * Value for the duration of the window; markRoots traces the whole stack;
 * callers release with gcPopTemps(n) once the dangerous allocations are
 * done. Unlike the VM value stack there is no fixed depth limit. */
static Value* gcTempStack = NULL;
static int gcTempCount = 0;
static int gcTempCapacity = 0;

void gcProtectTemp(Value v) {
    if (gcTempCount == gcTempCapacity) {
        int ncap = gcTempCapacity < 32 ? 32 : gcTempCapacity * 2;
        Value* ns = (Value*)realloc(gcTempStack, sizeof(Value) * (size_t)ncap);
        if (ns == NULL) return; /* best effort: protect nothing rather than die */
        gcTempStack = ns;
        gcTempCapacity = ncap;
    }
    gcTempStack[gcTempCount++] = v;
}

void gcPopTemps(int n) {
    gcTempCount -= n;
    if (gcTempCount < 0) gcTempCount = 0;
}

static void markRoots(void) {"""),

    ("src/core/memory.c",
     "KI-27 (T26): markRoots traces gc temps",
     """    markValue(vm.kwCallDict); /* KI-27 (T31): OP_CALL_KW root */""",
     """    markValue(vm.kwCallDict); /* KI-27 (T31): OP_CALL_KW root */
    for (int i = 0; i < gcTempCount; i++) {
        markValue(gcTempStack[i]); /* KI-27 (T26): temp-protected values */
    }"""),

    ("src/core/memory.c",
     "KI-27 (T26): freeVM releases gc temp stack",
     """    free(vm.grayStack);
    clearObjFreelist();""",
     """    free(vm.grayStack);
    free(gcTempStack);
    gcTempStack = NULL;
    gcTempCount = 0;
    gcTempCapacity = 0;
    clearObjFreelist();"""),

    # ---- memory.c: record-def mid-construction guard (suites 46/48) --------
    ("src/core/memory.c",
     "KI-27 (T26): record-def blacken NULL guard",
     """        case OBJ_RECORD_DEF: {
            ObjRecordDef* def = (ObjRecordDef*)object;
            markObject((Obj*)def->name);
            for (int i = 0; i < def->fieldCount; i++) {
                markObject((Obj*)def->fieldNames[i]);
            }
            break;
        }""",
     """        case OBJ_RECORD_DEF: {
            ObjRecordDef* def = (ObjRecordDef*)object;
            if (def->name != NULL) markObject((Obj*)def->name);
            /* KI-27 (T26): the def can be reached by the remembered set
             * mid-construction (fieldNames allocated before being filled);
             * a stress collection then walks NULL slots (SEGV). */
            for (int i = 0; i < def->fieldCount; i++) {
                if (def->fieldNames[i] != NULL) markObject((Obj*)def->fieldNames[i]);
            }
            break;
        }"""),

    # ---- autograd_ops.c: entry protection (suites 193/194 + family) --------
    ("src/ai/autograd_ops.c",
     "KI-27 (T26): matmul protect inputs across newTensor",
     """    int64_t outShape[] = {M, N};
    ObjTensor* out = newTensor(2, outShape);

    cudaAutogradResidentPin2(a, b); /* P2-2c residency pin */""",
     """    int64_t outShape[] = {M, N};
    gcProtectTemp(OBJ_VAL(a)); /* KI-27 (T26): stress-GC inside newTensor may
                                * collect the caller's unrooted tensors */
    gcProtectTemp(OBJ_VAL(b));
    ObjTensor* out = newTensor(2, outShape);
    gcProtectTemp(OBJ_VAL(out));

    cudaAutogradResidentPin2(a, b); /* P2-2c residency pin */"""),

    ("src/ai/autograd_ops.c",
     "KI-27 (T26): matmul pop at cuda-branch return",
     """            if (a->requiresGrad || b->requiresGrad) {
                out->requiresGrad = true;
                out->op = AUTOGRAD_MATMUL;
                out->prev1 = a;
                out->prev2 = b;
            }
            return out;
        }
    }""",
     """            if (a->requiresGrad || b->requiresGrad) {
                out->requiresGrad = true;
                out->op = AUTOGRAD_MATMUL;
                out->prev1 = a;
                out->prev2 = b;
            }
            gcPopTemps(3);
            return out;
        }
    }"""),

    ("src/ai/autograd_ops.c",
     "KI-27 (T26): matmul pop at tail return",
     """    if (a->requiresGrad || b->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_MATMUL;
        out->prev1 = a;
        out->prev2 = b;
    }
    return out;
}""",
     """    if (a->requiresGrad || b->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_MATMUL;
        out->prev1 = a;
        out->prev2 = b;
    }
    gcPopTemps(3);
    return out;
}"""),

    ("src/ai/autograd_ops.c",
     "KI-27 (T26): sub protect inputs across newTensor",
     """    const int64_t* shape = a->ndim >= b->ndim ? a->shape : b->shape;

    ObjTensor* out = newTensor(ndim, shape);
    if (count > 0 && a->totalElements == b->totalElements &&
        cudaAutogradIsAvailable() &&
        ((a->onGpu && a->gpuPointer) || (b->onGpu && b->gpuPointer)) &&
        cudaElemBinaryForward(a, b, out, 9)) {""",
     """    const int64_t* shape = a->ndim >= b->ndim ? a->shape : b->shape;

    gcProtectTemp(OBJ_VAL(a)); /* KI-27 (T26): stress-GC inside newTensor may
                                * collect the caller's unrooted tensors */
    gcProtectTemp(OBJ_VAL(b));
    ObjTensor* out = newTensor(ndim, shape);
    gcProtectTemp(OBJ_VAL(out));
    if (count > 0 && a->totalElements == b->totalElements &&
        cudaAutogradIsAvailable() &&
        ((a->onGpu && a->gpuPointer) || (b->onGpu && b->gpuPointer)) &&
        cudaElemBinaryForward(a, b, out, 9)) {"""),

    ("src/ai/autograd_ops.c",
     "KI-27 (T26): sub pop at tail return",
     """    if (a->requiresGrad || b->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_SUB;
        out->prev1 = a;
        out->prev2 = b;
    }
    return out;
}""",
     """    if (a->requiresGrad || b->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_SUB;
        out->prev1 = a;
        out->prev2 = b;
    }
    gcPopTemps(3);
    return out;
}"""),

    ("src/ai/autograd_ops.c",
     "KI-27 (T26): pow protect input across newTensor",
     """    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    const double* aData = tensorGetDataOrDequant(a);
    for (int64_t i = 0; i < a->totalElements; i++) {
        out->data[i] = pow(aData[i], power);
    }""",
     """    if (a == NULL) return NULL;
    gcProtectTemp(OBJ_VAL(a)); /* KI-27 (T26): stress-GC inside newTensor may
                                * collect the caller's unrooted tensor */
    ObjTensor* out = newTensor(a->ndim, a->shape);
    gcProtectTemp(OBJ_VAL(out));
    const double* aData = tensorGetDataOrDequant(a);
    for (int64_t i = 0; i < a->totalElements; i++) {
        out->data[i] = pow(aData[i], power);
    }"""),

    ("src/ai/autograd_ops.c",
     "KI-27 (T26): pow pop at tail return",
     """    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_POW;
        out->prev1 = a;
        out->scalarParam = power;
    }
    return out;
}""",
     """    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_POW;
        out->prev1 = a;
        out->scalarParam = power;
    }
    gcPopTemps(2);
    return out;
}"""),

    ("src/ai/autograd_ops.c",
     "KI-27 (T26): relu protect input across newTensor",
     """    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    if (a->onGpu && cudaAutogradIsAvailable()) {
        cudaActivationForward(a, out, 0);""",
     """    if (a == NULL) return NULL;
    gcProtectTemp(OBJ_VAL(a)); /* KI-27 (T26): stress-GC inside newTensor may
                                * collect the caller's unrooted tensor */
    ObjTensor* out = newTensor(a->ndim, a->shape);
    gcProtectTemp(OBJ_VAL(out));
    if (a->onGpu && cudaAutogradIsAvailable()) {
        cudaActivationForward(a, out, 0);"""),

    ("src/ai/autograd_ops.c",
     "KI-27 (T26): relu pop at tail return",
     """    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_RELU;
        out->prev1 = a;
        out->onGpu = a->onGpu;
    }
    return out;
}""",
     """    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_RELU;
        out->prev1 = a;
        out->onGpu = a->onGpu;
    }
    gcPopTemps(2);
    return out;
}"""),

    # ---- object_tensor.c: tensorTranspose (suite 217) ----------------------
    ("src/core/object_tensor.c",
     "KI-27 (T26): transpose protect input across newTensor",
     """    int64_t rows = a->shape[0];
    int64_t cols = a->shape[1];
    int64_t newShape[] = {cols, rows};
    ObjTensor* out = newTensor(2, newShape);

    if (a->onGpu && cudaAutogradIsAvailable()) {""",
     """    int64_t rows = a->shape[0];
    int64_t cols = a->shape[1];
    int64_t newShape[] = {cols, rows};
    gcProtectTemp(OBJ_VAL(a)); /* KI-27 (T26): stress-GC inside newTensor may
                                * collect the caller's unrooted tensor */
    ObjTensor* out = newTensor(2, newShape);
    gcProtectTemp(OBJ_VAL(out));

    if (a->onGpu && cudaAutogradIsAvailable()) {"""),

    ("src/core/object_tensor.c",
     "KI-27 (T26): transpose pop at cuda-branch return",
     """            if (a->requiresGrad) {
                out->requiresGrad = true;
                out->op = AUTOGRAD_TRANSPOSE;
                out->prev1 = a;
                out->onGpu = true;
            }
            return out;
        }
    }""",
     """            if (a->requiresGrad) {
                out->requiresGrad = true;
                out->op = AUTOGRAD_TRANSPOSE;
                out->prev1 = a;
                out->onGpu = true;
            }
            gcPopTemps(2);
            return out;
        }
    }"""),

    ("src/core/object_tensor.c",
     "KI-27 (T26): transpose pop at tail return",
     """    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_TRANSPOSE;
        out->prev1 = a;
    }
    if (a->onGpu) tensorToGpu(out);
    return out;
}""",
     """    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_TRANSPOSE;
        out->prev1 = a;
    }
    if (a->onGpu) tensorToGpu(out);
    gcPopTemps(2);
    return out;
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
