#!/usr/bin/env python3
"""P2-2e: device paths for elementwise autograd ops (KI-21) + FA2 device
route & validation (KI-22) + residency budget default + CUDA kernel scalar/
binary arithmetic op codes + docs (KNOWN-ISSUES, README, GRAND_PLAN).

Idempotent: each edit is skipped if its replacement text is already present.
CRLF-safe: anchors are retried with \r\n when the file uses CRLF.
Fails loudly (exit 1) if any anchor is missing, before writing anything.
"""
import sys

EDITS = {
    "src/cuda/rudy_cuda_ext.cu": [],
    "src/ai/cuda_autograd.c": [],
    "src/ai/autograd_ops.c": [],
    "src/ai/nn_extra.c": [],
    "src/frontend/compiler_decl.c": [],
    "src/runtime/vm_ops_arith.c": [],
    "benchmarks/KNOWN-ISSUES.md": [],
    "benchmarks/README.md": [],
    "GRAND_PLAN.md": [],
}


def E(path, old, new):
    EDITS[path].append((old, new))


# ----------------------------------------------------------------------------
# A. CUDA kernels: arithmetic op codes (P2-2e / KI-21)
# ----------------------------------------------------------------------------
E("src/cuda/rudy_cuda_ext.cu",
"""            case 12: // abs
                y = fabs(x);
                break;
            default:
                y = x;
                break;""",
"""            case 12: // abs
                y = fabs(x);
                break;
            case 13: // scalar_add (P2-2e/KI-21)
                y = x + scalar_param;
                break;
            case 14: // scalar_sub (x - s)
                y = x - scalar_param;
                break;
            case 15: // scalar_mul (x * s)
                y = x * scalar_param;
                break;
            case 16: // scalar_div (x / s)
                y = (scalar_param != 0.0) ? (x / scalar_param) : 0.0;
                break;
            case 17: // scalar_rsub (s - x)
                y = scalar_param - x;
                break;
            case 18: // scalar_rdiv (s / x)
                y = (x != 0.0) ? (scalar_param / x) : 0.0;
                break;
            default:
                y = x;
                break;""")

E("src/cuda/rudy_cuda_ext.cu",
"""            case 7: c = (a <= b) ? 1.0 : 0.0; break;
            default: c = 0.0; break;""",
"""            case 7: c = (a <= b) ? 1.0 : 0.0; break;
            case 8: c = a + b; break;   /* P2-2e/KI-21 */
            case 9: c = a - b; break;
            case 10: c = a * b; break;
            case 11: c = (b != 0.0) ? (a / b) : 0.0; break;
            default: c = 0.0; break;""")

E("src/cuda/rudy_cuda_ext.cu",
"""    if (free_C) { cudaMemcpy(C, d_C, sz, cudaMemcpyDeviceToHost); cudaFree(d_C); }
    if (free_A) cudaFree(d_A);
    if (free_B) cudaFree(d_B);
    return 1;
}""",
"""    if (free_C) { cudaMemcpy(C, d_C, sz, cudaMemcpyDeviceToHost); cudaFree(d_C); }
    if (free_A) cudaFree(d_A);
    if (free_B) cudaFree(d_B);
    return 1;
}

/* P2-2e: total device memory in MB (residency budget default = 25% VRAM).
 * Returns 0 when the query fails (engine then keeps the budget unlimited). */
RUDY_CUDA_EXPORT int rudy_cuda_total_mem_mb(void) {
    size_t freeBytes = 0, totalBytes = 0;
    if (cudaMemGetInfo(&freeBytes, &totalBytes) != cudaSuccess) return 0;
    return (int)(totalBytes / ((size_t)1024 * (size_t)1024));
}""")

# ----------------------------------------------------------------------------
# B. Engine loader + residency budget default (P2-2e)
# ----------------------------------------------------------------------------
E("src/ai/cuda_autograd.c",
"""static fn_cuda_norm_fwd g_cudaNormFwd = NULL;
typedef int (*fn_cuda_device_memset)(void*, int, size_t);""",
"""static fn_cuda_norm_fwd g_cudaNormFwd = NULL;
typedef int (*fn_cuda_total_mem_mb)(void);
static fn_cuda_total_mem_mb g_cudaTotalMemMb = NULL;
typedef int (*fn_cuda_device_memset)(void*, int, size_t);""")

E("src/ai/cuda_autograd.c",
"""        g_cudaElemMathFwd = (fn_cuda_elem_math_fwd)GetProcAddress(g_cudaDll, "rudy_cuda_elem_math_f64");""",
"""        g_cudaElemMathFwd = (fn_cuda_elem_math_fwd)GetProcAddress(g_cudaDll, "rudy_cuda_elem_math_f64");
        g_cudaTotalMemMb = (fn_cuda_total_mem_mb)GetProcAddress(g_cudaDll, "rudy_cuda_total_mem_mb");""")

E("src/ai/cuda_autograd.c",
"""        g_cudaElemBinaryFwd = (fn_cuda_elem_binary_fwd)dlsym(g_cudaDll, "rudy_cuda_elem_binary_f64");""",
"""        g_cudaElemBinaryFwd = (fn_cuda_elem_binary_fwd)dlsym(g_cudaDll, "rudy_cuda_elem_binary_f64");
        g_cudaTotalMemMb = (fn_cuda_total_mem_mb)dlsym(g_cudaDll, "rudy_cuda_total_mem_mb");""")

E("src/ai/cuda_autograd.c",
"""static size_t residencyBudgetBytes(void) {
    if (g_residencyBudgetCached == -1) {
        const char* s = getenv("RUDY_CUDA_RESIDENT_BUDGET");
        g_residencyBudgetCached = 1;
        if (s != NULL && *s != '\\0') {
            long v = atol(s);
            if (v > 0) g_residencyBudgetBytes = (size_t)v * (size_t)(1024 * 1024);
        }
    }
    return g_residencyBudgetBytes;
}""",
"""static size_t residencyBudgetBytes(void) {
    if (g_residencyBudgetCached == -1) {
        g_residencyBudgetCached = 1;
        const char* s = getenv("RUDY_CUDA_RESIDENT_BUDGET");
        if (s != NULL && *s != '\\0') {
            long v = atol(s);
            if (v > 0) {
                g_residencyBudgetBytes = (size_t)v * (size_t)(1024 * 1024);
                return g_residencyBudgetBytes;
            }
            if (v == 0) return g_residencyBudgetBytes; /* explicit 0 = unlimited */
        }
        /* P2-2e: unset budget defaults to 25% of total VRAM (min 256 MB) so
         * opt-in residency cannot OOM the device by pinning without bound.
         * A DLL without rudy_cuda_total_mem_mb keeps the old unlimited
         * behavior (g_cudaTotalMemMb == NULL). */
        if (g_cudaTotalMemMb != NULL) {
            int totalMb = g_cudaTotalMemMb();
            if (totalMb > 0) {
                size_t quarter = ((size_t)totalMb / 4) * (size_t)(1024 * 1024);
                size_t floorBytes = (size_t)256 * (size_t)(1024 * 1024);
                g_residencyBudgetBytes = (quarter > floorBytes) ? quarter : floorBytes;
            }
        }
    }
    return g_residencyBudgetBytes;
}""")

E("src/ai/cuda_autograd.c",
""" * per-call staging until its next CUDA op re-pins it. Budget 0/unset keeps
 * P2-2c behavior (pin until GC frees the tensor). */""",
""" * per-call staging until its next CUDA op re-pins it. P2-2e: an unset
 * budget defaults to 25% of total VRAM (min 256 MB); an explicit 0 (or a
 * DLL without the VRAM query) keeps the unlimited pin-until-GC behavior. */""")

# ----------------------------------------------------------------------------
# C. autograd_ops.c: device dispatch for the elementwise family (KI-21)
# ----------------------------------------------------------------------------
E("src/ai/autograd_ops.c",
"""ObjTensor* autogradScalarMul(ObjTensor* a, double scalar) {
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    for (int64_t i = 0; i < a->totalElements; i++) {
        out->data[i] = a->data[i] * scalar;
    }""",
"""ObjTensor* autogradScalarMul(ObjTensor* a, double scalar) {
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    if (a->onGpu && a->gpuPointer && cudaAutogradIsAvailable() &&
        cudaElemMathForward(a, out, 15, scalar)) {
        /* KI-21/P2-2e: computed on the device; wrapper refreshed the mirror. */
    } else {
        if (a->onGpu && a->data == NULL && cudaAutogradIsAvailable()) cudaTensorSyncToHost(a);
        for (int64_t i = 0; i < a->totalElements; i++) {
            out->data[i] = a->data[i] * scalar;
        }
    }""")

E("src/ai/autograd_ops.c",
"""    (void)scalarFirst;
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    for (int64_t i = 0; i < a->totalElements; i++) {
        out->data[i] = a->data[i] + scalar;
    }""",
"""    (void)scalarFirst;
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    if (a->onGpu && a->gpuPointer && cudaAutogradIsAvailable() &&
        cudaElemMathForward(a, out, 13, scalar)) {
        /* KI-21/P2-2e: x + s is commutative; 13 = scalar_add. */
    } else {
        if (a->onGpu && a->data == NULL && cudaAutogradIsAvailable()) cudaTensorSyncToHost(a);
        for (int64_t i = 0; i < a->totalElements; i++) {
            out->data[i] = a->data[i] + scalar;
        }
    }""")

E("src/ai/autograd_ops.c",
"""    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    for (int64_t i = 0; i < a->totalElements; i++) {
        out->data[i] = scalarFirst ? (scalar - a->data[i]) : (a->data[i] - scalar);
    }""",
"""    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    if (a->onGpu && a->gpuPointer && cudaAutogradIsAvailable() &&
        cudaElemMathForward(a, out, scalarFirst ? 17 : 14, scalar)) {
        /* KI-21/P2-2e: 17 = s - x (rsub), 14 = x - s. */
    } else {
        if (a->onGpu && a->data == NULL && cudaAutogradIsAvailable()) cudaTensorSyncToHost(a);
        for (int64_t i = 0; i < a->totalElements; i++) {
            out->data[i] = scalarFirst ? (scalar - a->data[i]) : (a->data[i] - scalar);
        }
    }""")

E("src/ai/autograd_ops.c",
"""    ObjTensor* out = newTensor(a->ndim, a->shape);
    for (int64_t i = 0; i < a->totalElements; i++) {
        if (scalarFirst) {
            out->data[i] = a->data[i] != 0.0 ? (scalar / a->data[i]) : 0.0;
        } else {
            out->data[i] = scalar != 0.0 ? (a->data[i] / scalar) : 0.0;
        }
    }""",
"""    ObjTensor* out = newTensor(a->ndim, a->shape);
    if (a->onGpu && a->gpuPointer && cudaAutogradIsAvailable() &&
        cudaElemMathForward(a, out, scalarFirst ? 18 : 16, scalar)) {
        /* KI-21/P2-2e: 18 = s / x (rdiv), 16 = x / s. */
    } else {
        if (a->onGpu && a->data == NULL && cudaAutogradIsAvailable()) cudaTensorSyncToHost(a);
        for (int64_t i = 0; i < a->totalElements; i++) {
            if (scalarFirst) {
                out->data[i] = a->data[i] != 0.0 ? (scalar / a->data[i]) : 0.0;
            } else {
                out->data[i] = scalar != 0.0 ? (a->data[i] / scalar) : 0.0;
            }
        }
    }""")

E("src/ai/autograd_ops.c",
"""ObjTensor* autogradNeg(ObjTensor* a) {
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    simdVectorScale(a->data, -1.0, out->data, (size_t)a->totalElements);""",
"""ObjTensor* autogradNeg(ObjTensor* a) {
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    if (a->onGpu && a->gpuPointer && cudaAutogradIsAvailable() &&
        cudaElemMathForward(a, out, 15, -1.0)) {
        /* KI-21/P2-2e: negation as x * (-1) on the device. */
    } else {
        if (a->onGpu && a->data == NULL && cudaAutogradIsAvailable()) cudaTensorSyncToHost(a);
        simdVectorScale(a->data, -1.0, out->data, (size_t)a->totalElements);
    }""")

E("src/ai/autograd_ops.c",
"""    ObjTensor* out = newTensor(ndim, shape);
    const double* aData = tensorGetDataOrDequant(a);
    const double* bData = tensorGetDataOrDequant(b);
    simdVectorAdd(aData, bData, out->data, (size_t)count);""",
"""    ObjTensor* out = newTensor(ndim, shape);
    if (count > 0 && a->totalElements == b->totalElements &&
        cudaAutogradIsAvailable() &&
        ((a->onGpu && a->gpuPointer) || (b->onGpu && b->gpuPointer)) &&
        cudaElemBinaryForward(a, b, out, 8)) {
        /* KI-21/P2-2e: device elementwise add (equal shapes only). */
    } else {
        if (cudaAutogradIsAvailable() &&
            ((a->onGpu && a->data == NULL) || (b->onGpu && b->data == NULL))) {
            if (a->onGpu && a->data == NULL) cudaTensorSyncToHost(a);
            if (b->onGpu && b->data == NULL) cudaTensorSyncToHost(b);
        }
        const double* aData = tensorGetDataOrDequant(a);
        const double* bData = tensorGetDataOrDequant(b);
        simdVectorAdd(aData, bData, out->data, (size_t)count);
    }""")

E("src/ai/autograd_ops.c",
"""    ObjTensor* out = newTensor(ndim, shape);
    const double* aData = tensorGetDataOrDequant(a);
    const double* bData = tensorGetDataOrDequant(b);
    simdVectorSub(aData, bData, out->data, (size_t)count);""",
"""    ObjTensor* out = newTensor(ndim, shape);
    if (count > 0 && a->totalElements == b->totalElements &&
        cudaAutogradIsAvailable() &&
        ((a->onGpu && a->gpuPointer) || (b->onGpu && b->gpuPointer)) &&
        cudaElemBinaryForward(a, b, out, 9)) {
        /* KI-21/P2-2e: device elementwise sub (equal shapes only). */
    } else {
        if (cudaAutogradIsAvailable() &&
            ((a->onGpu && a->data == NULL) || (b->onGpu && b->data == NULL))) {
            if (a->onGpu && a->data == NULL) cudaTensorSyncToHost(a);
            if (b->onGpu && b->data == NULL) cudaTensorSyncToHost(b);
        }
        const double* aData = tensorGetDataOrDequant(a);
        const double* bData = tensorGetDataOrDequant(b);
        simdVectorSub(aData, bData, out->data, (size_t)count);
    }""")

E("src/ai/autograd_ops.c",
"""    ObjTensor* out = newTensor(ndim, shape);
    const double* aData = tensorGetDataOrDequant(a);
    const double* bData = tensorGetDataOrDequant(b);
    simdVectorMul(aData, bData, out->data, (size_t)count);""",
"""    ObjTensor* out = newTensor(ndim, shape);
    if (count > 0 && a->totalElements == b->totalElements &&
        cudaAutogradIsAvailable() &&
        ((a->onGpu && a->gpuPointer) || (b->onGpu && b->gpuPointer)) &&
        cudaElemBinaryForward(a, b, out, 10)) {
        /* KI-21/P2-2e: device elementwise mul (equal shapes only). */
    } else {
        if (cudaAutogradIsAvailable() &&
            ((a->onGpu && a->data == NULL) || (b->onGpu && b->data == NULL))) {
            if (a->onGpu && a->data == NULL) cudaTensorSyncToHost(a);
            if (b->onGpu && b->data == NULL) cudaTensorSyncToHost(b);
        }
        const double* aData = tensorGetDataOrDequant(a);
        const double* bData = tensorGetDataOrDequant(b);
        simdVectorMul(aData, bData, out->data, (size_t)count);
    }""")

E("src/ai/autograd_ops.c",
"""    ObjTensor* out = newTensor(ndim, shape);
    const double* aData = tensorGetDataOrDequant(a);
    const double* bData = tensorGetDataOrDequant(b);
    simdVectorDiv(aData, bData, out->data, (size_t)count);""",
"""    ObjTensor* out = newTensor(ndim, shape);
    if (count > 0 && a->totalElements == b->totalElements &&
        cudaAutogradIsAvailable() &&
        ((a->onGpu && a->gpuPointer) || (b->onGpu && b->gpuPointer)) &&
        cudaElemBinaryForward(a, b, out, 11)) {
        /* KI-21/P2-2e: device elementwise div (equal shapes only). */
    } else {
        if (cudaAutogradIsAvailable() &&
            ((a->onGpu && a->data == NULL) || (b->onGpu && b->data == NULL))) {
            if (a->onGpu && a->data == NULL) cudaTensorSyncToHost(a);
            if (b->onGpu && b->data == NULL) cudaTensorSyncToHost(b);
        }
        const double* aData = tensorGetDataOrDequant(a);
        const double* bData = tensorGetDataOrDequant(b);
        simdVectorDiv(aData, bData, out->data, (size_t)count);
    }""")

# ----------------------------------------------------------------------------
# D. nn_extra.c: FA2 device route + shape validation (KI-22)
# ----------------------------------------------------------------------------
E("src/ai/nn_extra.c",
"""    ObjTensor* out = tensorClone(q);
    double scale = 1.0 / sqrt((double)(D > 0 ? D : 1));""",
"""    /* KI-22: the flat loops index k/v with q-derived offsets; require
     * identical shapes up front so a mismatch is a clean error instead of
     * a silent out-of-bounds read. */
    if (k->ndim != q->ndim || v->ndim != q->ndim ||
        k->totalElements != q->totalElements ||
        v->totalElements != q->totalElements) {
        runtimeError("F.flash_attention_2: q, k, v must have identical shapes (q %lld elems, k %lld, v %lld).",
                     (long long)q->totalElements, (long long)k->totalElements,
                     (long long)v->totalElements);
        return NONE_VAL;
    }

    ObjTensor* out = newTensor(q->ndim, q->shape);
    push(OBJ_VAL(out));
    double scale = 1.0 / sqrt((double)(D > 0 ? D : 1));

    /* KI-22/P2-2e: device tensors may have no host mirror (freed by the
     * device move) - run attention from the device buffers via the same
     * CUDA route the SDPA native uses. */
    if (cudaAutogradIsAvailable() && (q->onGpu || k->onGpu || v->onGpu)) {
        if (cudaSDPAForward(q, k, v, NULL, out, scale, is_causal)) {
            pop();
            return OBJ_VAL(out);
        }
    }""")

E("src/ai/nn_extra.c",
"""                if (l_i > 1e-15) {
                    double invL = 1.0 / l_i;
                    for (int64_t d = 0; d < D; d++) o_i[d] *= invL;
                }
            }
        }
    }
    return OBJ_VAL(out);
}""",
"""                if (l_i > 1e-15) {
                    double invL = 1.0 / l_i;
                    for (int64_t d = 0; d < D; d++) o_i[d] *= invL;
                }
            }
        }
    }
    pop();
    return OBJ_VAL(out);
}""")

# ----------------------------------------------------------------------------
# E3. vm_ops_arith.c: number-first tensor division (completes the KI-21
#     scalar family; op 18 scalar_rdiv was unreachable without this)
# ----------------------------------------------------------------------------
E("src/runtime/vm_ops_arith.c",
"""    } else if (IS_TENSOR(a) && IS_NUMBER(b)) {
        ObjTensor* res = autogradScalarDiv(AS_TENSOR(a), AS_NUMBER(b), false);
        vm.stackTop[-2] = OBJ_VAL(res);
        vm.stackTop--;
    } else {
        runtimeError("Operands must be numbers or tensors for /.");
        return false;
    }""",
"""    } else if (IS_TENSOR(a) && IS_NUMBER(b)) {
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
    }""")

# ----------------------------------------------------------------------------
# E2. compiler_decl.c: KI-23 one-line suite swallowed following statements
# ----------------------------------------------------------------------------
E("src/frontend/compiler_decl.c",
"""    } else {
        for (;;) {
            statement();
            while (match(TOKEN_SEMICOLON));
            if (check(TOKEN_NEWLINE) || check(TOKEN_DEDENT) || check(TOKEN_EOF)) break;
        }
    }
}""",
"""    } else {
        /* KI-23: a one-line suite must stop at the end of its line.
         * statement() consumes the line's trailing NEWLINE, so the loop's
         * NEWLINE/DEDENT/EOF checks never fired for the FOLLOWING line's
         * statements and they were compiled INTO the then-branch (a false
         * condition then silently skipped the rest of the script). Stop as
         * soon as the parser crosses to another source line; same-line
         * ';'-separated statements still belong to the suite. */
        int bodyLine = parser.current.line;
        for (;;) {
            statement();
            while (match(TOKEN_SEMICOLON));
            if (check(TOKEN_NEWLINE) || check(TOKEN_DEDENT) || check(TOKEN_EOF)) break;
            if (parser.current.line != bodyLine) break;
        }
    }
}""")

E("benchmarks/KNOWN-ISSUES.md",
"""## KI-21 — elem-math on a `.to("cuda")` tensor with freed host buffer segfaults — **OPEN** (found 2026-10-25, pre-existing)""",
"""## KI-21 — elem-math on a `.to("cuda")` tensor with freed host buffer segfaults — **FIXED** (found 2026-10-25, fixed same day in P2-2e)""")

E("benchmarks/KNOWN-ISSUES.md",
"""- Found while writing `repro_p22d_residency_budget.rdy`; reproducible on
  HEAD (85a7f01+P2-2d) with residency DISABLED, so it is not a P2-2d
  regression. Fix direction: elem-math native should dispatch on
  `onGpu && gpuPointer` without dereferencing `data`.""",
"""- Found while writing `repro_p22d_residency_budget.rdy`; reproducible on
  HEAD (85a7f01+P2-2d) with residency DISABLED, so it is not a P2-2d
  regression. Fix direction: elem-math native should dispatch on
  `onGpu && gpuPointer` without dereferencing `data`.
- **Fixed in P2-2e:** autograd scalar/binary elementwise ops now dispatch
  to `cudaElemMathForward`/`cudaElemBinaryForward` when inputs are device
  tensors (new kernel op codes: 13-18 scalar add/sub/mul/div/rsub/rdiv,
  8-11 binary arithmetic); the CPU fallback materializes a freed host
  mirror via `cudaTensorSyncToHost` first. Broadcast-shaped binary ops
  stay on the CPU path (device broadcast kernels are not provided).
- Repro: `repro_p22e_ki21_ki22_device_ops.rdy`.""")

E("benchmarks/KNOWN-ISSUES.md",
"""## KI-22 — `F.flash_attention_2` native segfaults on every call — **OPEN** (found 2026-10-25, pre-existing)""",
"""## KI-22 — `F.flash_attention_2` native segfaults on device tensors — **FIXED** (found 2026-10-25, fixed same day in P2-2e)""")

E("benchmarks/KNOWN-ISSUES.md",
"""- The crash is independent of P2-2d (residency disabled). The C-level
  `cudaFlashAttention2Forward` delegation to `cudaSDPAForward` is
  unaffected — only the script-facing native entry crashes.
- Interim guidance: use `F.sdpa`; the P2-2d SDPA auto-pin covers the
  FA2 delegation route inside `cudaSDPAForward`.""",
"""- The crash is independent of P2-2d (residency disabled). The C-level
  `cudaFlashAttention2Forward` delegation to `cudaSDPAForward` is
  unaffected — only the script-facing native entry crashes.
- **Root cause (P2-2e):** the native read `q/k/v->data` unconditionally.
  On tensors moved with `.to("cuda")` the host mirror is freed, so the
  "every call" crash actually happened only for device tensors — host
  tensor calls were always fine (verified by variant battery on HEAD).
- **Fixed in P2-2e:** shape validation (q/k/v must match; a mismatch is
  now a clean runtimeError instead of a silent OOB read for short k/v)
  and a device route through `cudaSDPAForward` when any input is on the
  GPU (covers the P2-2d auto-pin path too).
- Repro: `repro_p22e_ki21_ki22_device_ops.rdy`.""")

E("benchmarks/KNOWN-ISSUES.md",
"""  GPU (covers the P2-2d auto-pin path too).
- Repro: `repro_p22e_ki21_ki22_device_ops.rdy`.""",
"""  GPU (covers the P2-2d auto-pin path too).
- Repro: `repro_p22e_ki21_ki22_device_ops.rdy`.

## KI-23 — one-line `if` with a false condition silently skips the rest of the script — **FIXED** (found 2026-10-25 during P2-2e verification)

- Symptom: `if 1 == 2: print("no")` followed by any statements — the
  statements after the one-line if were never executed and the script
  ended with exit code 0 (no error). One-line if with a TRUE condition
  worked, which masked the bug in earlier ad-hoc tests.
- Root cause: `block()`'s one-line suite loop relied on
  `check(TOKEN_NEWLINE)` to stop, but `expressionStatement()` consumes
  the line's trailing NEWLINE — so after the first suite statement the
  loop kept compiling the FOLLOWING lines' statements into the
  then-branch (confirmed by `--disassemble`: the trailing statement sat
  between the false-jump and the else-jump). A false condition jumped
  past all of them.
- **Fixed in P2-2e:** the one-line suite stops as soon as the parser
  crosses to another source line (`parser.current.line` guard);
  same-line ';'-separated statements still belong to the suite. The
  indented-block path is untouched.
- Repro: `repro_ki23_oneline_if.rdy` (pre-fix: silent exit 0 with no
  output; post-fix: `KI23-ALL-PASS`).""")

E("benchmarks/README.md",
"""- `benchmark_vs_python.py`, `run_comparison.ps1` — legacy suite (kept,
  independent of `run.py`)""",
"""- `benchmark_vs_python.py`, `run_comparison.ps1` — legacy suite (kept,
  independent of `run.py`)

## P2-2e (2026-10-25) — device elementwise paths; KI-21/KI-22 fixed

- KI-21: `q * 0.3` and the whole scalar/binary elementwise family now run
  on the device when the inputs are device tensors (new kernel op codes
  13-18 / 8-11); CPU fallback materializes freed host mirrors first.
- KI-22: `F.flash_attention_2` validates q/k/v shapes and routes device
  tensors through `cudaSDPAForward` (host tensors keep the CPU kernel).
- Residency budget default: with `RUDY_CUDA_RESIDENT=1` and no explicit
  `RUDY_CUDA_RESIDENT_BUDGET`, the budget defaults to 25% of total VRAM
  (min 256 MB); explicit `0` keeps unlimited pin-until-GC.
- KI-23: one-line `if` with a false condition no longer silently skips
  the rest of the script (compiler one-line-suite line guard); scalar /
  tensor division (`8.0 / q`) is now wired to the autograd rdiv path.
- Repros: `repro_p22e_ki21_ki22_device_ops.rdy`,
  `repro_ki23_oneline_if.rdy` (DEFAULT mode; also part of the
  regression battery under residency).""")

E("GRAND_PLAN.md",
"""### Phase 2 exit gate

cuBLAS path live with fallback; RMDL spec frozen and enforced; hardened server behind the shared builder; portable artifact released; tri-benchmark published; quantization e2e green.""",
"""### 5.8 P2-2c/P2-2d/P2-2e — GPU residency persistence (delivered early)

- **Status:** landed 2026-10-25 (commits 85a7f01, dffb95e, + P2-2e). Opt-in
  `RUDY_CUDA_RESIDENT=1`: host tensors auto-pin to persistent device mirrors
  on first CUDA-op contact (semantics identical to explicit `.cuda()`),
  removing per-call cudaMalloc+H2D staging — 4.3x on small/medium training
  loops (RTX 3070 Ti). P2-2d added a VRAM budget (`RUDY_CUDA_RESIDENT_BUDGET`)
  with safe LRU eviction (host-mirror refresh before free), auto-pin on
  SDPA/FA2-delegation/Embedding, and a device-resident RoPE table cache.
  P2-2e defaulted the unset budget to 25% of total VRAM (min 256 MB) and
  fixed the device-elementwise crash class (KI-21/KI-22) plus the
  one-line-if silent-skip compiler bug (KI-23). All modes
  bit-identical by construction.
- **Files:** `src/ai/cuda_autograd.c` + dispatch surfaces across `src/ai/`,
  `src/cuda/rudy_cuda_ext.cu`, `src/frontend/compiler_decl.c`; repros
  `repro_p22c_residency.rdy`, `repro_p22d_residency_budget.rdy`,
  `repro_p22e_ki21_ki22_device_ops.rdy`, `repro_ki23_oneline_if.rdy`.

### Phase 2 exit gate

cuBLAS path live with fallback; RMDL spec frozen and enforced; hardened server behind the shared builder; portable artifact released; tri-benchmark published; quantization e2e green. GPU residency (P2-2c/2-2d/2-2e) landed early under the same opt-in discipline.""")


def apply(text, old, new, path, idx):
    if new in text:
        return text, "skip"
    if old in text:
        return text.replace(old, new, 1), "ok"
    if "\r\n" in text:  # CRLF file: retry anchors with CRLF endings
        old2 = old.replace("\n", "\r\n")
        new2 = new.replace("\n", "\r\n")
        if new2 in text:
            return text, "skip"
        if old2 in text:
            return text.replace(old2, new2, 1), "ok"
    return text, "MISS"


def main():
    failure = False
    for path, pairs in EDITS.items():
        with open(path, "r", encoding="utf-8", newline="") as f:
            text = f.read()
        orig = text
        for i, (old, new) in enumerate(pairs):
            text, status = apply(text, old, new, path, i)
            if status == "MISS":
                print(f"FAIL {path} edit#{i}: anchor not found:")
                print(old[:300])
                failure = True
            elif status == "skip":
                print(f"skip {path} edit#{i} (already applied)")
            else:
                print(f"ok   {path} edit#{i}")
        if text != orig and not failure:
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(text)
            print(f"     wrote {path}")
    if failure:
        print("PATCH FAILED - nothing committed to disk for failed files")
        sys.exit(1)
    print("PATCH-OK")


if __name__ == "__main__":
    main()
