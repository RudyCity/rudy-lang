#!/usr/bin/env python3
"""P2-2c: GPU residency auto-pin (opt-in RUDY_CUDA_RESIDENT).

Adds opt-in persistent device mirrors so repeated CUDA ops on host tensors
stop paying per-call cudaMalloc+H2D+free. Semantics: a pinned tensor behaves
exactly like an explicitly .cuda()'d tensor (existing tested machinery:
device-authoritative mirror, KI-1b mirror-back for kernel-written outputs,
GC destructor frees via intParam3==1). The KI-1 host-mirror contract for
kernel OUTPUTS is untouched. Opt-in via env; default off = zero change.

Idempotent: every insertion carries the marker "P2-2c residency pin".
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MARK = "P2-2c residency pin"


def load_text(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def save_text(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def replace_count(text, old, new, expect, path):
    """Replace all `old` occurrences; verify count == expect."""
    n = text.count(old)
    if n != expect:
        print(f"  SKIP {path}: anchor found {n}x (expected {expect}): {old[:72]!r}")
        return text, False
    return text.replace(old, new), True


def insert_once_if_absent(text, anchor, insert, path):
    """Insert `insert` before `anchor` unless MARK already present nearby."""
    if MARK in text.split(anchor[:120])[0][-400:] if anchor[:120] in text else False:
        return text, False
    n = text.count(anchor)
    if n != 1:
        print(f"  SKIP {path}: anchor {n}x (expected 1): {anchor[:72]!r}")
        return text, False
    return text.replace(anchor, insert + anchor), True


def main() -> int:
    ok_all = True

    # ------------------------------------------------------------------
    # 1) cuda_autograd.c: residency helpers before cudaAutogradMemset
    # ------------------------------------------------------------------
    p = os.path.join(ROOT, "src", "ai", "cuda_autograd.c")
    t = load_text(p)
    if MARK + " helpers" in t:
        print("= cuda_autograd.c: helpers already present")
    else:
        helpers = """/* ---- MARK helpers -------------------------------------------------
 * Opt-in persistent device mirrors ("residency"). RUDY_CUDA_RESIDENT
 * pins a host tensor to a device buffer on first CUDA-op contact; the
 * tensor then behaves exactly like an explicitly .cuda()'d tensor:
 * device-authoritative mirror, KI-1b mirror-back for kernel outputs,
 * destructor frees via cudaAutogradFree (intParam3==1). Repeated ops on
 * the same tensor stop paying per-call cudaMalloc+H2D+free staging.
 * Default (env unset) is a strict no-op. */
static bool cudaAutogradResidentEnabled(void) {
    static int cached = -1;
    if (cached == -1) cached = (getenv("RUDY_CUDA_RESIDENT") != NULL) ? 1 : 0;
    return cached == 1;
}

static void cudaAutogradResidentPin1(ObjTensor* t) {
    if (t == NULL || t->onGpu || t->data == NULL || t->totalElements <= 0) return;
    if (t->gpuPointer != NULL) return; /* RMDL quant buffers: never touch */
    if (!cudaAutogradResidentEnabled() || !cudaAutogradIsAvailable()) return;
    cudaTensorEnsureGpuBuffer(t);
}

void cudaAutogradResidentPin2(ObjTensor* a, ObjTensor* b) {
    cudaAutogradResidentPin1(a);
    cudaAutogradResidentPin1(b);
}

void cudaAutogradResidentPin3(ObjTensor* a, ObjTensor* b, ObjTensor* c) {
    cudaAutogradResidentPin1(a);
    cudaAutogradResidentPin1(b);
    cudaAutogradResidentPin1(c);
}
/* ---- end MARK helpers ---------------------------------------------*/

bool cudaAutogradMemset(void* dptr, int value, size_t bytes) {"""
        t, ok = insert_once_if_absent(
            t, "bool cudaAutogradMemset(void* dptr, int value, size_t bytes) {",
            helpers.replace("MARK", MARK), "cuda_autograd.c")
        ok_all &= ok
        # getenv needs stdlib.h
        if "#include <stdlib.h>" not in t:
            t = t.replace('#include <stdio.h>', '#include <stdio.h>\n#include <stdlib.h>', 1)
            print("  + added #include <stdlib.h> to cuda_autograd.c")
        save_text(p, t)
        print("+ cuda_autograd.c: helpers inserted")

    # ------------------------------------------------------------------
    # 2) header declarations
    # ------------------------------------------------------------------
    p = os.path.join(ROOT, "include", "rudy", "ai", "cuda_autograd.h")
    t = load_text(p)
    if MARK in t:
        print("= cuda_autograd.h: declarations already present")
    else:
        decls = """
/* MARK: opt-in residency auto-pin (RUDY_CUDA_RESIDENT).
 * No-op unless the env var is set; pins host tensors to persistent
 * device mirrors so repeated CUDA ops skip per-call staging. */
void cudaAutogradResidentPin2(ObjTensor* a, ObjTensor* b);
void cudaAutogradResidentPin3(ObjTensor* a, ObjTensor* b, ObjTensor* c);
"""
        t = t.rstrip("\n") + "\n" + decls.replace("MARK", MARK)
        save_text(p, t)
        print("+ cuda_autograd.h: declarations appended")

    # ------------------------------------------------------------------
    # 3) dispatch/forward gate sites
    # ------------------------------------------------------------------
    sites = [
        # (file, anchor, pin-call, expected occurrences)
        ("src", "ai", "autograd_ops.c",
         "    if (cudaAutogradIsAvailable() && (a->onGpu || b->onGpu || ((int64_t)M * K * N >= 131072))) {",
         "    cudaAutogradResidentPin2(a, b); /* MARK */\n", 1),
        ("src", "core", "object_tensor.c",
         "    if (cudaAutogradIsAvailable() && (a->onGpu || b->onGpu || ((int64_t)M * K * N >= 131072))) {",
         "    cudaAutogradResidentPin2(a, b); /* MARK */\n", 1),
        ("src", "ai", "nn.c",
         "                    if ((p->onGpu || (p->grad && p->grad->onGpu)) && cudaAutogradIsAvailable()) {",
         "                    cudaAutogradResidentPin2(p, v); /* MARK */\n", 1),
        ("src", "ai", "nn.c",
         "                        if (p->onGpu && cudaAutogradIsAvailable()) {",
         "                        cudaAutogradResidentPin3(p, m, v); /* MARK */\n", 1),
        ("src", "ai", "nn.c",
         "        if ((x->onGpu || w->onGpu || (hasBias && b != NULL && b->onGpu)) && cudaAutogradIsAvailable() &&",
         "        cudaAutogradResidentPin3(x, w, b); /* MARK */\n", 1),
        ("src", "ai", "torch_ops.c",
         "    if (in->onGpu && cudaAutogradIsAvailable()) {",
         "    cudaAutogradResidentPin1(in); /* MARK */\n", None),  # count discovered below
        ("src", "ai", "torch_ops.c",
         "        if (a->totalElements == b->totalElements && (a->onGpu || b->onGpu) && cudaAutogradIsAvailable()) {",
         "        cudaAutogradResidentPin2(a, b); /* MARK */\n", None),
        ("src", "ai", "torch_tensor_ops.c",
         "        if (a->totalElements == b->totalElements && (a->onGpu || b->onGpu) && cudaAutogradIsAvailable()) {",
         "        cudaAutogradResidentPin2(a, b); /* MARK */\n", 1),
        ("src", "ai", "autograd_engine.c",
         "                    if ((node->onGpu || A->onGpu || B->onGpu) && cudaAutogradIsAvailable()) {",
         "                    cudaAutogradResidentPin3(node, A, B); /* MARK */\n", 1),
        ("src", "ai", "autograd_engine.c",
         "                    if ((node->onGpu || node->prev1->onGpu) && cudaAutogradIsAvailable()) {",
         "                    cudaAutogradResidentPin2(node->prev1, node); /* MARK */\n", None),
        ("src", "ai", "autograd_engine.c",
         "                    if ((node->onGpu || pred->onGpu || (target && target->onGpu)) &&",
         "                    cudaAutogradResidentPin2(node, pred); /* MARK */\n", 1),
        ("src", "ai", "autograd_engine.c",
         "                    if ((node->onGpu || W->onGpu) && cudaAutogradIsAvailable()) {",
         "                    cudaAutogradResidentPin2(node, W); /* MARK */\n", 1),
        ("src", "ai", "autograd_engine.c",
         "                if ((node->onGpu || (X && X->onGpu) || (gamma && gamma->onGpu)) && cudaAutogradIsAvailable()) {",
         "                cudaAutogradResidentPin3(node, X, gamma); /* MARK */\n", 1),
        ("src", "ai", "autograd_engine.c",
         "                if (X && (node->onGpu || X->onGpu || (gamma && gamma->onGpu)) && cudaAutogradIsAvailable()) {",
         "                cudaAutogradResidentPin3(node, X, gamma); /* MARK */\n", 1),
    ]

    cache = {}
    for base, sub, fname, anchor, pin, expect in sites:
        path = os.path.join(ROOT, base, sub, fname)
        key = path
        if key not in cache:
            cache[key] = [load_text(path), True]
        text, file_ok = cache[key]
        if pin.replace(" /* MARK */", "") + anchor in text:
            print(f"= {base}/{sub}/{fname}: pin already present for anchor")
            continue
        new_text, ok = replace_count(text, anchor, pin.replace("MARK", MARK) + anchor,
                                     expect if expect is not None else text.count(anchor),
                                     f"{sub}/{fname}")
        if ok and expect is None:
            print(f"  + {sub}/{fname}: pinned {text.count(anchor)} site(s) of {anchor[:58]!r}")
        ok_all &= ok
        cache[key] = [new_text, file_ok and ok]

    for (path, (text, _)) in cache.items():
        if MARK in text:
            save_text(path, text)
            print(f"* saved {os.path.relpath(path, ROOT)}")

    # ------------------------------------------------------------------
    # 4) verification summary
    # ------------------------------------------------------------------
    total = 0
    for rel in ("src/ai/cuda_autograd.c", "include/rudy/ai/cuda_autograd.h",
                "src/ai/autograd_ops.c", "src/core/object_tensor.c", "src/ai/nn.c",
                "src/ai/torch_ops.c", "src/ai/torch_tensor_ops.c", "src/ai/autograd_engine.c"):
        c = load_text(os.path.join(ROOT, rel)).count(MARK)
        total += c
        print(f"  verify {rel}: {c} marker(s)")
    print(f"P2-2c patch: {'OK' if ok_all and total > 0 else 'CHECK NEEDED'} (markers total={total})")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
