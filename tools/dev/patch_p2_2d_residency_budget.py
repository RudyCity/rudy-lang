#!/usr/bin/env python3
"""P2-2d: residency budget + LRU eviction + attention-wrapper auto-pin.

Idempotent (per-file marker: "P2-2d"). Run from anywhere:
    python tools/dev/patch_p2_2d_residency_budget.py

Edits
  1. src/ai/cuda_autograd.c
     - residency registry (4096 slots) + budget (RUDY_CUDA_RESIDENT_BUDGET, MB)
       + LRU eviction (sync -> D2H refresh -> detach -> free)
     - hooks: cudaTensorEnsureGpuBuffer (touch/insert/enforce-budget),
       cudaAutogradFree (unregister by device pointer)
     - Pin1 budget guard (single tensor larger than budget stays staged)
     - Pin4(q,k,v,mask); cudaRoPERawForward; adopt/release external bytes;
       exported cudaAutogradResidencyEnabled()
     - cudaSDPAForward: Pin4 before pointer extraction (covers FA2 delegation)
     - cudaEmbeddingForward: Pin2(w, indices)
  2. include/rudy/ai/cuda_autograd.h - declarations for the above
  3. src/ai/ai_advanced_arch.c - device-resident RoPE cos/sin table cache
     (4 round-robin slots keyed by seq/half/dim/offset/base)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REPORT = []


def rd(rel):
    with open(os.path.join(ROOT, rel), "r", encoding="utf-8") as f:
        return f.read()


def wr(rel, text):
    with open(os.path.join(ROOT, rel), "w", encoding="utf-8", newline="") as f:
        f.write(text)


def count(text, needle):
    return text.count(needle)


def insert_before(text, anchor, block, label, expect=1):
    n = count(text, anchor)
    if n != expect:
        REPORT.append(f"SKIP  {label}: anchor count {n} != {expect}")
        return text
    REPORT.append(f"OK    {label}")
    return text.replace(anchor, block + anchor, 1)


def replace_once(text, old, new, label, expect=1):
    n = count(text, old)
    if n != expect:
        REPORT.append(f"SKIP  {label}: anchor count {n} != {expect}")
        return text
    REPORT.append(f"OK    {label}")
    return text.replace(old, new, 1)


# --------------------------------------------------------------------------
# 1. src/ai/cuda_autograd.c
# --------------------------------------------------------------------------
P = "src/ai/cuda_autograd.c"
t = rd(P)
if "P2-2d" in t:
    REPORT.append(f"SKIP  {P}: already patched")
else:
    # E1: forward decls before cudaAutogradFree
    t = insert_before(
        t,
        "void cudaAutogradFree(void* ptr) {",
        "/* P2-2d residency registry forward decls (definitions live near Pin1). */\n"
        "static int residencyActive(void);\n"
        "static void residencyRemoveDev(const void* dev);\n"
        "static void residencyTouch(ObjTensor* t);\n"
        "static void residencyEnforceBudget(size_t incomingBytes);\n"
        "static void residencyInsert(ObjTensor* t, void* dev, size_t bytes);\n\n",
        "E1 fwd-decls before cudaAutogradFree",
    )

    # E2: unregister inside cudaAutogradFree
    t = replace_once(
        t,
        "void cudaAutogradFree(void* ptr) {\n"
        "    if (ptr == NULL) return;\n"
        "    if (g_cudaDeviceFree != NULL) {",
        "void cudaAutogradFree(void* ptr) {\n"
        "    if (ptr == NULL) return;\n"
        "    if (residencyActive()) residencyRemoveDev(ptr); /* P2-2d */\n"
        "    if (g_cudaDeviceFree != NULL) {",
        "E2 cudaAutogradFree unregister hook",
    )

    # E3a: touch on the hot already-resident path
    t = replace_once(
        t,
        "    if (t->gpuPointer != NULL && t->onGpu) return true;",
        "    if (t->gpuPointer != NULL && t->onGpu) { residencyTouch(t); return true; } /* P2-2d */",
        "E3a ensure: residencyTouch",
    )
    # E3b: enforce budget before alloc
    t = replace_once(
        t,
        "    t->gpuPointer = cudaAutogradAlloc(bytes);",
        "    residencyEnforceBudget(bytes); /* P2-2d */\n"
        "    t->gpuPointer = cudaAutogradAlloc(bytes);",
        "E3b ensure: enforceBudget",
    )
    # E3c: register after successful pin
    t = replace_once(
        t,
        "        t->intParam3 = 1;\n        return true;",
        "        t->intParam3 = 1;\n"
        "        residencyInsert(t, t->gpuPointer, bytes); /* P2-2d */\n"
        "        return true;",
        "E3c ensure: residencyInsert",
    )

    # E4: registry + budget + LRU + Pin4 + external accounting, before Pin1
    E4 = r"""/* ---- P2-2d residency registry: budget + LRU eviction ------------------------------
 * RUDY_CUDA_RESIDENT_BUDGET (MB, requires RUDY_CUDA_RESIDENT=1) caps the total
 * bytes of tracked device mirrors. When a new pin would exceed the budget the
 * least-recently-used mirror is evicted: device sync, host-mirror refresh
 * (D2H), flag detach, then free. An evicted tensor simply falls back to
 * per-call staging until its next CUDA op re-pins it. Budget 0/unset keeps
 * P2-2c behavior (pin until GC frees the tensor). */
#define RUDY_RESIDENT_MAX_SLOTS 4096
typedef struct ResidencyEntry {
    ObjTensor* t;                /* owning tensor (NULL = free slot) */
    void* dev;                  /* device buffer (== t->gpuPointer) */
    size_t bytes;
    unsigned long long lastUse; /* LRU stamp */
} ResidencyEntry;
static ResidencyEntry g_residency[RUDY_RESIDENT_MAX_SLOTS];
static int g_residencyCount = 0;
static unsigned long long g_residencyClock = 0;
static size_t g_residencyBytes = 0;
static size_t g_residencyBudgetBytes = 0;
static int g_residencyBudgetCached = -1;

static size_t residencyBudgetBytes(void) {
    if (g_residencyBudgetCached == -1) {
        const char* s = getenv("RUDY_CUDA_RESIDENT_BUDGET");
        g_residencyBudgetCached = 1;
        if (s != NULL && *s != '\0') {
            long v = atol(s);
            if (v > 0) g_residencyBudgetBytes = (size_t)v * (size_t)(1024 * 1024);
        }
    }
    return g_residencyBudgetBytes;
}

bool cudaAutogradResidencyEnabled(void) {
    return cudaAutogradResidentEnabled();
}

static int residencyActive(void) {
    return g_residencyCount > 0;
}

void cudaAutogradResidencyAdoptExternal(size_t bytes) {
    if (cudaAutogradResidentEnabled()) g_residencyBytes += bytes;
}

void cudaAutogradResidencyReleaseExternal(size_t bytes) {
    if (cudaAutogradResidentEnabled()) {
        g_residencyBytes = (bytes > g_residencyBytes) ? 0 : g_residencyBytes - bytes;
    }
}

static void residencyDebugEvict(const ObjTensor* t, size_t bytes) {
    if (getenv("RUDY_CUDA_RESIDENT_DEBUG") != NULL) {
        fprintf(stderr, "[rudy] residency: evicted %zu bytes (tensor %p)\n",
                bytes, (const void*)t);
    }
}

static void residencyTouch(ObjTensor* t) {
    if (t == NULL || residencyBudgetBytes() == 0) return;
    for (int i = 0; i < RUDY_RESIDENT_MAX_SLOTS; i++) {
        if (g_residency[i].t == t) {
            g_residency[i].lastUse = ++g_residencyClock;
            return;
        }
    }
}

static void residencyRemoveDev(const void* dev) {
    if (dev == NULL) return;
    for (int i = 0; i < RUDY_RESIDENT_MAX_SLOTS; i++) {
        if (g_residency[i].t != NULL && g_residency[i].dev == dev) {
            g_residencyBytes -= g_residency[i].bytes;
            g_residency[i].t = NULL;
            g_residency[i].dev = NULL;
            g_residency[i].bytes = 0;
            g_residency[i].lastUse = 0;
            g_residencyCount--;
            return;
        }
    }
}

static bool residencyEvictOldest(void) {
    int idx = -1;
    unsigned long long best = 0;
    for (int i = 0; i < RUDY_RESIDENT_MAX_SLOTS; i++) {
        if (g_residency[i].t == NULL) continue;
        if (idx == -1 || g_residency[i].lastUse < best) {
            idx = i;
            best = g_residency[i].lastUse;
        }
    }
    if (idx == -1) return false;
    ResidencyEntry* e = &g_residency[idx];
    ObjTensor* t = e->t;
    void* dev = e->dev;
    size_t bytes = e->bytes;
    cudaAutogradSync();          /* queued kernels must finish before free */
    cudaTensorSyncToHost(t);     /* refresh host mirror before detach */
    t->gpuPointer = NULL;
    t->onGpu = false;
    t->intParam3 = 0;
    e->t = NULL;
    e->dev = NULL;
    e->bytes = 0;
    e->lastUse = 0;
    g_residencyCount--;
    g_residencyBytes -= bytes;
    residencyDebugEvict(t, bytes);
    cudaAutogradFree(dev);       /* single free path (already unregistered) */
    return true;
}

static void residencyEnforceBudget(size_t incomingBytes) {
    size_t budget = residencyBudgetBytes();
    if (budget == 0) return;
    while (g_residencyCount > 0 && g_residencyBytes + incomingBytes > budget) {
        if (!residencyEvictOldest()) break;
    }
}

static void residencyInsert(ObjTensor* t, void* dev, size_t bytes) {
    if (!cudaAutogradResidentEnabled() || t == NULL || dev == NULL) return;
    for (int i = 0; i < RUDY_RESIDENT_MAX_SLOTS; i++) {
        if (g_residency[i].t == t) { /* refresh in place (defensive) */
            g_residency[i].dev = dev;
            g_residency[i].bytes = bytes;
            g_residency[i].lastUse = ++g_residencyClock;
            return;
        }
    }
    if (g_residencyCount >= RUDY_RESIDENT_MAX_SLOTS) {
        if (!residencyEvictOldest()) return;
    }
    for (int i = 0; i < RUDY_RESIDENT_MAX_SLOTS; i++) {
        if (g_residency[i].t == NULL) {
            g_residency[i].t = t;
            g_residency[i].dev = dev;
            g_residency[i].bytes = bytes;
            g_residency[i].lastUse = ++g_residencyClock;
            g_residencyCount++;
            g_residencyBytes += bytes;
            return;
        }
    }
}

void cudaAutogradResidentPin4(ObjTensor* a, ObjTensor* b, ObjTensor* c, ObjTensor* d) {
    cudaAutogradResidentPin1(a);
    cudaAutogradResidentPin1(b);
    cudaAutogradResidentPin1(c);
    cudaAutogradResidentPin1(d);
}

"""
    t = insert_before(
        t, "void cudaAutogradResidentPin1(ObjTensor* t) {", E4,
        "E4 registry+budget+LRU+Pin4 block",
    )

    # E5: Pin1 budget guard
    t = replace_once(
        t,
        "    if (!cudaAutogradResidentEnabled() || !cudaAutogradIsAvailable()) return;\n"
        "    cudaTensorEnsureGpuBuffer(t);",
        "    if (!cudaAutogradResidentEnabled() || !cudaAutogradIsAvailable()) return;\n"
        "    if (residencyBudgetBytes() > 0 /* P2-2d */\n"
        "        && (size_t)t->totalElements * sizeof(double) > residencyBudgetBytes()) {\n"
        "        return; /* single tensor larger than budget: keep per-call staging */\n"
        "    }\n"
        "    cudaTensorEnsureGpuBuffer(t);",
        "E5 Pin1 budget guard",
    )

    # E6: SDPA wrapper auto-pin
    t = replace_once(
        t,
        "    cudaTensorEnsureGpuBuffer(out);\n\n"
        "    const double* pQ = (q->onGpu && q->gpuPointer) ? (const double*)q->gpuPointer : q->data;",
        "    cudaAutogradResidentPin4(q, k, v, mask); /* P2-2d: SDPA/FA2 wrapper auto-pin */\n"
        "    cudaTensorEnsureGpuBuffer(out);\n\n"
        "    const double* pQ = (q->onGpu && q->gpuPointer) ? (const double*)q->gpuPointer : q->data;",
        "E6 cudaSDPAForward Pin4",
    )

    # E7: embedding forward auto-pin
    t = replace_once(
        t,
        "    if (V <= 0 || D <= 0 || num_indices <= 0) return false;\n"
        "    cudaTensorEnsureGpuBuffer(out);\n\n"
        "    const double* pW = (w->onGpu && w->gpuPointer) ? (const double*)w->gpuPointer : w->data;",
        "    if (V <= 0 || D <= 0 || num_indices <= 0) return false;\n"
        "    cudaAutogradResidentPin2(w, indices); /* P2-2d: embedding weight auto-pin */\n"
        "    cudaTensorEnsureGpuBuffer(out);\n\n"
        "    const double* pW = (w->onGpu && w->gpuPointer) ? (const double*)w->gpuPointer : w->data;",
        "E7 cudaEmbeddingForward Pin2",
    )

    # E8: raw-device-pointer RoPE forward, before cudaSDPAForward
    E8 = r"""/* P2-2d: RoPE forward whose cos/sin tables live on the device already
 * (device-resident table cache in ai_advanced_arch.c). Mirrors the KI-7
 * contract of cudaRoPEForward for the output tensor. */
bool cudaRoPERawForward(ObjTensor* x, const void* cosDev, const void* sinDev,
                        ObjTensor* out, int batches, int seq_len, int num_heads,
                        int head_dim) {
    if (!cudaAutogradIsAvailable() || g_cudaRoPEFwd == NULL) return false;
    if (x == NULL || out == NULL || cosDev == NULL || sinDev == NULL) return false;
    if (!(x->onGpu && x->gpuPointer)) return false;

    cudaTensorEnsureGpuBuffer(out);
    const double* pX = (const double*)x->gpuPointer;
    const double* pC = (const double*)cosDev;
    const double* pS = (const double*)sinDev;
    double* pY = (out->onGpu && out->gpuPointer) ? (double*)out->gpuPointer : out->data;

    int ok = g_cudaRoPEFwd(pX, pC, pS, pY, batches, seq_len, num_heads, head_dim);
    if (!ok) return false;

    cudaAutogradMirrorBackwardOutput(out, pY);
    out->onGpu = true;
    return true;
}

"""
    t = insert_before(
        t,
        "bool cudaSDPAForward(ObjTensor* q, ObjTensor* k, ObjTensor* v, ObjTensor* mask, ObjTensor* out, double scale, bool is_causal) {",
        E8,
        "E8 cudaRoPERawForward",
    )
    wr(P, t)

# --------------------------------------------------------------------------
# 2. include/rudy/ai/cuda_autograd.h
# --------------------------------------------------------------------------
P = "include/rudy/ai/cuda_autograd.h"
t = rd(P)
if "P2-2d" in t:
    REPORT.append(f"SKIP  {P}: already patched")
else:
    t = replace_once(
        t,
        "void cudaAutogradResidentPin3(ObjTensor* a, ObjTensor* b, ObjTensor* c);",
        "void cudaAutogradResidentPin3(ObjTensor* a, ObjTensor* b, ObjTensor* c);\n"
        "void cudaAutogradResidentPin4(ObjTensor* a, ObjTensor* b, ObjTensor* c, ObjTensor* d);\n"
        "/* P2-2d: RoPE forward from device-resident cos/sin tables (raw device pointers). */\n"
        "bool cudaRoPERawForward(ObjTensor* x, const void* cosDev, const void* sinDev,\n"
        "                        ObjTensor* out, int batches, int seq_len, int num_heads, int head_dim);\n"
        "/* P2-2d: account non-ObjTensor device buffers (RoPE table cache) in the budget. */\n"
        "void cudaAutogradResidencyAdoptExternal(size_t bytes);\n"
        "void cudaAutogradResidencyReleaseExternal(size_t bytes);\n"
        "/* P2-2d: true when RUDY_CUDA_RESIDENT opted in. */\n"
        "bool cudaAutogradResidencyEnabled(void);\n",
        "E9 header declarations",
    )
    wr(P, t)

# --------------------------------------------------------------------------
# 3. src/ai/ai_advanced_arch.c - device-resident RoPE table cache
# --------------------------------------------------------------------------
P = "src/ai/ai_advanced_arch.c"
t = rd(P)
if "P2-2d" in t:
    REPORT.append(f"SKIP  {P}: already patched")
else:
    E10 = r"""/* ---- P2-2d: device-resident RoPE cos/sin table cache ------------------------------
 * torch.apply_rotary_emb rebuilds cos/sin tables on the host every call and
 * stages them H2D per call. With RUDY_CUDA_RESIDENT=1 the tables are built
 * once per (seq, half, dim, offset, base) key and served from device memory;
 * the kernel runs through cudaRoPERawForward. Cache adopts its bytes into the
 * residency budget accounting (it is never LRU-evicted; slots are round-robin). */
#define RUDY_ROPE_TAB_SLOTS 4
typedef struct RudyRopeTab {
    int valid;
    int64_t seq, half, dim, offset;
    double base;
    void* devCos;
    void* devSin;
    size_t bytes;
} RudyRopeTab;
static RudyRopeTab g_ropeTabs[RUDY_ROPE_TAB_SLOTS];
static int g_ropeTabClock = 0;

static RudyRopeTab* ropeTabLookup(int64_t seq, int64_t half, int64_t dim,
                                  int64_t offset, double base) {
    for (int i = 0; i < RUDY_ROPE_TAB_SLOTS; i++) {
        RudyRopeTab* e = &g_ropeTabs[i];
        if (e->valid && e->seq == seq && e->half == half && e->dim == dim
            && e->offset == offset && e->base == base) {
            return e;
        }
    }
    return NULL;
}

static RudyRopeTab* ropeTabBuild(int64_t seq, int64_t half, int64_t dim,
                                 int64_t offset, double base) {
    size_t tabBytes = (size_t)(seq * half) * sizeof(double);
    if (tabBytes == 0) return NULL;
    void* dc = cudaAutogradAlloc(tabBytes);
    void* ds = cudaAutogradAlloc(tabBytes);
    if (dc == NULL || ds == NULL) {
        if (dc != NULL) cudaAutogradFree(dc);
        if (ds != NULL) cudaAutogradFree(ds);
        return NULL;
    }
    double* hc = (double*)malloc(tabBytes);
    double* hs = (double*)malloc(tabBytes);
    if (hc == NULL || hs == NULL) {
        free(hc);
        free(hs);
        cudaAutogradFree(dc);
        cudaAutogradFree(ds);
        return NULL;
    }
    for (int64_t m = 0; m < seq; m++) {
        double pos = (double)(m + offset);
        for (int64_t d = 0; d < half; d++) {
            double theta = pow(base, -((double)(2 * d) / (double)dim));
            double angle = pos * theta;
            hc[m * half + d] = cos(angle);
            hs[m * half + d] = sin(angle);
        }
    }
    bool okc = cudaAutogradMemcpyH2D(dc, hc, tabBytes);
    bool oks = cudaAutogradMemcpyH2D(ds, hs, tabBytes);
    free(hc);
    free(hs);
    if (!okc || !oks) {
        cudaAutogradFree(dc);
        cudaAutogradFree(ds);
        return NULL;
    }
    RudyRopeTab* e = &g_ropeTabs[g_ropeTabClock % RUDY_ROPE_TAB_SLOTS];
    g_ropeTabClock++;
    if (e->valid) {
        cudaAutogradFree(e->devCos);
        cudaAutogradFree(e->devSin);
        cudaAutogradResidencyReleaseExternal(e->bytes);
        e->valid = 0;
    }
    e->valid = 1;
    e->seq = seq;
    e->half = half;
    e->dim = dim;
    e->offset = offset;
    e->base = base;
    e->devCos = dc;
    e->devSin = ds;
    e->bytes = 2 * tabBytes;
    cudaAutogradResidencyAdoptExternal(e->bytes);
    return e;
}

"""
    t = insert_before(
        t, "Value torchApplyRotaryEmbNative(int argCount, Value* args) {", E10,
        "E10 RoPE table cache block",
    )

    E11 = r"""    /* P2-2d: serve rotation tables from the device cache when residency is on. */
    if (x->onGpu && cudaAutogradIsAvailable() && cudaAutogradResidencyEnabled()) {
        int64_t dimE = x->shape[x->ndim - 1];
        if (dimE % 2 != 0) dimE--;
        int64_t halfE = dimE / 2;
        int64_t seqE = x->shape[x->ndim - 2];
        if (seqE > 0 && halfE > 0) {
            RudyRopeTab* e = ropeTabLookup(seqE, halfE, dimE, offset, base);
            if (e == NULL) e = ropeTabBuild(seqE, halfE, dimE, offset, base);
            if (e != NULL) {
                int batchesE = (int)(x->totalElements / (seqE * dimE));
                ObjTensor* ropeOut = newTensor(x->ndim, x->shape);
                if (ropeOut != NULL
                    && cudaRoPERawForward(x, e->devCos, e->devSin, ropeOut,
                                          batchesE, (int)seqE, 1, (int)dimE)) {
                    return OBJ_VAL(ropeOut);
                }
            }
        }
    }
"""
    t = insert_before(
        t,
        "    if (x->onGpu && cudaAutogradIsAvailable()) {",
        E11,
        "E11 RoPE runtime hook (expect 1 site)",
    )
    wr(P, t)

print("== patch_p2_2d_residency_budget ==")
for line in REPORT:
    print(line)
skipped = sum(1 for r in REPORT if r.startswith("SKIP") and "already patched" not in r)
already = sum(1 for r in REPORT if "already patched" in r)
if skipped:
    sys.exit(1)
print(f"done ({already} file(s) already patched)" if already else "done")
