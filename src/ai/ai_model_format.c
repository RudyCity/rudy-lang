#ifndef _WIN32
#include <strings.h>
#define _stricmp(a, b) strcasecmp((a), (b))
#endif
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_rmdl_mmap.h"
#include "rudy/ai/ai_rmdl_block_quant.h"
#include "rudy/ai/ai_quant_pack.h"
#include "rudy/ai/ai_quant_stream.h"
#include "rudy/ai/ai_rmdl_gemv.h"
#include "rudy/ai/ai_rmdl_engine.h"
#include "rudy/ai/ai_generation.h"
#include "rudy/ai/ai_training.h"
#include "rudy/ai/autograd.h"
#include "rudy/core/memory.h"
#include "rudy/core/safe_arith.h"
#include "rudy/core/tempfile.h"
#include "rudy/ai/nn.h"
#include "rudy/runtime/vm.h"
#include "rudy/ai/onnx_import.h"
#include "rudy/ai/ai_mlx_converter.h"
#include "rudy/ai/ai_gguf_converter.h"
#include "rudy/ai/ai_rmdl_to_gguf.h"
#include "rudy/ai/ai_rmdl_to_safetensors.h"
#include "rudy/ai/ai_rmdl_to_mlx.h"

/* 64-bit stream positioning for the header-plausibility check (same pattern
 * the native AI loaders use). */
#ifdef _WIN32
#define RUDY_FTELL64 _ftelli64
#define RUDY_FSEEK64 _fseeki64
#else
#define RUDY_FTELL64 ftello
#define RUDY_FSEEK64 fseeko
#endif
#include "rudy/ai/llama_engine.h"

extern Value safetensorsLoadNative(int argCount, Value* args);

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if ((defined(__AVX2__) || defined(__AVX__)) || (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))))
#include <immintrin.h>
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

/* VAL-02: a tensor descriptor carries both a shape and a declared element
 * count, and the two loaders size buffers from one while reading from the
 * other. If they disagree - or the rank does not fit the 8-slot shape array -
 * a forged header becomes an out-of-bounds write (the FP64 stream path reads
 * `totalElements` doubles into a shape-sized tensor) or an out-of-bounds read
 * (dequantization walks `totalElements` from a short payload). Both loaders
 * and the CLI inspector must agree with this rule. */
static bool rmdlTensorShapeConsistent(uint32_t ndim, const uint64_t shape[8],
                                      uint64_t totalElements) {
    if (ndim > 8) return false;
    if (ndim == 0) return totalElements == 1;
    uint64_t product = 1;
    for (uint32_t d = 0; d < ndim; d++) {
        if (shape[d] == 0) return false;
        if (!rudy_ck_mul_u64(product, shape[d], &product)) return false;
    }
    /* The object model stores the count in int64_t and materializes it as
     * doubles, so a product beyond either range is not representable and would
     * wrap the size arithmetic downstream. */
    if (product > (uint64_t)INT64_MAX) return false;
    if (product > (uint64_t)(SIZE_MAX / sizeof(double))) return false;
    return product == totalElements;
}

/* True when `totalElements` can be backed by `remaining` payload bytes. No RMDL
 * encoding packs more than 64 elements per byte (BIT0125, 8 weights per bit),
 * so a larger count cannot be present in the file. Division keeps the test free
 * of the wrap the untrusted count is otherwise able to cause. */
static bool rmdlTensorCountFits(uint64_t totalElements, uint64_t remaining) {
    return totalElements / 64u + ((totalElements % 64u) != 0) <= remaining;
}

static int getHardwareThreadCount(void) {
#ifdef _WIN32
    SYSTEM_INFO sysinfo;
    GetSystemInfo(&sysinfo);
    int n = (int)sysinfo.dwNumberOfProcessors;
    return n > 0 ? n : 4;
#elif defined(_SC_NPROCESSORS_ONLN)
    int n = (int)sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? n : 4;
#else
    return 4;
#endif
}

#define keyStr copyCString

/* KI-27 (Task 30): dictSet into a rooted dict still receives its key (and
 * often value) as fresh, unrooted C locals - the growth or write-barrier
 * path inside dictSet can trigger a GC that sweeps them before the store
 * lands (proven by the model-export suite: heap-use-after-free in
 * gcWriteBarrierSlow via parseModelMetadata's metadata loop, identical on
 * the pre-fix control build - this class bites in NORMAL builds too).
 * Root both arguments around the call. The push/pop pair brackets dictSet
 * exactly, so every caller's stack discipline is unchanged. */
static void dictSetRooted(ObjDict* dict, Value key, Value value) {
    push(key);
    push(value);
    dictSet(dict, key, value);
    pop();
    pop();
}

/* KI-27 (Task 30 v6): variant of dictSetRooted for sites whose VALUE is
 * also freshly built inside the call. C evaluates both argument
 * expressions before the callee runs, so dictSetRooted's own pushes come
 * too late: the second keyStr() (string interning inside copyString ->
 * tableSet(&vm.strings) -> adjustCapacity) can GC and sweep the first,
 * not-yet-pushed key (heap-use-after-free in gcWriteBarrierSlow; freed
 * from allocateStringSSO <- copyString <- copyCString - proven at
 * parseModelMetadata after v5). Create and root the key FIRST, then build
 * and root the value, then store. */
#define DICT_SET_SS(dict, kexpr, vval) do { \
    ObjString* _dk = (kexpr); \
    push(OBJ_VAL(_dk)); \
    Value _dv = (vval); \
    push(_dv); \
    dictSet((dict), OBJ_VAL(_dk), _dv); \
    pop(); \
    pop(); \
} while (0)

/* The .rmdl layout is packed, so scalar fields inside an mmap file can sit at
 * any byte offset. Dereferencing cast pointers is undefined behavior on
 * strict-alignment targets and trips UBSan even on x86; read via memcpy. */
static uint32_t rmdlReadU32(const uint8_t* p) { uint32_t v; memcpy(&v, p, sizeof(v)); return v; }
static uint64_t rmdlReadU64(const uint8_t* p) { uint64_t v; memcpy(&v, p, sizeof(v)); return v; }
static float rmdlReadF32(const uint8_t* p) { float v; memcpy(&v, p, sizeof(v)); return v; }

static uint32_t calcChecksum(const void* data, size_t len) {
    const uint8_t* bytes = (const uint8_t*)data;
    uint32_t a = 1, b = 0;
    for (size_t i = 0; i < len; i++) {
        a = (a + bytes[i]) % 65521;
        b = (b + a) % 65521;
    }
    return (b << 16) | a;
}

// ============================================================================
// 1. Model Serialization (.rmdl Binary Container)
// ============================================================================

typedef struct {
    char name[128];
    uint32_t ndim;
    uint64_t shape[8];
    uint64_t totalElements;
    uint64_t offset;
    ObjTensor* tensor;
} SerializedTensor;

typedef struct {
    char typeName[64];
    int32_t inFeatures;
    int32_t outFeatures;
    uint8_t hasBias;
    double eps;
    double momentum;
    double dropoutP;
    int32_t weightTensorIdx;
    int32_t biasTensorIdx;
    int32_t meanTensorIdx;
    int32_t varTensorIdx;
} SerializedLayer;

/* A serialized header claim sizes the first allocations, so bound the counts
 * before calloc()/malloc(). A layer record costs sizeof(SerializedLayer) and a
 * tensor record at least 88 bytes (4-byte name length + name + 4-byte ndim +
 * 8x8 shape + totalElements + offset), so neither can exceed what the file can
 * physically hold. The hard caps keep a forged header from turning into a
 * multi-gigabyte allocation (fuzz reproducer asked calloc() for 338 GB). */
#define RMDL_FORMAT_MAX_LAYERS 65536u
#define RMDL_FORMAT_MAX_TENSORS 1000000u
#define RMDL_FORMAT_MAX_METADATA_BYTES (64u * 1024u * 1024u)
static bool rmdlHeaderCountsPlausible(const RmdlHeader* header, int64_t fileSize) {
    if (header->layerCount > RMDL_FORMAT_MAX_LAYERS) return false;
    if (header->tensorCount > RMDL_FORMAT_MAX_TENSORS) return false;
    if (header->metadataLen > RMDL_FORMAT_MAX_METADATA_BYTES) return false;
    if (fileSize < 0) return true;   /* not seekable: the caps above are the bound */
    int64_t remaining = fileSize - (int64_t)sizeof(RmdlHeader);
    if (remaining < 0) return false;
    if ((int64_t)header->metadataLen > remaining) return false;
    remaining -= (int64_t)header->metadataLen;
    if ((int64_t)header->layerCount * (int64_t)sizeof(SerializedLayer) > remaining) return false;
    if ((int64_t)header->tensorCount * 88 > remaining) return false;
    return true;
}

static uint32_t parsePrecisionFlag(const char* ps) {
    if (ps == NULL) return RMDL_FLAG_FP64;
    return rmdlStringToFlag(ps);
}

/* The metadata stream is a flat ";key=value" list and parseModelMetadata
 * splits it on ';', so a ';' inside a record's key or value would start a new
 * record (source_path carries a user path). Replace it with a space in the
 * record just appended, keeping the leading separator; this is lossy by design
 * because functional names never contain ';', and records without ';' or
 * CR/LF stay byte-identical. */
static void sanitizeMetaRecord(char* buf, size_t cap, int recStart, int recEnd) {
    size_t begin = (recStart >= 0) ? (size_t)recStart + 1 : 0; /* skip the separator */
    size_t end = (recEnd >= 0) ? (size_t)recEnd : 0;
    if (end > cap) end = cap;
    if (begin > cap) begin = cap; /* a caller's oversized range must not walk past cap */
    if (begin >= end) return;
    for (size_t i = begin; i < end; i++) {
        if (buf[i] == ';') buf[i] = ' ';
    }
}

bool rmdlExportModel(ObjDict* model, const char* filepath, ObjDict* extraMeta) {
    return rmdlExportModelEx(model, filepath, extraMeta, 0);
}

bool rmdlExportModelEx(ObjDict* model, const char* filepath, ObjDict* extraMeta, uint32_t flags) {
    if (model == NULL || filepath == NULL) return false;

    // Resolve quantization/precision flags from extraMeta if not explicitly specified
    if (flags == 0 && extraMeta != NULL) {
        Value qVal;
        if (dictGetByCString(extraMeta, "quantize", &qVal) ||
            dictGetByCString(extraMeta, "precision", &qVal) ||
            dictGetByCString(extraMeta, "format", &qVal)) {
            if (IS_STRING(qVal)) {
                flags = parsePrecisionFlag(AS_CSTRING(qVal));
            }
        }
    }
    if (flags == 0) {
        flags = RMDL_FLAG_FP64;
    }

    // Collect layers from Sequential or single layer
    ObjList* layersList = NULL;
    Value layersVal;
    if (dictGetByCString(model, "layers", &layersVal) && IS_LIST(layersVal)) {
        layersList = AS_LIST(layersVal);
    }

    int layerCount = layersList ? layersList->items.count : 1;
    SerializedLayer* sLayers = (SerializedLayer*)calloc((size_t)layerCount, sizeof(SerializedLayer));
    if (sLayers == NULL) return false;

    SerializedTensor sTensors[2048];
    int tensorCount = 0;
    uint64_t currentOffset = 0;

    /* Task 53: collect the canonical state_dict FIRST so real tensor names
     * win. The per-layer slot scan below can see the same ObjTensor many
     * times (GGUF-origin layer tables bind several slots - and, before the
     * index fix, several LAYERS - to one tensor), and the first layer to
     * touch a tensor used to re-baptise it "layer_N_weight", hiding names
     * the serve engine and state_dict consumers look up. */
    {
        Value sdPreVal;
        if (dictGetByCString(model, "state_dict", &sdPreVal) && IS_DICT(sdPreVal)) {
            ObjDict* sdPre = AS_DICT(sdPreVal);
            for (int e = 0; e < sdPre->capacity && tensorCount < 2048; e++) {
                if (!sdPre->entries[e].isOccupied || !IS_STRING(sdPre->entries[e].key)) continue;
                if (!IS_TENSOR(sdPre->entries[e].value)) continue;
                ObjTensor* t = AS_TENSOR(sdPre->entries[e].value);
                bool alreadyCollected = false;
                for (int q = 0; q < tensorCount; q++) {
                    if (sTensors[q].tensor == t) { alreadyCollected = true; break; }
                }
                if (alreadyCollected) continue;
                const char* kstr = AS_CSTRING(sdPre->entries[e].key);
                snprintf(sTensors[tensorCount].name, sizeof(sTensors[tensorCount].name), "%s", kstr);
                sTensors[tensorCount].ndim = (uint32_t)t->ndim;
                for (int d = 0; d < t->ndim && d < 8; d++) {
                    sTensors[tensorCount].shape[d] = (uint64_t)t->shape[d];
                }
                sTensors[tensorCount].totalElements = (uint64_t)t->totalElements;
                sTensors[tensorCount].offset = currentOffset;
                sTensors[tensorCount].tensor = t;
                currentOffset += (uint64_t)t->totalElements;
                tensorCount++;
            }
        }
    }

    for (int i = 0; i < layerCount; i++) {
        ObjDict* lDict = NULL;
        if (layersList) {
            if (IS_DICT(layersList->items.values[i])) {
                lDict = AS_DICT(layersList->items.values[i]);
            }
        } else {
            lDict = model;
        }

        sLayers[i].weightTensorIdx = -1;
        sLayers[i].biasTensorIdx = -1;
        sLayers[i].meanTensorIdx = -1;
        sLayers[i].varTensorIdx = -1;
        sLayers[i].eps = 1e-5;
        sLayers[i].momentum = 0.1;

        if (lDict == NULL) continue;

        Value tVal;
        if (dictGetByCString(lDict, "type", &tVal) && IS_STRING(tVal)) {
            strncpy(sLayers[i].typeName, AS_CSTRING(tVal), sizeof(sLayers[i].typeName) - 1);
        } else {
            strcpy(sLayers[i].typeName, "Unknown");
        }

        Value inF, outF, epsV, momV, dropV, dimV, latV, ntV;
        if (dictGetByCString(lDict, "in_features", &inF) && IS_NUMBER(inF)) sLayers[i].inFeatures = (int32_t)AS_NUMBER(inF);
        else if (dictGetByCString(lDict, "dim", &dimV) && IS_NUMBER(dimV)) sLayers[i].inFeatures = sLayers[i].outFeatures = (int32_t)AS_NUMBER(dimV);
        else if (dictGetByCString(lDict, "latent_dim", &latV) && IS_NUMBER(latV)) sLayers[i].inFeatures = (int32_t)AS_NUMBER(latV);
        if (dictGetByCString(lDict, "out_features", &outF) && IS_NUMBER(outF)) sLayers[i].outFeatures = (int32_t)AS_NUMBER(outF);
        else if (dictGetByCString(lDict, "num_tools", &ntV) && IS_NUMBER(ntV)) sLayers[i].outFeatures = (int32_t)AS_NUMBER(ntV);
        if (dictGetByCString(lDict, "eps", &epsV) && IS_NUMBER(epsV)) sLayers[i].eps = AS_NUMBER(epsV);
        if (dictGetByCString(lDict, "momentum", &momV) && IS_NUMBER(momV)) sLayers[i].momentum = AS_NUMBER(momV);
        if (dictGetByCString(lDict, "p", &dropV) && IS_NUMBER(dropV)) sLayers[i].dropoutP = AS_NUMBER(dropV);

        // Check bound tensors across standard and frontier layer architectures
        static const char* kSlot0[] = {"weight", "w_gate", "w_real", "w_word", "w_q", "w_router", "enc_w", "q_proj", NULL};
        static const char* kSlot1[] = {"bias", "w_imag", "w_ngram", "w_k", "proj_w", "kv_a_proj", NULL};
        static const char* kSlot2[] = {"running_mean", "w_v", "pred_w", "kv_b_proj", NULL};
        static const char* kSlot3[] = {"running_var", "w_out", "w_beta", "out_proj", NULL};
        const char** allSlots[] = {kSlot0, kSlot1, kSlot2, kSlot3};

        int* tensorIndices[] = {
            &sLayers[i].weightTensorIdx,
            &sLayers[i].biasTensorIdx,
            &sLayers[i].meanTensorIdx,
            &sLayers[i].varTensorIdx
        };

        for (int k = 0; k < 4; k++) {
            for (int s = 0; allSlots[k][s] != NULL; s++) {
                Value tensorVal;
                if (dictGetByCString(lDict, allSlots[k][s], &tensorVal) && IS_TENSOR(tensorVal)) {
                    ObjTensor* t = AS_TENSOR(tensorVal);
                    /* Task 53: dedup against every tensor already collected.
                     * Loaded models alias one ObjTensor across layer slots
                     * (unset converter slots all pointed at tensor 0); the
                     * old unconditional add re-exported it once per slot per
                     * layer and inflated compress-model output up to 18x
                     * (394 tensors / 11.4G elements from a 630M model).
                     * Rebind this slot to the existing entry instead. */
                    int existingIdx = -1;
                    for (int q = 0; q < tensorCount; q++) {
                        if (sTensors[q].tensor == t) { existingIdx = q; break; }
                    }
                    if (existingIdx >= 0) {
                        *tensorIndices[k] = existingIdx;
                        if (k == 1) sLayers[i].hasBias = 1;
                        break;
                    }
                    if (tensorCount < 2048) {
                        snprintf(sTensors[tensorCount].name, sizeof(sTensors[tensorCount].name),
                                 "layer_%d_%s", i, allSlots[k][s]);
                        sTensors[tensorCount].ndim = (uint32_t)t->ndim;
                        for (int d = 0; d < t->ndim && d < 8; d++) {
                            sTensors[tensorCount].shape[d] = (uint64_t)t->shape[d];
                        }
                        sTensors[tensorCount].totalElements = (uint64_t)t->totalElements;
                        sTensors[tensorCount].offset = currentOffset;
                        sTensors[tensorCount].tensor = t;

                        *tensorIndices[k] = tensorCount;
                        currentOffset += (uint64_t)t->totalElements;
                        tensorCount++;

                        if (k == 1) sLayers[i].hasBias = 1;
                        break;
                    }
                }
            }
        }

        // Generic fallback: inspect layer parameters list for any unassigned slots
        Value pListVal;
        if (dictGetByCString(lDict, "parameters", &pListVal) && IS_LIST(pListVal)) {
            ObjList* pl = AS_LIST(pListVal);
            int slotIdx = 0;
            for (int p = 0; p < pl->items.count && slotIdx < 4; p++) {
                if (IS_TENSOR(pl->items.values[p])) {
                    ObjTensor* t = AS_TENSOR(pl->items.values[p]);
                    bool alreadyBound = false;
                    for (int k = 0; k < 4; k++) {
                        if (*tensorIndices[k] >= 0 && sTensors[*tensorIndices[k]].tensor == t) {
                            alreadyBound = true;
                            break;
                        }
                    }
                    if (!alreadyBound) {
                        while (slotIdx < 4 && *tensorIndices[slotIdx] != -1) slotIdx++;
                        if (slotIdx < 4 && tensorCount < 2048) {
                            snprintf(sTensors[tensorCount].name, sizeof(sTensors[tensorCount].name),
                                     "layer_%d_param_%d", i, p);
                            sTensors[tensorCount].ndim = (uint32_t)t->ndim;
                            for (int d = 0; d < t->ndim && d < 8; d++) {
                                sTensors[tensorCount].shape[d] = (uint64_t)t->shape[d];
                            }
                            sTensors[tensorCount].totalElements = (uint64_t)t->totalElements;
                            sTensors[tensorCount].offset = currentOffset;
                            sTensors[tensorCount].tensor = t;

                            *tensorIndices[slotIdx] = tensorCount;
                            currentOffset += (uint64_t)t->totalElements;
                            tensorCount++;
                            slotIdx++;
                        }
                    }
                }
            }
        }

        // Generic fallback #2: export any direct tensor-valued dict entry under its
        // original dotted key (e.g. "layers.0.attention.wq") so round-trips through
        // save/load preserve exact state_dict names for tools like rsi.merge_lora.
        if (tensorCount < 2048) {
            for (int e = 0; e < lDict->capacity && tensorCount < 2048; e++) {
                if (!lDict->entries[e].isOccupied || !IS_STRING(lDict->entries[e].key)) continue;
                if (!IS_TENSOR(lDict->entries[e].value)) continue;
                ObjTensor* t = AS_TENSOR(lDict->entries[e].value);
                bool alreadyBound = false;
                for (int k = 0; k < 4; k++) {
                    int bi = *tensorIndices[k];
                    if (bi >= 0 && sTensors[bi].tensor == t) { alreadyBound = true; break; }
                }
                for (int s = 0; s < tensorCount && !alreadyBound; s++) {
                    if (sTensors[s].tensor == t) alreadyBound = true;
                }
                if (alreadyBound) continue;
                const char* kstr = AS_CSTRING(lDict->entries[e].key);
                snprintf(sTensors[tensorCount].name, sizeof(sTensors[tensorCount].name), "%s", kstr);
                sTensors[tensorCount].ndim = (uint32_t)t->ndim;
                for (int d = 0; d < t->ndim && d < 8; d++) {
                    sTensors[tensorCount].shape[d] = (uint64_t)t->shape[d];
                }
                sTensors[tensorCount].totalElements = (uint64_t)t->totalElements;
                sTensors[tensorCount].offset = currentOffset;
                sTensors[tensorCount].tensor = t;
                if (*tensorIndices[0] < 0 && tensorCount >= 0) {
                    /* first exported tensor doubles as the layer weight slot */
                    if (sLayers[i].weightTensorIdx < 0) sLayers[i].weightTensorIdx = tensorCount;
                }
                currentOffset += (uint64_t)t->totalElements;
                tensorCount++;
            }
        }
        // Generic fallback #3: export any tensor stored in the top-level
        // "state_dict" that was not bound by the layers loop (e.g. router
        // centroids/projection, cerebellar gate weights from train-router,
        // or flat GGUF-style checkpoints without a layers list).
        Value sdExportVal;
        if (tensorCount < 2048 && dictGetByCString(model, "state_dict", &sdExportVal) && IS_DICT(sdExportVal)) {
            ObjDict* sdExport = AS_DICT(sdExportVal);
            for (int e = 0; e < sdExport->capacity && tensorCount < 2048; e++) {
                if (!sdExport->entries[e].isOccupied || !IS_STRING(sdExport->entries[e].key)) continue;
                if (!IS_TENSOR(sdExport->entries[e].value)) continue;
                ObjTensor* t = AS_TENSOR(sdExport->entries[e].value);
                bool alreadyBound = false;
                for (int s = 0; s < tensorCount; s++) {
                    if (sTensors[s].tensor == t) { alreadyBound = true; break; }
                }
                if (alreadyBound) continue;
                const char* kstr = AS_CSTRING(sdExport->entries[e].key);
                snprintf(sTensors[tensorCount].name, sizeof(sTensors[tensorCount].name), "%s", kstr);
                sTensors[tensorCount].ndim = (uint32_t)t->ndim;
                for (int d = 0; d < t->ndim && d < 8; d++) {
                    sTensors[tensorCount].shape[d] = (uint64_t)t->shape[d];
                }
                sTensors[tensorCount].totalElements = (uint64_t)t->totalElements;
                sTensors[tensorCount].offset = currentOffset;
                sTensors[tensorCount].tensor = t;
                currentOffset += (uint64_t)t->totalElements;
                tensorCount++;
            }
        }
    }

    // Top-level Fallback: if no tensors collected (e.g. layers=[] was set to
    // force de-duplication), drain the state_dict directly. This preserves
    // exact tensor names (blk.X.attn_q.weight etc) from GGUF-origin models.
    if (tensorCount == 0) {
        Value sdTopVal;
        if (dictGetByCString(model, "state_dict", &sdTopVal) && IS_DICT(sdTopVal)) {
            ObjDict* sdTop = AS_DICT(sdTopVal);
            for (int e = 0; e < sdTop->capacity && tensorCount < 2048; e++) {
                if (!sdTop->entries[e].isOccupied || !IS_STRING(sdTop->entries[e].key)) continue;
                if (!IS_TENSOR(sdTop->entries[e].value)) continue;
                ObjTensor* t = AS_TENSOR(sdTop->entries[e].value);
                const char* kstr = AS_CSTRING(sdTop->entries[e].key);
                snprintf(sTensors[tensorCount].name, sizeof(sTensors[tensorCount].name), "%s", kstr);
                sTensors[tensorCount].ndim = (uint32_t)t->ndim;
                for (int d = 0; d < t->ndim && d < 8; d++) {
                    sTensors[tensorCount].shape[d] = (uint64_t)t->shape[d];
                }
                sTensors[tensorCount].totalElements = (uint64_t)t->totalElements;
                sTensors[tensorCount].offset = currentOffset;
                sTensors[tensorCount].tensor = t;
                currentOffset += (uint64_t)t->totalElements;
                tensorCount++;
            }
        }
    }

    FILE* f = rudyOpenReservedForWrite(filepath);
    if (!f) {
        free(sLayers);
        return false;
    }

    // Build metadata payload
    char metaBuf[4096];
    int metaLen = snprintf(metaBuf, sizeof(metaBuf),
        "framework=RudyLang;version=%s;architecture=%s;format=RMDL_V1",
        RUDY_VERSION, layersList ? "Sequential" : "Module");
    if (extraMeta != NULL) {
        // Append custom user metadata
        for (int i = 0; i < extraMeta->capacity; i++) {
            if (extraMeta->entries[i].isOccupied && IS_STRING(extraMeta->entries[i].key)) {
                const char* k = AS_CSTRING(extraMeta->entries[i].key);
                if (IS_STRING(extraMeta->entries[i].value)) {
                    /* Fail closed like the scalar loop below: once fewer than
                     * 300 bytes remain, stop appending instead of letting the
                     * size subtraction below wrap and write past metaBuf. */
                    if (metaLen < 0 || (size_t)metaLen > sizeof(metaBuf) - 300) break;
                    int recStart = metaLen;
                    metaLen += snprintf(metaBuf + metaLen, sizeof(metaBuf) - (size_t)metaLen,
                                        ";%s=%s", k, AS_CSTRING(extraMeta->entries[i].value));
                    /* snprintf() returns the WOULD-BE length, so a single long
                     * value can still push metaLen past the buffer; clamp it so
                     * header.metadataLen, the checksum and the fwrite() below
                     * never read past metaBuf. */
                    if (metaLen > (int)sizeof(metaBuf) - 1) metaLen = (int)sizeof(metaBuf) - 1;
                    sanitizeMetaRecord(metaBuf, sizeof(metaBuf), recStart, metaLen);
                }
            }
        }
    }

    // Auto-persist top-level scalar configuration (dim, num_topics, heads,
    // router_trained, intermediate_dim, ...) so any model round-trip keeps its
    // full config — the loader parses these key=value pairs back into the model
    // dict. Structural/derived keys are skipped; extraMeta wins on conflicts.
    {
        static const char* kSkip[] = {
            "type", "layers", "state_dict", "tensors", "parameters", "device",
            "training", "filepath", "__filepath__", "__rmdl_mmap__", "mmap",
            "metadata", "metadata_raw", "precision", "flags", NULL
        };
        for (int e = 0; e < model->capacity; e++) {
            if (!model->entries[e].isOccupied || !IS_STRING(model->entries[e].key)) continue;
            Value v = model->entries[e].value;
            if (IS_TENSOR(v) || IS_DICT(v) || IS_LIST(v)) continue;
            const char* k = AS_CSTRING(model->entries[e].key);
            bool skip = false;
            for (int s = 0; kSkip[s]; s++) {
                if (strcmp(k, kSkip[s]) == 0) { skip = true; break; }
            }
            if (!skip && extraMeta != NULL) {
                Value dup;
                if (dictGetByCString(extraMeta, k, &dup)) skip = true;
            }
            if (skip) continue;
            char scalarBuf[256];
            if (IS_STRING(v)) {
                snprintf(scalarBuf, sizeof(scalarBuf), "%s", AS_CSTRING(v));
            } else if (IS_INT(v)) {
                snprintf(scalarBuf, sizeof(scalarBuf), "%lld", (long long)AS_INT(v));
            } else if (IS_BOOL(v)) {
                snprintf(scalarBuf, sizeof(scalarBuf), "%s", AS_BOOL(v) ? "true" : "false");
            } else if (IS_NUMBER(v)) {
                snprintf(scalarBuf, sizeof(scalarBuf), "%.17g", AS_NUMBER(v));
            } else {
                continue;
            }
            if (metaLen < 0 || (size_t)metaLen > sizeof(metaBuf) - 300) break;
            int recStart = metaLen;
            metaLen += snprintf(metaBuf + metaLen, sizeof(metaBuf) - (size_t)metaLen,
                                ";%s=%s", k, scalarBuf);
            if (metaLen > (int)sizeof(metaBuf) - 1) metaLen = (int)sizeof(metaBuf) - 1;
            sanitizeMetaRecord(metaBuf, sizeof(metaBuf), recStart, metaLen);
        }
    }

    /* Metadata is one flat ";key=value" stream, so a CR/LF inside a string
     * value (source_path, custom extraMeta, any persisted model string) would
     * end the record and inject extra metadata lines. Replace CR/LF with a
     * single space before the checksum is taken; values that contain no CR/LF
     * are left byte-identical. */
    if (metaLen > 0 && (size_t)metaLen <= sizeof(metaBuf)) {
        for (int i = 0; i < metaLen; i++) {
            if (metaBuf[i] == '\r' || metaBuf[i] == '\n') metaBuf[i] = ' ';
        }
    }

    uint32_t graphLen = (uint32_t)(layerCount * sizeof(SerializedLayer) +
                                   tensorCount * (sizeof(uint32_t) * 2 + 128 + 8 * 8 + 8 * 2));
    uint64_t weightsLen = 0;
    for (int t = 0; t < tensorCount; t++) {
        uint32_t tFlags = (flags & RMDL_FLAG_MIXED_PRECISION) ?
            rmdlGetTensorPrecision(sTensors[t].name, flags, sTensors[t].ndim, sTensors[t].totalElements) :
            (flags & ~RMDL_FLAG_OPTIMIZED_MASK);
        weightsLen += rmdlCalculateTensorWeightBytes(sTensors[t].totalElements, tFlags);
    }

    RmdlHeader header;
    memset(&header, 0, sizeof(header));
    memcpy(header.magic, RMDL_MAGIC, 4);
    header.version = RMDL_VERSION;
    header.flags = flags;
    header.timestamp = (uint64_t)time(NULL);
    header.layerCount = (uint32_t)layerCount;
    header.tensorCount = (uint32_t)tensorCount;
    header.totalElements = currentOffset;
    header.metadataLen = (uint32_t)metaLen;
    header.graphLen = graphLen;
    header.weightsLen = weightsLen;
    header.checksum = calcChecksum(metaBuf, (size_t)metaLen);

    fwrite(&header, sizeof(RmdlHeader), 1, f);
    fwrite(metaBuf, 1, (size_t)metaLen, f);
    fwrite(sLayers, sizeof(SerializedLayer), (size_t)layerCount, f);

    // Write tensor descriptor table
    for (int t = 0; t < tensorCount; t++) {
        uint32_t nameLen = (uint32_t)strlen(sTensors[t].name);
        fwrite(&nameLen, sizeof(uint32_t), 1, f);
        fwrite(sTensors[t].name, 1, (size_t)nameLen, f);
        fwrite(&sTensors[t].ndim, sizeof(uint32_t), 1, f);
        fwrite(sTensors[t].shape, sizeof(uint64_t), 8, f);
        fwrite(&sTensors[t].totalElements, sizeof(uint64_t), 1, f);
        fwrite(&sTensors[t].offset, sizeof(uint64_t), 1, f);
    }

    // Write weights stream according to per-tensor flags
    for (int t = 0; t < tensorCount; t++) {
        ObjTensor* tens = sTensors[t].tensor;
        const double* tData = tens->data ? tens->data : tensorGetDataOrDequant(tens);
        uint32_t tFlags = (flags & RMDL_FLAG_MIXED_PRECISION) ?
            rmdlGetTensorPrecision(sTensors[t].name, flags, sTensors[t].ndim, sTensors[t].totalElements) :
            (flags & ~RMDL_FLAG_OPTIMIZED_MASK);

        if (tFlags & RMDL_FLAG_FP64) {
            fwrite(tData, sizeof(double), (size_t)tens->totalElements, f);
        } else if (tFlags & RMDL_FLAG_FP32) {
            float chunk[1024];
            int64_t remaining = tens->totalElements;
            int64_t offset = 0;
            while (remaining > 0) {
                int64_t toWrite = remaining < 1024 ? remaining : 1024;
                for (int64_t k = 0; k < toWrite; k++) chunk[k] = (float)tData[offset + k];
                fwrite(chunk, sizeof(float), (size_t)toWrite, f);
                offset += toWrite;
                remaining -= toWrite;
            }
        } else if (tFlags & (RMDL_FLAG_FP16 | RMDL_FLAG_BF16)) {
            uint16_t hChunk[1024];
            int64_t remaining = tens->totalElements;
            int64_t offset = 0;
            while (remaining > 0) {
                int64_t toWrite = remaining < 1024 ? remaining : 1024;
                if (tFlags & RMDL_FLAG_FP16) {
                    for (int64_t k = 0; k < toWrite; k++) hChunk[k] = rmdlFloatToFp16((float)tData[offset + k]);
                } else {
                    for (int64_t k = 0; k < toWrite; k++) hChunk[k] = rmdlFloatToBf16((float)tData[offset + k]);
                }
                fwrite(hChunk, sizeof(uint16_t), (size_t)toWrite, f);
                offset += toWrite;
                remaining -= toWrite;
            }
        } else if (tFlags & RMDL_FLAG_Q8_0) {
            int64_t total = tens->totalElements;
            int64_t numBlocks = (total + 31) / 32;
            RmdlBlockQ8_0* blocks = (RmdlBlockQ8_0*)malloc((size_t)numBlocks * sizeof(RmdlBlockQ8_0));
            if (blocks) {
                float fbuf[32];
                for (int64_t b = 0; b < numBlocks; b++) {
                    int64_t base = b * 32;
                    int kMax = (total - base < 32) ? (int)(total - base) : 32;
                    for (int k = 0; k < kMax; k++) fbuf[k] = (float)tData[base + k];
                    for (int k = kMax; k < 32; k++) fbuf[k] = 0.0f;
                    quantizeRowQ8_0(fbuf, &blocks[b], 32);
                }
                fwrite(blocks, sizeof(RmdlBlockQ8_0), (size_t)numBlocks, f);
                free(blocks);
            }
        } else if (tFlags & RMDL_FLAG_Q4_0) {
            int64_t total = tens->totalElements;
            int64_t numBlocks = (total + 31) / 32;
            RmdlBlockQ4_0* blocks = (RmdlBlockQ4_0*)malloc((size_t)numBlocks * sizeof(RmdlBlockQ4_0));
            if (blocks) {
                float fbuf[32];
                for (int64_t b = 0; b < numBlocks; b++) {
                    int64_t base = b * 32;
                    int kMax = (total - base < 32) ? (int)(total - base) : 32;
                    for (int k = 0; k < kMax; k++) fbuf[k] = (float)tData[base + k];
                    for (int k = kMax; k < 32; k++) fbuf[k] = 0.0f;
                    quantizeRowQ4_0(fbuf, &blocks[b], 32);
                }
                fwrite(blocks, sizeof(RmdlBlockQ4_0), (size_t)numBlocks, f);
                free(blocks);
            }
        } else if (tFlags & RMDL_FLAG_BIT1) {
            double sumAbs = 0.0;
            for (int64_t i = 0; i < tens->totalElements; i++) sumAbs += fabs(tData[i]);
            float scale = (tens->totalElements > 0) ? (float)(sumAbs / (double)tens->totalElements) : 1.0f;
            fwrite(&scale, sizeof(float), 1, f);
            for (int64_t i = 0; i < tens->totalElements; i += 8) {
                uint8_t b = 0;
                for (int bit = 0; bit < 8 && i + bit < tens->totalElements; bit++) {
                    if (tData[i + bit] >= 0.0) b |= (uint8_t)(1 << bit);
                }
                fputc(b, f);
            }
        } else if (tFlags & RMDL_FLAG_TERNARY) {
            double sumAbs = 0.0;
            for (int64_t i = 0; i < tens->totalElements; i++) sumAbs += fabs(tData[i]);
            float scale = (tens->totalElements > 0) ? (float)((sumAbs / (double)tens->totalElements) + 1e-7) : 1.0f;
            fwrite(&scale, sizeof(float), 1, f);
            double invScale = (scale > 1e-12f) ? (1.0 / (double)scale) : 1.0;
            for (int64_t i = 0; i < tens->totalElements; i += 4) {
                uint8_t b = 0;
                for (int p = 0; p < 4 && i + p < tens->totalElements; p++) {
                    double sc = tData[i + p] * invScale;
                    uint8_t code = (sc > 0.5) ? 1 : ((sc < -0.5) ? 2 : 0);
                    b |= (uint8_t)(code << (p * 2));
                }
                fputc(b, f);
            }
        } else if (tFlags & (RMDL_FLAG_BIT05 | RMDL_FLAG_BIT025 | RMDL_FLAG_BIT0125)) {
            int wPerBit = rmdlSubBitWeightsPerBit(tFlags);
            int wPerByte = wPerBit * 8;
            double sumAbs = 0.0;
            for (int64_t i = 0; i < tens->totalElements; i++) sumAbs += fabs(tData[i]);
            float scale = (tens->totalElements > 0) ? (float)(sumAbs / (double)tens->totalElements) : 1.0f;
            fwrite(&scale, sizeof(float), 1, f);
            for (int64_t i = 0; i < tens->totalElements; i += wPerByte) {
                uint8_t b = 0;
                for (int bit = 0; bit < 8; bit++) {
                    int64_t groupStart = i + (int64_t)bit * wPerBit;
                    if (groupStart >= tens->totalElements) break;
                    double groupSum = 0.0;
                    for (int g = 0; g < wPerBit && (groupStart + g) < tens->totalElements; g++) {
                        groupSum += tData[groupStart + g];
                    }
                    if (groupSum >= 0.0) {
                        b |= (uint8_t)(1 << bit);
                    }
                }
                fputc(b, f);
            }
        } else {
            // Universal N-bit integer quantization (INT2-INT8)
            int nBits = rmdlFlagToBits(tFlags);
            double maxVal = 0.0;
            for (int64_t i = 0; i < tens->totalElements; i++) {
                double v = fabs(tData[i]);
                if (v > maxVal) maxVal = v;
            }
            float scale = rmdlFindOptimalScaleMseDouble(tData, (size_t)tens->totalElements, nBits, maxVal);
            if (scale < 1e-12f) scale = 1.0f;
            fwrite(&scale, sizeof(float), 1, f);
            double invScale = (scale > 1e-12f) ? (1.0 / (double)scale) : 1.0;

            uint8_t chunk[16384 + 8];
            int64_t total = tens->totalElements;
            int64_t i = 0;
            while (i < total) {
                int64_t batchCount = (total - i < 8192) ? (total - i) : 8192;
                size_t packedBytes = ((size_t)batchCount * (size_t)nBits + 7) / 8;
                memset(chunk, 0, packedBytes + 4);
                rmdlPackIntData(chunk, tData + i, batchCount, invScale, nBits);
                fwrite(chunk, 1, packedBytes, f);
                i += batchCount;
            }
        }
    }

    // Write trailer signature
    fwrite(RMDL_TRAILER, 1, 4, f);

    fclose(f);
    free(sLayers);
    return true;
}

// ============================================================================
// 2. Model Deserialization & Inference Graph Loading (.rmdl)
// ============================================================================

static void buildModelDicts(ObjList* layersList, ObjList* allParameters,
                            const SerializedLayer* sLayers, uint32_t layerCount,
                            ObjTensor** loadedTensors, uint32_t tensorCount) {
    static const char* kSlots[][8] = {
        {"weight", "w_gate", "w_real", "w_word", "w_q", "w_router", "enc_w", "q_proj"},
        {"bias", "w_imag", "w_ngram", "w_k", "proj_w", "kv_a_proj", NULL, NULL},
        {"running_mean", "w_v", "pred_w", "kv_b_proj", NULL, NULL, NULL, NULL},
        {"running_var", "w_out", "w_beta", "out_proj", NULL, NULL, NULL, NULL}
    };
    for (uint32_t i = 0; i < layerCount; i++) {
        ObjDict* layer = newDict();
        push(OBJ_VAL(layer));
        DICT_SET_SS(layer, keyStr("type"), OBJ_VAL(keyStr(sLayers[i].typeName)));
        if (sLayers[i].inFeatures > 0) { dictSetRooted(layer, OBJ_VAL(keyStr("in_features")), INT_VAL(sLayers[i].inFeatures)); dictSetRooted(layer, OBJ_VAL(keyStr("dim")), INT_VAL(sLayers[i].inFeatures)); dictSetRooted(layer, OBJ_VAL(keyStr("latent_dim")), INT_VAL(sLayers[i].inFeatures)); }
        if (sLayers[i].outFeatures > 0) { dictSetRooted(layer, OBJ_VAL(keyStr("out_features")), INT_VAL(sLayers[i].outFeatures)); dictSetRooted(layer, OBJ_VAL(keyStr("num_tools")), INT_VAL(sLayers[i].outFeatures)); }
        if (sLayers[i].eps > 0) dictSetRooted(layer, OBJ_VAL(keyStr("eps")), NUMBER_VAL(sLayers[i].eps));
        if (sLayers[i].momentum > 0) dictSetRooted(layer, OBJ_VAL(keyStr("momentum")), NUMBER_VAL(sLayers[i].momentum));
        if (sLayers[i].dropoutP > 0) dictSetRooted(layer, OBJ_VAL(keyStr("p")), NUMBER_VAL(sLayers[i].dropoutP));

        ObjList* layerParams = newList();
        push(OBJ_VAL(layerParams));
        int sIdxs[4] = { sLayers[i].weightTensorIdx, sLayers[i].biasTensorIdx, sLayers[i].meanTensorIdx, sLayers[i].varTensorIdx };
        for (int sk = 0; sk < 4; sk++) {
            int tIdx = sIdxs[sk];
            if (tIdx >= 0 && (uint32_t)tIdx < tensorCount) {
                ObjTensor* wt = loadedTensors[tIdx];
                for (int si = 0; si < 8 && kSlots[sk][si] != NULL; si++) {
                    dictSetRooted(layer, OBJ_VAL(keyStr(kSlots[sk][si])), OBJ_VAL(wt));
                }
                listAppend(layerParams, OBJ_VAL(wt));
                listAppend(allParameters, OBJ_VAL(wt));
            }
        }
        dictSetRooted(layer, OBJ_VAL(keyStr("parameters")), OBJ_VAL(layerParams));
        pop(); // layerParams
        listAppend(layersList, OBJ_VAL(layer));
        pop(); // layer
    }
}

static void parseModelMetadata(ObjDict* rootModel, const char* metaBuf) {
    if (!metaBuf) return;
    DICT_SET_SS(rootModel, keyStr("metadata"), OBJ_VAL(keyStr(metaBuf)));
    DICT_SET_SS(rootModel, keyStr("metadata_raw"), OBJ_VAL(keyStr(metaBuf)));
    char* copyMeta = (char*)malloc(strlen(metaBuf) + 1);
    if (copyMeta) {
        strcpy(copyMeta, metaBuf);
        char* ctxPtr = NULL;
#if defined(_WIN32)
        char* token = strtok_s(copyMeta, ";", &ctxPtr);
#else
        char* token = strtok_r(copyMeta, ";", &ctxPtr);
#endif
        ObjDict* metaDict = newDict();
        push(OBJ_VAL(metaDict));
        
        while (token != NULL) {
            char* eq = strchr(token, '=');
            if (eq != NULL) {
                *eq = '\0';
                DICT_SET_SS(metaDict, keyStr(token), OBJ_VAL(keyStr(eq + 1)));
            }
#if defined(_WIN32)
            token = strtok_s(NULL, ";", &ctxPtr);
#else
            token = strtok_r(NULL, ";", &ctxPtr);
#endif
        }
        
        dictSetRooted(rootModel, OBJ_VAL(keyStr("metadata_dict")), OBJ_VAL(metaDict));
        pop(); // metaDict
        free(copyMeta);
    }
}

static Value assembleModelDict(const char* filepath, const RmdlHeader* header,
                               const SerializedLayer* sLayers, const SerializedTensor* sTensors,
                               ObjTensor** loadedTensors, char* metaBuf,
                               RmdlMmapFile* mf) {
    ObjList* layersList = newList();
    push(OBJ_VAL(layersList));
    ObjList* allParameters = newList();
    push(OBJ_VAL(allParameters));
    buildModelDicts(layersList, allParameters, sLayers, header->layerCount, loadedTensors, header->tensorCount);

    ObjDict* rootModel = newDict();
    push(OBJ_VAL(rootModel));
    DICT_SET_SS(rootModel, keyStr("type"), OBJ_VAL(keyStr("Sequential")));
    dictSetRooted(rootModel, OBJ_VAL(keyStr("layers")), OBJ_VAL(layersList));
    dictSetRooted(rootModel, OBJ_VAL(keyStr("parameters")), OBJ_VAL(allParameters));
    DICT_SET_SS(rootModel, keyStr("device"), OBJ_VAL(keyStr("cpu")));
    dictSetRooted(rootModel, OBJ_VAL(keyStr("training")), BOOL_VAL(false));
    const char* precName = rmdlFlagToString(header->flags);
    DICT_SET_SS(rootModel, keyStr("precision"), OBJ_VAL(keyStr(precName)));
    DICT_SET_SS(rootModel, keyStr("filepath"), OBJ_VAL(copyString(filepath, (int)strlen(filepath))));
    DICT_SET_SS(rootModel, keyStr("__filepath__"), OBJ_VAL(copyString(filepath, (int)strlen(filepath))));
    dictSetRooted(rootModel, OBJ_VAL(keyStr("flags")), INT_VAL(header->flags | (mf ? RMDL_FLAG_MMAP : 0)));
    if (mf) {
        dictSetByCString(rootModel, "__rmdl_mmap__", INT_VAL((uintptr_t)mf));
        dictSetByCString(rootModel, "mmap", BOOL_VAL(true));
    }

    ObjDict* stateDict = newDict();
    push(OBJ_VAL(stateDict));
    for (uint32_t t = 0; t < header->tensorCount; t++) {
        dictSetRooted(stateDict, OBJ_VAL(copyString(sTensors[t].name, (int)strlen(sTensors[t].name))), OBJ_VAL(loadedTensors[t]));
    }
    dictSetRooted(rootModel, OBJ_VAL(keyStr("state_dict")), OBJ_VAL(stateDict));
    dictSetRooted(rootModel, OBJ_VAL(keyStr("tensors")), OBJ_VAL(stateDict));
    pop(); // stateDict

    parseModelMetadata(rootModel, metaBuf);
    if (metaBuf != NULL) free(metaBuf);

    Value resultModel = OBJ_VAL(rootModel);
    pop(); // rootModel
    pop(); // allParameters
    pop(); // layersList
    for (uint32_t t = 0; t < header->tensorCount; t++) pop();

    return resultModel;
}

Value rmdlLoadModel(const char* filepath) {
    if (filepath == NULL) return NONE_VAL;

    // 1. Try Zero-Copy Memory-Mapped Loading by Default (GGUF Mode)
    // Eliminates ~1.5-2GB of heap allocations in host RAM.
    Value mmapLoaded = rmdlLoadModelMmap(filepath);
    if (!IS_NONE(mmapLoaded)) {
        return mmapLoaded;
    }

    // 2. Fallback to buffered file stream if mmap is unavailable
    FILE* f = fopen(filepath, "rb");
    if (!f) {
        runtimeError("Could not open Rudy model file: '%s'", filepath);
        return NONE_VAL;
    }
    char* streamBuf = (char*)malloc(2 * 1024 * 1024);
    if (streamBuf) setvbuf(f, streamBuf, _IOFBF, 2 * 1024 * 1024);

    RmdlHeader header;
    if (fread(&header, sizeof(RmdlHeader), 1, f) != 1) {
        if (streamBuf) free(streamBuf);
        fclose(f);
        runtimeError("Failed to read header from model file '%s'", filepath);
        return NONE_VAL;
    }

    if (memcmp(header.magic, RMDL_MAGIC, 4) != 0) {
        if (streamBuf) free(streamBuf);
        fclose(f);
        runtimeError("Invalid model format in '%s': expected magic 'RMDL'", filepath);
        return NONE_VAL;
    }
    /* P2-3 spec enforcement: refuse-future (docs/rmdl-spec.md section 10) */
    if (header.version > RMDL_VERSION) {
        if (streamBuf) free(streamBuf);
        fclose(f);
        runtimeError("Unsupported future RMDL version %u in '%s' (this build supports v%d); refusing to load",
                     header.version, filepath, RMDL_VERSION);
        return NONE_VAL;
    }

    /* The header's own counts size the first allocations below. Estimate the
     * file size from the stream (seekable files only) and refuse implausible
     * claims before any calloc(), instead of trusting them. */
    int64_t streamFileSize = -1;
    {
        int64_t savedPos = RUDY_FTELL64(f);
        if (savedPos >= 0 && RUDY_FSEEK64(f, 0, SEEK_END) == 0) {
            streamFileSize = RUDY_FTELL64(f);
            if (RUDY_FSEEK64(f, savedPos, SEEK_SET) != 0) streamFileSize = -1;
        }
    }
    if (!rmdlHeaderCountsPlausible(&header, streamFileSize)) {
        if (streamBuf) free(streamBuf);
        fclose(f);
        runtimeError("Corrupted header in model file '%s' (layers=%u, tensors=%u, metadata=%u): "
                     "counts exceed what a %lld-byte file can hold - refusing the file.",
                     filepath, header.layerCount, header.tensorCount, header.metadataLen,
                     (long long)streamFileSize);
        return NONE_VAL;
    }

    // Read metadata
    char* metaBuf = (char*)malloc((size_t)header.metadataLen + 1);
    if (metaBuf) {
        size_t metaGot = 0;
        if (header.metadataLen > 0) {
            metaGot = fread(metaBuf, 1, (size_t)header.metadataLen, f);
        }
        /* Task 51: terminate unconditionally - with metadataLen == 0 the
         * old guard skipped the write and left the malloc(1) buffer
         * uninitialized, so keyStr(metaBuf) strlen-read past the
         * allocation (ASan heap-buffer-overflow in rmdlGetModelInfo,
         * found by the asan-fix1 gate sweep at testRmdlNoExecSuite). */
        metaBuf[metaGot] = '\0';
    }

    // Read graph layers
    SerializedLayer* sLayers = (SerializedLayer*)malloc(header.layerCount * sizeof(SerializedLayer));
    if (sLayers == NULL || fread(sLayers, sizeof(SerializedLayer), header.layerCount, f) != header.layerCount) {
        if (metaBuf) free(metaBuf);
        if (sLayers) free(sLayers);
        if (streamBuf) free(streamBuf);
        fclose(f);
        runtimeError("Corrupted layer graph in model file '%s'", filepath);
        return NONE_VAL;
    }

    // Read tensor table
    SerializedTensor* sTensors = (SerializedTensor*)calloc(header.tensorCount, sizeof(SerializedTensor));
    if (sTensors == NULL && header.tensorCount > 0) {
        if (metaBuf) free(metaBuf);
        free(sLayers);
        if (streamBuf) free(streamBuf);
        fclose(f);
        return NONE_VAL;
    }

    for (uint32_t t = 0; t < header.tensorCount; t++) {
        uint32_t nameLen = 0;
        if (fread(&nameLen, sizeof(uint32_t), 1, f) != 1 || nameLen >= sizeof(sTensors[t].name)) {
            if (metaBuf) free(metaBuf);
            free(sLayers);
            free(sTensors);
            if (streamBuf) free(streamBuf);
            fclose(f);
            runtimeError("Corrupted tensor metadata in model file '%s'", filepath);
            return NONE_VAL;
        }
        if (fread(sTensors[t].name, 1, (size_t)nameLen, f) != nameLen) {
            if (metaBuf) free(metaBuf);
            free(sLayers);
            free(sTensors);
            if (streamBuf) free(streamBuf);
            fclose(f);
            runtimeError("Corrupted tensor name in model file '%s'", filepath);
            return NONE_VAL;
        }
        sTensors[t].name[nameLen] = '\0';
        if (fread(&sTensors[t].ndim, sizeof(uint32_t), 1, f) != 1 ||
            fread(sTensors[t].shape, sizeof(uint64_t), 8, f) != 8 ||
            fread(&sTensors[t].totalElements, sizeof(uint64_t), 1, f) != 1 ||
            fread(&sTensors[t].offset, sizeof(uint64_t), 1, f) != 1) {
            if (metaBuf) free(metaBuf);
            free(sLayers);
            free(sTensors);
            if (streamBuf) free(streamBuf);
            fclose(f);
            runtimeError("Corrupted tensor header in model file '%s'", filepath);
            return NONE_VAL;
        }
        if (!rmdlTensorShapeConsistent(sTensors[t].ndim, sTensors[t].shape,
                                       sTensors[t].totalElements)) {
            /* Copy the name before freeing the table: runtimeError() formats it
             * immediately, but the free below already released the storage. */
            char badName[128];
            snprintf(badName, sizeof(badName), "%s", sTensors[t].name);
            if (metaBuf) free(metaBuf);
            free(sLayers);
            free(sTensors);
            if (streamBuf) free(streamBuf);
            fclose(f);
            runtimeError("Tensor '%s' in model '%s' has a shape that does not match its "
                         "declared element count - refusing the file.",
                         badName, filepath);
            return NONE_VAL;
        }
    }

    /* Same file-capacity rule as the mmap loader: a self-consistent shape can
     * still claim far more elements than the rest of the file can hold, and
     * rmdlLoadModel() falls back to this stream parser when the mmap loader
     * rejects the file. Only possible when the size is known (seekable files). */
    if (streamFileSize >= 0) {
        int64_t tableEnd = RUDY_FTELL64(f);
        if (tableEnd >= 0 && tableEnd <= streamFileSize) {
            uint64_t remaining = (uint64_t)(streamFileSize - tableEnd);
            for (uint32_t t = 0; t < header.tensorCount; t++) {
                if (rmdlTensorCountFits(sTensors[t].totalElements, remaining)) continue;
                char badName[128];
                snprintf(badName, sizeof(badName), "%s", sTensors[t].name);
                if (metaBuf) free(metaBuf);
                free(sLayers);
                free(sTensors);
                if (streamBuf) free(streamBuf);
                fclose(f);
                runtimeError("Tensor '%s' in model '%s' claims more elements than the "
                             "remaining file bytes can hold - refusing the file.",
                             badName, filepath);
                return NONE_VAL;
            }
        }
    }

    // Instantiate and stream tensors directly into heap memory (Zero-Copy intermediate buffer)
    ObjTensor** loadedTensors = (ObjTensor**)malloc(header.tensorCount * sizeof(ObjTensor*));
    if (loadedTensors == NULL && header.tensorCount > 0) {
        if (metaBuf) free(metaBuf);
        free(sLayers);
        free(sTensors);
        if (streamBuf) free(streamBuf);
        fclose(f);
        return NONE_VAL;
    }

    bool streamError = false;

    int totalLayers = 0;
    if (metaBuf && strstr(metaBuf, "layers=")) {
        sscanf(strstr(metaBuf, "layers="), "layers=%d", &totalLayers);
    }
    if (totalLayers <= 0 && header.layerCount > 2) {
        totalLayers = (int)header.layerCount - 2;
    }
    for (uint32_t t = 0; t < header.tensorCount; t++) {
        int64_t shape[8];
        for (uint32_t d = 0; d < sTensors[t].ndim && d < 8; d++) {
            shape[d] = (int64_t)sTensors[t].shape[d];
        }
        if (header.flags != RMDL_FLAG_FP64) {
            float qScale = 1.0f;
            void* rawBytes = NULL;
            size_t rawLen = 0;
            int layerIdx = -1;
            if (strstr(sTensors[t].name, "blk.")) {
                sscanf(sTensors[t].name, "blk.%d.", &layerIdx);
            }
            uint32_t tFlags = (header.flags & RMDL_FLAG_MIXED_PRECISION) ?
                rmdlGetTensorPrecisionEx(sTensors[t].name, header.flags, sTensors[t].ndim, sTensors[t].totalElements, layerIdx, totalLayers) :
                (header.flags & ~RMDL_FLAG_OPTIMIZED_MASK);
            if (!rmdlReadQuantizedTensorData(f, tFlags, (int64_t)sTensors[t].totalElements, &qScale, &rawBytes, &rawLen)) {
                /* Truncated file: zero-fill this and all remaining tensors */

                for (uint32_t r = t; r < header.tensorCount; r++) {
                    int64_t rshape[8];
                    for (uint32_t d = 0; d < sTensors[r].ndim && d < 8; d++) rshape[d] = (int64_t)sTensors[r].shape[d];
                    int rLayerIdx = -1;
                    if (strstr(sTensors[r].name, "blk.")) sscanf(sTensors[r].name, "blk.%d.", &rLayerIdx);
                    uint32_t rtFlags = (header.flags & RMDL_FLAG_MIXED_PRECISION) ?
                        rmdlGetTensorPrecisionEx(sTensors[r].name, header.flags, sTensors[r].ndim, sTensors[r].totalElements, rLayerIdx, totalLayers) :
                        (header.flags & ~RMDL_FLAG_OPTIMIZED_MASK);
                    loadedTensors[r] = newQuantizedTensor((int)sTensors[r].ndim, rshape, rtFlags, 1.0f, NULL, 0);
                    push(OBJ_VAL(loadedTensors[r]));
                }
                break;
            }
            loadedTensors[t] = newQuantizedTensor((int)sTensors[t].ndim, shape, tFlags, qScale, rawBytes, 1);
            push(OBJ_VAL(loadedTensors[t]));
        } else {
            loadedTensors[t] = newTensor((int)sTensors[t].ndim, shape);
            push(OBJ_VAL(loadedTensors[t]));
            /* Read exactly what newTensor() allocated: the consistency gate
             * above made the declared count equal to the shape product, and the
             * allocation's count is the one that bounds the buffer. */
            size_t nRead = fread(loadedTensors[t]->data, sizeof(double), (size_t)loadedTensors[t]->totalElements, f);
            if (nRead != (size_t)loadedTensors[t]->totalElements) {
                streamError = true;
                break;
            }
        }
    }

    if (streamError) {
        if (metaBuf) free(metaBuf);
        free(sLayers);
        free(sTensors);
        free(loadedTensors);
        if (streamBuf) free(streamBuf);
        fclose(f);
        runtimeError("Corrupted weights payload in model file '%s'", filepath);
        return NONE_VAL;
    }

    char trailer[4];
    if (fread(trailer, 1, 4, f) != 4 || memcmp(trailer, RMDL_TRAILER, 4) != 0) {
        // Warning on missing trailer, but still proceed if payload intact
    }
    if (streamBuf) free(streamBuf);
    fclose(f);

    Value resultModel = assembleModelDict(filepath, &header, sLayers, sTensors, loadedTensors, metaBuf, NULL);
    free(loadedTensors);
    free(sLayers);
    free(sTensors);
    return resultModel;
}

Value rmdlLoadModelMmap(const char* filepath) {
    if (filepath == NULL) return NONE_VAL;

    RmdlMmapFile* mf = rmdlMmapOpen(filepath);
    if (!mf) {
        runtimeError("Could not mmap Rudy model file: '%s'", filepath);
        return NONE_VAL;
    }

    if (mf->size < sizeof(RmdlHeader)) {
        rmdlMmapClose(mf);
        runtimeError("File too small for RMDL header: '%s'", filepath);
        return NONE_VAL;
    }

    const RmdlHeader* pHeader = (const RmdlHeader*)mf->addr;
    if (memcmp(pHeader->magic, RMDL_MAGIC, 4) != 0) {
        rmdlMmapClose(mf);
        runtimeError("Invalid model format in '%s': expected magic 'RMDL'", filepath);
        return NONE_VAL;
    }
    /* P2-3 spec enforcement: refuse-future (docs/rmdl-spec.md section 10) */
    if (pHeader->version > RMDL_VERSION) {
        uint32_t badVer = pHeader->version; /* copy BEFORE unmapping */
        rmdlMmapClose(mf);
        runtimeError("Unsupported future RMDL version %u in '%s' (this build supports v%d); refusing to load",
                     badVer, filepath, RMDL_VERSION);
        return NONE_VAL;
    }
    RmdlHeader header = *pHeader;
    size_t curOff = sizeof(RmdlHeader);

    /* Bound the header's own counts before calloc()/malloc() below: a forged
     * RMDL header used to turn tensorCount into a 338 GB calloc() request. */
    if (!rmdlHeaderCountsPlausible(&header, (int64_t)mf->size)) {
        rmdlMmapClose(mf);
        runtimeError("Corrupted header in mmap model '%s' (layers=%u, tensors=%u, metadata=%u): "
                     "counts exceed what the file can hold - refusing the file.",
                     filepath, header.layerCount, header.tensorCount, header.metadataLen);
        return NONE_VAL;
    }

    char* metaBuf = NULL;
    if (header.metadataLen > 0 && curOff + header.metadataLen <= mf->size) {
        metaBuf = (char*)malloc((size_t)header.metadataLen + 1);
        if (metaBuf) {
            memcpy(metaBuf, (const char*)mf->addr + curOff, header.metadataLen);
            metaBuf[header.metadataLen] = '\0';
        }
        curOff += header.metadataLen;
    }

    size_t layersByteSize = (size_t)header.layerCount * sizeof(SerializedLayer);
    if (curOff + layersByteSize > mf->size) {
        if (metaBuf) free(metaBuf);
        rmdlMmapClose(mf);
        runtimeError("Corrupted layer graph in mmap model '%s'", filepath);
        return NONE_VAL;
    }
    SerializedLayer* sLayers = (SerializedLayer*)calloc((size_t)header.layerCount + 1, sizeof(SerializedLayer));
    if (sLayers == NULL) {
        if (metaBuf) free(metaBuf);
        rmdlMmapClose(mf);
        runtimeError("Out of memory loading layer graph of %s", filepath);
        return NONE_VAL;
    }
    for (uint32_t li = 0; li < header.layerCount; li++) {
        memcpy(&sLayers[li], (const uint8_t*)mf->addr + curOff + (size_t)li * sizeof(SerializedLayer), sizeof(SerializedLayer));
    }
    curOff += layersByteSize;

    SerializedTensor* sTensors = (SerializedTensor*)calloc(header.tensorCount, sizeof(SerializedTensor));
    if (sTensors == NULL && header.tensorCount > 0) {
        if (metaBuf) free(metaBuf);
        free(sLayers);
        rmdlMmapClose(mf);
        return NONE_VAL;
    }

    for (uint32_t t = 0; t < header.tensorCount; t++) {
        if (curOff + sizeof(uint32_t) > mf->size) {
            if (metaBuf) free(metaBuf);
            free(sLayers); free(sTensors);
            rmdlMmapClose(mf);
            runtimeError("Truncated tensor table in mmap model '%s'", filepath);
            return NONE_VAL;
        }
        uint32_t nameLen = rmdlReadU32((const uint8_t*)mf->addr + curOff);
        curOff += sizeof(uint32_t);
        if (nameLen >= sizeof(sTensors[t].name) || curOff + nameLen > mf->size) {
            if (metaBuf) free(metaBuf);
            free(sLayers); free(sTensors);
            rmdlMmapClose(mf);
            runtimeError("Corrupted tensor name in mmap model '%s'", filepath);
            return NONE_VAL;
        }
        memcpy(sTensors[t].name, (const char*)mf->addr + curOff, nameLen);
        sTensors[t].name[nameLen] = '\0';
        curOff += nameLen;

        if (curOff + sizeof(uint32_t) + 10 * sizeof(uint64_t) > mf->size) {
            if (metaBuf) free(metaBuf);
            free(sLayers); free(sTensors);
            rmdlMmapClose(mf);
            runtimeError("Truncated tensor dimensions in mmap model '%s'", filepath);
            return NONE_VAL;
        }
        sTensors[t].ndim = rmdlReadU32((const uint8_t*)mf->addr + curOff); curOff += sizeof(uint32_t);
        memcpy(sTensors[t].shape, (const uint8_t*)mf->addr + curOff, 8 * sizeof(uint64_t)); curOff += 8 * sizeof(uint64_t);
        sTensors[t].totalElements = rmdlReadU64((const uint8_t*)mf->addr + curOff); curOff += sizeof(uint64_t);
        sTensors[t].offset = rmdlReadU64((const uint8_t*)mf->addr + curOff); curOff += sizeof(uint64_t);
        if (!rmdlTensorShapeConsistent(sTensors[t].ndim, sTensors[t].shape,
                                       sTensors[t].totalElements)) {
            /* As above: keep the name off the freed table. */
            char badName[128];
            snprintf(badName, sizeof(badName), "%s", sTensors[t].name);
            if (metaBuf) free(metaBuf);
            free(sLayers); free(sTensors);
            rmdlMmapClose(mf);
            runtimeError("Tensor '%s' in mmap model '%s' has a shape that does not match "
                         "its declared element count - refusing the file.",
                         badName, filepath);
            return NONE_VAL;
        }
    }

    ObjTensor** loadedTensors = (ObjTensor**)malloc(header.tensorCount * sizeof(ObjTensor*));
    if (loadedTensors == NULL && header.tensorCount > 0) {
        if (metaBuf) free(metaBuf);
        free(sLayers); free(sTensors);
        rmdlMmapClose(mf);
        return NONE_VAL;
    }

    int totalLayers = 0;
    if (metaBuf && strstr(metaBuf, "layers=")) sscanf(strstr(metaBuf, "layers="), "layers=%d", &totalLayers);
    if (totalLayers <= 0 && header.layerCount > 2) totalLayers = (int)header.layerCount - 2;

    for (uint32_t t = 0; t < header.tensorCount; t++) {
        int64_t shape[8];
        for (uint32_t d = 0; d < sTensors[t].ndim && d < 8; d++) shape[d] = (int64_t)sTensors[t].shape[d];
        int layerIdx = -1;
        if (strstr(sTensors[t].name, "blk.")) sscanf(sTensors[t].name, "blk.%d.", &layerIdx);
        uint32_t tFlags = (header.flags & RMDL_FLAG_MIXED_PRECISION) ?
            rmdlGetTensorPrecisionEx(sTensors[t].name, header.flags, sTensors[t].ndim, sTensors[t].totalElements, layerIdx, totalLayers) :
            (header.flags & ~RMDL_FLAG_OPTIMIZED_MASK);

        float qScale = 1.0f;
        size_t rawLen = 0;
        if (rmdlIsBlockQuantized(tFlags)) {
            int bSize = rmdlBlockSize(tFlags);
            rawLen = ((size_t)sTensors[t].totalElements + (size_t)bSize - 1) / (size_t)bSize * rmdlBlockBytes(tFlags);
        } else if (tFlags & (RMDL_FLAG_BIT05 | RMDL_FLAG_BIT025 | RMDL_FLAG_BIT0125)) {
            if (curOff + sizeof(float) <= mf->size) { qScale = rmdlReadF32((const uint8_t*)mf->addr + curOff); curOff += sizeof(float); }
            int wPerByte = rmdlSubBitWeightsPerBit(tFlags) * 8;
            rawLen = ((size_t)sTensors[t].totalElements + (size_t)wPerByte - 1) / (size_t)wPerByte;
        } else if (tFlags & RMDL_FLAG_BIT1) {
            if (curOff + sizeof(float) <= mf->size) { qScale = rmdlReadF32((const uint8_t*)mf->addr + curOff); curOff += sizeof(float); }
            rawLen = ((size_t)sTensors[t].totalElements + 7) / 8;
        } else if (tFlags & RMDL_FLAG_TERNARY) {
            if (curOff + sizeof(float) <= mf->size) { qScale = rmdlReadF32((const uint8_t*)mf->addr + curOff); curOff += sizeof(float); }
            rawLen = ((size_t)sTensors[t].totalElements + 3) / 4;
        } else if (tFlags & (RMDL_FLAG_FP16 | RMDL_FLAG_BF16)) {
            rawLen = (size_t)sTensors[t].totalElements * sizeof(uint16_t);
        } else if (tFlags & RMDL_FLAG_FP32) {
            rawLen = (size_t)sTensors[t].totalElements * sizeof(float);
        } else if (tFlags & RMDL_FLAG_FP64) {
            rawLen = (size_t)sTensors[t].totalElements * sizeof(double);
        } else {
            if (curOff + sizeof(float) <= mf->size) { qScale = rmdlReadF32((const uint8_t*)mf->addr + curOff); curOff += sizeof(float); }
            int nBits = rmdlFlagToBits(tFlags);
            if (nBits <= 0) nBits = 4;
            rawLen = ((size_t)sTensors[t].totalElements * (size_t)nBits + 7) / 8;
        }

        void* rawBytes = NULL;
        if (curOff > mf->size ||
            !rmdlTensorCountFits(sTensors[t].totalElements, (uint64_t)(mf->size - curOff))) {
            /* As above: keep the name off the tables being freed. The tensors
             * already built for earlier records are still rooted on the VM
             * stack, so unwind those pushes too. */
            char badName[128];
            snprintf(badName, sizeof(badName), "%s", sTensors[t].name);
            if (metaBuf) free(metaBuf);
            free(sLayers); free(sTensors); free(loadedTensors);
            for (uint32_t pushed = 0; pushed < t; pushed++) pop();
            rmdlMmapClose(mf);
            runtimeError("Tensor '%s' in mmap model '%s' claims more elements than the "
                         "remaining file bytes can hold - refusing the file.",
                         badName, filepath);
            return NONE_VAL;
        }
        /* rawLen is derived from the file's own count; subtract instead of
         * adding so a bogus length cannot wrap the comparison. */
        if (rawLen <= mf->size - curOff) {
            rawBytes = (void*)((uint8_t*)mf->addr + curOff);
            curOff += rawLen;
        }

        loadedTensors[t] = newQuantizedTensor((int)sTensors[t].ndim, shape, tFlags, qScale, rawBytes, 0);
        push(OBJ_VAL(loadedTensors[t]));
    }

    Value resultModel = assembleModelDict(filepath, &header, sLayers, sTensors, loadedTensors, metaBuf, mf);
    free(loadedTensors);
    free(sTensors);
    free(sLayers);
    return resultModel;
}

bool rmdlUnmapModel(ObjDict* modelDict) {
    if (!modelDict) return false;
    Value mmapVal;
    if (dictGetByCString(modelDict, "__rmdl_mmap__", &mmapVal) && IS_INT(mmapVal)) {
        RmdlMmapFile* mf = (RmdlMmapFile*)(uintptr_t)AS_INT(mmapVal);
        if (mf) {
            rmdlMmapClose(mf);
            dictSetByCString(modelDict, "__rmdl_mmap__", NONE_VAL);
            return true;
        }
    }
    return false;
}

static bool hasModelExt(const char* path, const char* ext) {
    if (!path || !ext) return false;
    size_t plen = strlen(path);
    size_t elen = strlen(ext);
    if (plen < elen) return false;
    const char* tail = path + plen - elen;
#ifdef _WIN32
    return _stricmp(tail, ext) == 0;
#else
    return strcasecmp(tail, ext) == 0;
#endif
}

#ifndef GGUF_MAGIC
#define GGUF_MAGIC 0x46554747
#endif

static bool parseSafetensorsHeaderInfo(const char* jsonBuf, uint64_t jsonLen, uint32_t* outTensorCount, uint64_t* outTotalParams, char* outDtypes, size_t outDtypesSz) {
    if (!jsonBuf || jsonLen == 0) return false;
    uint32_t tCount = 0;
    uint64_t totalParams = 0;
    char dtypeList[256] = {0};
    const char* p = jsonBuf;
    const char* end = jsonBuf + jsonLen;

    while (p < end && *p != '{') p++;
    if (p < end && *p == '{') p++;

    while (p < end) {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',')) p++;
        if (p >= end || *p == '}') break;
        if (*p != '"') { p++; continue; }
        p++;
        const char* keyStart = p;
        while (p < end && *p != '"') {
            if (*p == '\\' && p + 1 < end) p += 2;
            else p++;
        }
        size_t klen = (size_t)(p - keyStart);
        if (p < end && *p == '"') p++;
        while (p < end && (*p == ' ' || *p == '\t' || *p == ':')) p++;

        bool isMeta = (klen == 12 && strncmp(keyStart, "__metadata__", 12) == 0);
        if (isMeta) {
            int depth = 0;
            while (p < end) {
                if (*p == '{') depth++;
                else if (*p == '}') { depth--; if (depth <= 0) { p++; break; } }
                p++;
            }
            continue;
        }

        if (p >= end || *p != '{') break;
        p++;

        tCount++;
        uint64_t tParams = 1;
        bool hasShape = false;
        char curDtype[32] = {0};

        while (p < end && *p != '}') {
            while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',')) p++;
            if (p >= end || *p == '}') break;
            if (*p != '"') { p++; continue; }
            p++;
            const char* propStart = p;
            while (p < end && *p != '"') p++;
            size_t plen = (size_t)(p - propStart);
            if (p < end && *p == '"') p++;
            while (p < end && (*p == ' ' || *p == '\t' || *p == ':')) p++;

            if (plen == 5 && strncmp(propStart, "dtype", 5) == 0 && *p == '"') {
                p++;
                const char* dtStart = p;
                while (p < end && *p != '"') p++;
                size_t dtlen = (size_t)(p - dtStart);
                if (p < end && *p == '"') p++;
                if (dtlen < sizeof(curDtype)) {
                    strncpy(curDtype, dtStart, dtlen);
                    curDtype[dtlen] = '\0';
                    if (!strstr(dtypeList, curDtype)) {
                        if (dtypeList[0] != '\0') strncat(dtypeList, ", ", sizeof(dtypeList) - strlen(dtypeList) - 1);
                        strncat(dtypeList, curDtype, sizeof(dtypeList) - strlen(dtypeList) - 1);
                    }
                }
            } else if (plen == 5 && strncmp(propStart, "shape", 5) == 0 && *p == '[') {
                p++;
                hasShape = true;
                while (p < end && *p != ']') {
                    while (p < end && (*p == ' ' || *p == '\t' || *p == ',')) p++;
                    if (p < end && *p >= '0' && *p <= '9') {
                        uint64_t dim = 0;
                        while (p < end && *p >= '0' && *p <= '9') {
                            dim = dim * 10 + (*p - '0');
                            p++;
                        }
                        if (dim > 0) tParams *= dim;
                    } else if (p < end && *p != ']') {
                        p++;
                    }
                }
                if (p < end && *p == ']') p++;
            } else {
                while (p < end && *p != ',' && *p != '}') p++;
            }
        }
        if (p < end && *p == '}') p++;
        if (hasShape) totalParams += tParams;
    }

    if (outTensorCount) *outTensorCount = tCount;
    if (outTotalParams) *outTotalParams = totalParams;
    if (outDtypes && outDtypesSz > 0) {
        strncpy(outDtypes, dtypeList[0] ? dtypeList : "F32", outDtypesSz - 1);
        outDtypes[outDtypesSz - 1] = '\0';
    }
    return true;
}

// ============================================================================
// 3. Model Inspection Info API
// ============================================================================

Value rmdlGetModelInfo(const char* filepath) {
    if (filepath == NULL) return NONE_VAL;

    // 1. Check if GGUF format
    if (hasModelExt(filepath, ".gguf")) {
        FILE* f = fopen(filepath, "rb");
        if (f) {
            uint32_t magic = 0, version = 0;
            uint64_t tensorCount = 0, metadataCount = 0;
            if (fread(&magic, sizeof(uint32_t), 1, f) == 1 && magic == GGUF_MAGIC &&
                fread(&version, sizeof(uint32_t), 1, f) == 1 &&
                fread(&tensorCount, sizeof(uint64_t), 1, f) == 1 &&
                fread(&metadataCount, sizeof(uint64_t), 1, f) == 1) {
                fseek(f, 0, SEEK_END);
                long fsz = ftell(f);
                fclose(f);

                ObjDict* info = newDict();
                push(OBJ_VAL(info));
                DICT_SET_SS(info, keyStr("format"), OBJ_VAL(keyStr("gguf")));
                DICT_SET_SS(info, keyStr("magic"), OBJ_VAL(keyStr("GGUF")));
                dictSetRooted(info, OBJ_VAL(keyStr("version")), INT_VAL(version));
                dictSetRooted(info, OBJ_VAL(keyStr("tensor_count")), INT_VAL((int)tensorCount));
                dictSetRooted(info, OBJ_VAL(keyStr("metadata_count")), INT_VAL((int)metadataCount));
                dictSetRooted(info, OBJ_VAL(keyStr("file_size")), NUMBER_VAL((double)fsz));
                return pop();
            }
            fclose(f);
        }
    }

    // 2. Check if SafeTensors format (.safetensors)
    if (hasModelExt(filepath, ".safetensors")) {
        FILE* f = fopen(filepath, "rb");
        if (f) {
            uint8_t magic[8];
            if (fread(magic, 1, 8, f) == 8) {
                fseek(f, 0, SEEK_END);
                long fsz = ftell(f);
                fseek(f, 8, SEEK_SET);

                if (memcmp(magic, "SAFETENS", 8) == 0) {
                    uint32_t count = 0;
                    if (fread(&count, sizeof(uint32_t), 1, f) == 1) {
                        fclose(f);
                        ObjDict* info = newDict();
                        push(OBJ_VAL(info));
                        DICT_SET_SS(info, keyStr("format"), OBJ_VAL(keyStr("safetensors")));
                        dictSetRooted(info, OBJ_VAL(keyStr("tensor_count")), INT_VAL(count));
                        dictSetRooted(info, OBJ_VAL(keyStr("file_size")), NUMBER_VAL((double)fsz));
                        return pop();
                    }
                } else {
                    uint64_t headerLen = 0;
                    memcpy(&headerLen, magic, 8);
                    if (headerLen > 0 && headerLen < 64 * 1024 * 1024) {
                        char* jsonBuf = (char*)malloc((size_t)headerLen + 1);
                        if (jsonBuf && fread(jsonBuf, 1, (size_t)headerLen, f) == headerLen) {
                            jsonBuf[headerLen] = '\0';
                            fclose(f);
                            uint32_t tCount = 0;
                            uint64_t totalParams = 0;
                            char dtypesBuf[256] = {0};
                            parseSafetensorsHeaderInfo(jsonBuf, headerLen, &tCount, &totalParams, dtypesBuf, sizeof(dtypesBuf));
                            free(jsonBuf);

                            ObjDict* info = newDict();
                            push(OBJ_VAL(info));
                            DICT_SET_SS(info, keyStr("format"), OBJ_VAL(keyStr("safetensors")));
                            dictSetRooted(info, OBJ_VAL(keyStr("header_bytes")), NUMBER_VAL((double)headerLen));
                            dictSetRooted(info, OBJ_VAL(keyStr("tensor_count")), INT_VAL(tCount));
                            dictSetRooted(info, OBJ_VAL(keyStr("total_parameters")), NUMBER_VAL((double)totalParams));
                            DICT_SET_SS(info, keyStr("dtypes"), OBJ_VAL(keyStr(dtypesBuf[0] ? dtypesBuf : "F32")));
                            dictSetRooted(info, OBJ_VAL(keyStr("file_size")), NUMBER_VAL((double)fsz));
                            return pop();
                        }
                        if (jsonBuf) free(jsonBuf);
                    }
                }
            }
            fclose(f);
        }
    }

    // 3. Check if ONNX format (.onnx)
    if (hasModelExt(filepath, ".onnx")) {
        char errBuf[256];
        Value loaded = onnxImportFile(filepath, errBuf, sizeof(errBuf));
        if (!IS_NONE(loaded) && IS_DICT(loaded)) {
            ObjDict* mDict = AS_DICT(loaded);
            uint32_t tCount = 0;
            uint64_t totalParams = 0;
            uint32_t layerCount = 0;

            Value sdVal;
            if (dictGetByCString(mDict, "state_dict", &sdVal) && IS_DICT(sdVal)) {
                ObjDict* sd = AS_DICT(sdVal);
                for (int i = 0; i < sd->capacity; i++) {
                    if (sd->entries[i].isOccupied && !sd->entries[i].isTombstone) {
                        tCount++;
                        if (IS_TENSOR(sd->entries[i].value)) {
                            totalParams += (uint64_t)AS_TENSOR(sd->entries[i].value)->totalElements;
                        }
                    }
                }
            }
            Value lVal;
            if (dictGetByCString(mDict, "layers", &lVal) && IS_LIST(lVal)) {
                layerCount = (uint32_t)AS_LIST(lVal)->items.count;
            }

            long fsz = 0;
            FILE* f = fopen(filepath, "rb");
            if (f) {
                fseek(f, 0, SEEK_END);
                fsz = ftell(f);
                fclose(f);
            }

            ObjDict* info = newDict();
            push(OBJ_VAL(info));
            DICT_SET_SS(info, keyStr("format"), OBJ_VAL(keyStr("onnx")));
            dictSetRooted(info, OBJ_VAL(keyStr("tensor_count")), INT_VAL(tCount));
            dictSetRooted(info, OBJ_VAL(keyStr("total_parameters")), NUMBER_VAL((double)totalParams));
            dictSetRooted(info, OBJ_VAL(keyStr("layer_count")), INT_VAL(layerCount));
            dictSetRooted(info, OBJ_VAL(keyStr("file_size")), NUMBER_VAL((double)fsz));
            return pop();
        }
    }

    // 4. Check if Apple MLX directory (contains config.json)
    {
        char cfgPath[512];
        snprintf(cfgPath, sizeof(cfgPath), "%s/config.json", filepath);
        FILE* fCfg = fopen(cfgPath, "rb");
        if (fCfg) {
            fseek(fCfg, 0, SEEK_END);
            long cfgLen = ftell(fCfg);
            fseek(fCfg, 0, SEEK_SET);
            char* cfgBuf = (char*)malloc((size_t)cfgLen + 1);
            if (cfgBuf && fread(cfgBuf, 1, (size_t)cfgLen, fCfg) == (size_t)cfgLen) {
                cfgBuf[cfgLen] = '\0';
                fclose(fCfg);

                ObjDict* info = newDict();
                push(OBJ_VAL(info));
                DICT_SET_SS(info, keyStr("format"), OBJ_VAL(keyStr("mlx")));

                // Scan weights safetensors in mlx directory
                char stPath[512];
                snprintf(stPath, sizeof(stPath), "%s/model.safetensors", filepath);
                FILE* fSt = fopen(stPath, "rb");
                if (!fSt) {
                    snprintf(stPath, sizeof(stPath), "%s/weights.safetensors", filepath);
                    fSt = fopen(stPath, "rb");
                }
                if (fSt) {
                    uint8_t hMagic[8];
                    if (fread(hMagic, 1, 8, fSt) == 8) {
                        uint64_t hLen = 0;
                        memcpy(&hLen, hMagic, 8);
                        if (hLen > 0 && hLen < 64 * 1024 * 1024) {
                            char* jBuf = (char*)malloc((size_t)hLen + 1);
                            if (jBuf && fread(jBuf, 1, (size_t)hLen, fSt) == hLen) {
                                jBuf[hLen] = '\0';
                                uint32_t tCount = 0;
                                uint64_t totalParams = 0;
                                char dtBuf[64] = {0};
                                parseSafetensorsHeaderInfo(jBuf, hLen, &tCount, &totalParams, dtBuf, sizeof(dtBuf));
                                dictSetRooted(info, OBJ_VAL(keyStr("tensor_count")), INT_VAL(tCount));
                                dictSetRooted(info, OBJ_VAL(keyStr("total_parameters")), NUMBER_VAL((double)totalParams));
                                free(jBuf);
                            }
                        }
                    }
                    fclose(fSt);
                }
                free(cfgBuf);
                return pop();
            }
            if (cfgBuf) free(cfgBuf);
            fclose(fCfg);
        }
    }

    // 5. Default Native Rudy RMDL binary model (.rmdl)
    FILE* f = fopen(filepath, "rb");
    if (!f) return NONE_VAL;

    RmdlHeader header;
    if (fread(&header, sizeof(RmdlHeader), 1, f) != 1 || memcmp(header.magic, RMDL_MAGIC, 4) != 0) {
        fclose(f);
        return NONE_VAL;
    }

    char* metaBuf = (char*)malloc((size_t)header.metadataLen + 1);
    if (metaBuf) {
        size_t metaGot = 0;
        if (header.metadataLen > 0) {
            metaGot = fread(metaBuf, 1, (size_t)header.metadataLen, f);
        }
        /* Task 51: terminate unconditionally - with metadataLen == 0 the
         * old guard skipped the write and left the malloc(1) buffer
         * uninitialized, so keyStr(metaBuf) strlen-read past the
         * allocation (ASan heap-buffer-overflow in rmdlGetModelInfo,
         * found by the asan-fix1 gate sweep at testRmdlNoExecSuite). */
        metaBuf[metaGot] = '\0';
    }
    fclose(f);

    ObjDict* info = newDict();
    push(OBJ_VAL(info));
    DICT_SET_SS(info, keyStr("format"), OBJ_VAL(keyStr("rmdl")));
    DICT_SET_SS(info, keyStr("magic"), OBJ_VAL(keyStr("RMDL")));
    dictSetRooted(info, OBJ_VAL(keyStr("version")), INT_VAL(header.version));
    dictSetRooted(info, OBJ_VAL(keyStr("flags")), INT_VAL(header.flags));
    DICT_SET_SS(info, keyStr("precision"), OBJ_VAL(keyStr(rmdlFlagToString(header.flags))));
    dictSetRooted(info, OBJ_VAL(keyStr("layer_count")), INT_VAL(header.layerCount));
    dictSetRooted(info, OBJ_VAL(keyStr("tensor_count")), INT_VAL(header.tensorCount));
    dictSetRooted(info, OBJ_VAL(keyStr("total_parameters")), NUMBER_VAL((double)header.totalElements));
    dictSetRooted(info, OBJ_VAL(keyStr("weights_bytes")), NUMBER_VAL((double)header.weightsLen));
    dictSetRooted(info, OBJ_VAL(keyStr("timestamp")), NUMBER_VAL((double)header.timestamp));

    if (metaBuf) {
        DICT_SET_SS(info, keyStr("metadata_raw"), OBJ_VAL(keyStr(metaBuf)));
        free(metaBuf);
    }

    return pop();
}

// ============================================================================
// 4. Native Rudy Bindings (torch.export_model, torch.load_model, etc.)
// ============================================================================

Value torchExportModelNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_DICT(args[0]) || !IS_STRING(args[1])) {
        runtimeError("torch.export_model(model, filepath, [meta_dict/options], [precision]) requires model dict and string path.");
        return BOOL_VAL(false);
    }
    ObjDict* model = AS_DICT(args[0]);
    const char* filepath = AS_CSTRING(args[1]);
    ObjDict* meta = NULL;
    uint32_t flags = 0;
    const char* precStr = NULL;
    bool dynamicAxes = false;
    const char* loraPath = NULL;
    float loraScale = 1.0f;

    if (argCount >= 3) {
        if (IS_DICT(args[2])) {
            meta = AS_DICT(args[2]);
            Value v;
            if (dictGetByCString(meta, "precision", &v) && IS_STRING(v)) precStr = AS_CSTRING(v);
            if (dictGetByCString(meta, "dynamic_axes", &v) && IS_BOOL(v)) dynamicAxes = AS_BOOL(v);
            if (dictGetByCString(meta, "lora", &v) && IS_STRING(v)) loraPath = AS_CSTRING(v);
            if (dictGetByCString(meta, "lora_scale", &v) && IS_NUMBER(v)) loraScale = (float)AS_NUMBER(v);
            if (argCount >= 4 && IS_STRING(args[3])) {
                precStr = AS_CSTRING(args[3]);
                flags = parsePrecisionFlag(precStr);
            }
        } else if (IS_STRING(args[2])) {
            precStr = AS_CSTRING(args[2]);
            flags = parsePrecisionFlag(precStr);
            if (argCount >= 4 && IS_BOOL(args[3])) {
                dynamicAxes = AS_BOOL(args[3]);
            }
        }
    }
    if (precStr && flags == 0) {
        flags = parsePrecisionFlag(precStr);
    }

    // 1. Check if ONNX format (.onnx)
    if (hasModelExt(filepath, ".onnx")) {
        char tmpRmdl[512];
        if (!rudyReserveTempPathBeside(filepath, "tmp_exp", ".rmdl", tmpRmdl, sizeof(tmpRmdl))) return BOOL_VAL(false);
        if (!rmdlExportModelEx(model, tmpRmdl, meta, flags)) {
            remove(tmpRmdl);
            return BOOL_VAL(false);
        }
        bool ok = convertRmdlToOnnxEx2(tmpRmdl, filepath, loraPath, loraScale, dynamicAxes);
        remove(tmpRmdl);
        return BOOL_VAL(ok);
    }
    // 2. Check if SafeTensors format (.safetensors)
    else if (hasModelExt(filepath, ".safetensors")) {
        char tmpRmdl[512];
        if (!rudyReserveTempPathBeside(filepath, "tmp_exp", ".rmdl", tmpRmdl, sizeof(tmpRmdl))) return BOOL_VAL(false);
        if (!rmdlExportModelEx(model, tmpRmdl, meta, flags)) {
            remove(tmpRmdl);
            return BOOL_VAL(false);
        }
        RmdlToSafetensorsStats st;
        memset(&st, 0, sizeof(st));
        bool ok = convertRmdlToSafetensorsEx(tmpRmdl, filepath, precStr ? precStr : "bf16", loraPath, loraScale, 0, &st);
        remove(tmpRmdl);
        return BOOL_VAL(ok);
    }
    // 3. Check if GGUF format (.gguf)
    else if (hasModelExt(filepath, ".gguf")) {
        RmdlToGgufStats st;
        memset(&st, 0, sizeof(st));
        bool ok = exportDictToGguf(model, filepath, precStr ? precStr : "q8_0", meta, &st);
        if (!ok) {
            char tmpRmdl[512];
            if (!rudyReserveTempPathBeside(filepath, "tmp_exp", ".rmdl", tmpRmdl, sizeof(tmpRmdl))) return BOOL_VAL(false);
            if (rmdlExportModelEx(model, tmpRmdl, meta, flags)) {
                ok = convertRmdlToGgufEx(tmpRmdl, filepath, precStr ? precStr : "q8_0", loraPath, loraScale, &st);
                remove(tmpRmdl);
            }
        }
        return BOOL_VAL(ok);
    }
    // 4. Check if Apple MLX directory (ends in / or \ or .mlx)
    else {
        size_t fLen = strlen(filepath);
        if ((fLen > 0 && (filepath[fLen - 1] == '/' || filepath[fLen - 1] == '\\')) || hasModelExt(filepath, ".mlx")) {
            char tmpRmdl[512];
            if (!rudyReserveTempPathBeside(filepath, "tmp_exp", ".rmdl", tmpRmdl, sizeof(tmpRmdl))) return BOOL_VAL(false);
            if (!rmdlExportModelEx(model, tmpRmdl, meta, flags)) {
                remove(tmpRmdl);
                return BOOL_VAL(false);
            }
            RmdlToMlxStats st;
            memset(&st, 0, sizeof(st));
            bool ok = convertRmdlToMlxEx(tmpRmdl, filepath, precStr ? precStr : "bf16", loraPath, loraScale, &st);
            remove(tmpRmdl);
            return BOOL_VAL(ok);
        }
        // 5. Default Native Rudy RMDL binary container
        bool ok = rmdlExportModelEx(model, filepath, meta, flags);
        return BOOL_VAL(ok);
    }
}

Value torchLoadModelNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("torch.load_model(filepath, [gpu_or_options], [options]) requires a string path.");
        return NONE_VAL;
    }
    const char* filepath = AS_CSTRING(args[0]);
    Value loaded = NONE_VAL;

    bool useGpu = true;
    int nGpuLayers = 99;
    int nCtx = 4096;
    int nBatch = 512;
    int nThreads = 0;
    double temp = 0.7;
    double topP = 0.9;
    int topK = 40;
    double minP = 0.05;
    double repPenalty = 1.1;
    bool fastPath = true;
    float neuronSparsity = 0.0f;
    uint64_t layerSkipMask = 0;
    int layerSkipInterval = 0;
    int earlyExitLayer = 0;

    if (argCount >= 2) {
        if (IS_BOOL(args[1])) {
            useGpu = AS_BOOL(args[1]);
            nGpuLayers = useGpu ? 99 : 0;
        } else if (IS_DICT(args[1])) {
            ObjDict* opt = AS_DICT(args[1]);
            Value v;
            if (dictGetByCString(opt, "gpu", &v) && IS_BOOL(v)) {
                useGpu = AS_BOOL(v);
                nGpuLayers = useGpu ? 99 : 0;
            }
            if (dictGetByCString(opt, "use_gpu", &v) && IS_BOOL(v)) {
                useGpu = AS_BOOL(v);
                nGpuLayers = useGpu ? 99 : 0;
            }
            if ((dictGetByCString(opt, "gpu_layers", &v) || dictGetByCString(opt, "n_gpu_layers", &v)) && (IS_INT(v) || IS_NUMBER(v))) {
                nGpuLayers = (int)AS_NUMBER(v);
                useGpu = (nGpuLayers > 0);
            }
            if ((dictGetByCString(opt, "ctx", &v) || dictGetByCString(opt, "n_ctx", &v) || dictGetByCString(opt, "context_size", &v)) && (IS_INT(v) || IS_NUMBER(v))) {
                nCtx = (int)AS_NUMBER(v);
            }
            if ((dictGetByCString(opt, "batch", &v) || dictGetByCString(opt, "n_batch", &v)) && (IS_INT(v) || IS_NUMBER(v))) {
                nBatch = (int)AS_NUMBER(v);
            }
            if ((dictGetByCString(opt, "threads", &v) || dictGetByCString(opt, "n_threads", &v)) && (IS_INT(v) || IS_NUMBER(v))) {
                nThreads = (int)AS_NUMBER(v);
            }
            if ((dictGetByCString(opt, "temp", &v) || dictGetByCString(opt, "temperature", &v)) && (IS_INT(v) || IS_NUMBER(v))) {
                temp = AS_NUMBER(v);
            }
            if (dictGetByCString(opt, "top_p", &v) && (IS_INT(v) || IS_NUMBER(v))) {
                topP = AS_NUMBER(v);
            }
            if (dictGetByCString(opt, "top_k", &v) && (IS_INT(v) || IS_NUMBER(v))) {
                topK = (int)AS_NUMBER(v);
            }
            if (dictGetByCString(opt, "min_p", &v) && (IS_INT(v) || IS_NUMBER(v))) {
                minP = AS_NUMBER(v);
            }
            if ((dictGetByCString(opt, "repeat_penalty", &v) || dictGetByCString(opt, "repetition_penalty", &v)) && (IS_INT(v) || IS_NUMBER(v))) {
                repPenalty = AS_NUMBER(v);
            }
            if (dictGetByCString(opt, "fast_path", &v) && IS_BOOL(v)) {
                fastPath = AS_BOOL(v);
            }
            if ((dictGetByCString(opt, "neuron_sparsity", &v) || dictGetByCString(opt, "sparsity_threshold", &v)) && (IS_INT(v) || IS_NUMBER(v))) {
                neuronSparsity = (float)AS_NUMBER(v);
            }
            if (dictGetByCString(opt, "layer_skip_mask", &v) && (IS_INT(v) || IS_NUMBER(v))) {
                layerSkipMask = (uint64_t)AS_NUMBER(v);
            }
            if ((dictGetByCString(opt, "layer_skip_interval", &v) || dictGetByCString(opt, "layer_skip", &v)) && (IS_INT(v) || IS_NUMBER(v))) {
                layerSkipInterval = (int)AS_NUMBER(v);
            }
            if (dictGetByCString(opt, "early_exit_layer", &v) && (IS_INT(v) || IS_NUMBER(v))) {
                earlyExitLayer = (int)AS_NUMBER(v);
            }
        }
    }
    /* Compatibility: torch.load_model(path, gpu_bool, options_dict).
     * The historical parser only consumed args[1], so callers using a bool
     * followed by a config dict silently ran with default context/batch/thread
     * settings. Parse args[2] as an explicit override without changing the
     * existing dict-in-args[1] form. */
    if (argCount >= 3 && IS_DICT(args[2])) {
        ObjDict* opt = AS_DICT(args[2]);
        Value v;

        if (dictGetByCString(opt, "gpu", &v) && IS_BOOL(v)) {
            useGpu = AS_BOOL(v);
            nGpuLayers = useGpu ? 99 : 0;
        }
        if (dictGetByCString(opt, "use_gpu", &v) && IS_BOOL(v)) {
            useGpu = AS_BOOL(v);
            nGpuLayers = useGpu ? 99 : 0;
        }
        if ((dictGetByCString(opt, "gpu_layers", &v) ||
             dictGetByCString(opt, "n_gpu_layers", &v)) &&
            (IS_INT(v) || IS_NUMBER(v))) {
            nGpuLayers = (int)AS_NUMBER(v);
            useGpu = (nGpuLayers > 0);
        }
        if ((dictGetByCString(opt, "ctx", &v) ||
             dictGetByCString(opt, "n_ctx", &v) ||
             dictGetByCString(opt, "context_size", &v)) &&
            (IS_INT(v) || IS_NUMBER(v))) {
            nCtx = (int)AS_NUMBER(v);
        }
        if ((dictGetByCString(opt, "batch", &v) ||
             dictGetByCString(opt, "n_batch", &v)) &&
            (IS_INT(v) || IS_NUMBER(v))) {
            nBatch = (int)AS_NUMBER(v);
        }
        if ((dictGetByCString(opt, "threads", &v) ||
             dictGetByCString(opt, "n_threads", &v)) &&
            (IS_INT(v) || IS_NUMBER(v))) {
            nThreads = (int)AS_NUMBER(v);
        }
        if ((dictGetByCString(opt, "temp", &v) ||
             dictGetByCString(opt, "temperature", &v)) &&
            (IS_INT(v) || IS_NUMBER(v))) {
            temp = AS_NUMBER(v);
        }
        if (dictGetByCString(opt, "top_p", &v) &&
            (IS_INT(v) || IS_NUMBER(v))) {
            topP = AS_NUMBER(v);
        }
        if (dictGetByCString(opt, "top_k", &v) &&
            (IS_INT(v) || IS_NUMBER(v))) {
            topK = (int)AS_NUMBER(v);
        }
        if (dictGetByCString(opt, "min_p", &v) &&
            (IS_INT(v) || IS_NUMBER(v))) {
            minP = AS_NUMBER(v);
        }
        if ((dictGetByCString(opt, "repeat_penalty", &v) ||
             dictGetByCString(opt, "repetition_penalty", &v)) &&
            (IS_INT(v) || IS_NUMBER(v))) {
            repPenalty = AS_NUMBER(v);
        }
        if (dictGetByCString(opt, "fast_path", &v) && IS_BOOL(v)) {
            fastPath = AS_BOOL(v);
        }
        if ((dictGetByCString(opt, "neuron_sparsity", &v) ||
             dictGetByCString(opt, "sparsity_threshold", &v)) &&
            (IS_INT(v) || IS_NUMBER(v))) {
            neuronSparsity = (float)AS_NUMBER(v);
        }
        if (dictGetByCString(opt, "layer_skip_mask", &v) &&
            (IS_INT(v) || IS_NUMBER(v))) {
            layerSkipMask = (uint64_t)AS_NUMBER(v);
        }
        if ((dictGetByCString(opt, "layer_skip_interval", &v) ||
             dictGetByCString(opt, "layer_skip", &v)) &&
            (IS_INT(v) || IS_NUMBER(v))) {
            layerSkipInterval = (int)AS_NUMBER(v);
        }
        if (dictGetByCString(opt, "early_exit_layer", &v) &&
            (IS_INT(v) || IS_NUMBER(v))) {
            earlyExitLayer = (int)AS_NUMBER(v);
        }
    }

    if (nThreads <= 0) {
        nThreads = getHardwareThreadCount();
    }

    // 1. Check if ONNX format (.onnx)
    if (hasModelExt(filepath, ".onnx")) {
        char errBuf[256];
        loaded = onnxImportFile(filepath, errBuf, sizeof(errBuf));
        if (IS_NONE(loaded)) {
            runtimeError("torch.load_model failed to load ONNX file '%s': %s", filepath, errBuf[0] ? errBuf : "invalid model");
            return NONE_VAL;
        }
    }
    // 2. Check if SafeTensors format (.safetensors)
    else if (hasModelExt(filepath, ".safetensors")) {
        char dirBuf[512];
        strncpy(dirBuf, filepath, sizeof(dirBuf) - 1);
        dirBuf[sizeof(dirBuf) - 1] = '\0';
        char* lastSlash = strrchr(dirBuf, '/');
        if (!lastSlash) lastSlash = strrchr(dirBuf, '\\');
        char configPath[512];
        if (lastSlash) {
            *lastSlash = '\0';
            snprintf(configPath, sizeof(configPath), "%s/config.json", dirBuf);
        } else {
            snprintf(configPath, sizeof(configPath), "config.json");
        }

        FILE* fCfg = fopen(configPath, "rb");
        bool convertedTransformer = false;
        if (fCfg) {
            fclose(fCfg);
            char tmpRmdl[512];
            if (!rudyReserveTempPathBeside(filepath, "tmp_st", ".rmdl", tmpRmdl, sizeof(tmpRmdl))) tmpRmdl[0] = '\0';
            MlxConvertStats st;
            memset(&st, 0, sizeof(st));
            if (convertMlxToRmdl(filepath, tmpRmdl, "q4_k_m", 0, &st)) {
                loaded = rmdlLoadModel(tmpRmdl);
                remove(tmpRmdl);
                if (!IS_NONE(loaded)) {
                    convertedTransformer = true;
                }
            } else {
                remove(tmpRmdl);
            }
        }

        if (!convertedTransformer) {
            Value rawLoaded = safetensorsLoadNative(1, args);
            if (IS_DICT(rawLoaded)) {
                ObjDict* stDict = AS_DICT(rawLoaded);
                ObjDict* modelDict = newDict();
                push(OBJ_VAL(modelDict));
                dictSetByCString(modelDict, "type", OBJ_VAL(copyCString("Module")));
                dictSetByCString(modelDict, "source", OBJ_VAL(copyCString("safetensors")));
                dictSetByCString(modelDict, "source_path", OBJ_VAL(copyString(filepath, (int)strlen(filepath))));
                dictSetByCString(modelDict, "state_dict", rawLoaded);
                for (int i = 0; i < stDict->capacity; i++) {
                    if (stDict->entries[i].isOccupied && !stDict->entries[i].isTombstone) {
                        dictSet(modelDict, stDict->entries[i].key, stDict->entries[i].value);
                    }
                }
                pop();
                loaded = OBJ_VAL(modelDict);
            } else {
                loaded = rawLoaded;
            }
        }
    }
    // 3. Check if GGUF format (.gguf) - Direct In-Place Memory-Mapped (Zero Convert, Zero Disk Temp Files)
    else if (hasModelExt(filepath, ".gguf")) {
        int nGpu = useGpu ? nGpuLayers : 0;
        ObjLlamaModel* lModel = newLlamaModel(filepath, nGpu);
        if (lModel && lModel->nativeModel) {
            ObjLlamaContext* lCtx = newLlamaContext(lModel, nCtx, nBatch, nThreads, temp, topP, topK, minP, repPenalty);
            ObjDict* mDict = newDict();
            push(OBJ_VAL(mDict));
            dictSetByCString(mDict, "type", OBJ_VAL(copyCString("GGUFModule")));
            dictSetByCString(mDict, "format", OBJ_VAL(copyCString("gguf")));
            dictSetByCString(mDict, "source", OBJ_VAL(copyCString("gguf_inplace")));
            dictSetByCString(mDict, "source_path", OBJ_VAL(copyString(filepath, (int)strlen(filepath))));
            dictSetByCString(mDict, "use_gpu", BOOL_VAL(useGpu));
            dictSetByCString(mDict, "gpu_layers", INT_VAL(nGpu));
            dictSetByCString(mDict, "n_ctx", INT_VAL(nCtx));
            dictSetByCString(mDict, "n_batch", INT_VAL(nBatch));
            dictSetByCString(mDict, "n_threads", INT_VAL(nThreads));
            dictSetByCString(mDict, "fast_path", BOOL_VAL(fastPath));
            dictSetByCString(mDict, "__llama_model__", OBJ_VAL(lModel));
            if (lCtx) dictSetByCString(mDict, "__llama_ctx__", OBJ_VAL(lCtx));
            pop();
            loaded = OBJ_VAL(mDict);
        } else {
            // Fallback for non-standard / custom synthetic GGUF architectures (e.g. 'transformer')
            char tmpRmdl[512];
            if (!rudyReserveTempPathBeside(filepath, "tmp_gguf", ".rmdl", tmpRmdl, sizeof(tmpRmdl))) tmpRmdl[0] = '\0';
            GgufConvertStats st;
            memset(&st, 0, sizeof(st));
            if (convertGgufToRmdl(filepath, tmpRmdl, "q4_k_m", 0, &st)) {
                loaded = rmdlLoadModel(tmpRmdl);
                remove(tmpRmdl);
            } else {
                remove(tmpRmdl);
                runtimeError("torch.load_model failed to load GGUF model '%s'", filepath);
                return NONE_VAL;
            }
        }
    }
    // 4. Check if Apple MLX Directory (contains config.json)
    else {
        char testCfg[512];
        snprintf(testCfg, sizeof(testCfg), "%s/config.json", filepath);
        FILE* fTest = fopen(testCfg, "rb");
        if (fTest) {
            fclose(fTest);
            char tmpRmdl[512];
            if (!rudyReserveTempPathBeside(filepath, "tmp_mlx", ".rmdl", tmpRmdl, sizeof(tmpRmdl))) tmpRmdl[0] = '\0';
            MlxConvertStats st;
            memset(&st, 0, sizeof(st));
            if (convertMlxToRmdl(filepath, tmpRmdl, "q4_k_m", 0, &st)) {
                loaded = rmdlLoadModel(tmpRmdl);
                remove(tmpRmdl);
            } else {
                remove(tmpRmdl);
                runtimeError("torch.load_model failed to convert and load Apple MLX model from '%s'", filepath);
                return NONE_VAL;
            }
        } else {
            // 5. Native Rudy RMDL binary container
            loaded = rmdlLoadModel(filepath);
        }
    }

    if (IS_DICT(loaded)) {
        ObjDict* dict = AS_DICT(loaded);
        dictSetByCString(dict, "use_gpu", BOOL_VAL(useGpu));
        if (nCtx > 0) dictSetByCString(dict, "n_ctx", INT_VAL(nCtx));
        if (nThreads > 0) dictSetByCString(dict, "n_threads", INT_VAL(nThreads));
        dictSetByCString(dict, "fast_path", BOOL_VAL(fastPath));
        if (neuronSparsity > 0.0f) dictSetByCString(dict, "neuron_sparsity", NUMBER_VAL(neuronSparsity));
        if (layerSkipMask > 0) dictSetByCString(dict, "layer_skip_mask", INT_VAL(layerSkipMask));
        if (layerSkipInterval > 0) dictSetByCString(dict, "layer_skip_interval", INT_VAL(layerSkipInterval));
        if (earlyExitLayer > 0) dictSetByCString(dict, "early_exit_layer", INT_VAL(earlyExitLayer));

        // Eagerly instantiate Transformer context and prime GPU Resident CUDA Graph
        // This eliminates the 0.5s lazy load latency spike on the first inference turn.
        Value typeVal;
        if (dictGetByCString(dict, "type", &typeVal) && IS_STRING(typeVal) &&
            strcmp(AS_CSTRING(typeVal), "Sequential") == 0) {
            Value ctxVal;
            if (!dictGetByCString(dict, "__rmdl_ctx__", &ctxVal)) {
                RmdlTransformerContext* ctx = rmdlTransformerCreate(dict, nCtx > 0 ? nCtx : 4096);
                if (ctx != NULL) {
                    dictSetByCString(dict, "__rmdl_ctx__", INT_VAL((uintptr_t)ctx));
                    dictSetByCString(dict, "gpu_tensors", INT_VAL(ctx->n_gpu_tensors));
                    dictSetByCString(dict, "cpu_tensors", INT_VAL(ctx->n_cpu_tensors));
                }
            }
        }
    }
    return loaded;
}

Value torchLoadModelMmapNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("torch.load_model_mmap(filepath) requires a string path.");
        return NONE_VAL;
    }
    return rmdlLoadModelMmap(AS_CSTRING(args[0]));
}

Value torchCloseModelNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_DICT(args[0])) {
        runtimeError("torch.close_model(model) requires a model dict.");
        return BOOL_VAL(false);
    }
    ObjDict* modelDict = AS_DICT(args[0]);
    bool ok = false;

    // 1. Free RMDL Transformer Context & GPU VRAM if present
    Value ctxVal;
    if (dictGetByCString(modelDict, "__rmdl_ctx__", &ctxVal) && IS_INT(ctxVal)) {
        RmdlTransformerContext* ctx = (RmdlTransformerContext*)(uintptr_t)AS_INT(ctxVal);
        if (ctx) {
            rmdlTransformerFree(ctx);
            dictSetByCString(modelDict, "__rmdl_ctx__", NONE_VAL);
            ok = true;
        }
    }

    // 2. Free GGUF Llama Context if present
    Value lCtxVal;
    if (dictGetByCString(modelDict, "__llama_ctx__", &lCtxVal) && IS_OBJ(lCtxVal)) {
        ObjLlamaContext* lCtx = (ObjLlamaContext*)AS_OBJ(lCtxVal);
        closeLlamaContext(lCtx);
        dictSetByCString(modelDict, "__llama_ctx__", NONE_VAL);
        ok = true;
    }

    // 3. Free GGUF Llama Model if present
    Value lModelVal;
    if (dictGetByCString(modelDict, "__llama_model__", &lModelVal) && IS_OBJ(lModelVal)) {
        ObjLlamaModel* lModel = (ObjLlamaModel*)AS_OBJ(lModelVal);
        closeLlamaModel(lModel);
        dictSetByCString(modelDict, "__llama_model__", NONE_VAL);
        ok = true;
    }

    // 4. Free GPU tensors in state_dict if present
    Value stVal;
    if (dictGetByCString(modelDict, "state_dict", &stVal) && IS_DICT(stVal)) {
        ObjDict* st = AS_DICT(stVal);
        for (int i = 0; i < st->capacity; i++) {
            if (st->entries[i].isOccupied && !st->entries[i].isTombstone && IS_TENSOR(st->entries[i].value)) {
                ObjTensor* t = AS_TENSOR(st->entries[i].value);
                if (t && t->gpuDevice) {
                    rmdlCudaFreeWeights(t->gpuDevice);
                    t->gpuDevice = NULL;
                }
            }
        }
    }

    // 5. Unmap mmap memory if mapped
    if (rmdlUnmapModel(modelDict)) {
        ok = true;
    }

    dictSetByCString(modelDict, "is_closed", BOOL_VAL(true));
    return BOOL_VAL(ok);
}

Value torchModelInfoNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("torch.model_info(filepath) requires a string path.");
        return NONE_VAL;
    }
    return rmdlGetModelInfo(AS_CSTRING(args[0]));
}

// ============================================================================
// 5. Native Rudy Model Compression & Quantization
// ============================================================================

bool rmdlCompressModel(const char* inputPath, const char* outputPath, uint32_t targetFlags) {
    if (inputPath == NULL || outputPath == NULL) return false;
    Value loaded = rmdlLoadModel(inputPath);
    if (IS_NONE(loaded) || !IS_DICT(loaded)) return false;
    ObjDict* model = AS_DICT(loaded);
    return rmdlExportModelEx(model, outputPath, NULL, targetFlags);
}

Value torchCompressModelNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("torch.compress_model(input_path, output_path, [precision='int4']) requires string paths.");
        return BOOL_VAL(false);
    }
    const char* inPath = AS_CSTRING(args[0]);
    const char* outPath = AS_CSTRING(args[1]);
    const char* precStr = (argCount >= 3 && IS_STRING(args[2])) ? AS_CSTRING(args[2]) : "int4";
    uint32_t flags = parsePrecisionFlag(precStr);
    bool ok = rmdlCompressModel(inPath, outPath, flags);
    return BOOL_VAL(ok);
}
