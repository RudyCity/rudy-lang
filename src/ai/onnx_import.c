// =============================================================================
// Lightweight ONNX (Protobuf) Importer — .onnx → Rudy model dict → .rmdl
// No external dependency: walks the protobuf wire format directly.
// =============================================================================
#include "rudy/ai/onnx_import.h"
#include "rudy/ai/ai_rmdl_lora.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/safe_arith.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/runtime/vm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* A GraphProto entry (node or initializer) costs at least a 1-byte field tag and
 * a 1-byte length prefix, so the graph byte count bounds how many entries a
 * real file can hold. The hard cap keeps a deliberately dense 2 GB graph from
 * turning into hundreds of millions of per-entry heap objects. */
#define ONNX_MAX_GRAPH_ENTRIES 1000000u
#define ONNX_MAX_DIMS 8

typedef struct { const uint8_t* p; const uint8_t* end; } PbBuf;

static bool pbVarint(PbBuf* b, uint64_t* out) {
    uint64_t v = 0; int shift = 0;
    while (b->p < b->end) {
        uint8_t byte = *b->p++;
        v |= (uint64_t)(byte & 0x7F) << shift;
        if (!(byte & 0x80)) { *out = v; return true; }
        shift += 7;
        if (shift >= 70) return false;
    }
    return false;
}

static bool pbTag(PbBuf* b, uint32_t* fieldNum, int* wireType) {
    uint64_t key;
    if (!pbVarint(b, &key)) return false;
    *fieldNum = (uint32_t)(key >> 3);
    *wireType = (int)(key & 0x7);
    return true;
}

static bool pbSub(PbBuf* b, PbBuf* sub) {
    uint64_t len;
    if (!pbVarint(b, &len)) return false;
    if ((uint64_t)(b->end - b->p) < len) return false;
    sub->p = b->p; sub->end = b->p + len; b->p += len;
    return true;
}

static char* pbString(PbBuf* b) {
    PbBuf sub;
    if (!pbSub(b, &sub)) return NULL;
    size_t len = (size_t)(sub.end - sub.p);
    char* s = (char*)malloc(len + 1);
    if (!s) return NULL;
    memcpy(s, sub.p, len); s[len] = '\0';
    return s;
}

static bool pbSkip(PbBuf* b, int wireType) {
    switch (wireType) {
        case 0: { uint64_t v; return pbVarint(b, &v); }
        case 1: if (b->end - b->p < 8) return false; b->p += 8; return true;
        case 2: { PbBuf sub; return pbSub(b, &sub); }
        case 5: if (b->end - b->p < 4) return false; b->p += 4; return true;
        default: return false;
    }
}

/* Appends one ONNX dim (int64 varint) to the shape table. A negative dim, a
 * dim that does not fit int64, or a rank beyond what we store would make every
 * later element-count decision meaningless, so refuse it at parse time. */
static bool pbAppendDim(uint64_t d, int64_t* shape, int* ndim, char* err, size_t errSz) {
    if (d > (uint64_t)INT64_MAX || *ndim >= ONNX_MAX_DIMS) {
        snprintf(err, errSz, "initializer has an invalid dim or rank > %d", ONNX_MAX_DIMS);
        return false;
    }
    shape[(*ndim)++] = (int64_t)d;
    return true;
}

// --- TensorProto: 1=dims, 2=data_type, 4=float_data, 8=name, 9=raw_data ------
static ObjTensor* parseTensorProto(PbBuf* tp, char* err, size_t errSz) {
    int ndim = 0;
    int64_t shape[ONNX_MAX_DIMS] = {0};
    int dataType = 1;
    PbBuf raw = {0, 0};
    PbBuf floatData = {0, 0};
    bool hasRaw = false, hasFloat = false;
    PbBuf cur = *tp;
    while (cur.p < cur.end) {
        uint32_t f; int w;
        if (!pbTag(&cur, &f, &w)) break;
        if (f == 1 && w == 0) {
            uint64_t d;
            if (!pbVarint(&cur, &d)) { snprintf(err, errSz, "initializer dims truncated"); return NULL; }
            if (!pbAppendDim(d, shape, &ndim, err, errSz)) return NULL;
        } else if (f == 1 && w == 2) {
            PbBuf sub, s2;
            if (!pbSub(&cur, &sub)) break;
            s2 = sub;
            while (s2.p < s2.end) {
                uint64_t d;
                if (!pbVarint(&s2, &d)) { snprintf(err, errSz, "initializer dims truncated"); return NULL; }
                if (!pbAppendDim(d, shape, &ndim, err, errSz)) return NULL;
            }
        } else if (f == 2 && w == 0) {
            uint64_t dt;
            pbVarint(&cur, &dt);
            dataType = (int)dt;
        } else if (f == 4 && w == 2) {
            if (!pbSub(&cur, &floatData)) break;
            hasFloat = true;
        } else if (f == 9 && w == 2) {
            if (!pbSub(&cur, &raw)) break;
            hasRaw = true;
        } else {
            if (!pbSkip(&cur, w)) break;
        }
    }
    if (ndim == 0) { snprintf(err, errSz, "initializer has no dims"); return NULL; }

    /* Element count: every dim product goes through rudy_ck_mul and must fit the
     * int64 element counter newTensor() uses before we hand the shape over. */
    size_t total = 1;
    for (int i = 0; i < ndim; i++) {
        if (!rudy_ck_mul(total, (size_t)shape[i], &total)) {
            snprintf(err, errSz, "initializer dims product overflows");
            return NULL;
        }
    }
    if (total > (size_t)INT64_MAX) {
        snprintf(err, errSz, "initializer has too many elements (%zu)", total);
        return NULL;
    }

    /* Payload selection and length check happen before the allocation: a tensor
     * that cannot be backed by the bytes actually present in the file is
     * rejected without allocating anything. */
    enum { PB_PAYLOAD_NONE = 0, PB_PAYLOAD_RAW, PB_PAYLOAD_FLOAT } payload = PB_PAYLOAD_NONE;
    size_t elemBytes = 0;
    size_t payloadAvail = 0;
    if (hasRaw && raw.end > raw.p) {
        if (dataType == 1) {        // float32
            elemBytes = 4;
        } else if (dataType == 11) { // double
            elemBytes = 8;
        } else if (dataType == 6) {  // int32
            elemBytes = 4;
        } else if (dataType == 7) {  // int64
            elemBytes = 8;
        } else {
            snprintf(err, errSz, "unsupported ONNX data_type %d", dataType);
            return NULL;
        }
        payload = PB_PAYLOAD_RAW;
        payloadAvail = (size_t)(raw.end - raw.p);
    } else if (hasFloat && floatData.end > floatData.p) {
        elemBytes = 4;
        payload = PB_PAYLOAD_FLOAT;
        payloadAvail = (size_t)(floatData.end - floatData.p);
    } else if (total > 0) {
        snprintf(err, errSz, "initializer has no data payload");
        return NULL;
    }
    if (payload != PB_PAYLOAD_NONE && total > 0 &&
        !rudy_count_ok((uint64_t)total, payloadAvail, elemBytes)) {
        snprintf(err, errSz, "initializer payload truncated (%zu bytes for %zu elements)",
                 payloadAvail, total);
        return NULL;
    }

    ObjTensor* t = newTensor(ndim, shape);
    if (!t) { snprintf(err, errSz, "tensor alloc failed"); return NULL; }
    if (t->data && total > 0) memset(t->data, 0, sizeof(double) * total);

    if (payload == PB_PAYLOAD_RAW) {
        if (dataType == 1) { // float32
            for (size_t i = 0; i < total; i++) {
                uint32_t bits = (uint32_t)raw.p[i * 4] | ((uint32_t)raw.p[i * 4 + 1] << 8) |
                                ((uint32_t)raw.p[i * 4 + 2] << 16) | ((uint32_t)raw.p[i * 4 + 3] << 24);
                float fv;
                memcpy(&fv, &bits, 4);
                t->data[i] = (double)fv;
            }
        } else if (dataType == 11) { // double
            for (size_t i = 0; i < total; i++) memcpy(&t->data[i], raw.p + i * 8, 8);
        } else if (dataType == 6) { // int32
            for (size_t i = 0; i < total; i++) {
                int32_t v = (int32_t)((uint32_t)raw.p[i * 4] | ((uint32_t)raw.p[i * 4 + 1] << 8) |
                                      ((uint32_t)raw.p[i * 4 + 2] << 16) | ((uint32_t)raw.p[i * 4 + 3] << 24));
                t->data[i] = (double)v;
            }
        } else if (dataType == 7) { // int64
            for (size_t i = 0; i < total; i++) memcpy(&t->data[i], raw.p + i * 8, 8);
        }
    } else if (payload == PB_PAYLOAD_FLOAT) {
        for (size_t i = 0; i < total; i++) {
            float fv;
            memcpy(&fv, floatData.p + i * 4, 4);
            t->data[i] = (double)fv;
        }
    }
    return t;
}

static const char* mapOpType(const char* op) {
    if (!op) return "Unknown";
    if (strcmp(op, "Gemm") == 0 || strcmp(op, "MatMul") == 0) return "Linear";
    if (strcmp(op, "Relu") == 0) return "ReLU";
    if (strcmp(op, "Sigmoid") == 0) return "Sigmoid";
    if (strcmp(op, "Tanh") == 0) return "Tanh";
    if (strcmp(op, "Softmax") == 0) return "Softmax";
    if (strcmp(op, "Conv") == 0) return "Conv2d";
    if (strcmp(op, "BatchNormalization") == 0) return "BatchNorm2d";
    if (strcmp(op, "LayerNormalization") == 0) return "LayerNorm";
    if (strcmp(op, "MaxPool") == 0) return "MaxPool2d";
    if (strcmp(op, "AveragePool") == 0) return "AvgPool2d";
    if (strcmp(op, "Flatten") == 0) return "Flatten";
    if (strcmp(op, "Dropout") == 0) return "Dropout";
    return op;
}

Value onnxImportFile(const char* onnxPath, char* errBuf, size_t errBufSize) {
    Value undef = NONE_VAL;
    if (errBuf && errBufSize) errBuf[0] = '\0';

    FILE* f = fopen(onnxPath, "rb");
    if (!f) { snprintf(errBuf, errBufSize, "cannot open %s", onnxPath); return undef; }
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsize <= 8 || fsize > 2147483647L) {
        fclose(f);
        snprintf(errBuf, errBufSize, "invalid ONNX file size %ld", fsize);
        return undef;
    }
    uint8_t* buf = (uint8_t*)malloc((size_t)fsize);
    if (!buf) { fclose(f); snprintf(errBuf, errBufSize, "OOM reading %ld bytes", fsize); return undef; }
    if (fread(buf, 1, (size_t)fsize, f) != (size_t)fsize) {
        fclose(f); free(buf);
        snprintf(errBuf, errBufSize, "short read");
        return undef;
    }
    fclose(f);

    PbBuf model = { buf, buf + fsize };
    PbBuf graph = {0, 0};
    bool foundGraph = false;
    while (model.p < model.end) {
        uint32_t fld; int w;
        if (!pbTag(&model, &fld, &w)) break;
        if (fld == 7 && w == 2) { // ModelProto.graph
            if (!pbSub(&model, &graph)) break;
            foundGraph = true;
        } else if (!pbSkip(&model, w)) {
            break;
        }
    }
    if (!foundGraph) {
        free(buf);
        snprintf(errBuf, errBufSize, "no ModelProto.graph (field 7) — not an ONNX file?");
        return undef;
    }

    /* Bound the per-entry work by the bytes the graph actually occupies. Every
     * node/initializer entry needs a tag and a length prefix, so graphBytes/2 is
     * a hard upper bound on the entry count; the absolute cap additionally stops
     * a dense 2 GB graph from exhausting memory with millions of tiny entries. */
    size_t graphBytes = (size_t)(graph.end - graph.p);
    size_t maxGraphEntries = graphBytes / 2 + 1;
    if (maxGraphEntries > ONNX_MAX_GRAPH_ENTRIES) maxGraphEntries = ONNX_MAX_GRAPH_ENTRIES;

    // GC anchor: keep everything reachable on the VM stack while building
    Value* stackBase = vm.stackTop;
    Value pathVal = OBJ_VAL(copyString(onnxPath, (int)strlen(onnxPath)));
    push(pathVal); // [path]
    ObjDict* modelDict = newDict();
    push(OBJ_VAL(modelDict)); // [path, model]

    // GraphProto: 1=node(rep), 2=name, 5=initializer(rep), 11=input, 12=output
    int initCount = 0, nodeCount = 0;
    ObjDict* stateDict = NULL;
    ObjList* layers = NULL;
    Value sdKey = OBJ_VAL(copyString("state_dict", 10));
    Value layersKey = OBJ_VAL(copyString("layers", 6));
    push(sdKey); push(layersKey); // [path, model, sdKey, layersKey]

    // Pass 1: initializers → state_dict + Linear/Bias layer entries
    PbBuf g1 = graph;
    while (g1.p < g1.end) {
        uint32_t fld; int w;
        if (!pbTag(&g1, &fld, &w)) break;
        if (fld == 5 && w == 2) {
            if ((size_t)(initCount + nodeCount) >= maxGraphEntries) {
                snprintf(errBuf, errBufSize, "graph declares more initializers/nodes than its size allows");
                goto fail;
            }
            PbBuf tp;
            if (!pbSub(&g1, &tp)) break;
            PbBuf tn = tp;
            char* name = NULL;
            while (tn.p < tn.end) {
                uint32_t f2; int w2;
                if (!pbTag(&tn, &f2, &w2)) break;
                if (f2 == 8 && w2 == 2) { name = pbString(&tn); break; }
                if (!pbSkip(&tn, w2)) break;
            }
            if (!name) continue;
            /* Anchor below the pair: peek(1)=name, peek(0)=tensor at dictSet. */
            if (stateDict == NULL) {
                stateDict = newDict();
                push(OBJ_VAL(stateDict)); // anchored until the end
                dictSet(modelDict, sdKey, OBJ_VAL(stateDict));
            }
            push(OBJ_VAL(copyString(name, (int)strlen(name)))); // [..., name]
            ObjTensor* t = parseTensorProto(&tp, errBuf, errBufSize);
            if (!t) { pop(); free(name); goto fail; }
            push(OBJ_VAL(t)); // [..., name, tensor]
            dictSet(stateDict, peek(1), peek(0)); // key = initializer name, value = tensor
            pop(); pop(); // tensor, name
            free(name);
            initCount++;
        } else if (fld == 1 && w == 2) {
            if ((size_t)(initCount + nodeCount) >= maxGraphEntries) {
                snprintf(errBuf, errBufSize, "graph declares more initializers/nodes than its size allows");
                goto fail;
            }
            PbBuf np;
            if (!pbSub(&g1, &np)) break;
            nodeCount++;
        } else if (!pbSkip(&g1, w)) {
            break;
        }
    }

    // Pass 2: graph NODES → Rudy layers in original graph order.
    // Gemm/MatMul layers get their weight attached from the initializer named
    // by input[1] (shape [out,in]); bias tensors stay in state_dict (bool flag
    // only) to avoid duplicate state_dict keys at export time.
    if (layers == NULL) {
        layers = newList();
        push(OBJ_VAL(layers));
        dictSet(modelDict, layersKey, OBJ_VAL(layers));
    }
    int layerIdx = 0;
    PbBuf g2 = graph;
    while (g2.p < g2.end) {
        uint32_t fld; int w;
        if (!pbTag(&g2, &fld, &w)) break;
        if (fld == 1 && w == 2) {
            PbBuf np;
            if (!pbSub(&g2, &np)) break;
            char* op = NULL;
            const char* ins[4] = {NULL, NULL, NULL, NULL};
            int nIn = 0;
            PbBuf nn = np;
            while (nn.p < nn.end) {
                uint32_t f2; int w2;
                if (!pbTag(&nn, &f2, &w2)) break;
                if (f2 == 4 && w2 == 2) {
                    if (!op) op = pbString(&nn);
                    else { char* d = pbString(&nn); free(d); }
                } else if (f2 == 1 && w2 == 2 && nIn < 4) {
                    ins[nIn++] = pbString(&nn);
                } else if (!pbSkip(&nn, w2)) {
                    break;
                }
            }
            if (!op) { for (int k = 0; k < nIn; k++) free((void*)ins[k]); continue; }
            push(OBJ_VAL(copyString(op, (int)strlen(op)))); // op anchor
            ObjDict* layer = newDict();
            push(OBJ_VAL(layer));
            const char* mapped = mapOpType(op);
            dictSetByCString(layer, "type", OBJ_VAL(copyString(mapped, (int)strlen(mapped))));
            dictSetByCString(layer, "onnx_op", OBJ_VAL(copyString(op, (int)strlen(op))));
            char lname[32];
            snprintf(lname, sizeof(lname), "onnx_%d", layerIdx++);
            dictSetByCString(layer, "name", OBJ_VAL(copyString(lname, (int)strlen(lname))));
            if ((strcmp(op, "Gemm") == 0 || strcmp(op, "MatMul") == 0) && stateDict != NULL) {
                Value wv;
                if (nIn >= 2 && ins[1] && dictGetByCString(stateDict, ins[1], &wv) && IS_TENSOR(wv)) {
                    ObjTensor* wt = AS_TENSOR(wv);
                    if (wt->ndim == 2) {
                        dictSetByCString(layer, "in_features", INT_VAL(wt->shape[1]));
                        dictSetByCString(layer, "out_features", INT_VAL(wt->shape[0]));
                        dictSetByCString(layer, "weight", wv);
                        Value bv;
                        dictSetByCString(layer, "bias",
                            BOOL_VAL(nIn >= 3 && ins[2] && dictGetByCString(stateDict, ins[2], &bv) && IS_TENSOR(bv)));
                    }
                }
            }
            listAppend(layers, OBJ_VAL(layer));
            pop(); pop(); // layer, op anchor
            free(op);
            for (int k = 0; k < nIn; k++) free((void*)ins[k]);
        } else if (!pbSkip(&g2, w)) {
            break;
        }
    }

    // Metadata / provenance
    dictSetByCString(modelDict, "type", OBJ_VAL(copyString("Module", 6)));
    dictSetByCString(modelDict, "source", OBJ_VAL(copyString("onnx", 4)));
    /* Captured path value, not peek(0): the layers anchor sits on top here, and
     * the stateDict anchor is only present when the graph has initializers. */
    dictSet(modelDict, OBJ_VAL(copyString("source_path", 11)), pathVal);
    dictSet(modelDict, OBJ_VAL(copyString("onnx_initializer_count", 22)), INT_VAL(initCount));
    dictSet(modelDict, OBJ_VAL(copyString("onnx_node_count", 15)), INT_VAL(nodeCount));
    dictSetByCString(modelDict, "framework", OBJ_VAL(copyString("RudyLang", 8)));
    dictSetByCString(modelDict, "version", OBJ_VAL(copyString(RUDY_VERSION, (int)strlen(RUDY_VERSION))));

    while (vm.stackTop > stackBase) pop();
    free(buf);
    return OBJ_VAL(modelDict);

fail:
    while (vm.stackTop > stackBase) pop();
    free(buf);
    return undef;
}

// --- CLI: `rudy onnx-to-rmdl <in.onnx> -o <out.rmdl>` ------------------------
int handleOnnxToRmdlCommand(int argc, const char** argv) {
    const char* inPath = NULL;
    const char* outPath = NULL;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--output") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: -o requires a path argument\n"); return 1; }
            outPath = argv[++i];
        } else if (argv[i][0] == '-') {
            fprintf(stderr, "Warning: unknown option '%s' ignored\n", argv[i]);
        } else if (inPath == NULL) {
            inPath = argv[i];
        } else {
            fprintf(stderr, "Error: unexpected positional argument '%s'\n", argv[i]);
            return 1;
        }
    }
    if (inPath == NULL) {
        fprintf(stderr, "Usage: rudy onnx-to-rmdl <model.onnx> -o <model.rmdl>\n");
        return 1;
    }
    if (outPath == NULL) {
        fprintf(stderr, "Error: output path required (-o <file.rmdl>). Refusing to overwrite the input.\n");
        return 1;
    }
    if (strcmp(inPath, outPath) == 0) {
        fprintf(stderr, "Error: output path equals input path — refusing to overwrite the input.\n");
        return 1;
    }

    char err[256];
    Value m = onnxImportFile(inPath, err, sizeof(err));
    if (IS_NONE(m)) {
        fprintf(stderr, "[ONNX IMPORT] FAILED: %s\n", err[0] ? err : "unknown error");
        return 1;
    }
    push(m); // GC anchor during export
    ObjDict* mDict = AS_DICT(m);
    bool ok = rmdlExportModelEx(mDict, outPath, NULL, RMDL_FLAG_FP32);
    pop();
    if (!ok) {
        fprintf(stderr, "[ONNX IMPORT] export to '%s' failed\n", outPath);
        return 1;
    }
    printf("[ONNX IMPORT] SUCCESS: '%s' -> '%s'\n", inPath, outPath);
    Value lv;
    int nLayers = 0;
    if (dictGetByCString(mDict, "layers", &lv) && IS_LIST(lv)) nLayers = (int)AS_LIST(lv)->items.count;
    printf("               %d graph layers mapped; initializer tensors preserved in state_dict\n", nLayers);
    printf("               Verify: rudy model info %s\n", outPath);
    return 0;
}

extern Value torchOnnxExportNative(int argCount, Value* args);

bool convertRmdlToOnnx(const char* rmdlPath, const char* onnxPath) {
    return convertRmdlToOnnxEx2(rmdlPath, onnxPath, NULL, 1.0f, false);
}

bool convertRmdlToOnnxEx(const char* rmdlPath, const char* onnxPath, const char* loraPath, float loraScale) {
    return convertRmdlToOnnxEx2(rmdlPath, onnxPath, loraPath, loraScale, false);
}

/* Byte size of the FP32 staging buffer used when fusing a LoRA adapter onto a
 * loaded tensor. totalElements comes from the model file, so the multiply is
 * overflow-checked before it reaches malloc (and a non-positive count is
 * rejected rather than cast to a huge size_t). */
static bool onnxTensorStagingBytes(int64_t totalElements, size_t* outBytes) {
    if (!outBytes || totalElements <= 0) return false;
    return rudy_ck_mul((size_t)totalElements, sizeof(float), outBytes);
}

bool convertRmdlToOnnxEx2(const char* rmdlPath, const char* onnxPath, const char* loraPath, float loraScale, bool dynamicAxes) {
    if (!rmdlPath || !onnxPath) return false;

    Value modelVal = rmdlLoadModel(rmdlPath);
    if (IS_NONE(modelVal)) return false;
    push(modelVal);

    if (loraPath && loraPath[0] && IS_DICT(modelVal)) {
        RmdlLoraAdapter* lora = rmdlLoraLoad(loraPath);
        if (lora) {
            ObjDict* mDict = AS_DICT(modelVal);
            for (int i = 0; i < mDict->capacity; i++) {
                if (!mDict->entries[i].isOccupied || mDict->entries[i].isTombstone) continue;
                if (IS_STRING(mDict->entries[i].key) && IS_TENSOR(mDict->entries[i].value)) {
                    const char* tName = AS_CSTRING(mDict->entries[i].key);
                    ObjTensor* t = AS_TENSOR(mDict->entries[i].value);
                    if (t->ndim == 2 && t->data) {
                        size_t fBytes = 0;
                        if (!onnxTensorStagingBytes(t->totalElements, &fBytes)) {
                            fprintf(stderr, "[ONNX Export] Error: tensor '%s' has an invalid element count\n", tName);
                            rmdlLoraFree(lora);
                            pop();
                            return false;
                        }
                        float* fBuf = (float*)malloc(fBytes);
                        if (fBuf) {
                            for (int64_t k = 0; k < t->totalElements; k++) fBuf[k] = (float)t->data[k];
                            if (rmdlLoraFuseTensor(fBuf, (int)t->shape[0], (int)t->shape[1], tName, lora, loraScale)) {
                                for (int64_t k = 0; k < t->totalElements; k++) t->data[k] = (double)fBuf[k];
                            }
                            free(fBuf);
                        }
                    }
                }
            }

            Value layersVal;
            if (dictGetByCString(mDict, "layers", &layersVal) && IS_LIST(layersVal)) {
                ObjList* layersList = AS_LIST(layersVal);
                for (int i = 0; i < layersList->items.count; i++) {
                    if (!IS_DICT(layersList->items.values[i])) continue;
                    ObjDict* lDict = AS_DICT(layersList->items.values[i]);
                    Value wVal;
                    if (dictGetByCString(lDict, "weight", &wVal) && IS_TENSOR(wVal)) {
                        ObjTensor* wt = AS_TENSOR(wVal);
                        if (wt->ndim == 2 && wt->data) {
                            char lName[64];
                            snprintf(lName, sizeof(lName), "blk.%d.attn_q.weight", i);
                            size_t fBytes = 0;
                            if (!onnxTensorStagingBytes(wt->totalElements, &fBytes)) {
                                fprintf(stderr, "[ONNX Export] Error: layer %d weight has an invalid element count\n", i);
                                rmdlLoraFree(lora);
                                pop();
                                return false;
                            }
                            float* fBuf = (float*)malloc(fBytes);
                            if (fBuf) {
                                for (int64_t k = 0; k < wt->totalElements; k++) fBuf[k] = (float)wt->data[k];
                                if (rmdlLoraFuseTensor(fBuf, (int)wt->shape[0], (int)wt->shape[1], lName, lora, loraScale)) {
                                    for (int64_t k = 0; k < wt->totalElements; k++) wt->data[k] = (double)fBuf[k];
                                }
                                free(fBuf);
                            }
                        }
                    }
                }
            }
            rmdlLoraFree(lora);
        }
    }

    int64_t dummyShape[2] = {1, 16};
    ObjTensor* dummyInput = newTensor(2, dummyShape);
    push(OBJ_VAL(dummyInput));

    ObjString* outPathStr = copyString(onnxPath, (int)strlen(onnxPath));
    push(OBJ_VAL(outPathStr));

    Value expArgs[4] = { modelVal, OBJ_VAL(dummyInput), OBJ_VAL(outPathStr), BOOL_VAL(dynamicAxes) };
    Value res = torchOnnxExportNative(4, expArgs);

    pop(); // outPathStr
    pop(); // dummyInput
    pop(); // modelVal

    return IS_BOOL(res) && AS_BOOL(res);
}

int handleRmdlToOnnxCommand(int argc, const char** argv) {
    if (argc < 3 || strcmp(argv[2], "--help") == 0 || strcmp(argv[2], "-h") == 0) {
        printf("Usage: rudy rmdl-to-onnx <input.rmdl> -o <output.onnx> [options]\n\n"
               "Options:\n"
               "  -o, --out <path>            Output ONNX Protobuf file path (required)\n"
               "  --dynamic                   Enable dynamic batch & sequence axes (batch_size, sequence_length)\n"
               "  --lora <adapter.lora>       Fuse LoRA adapter weights directly on the fly\n"
               "  --lora-scale <float>        Scaling multiplier for LoRA delta (default: 1.0)\n"
               "  -h, --help                  Show this help message\n");
        return 0;
    }

    const char* inPath = argv[2];
    const char* outPath = NULL;
    const char* loraPath = NULL;
    float loraScale = 1.0f;
    bool dynamicAxes = false;

    for (int i = 3; i < argc; i++) {
        if ((strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--out") == 0 || strcmp(argv[i], "--output") == 0) && i + 1 < argc) {
            outPath = argv[++i];
        } else if (strcmp(argv[i], "--dynamic") == 0) {
            dynamicAxes = true;
        } else if (strcmp(argv[i], "--lora") == 0 && i + 1 < argc) {
            loraPath = argv[++i];
        } else if (strcmp(argv[i], "--lora-scale") == 0 && i + 1 < argc) {
            loraScale = (float)atof(argv[++i]);
        }
    }

    if (!outPath) {
        fprintf(stderr, "Error: Output path (-o <out.onnx>) is required.\n");
        return 1;
    }

    if (!convertRmdlToOnnxEx2(inPath, outPath, loraPath, loraScale, dynamicAxes)) {
        fprintf(stderr, "Error: RMDL to ONNX export failed.\n");
        return 1;
    }

    printf("[ONNX Export] SUCCESS: '%s' -> '%s'%s%s\n"
           "              Exported standard ONNX Protobuf graph (opset 17, ir_version 8)\n",
           inPath, outPath, loraPath ? " (LoRA fused)" : "", dynamicAxes ? " (dynamic axes)" : "");
    return 0;
}

Value rmdlToOnnxNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("rmdl.to_onnx(rmdl_path, onnx_path, [options_or_lora=None]) requires path strings.");
        return NONE_VAL;
    }
    const char* inPath = AS_CSTRING(args[0]);
    const char* outPath = AS_CSTRING(args[1]);
    const char* loraPath = NULL;
    float loraScale = 1.0f;
    bool dynamicAxes = false;

    if (argCount >= 3) {
        if (IS_BOOL(args[2])) {
            dynamicAxes = AS_BOOL(args[2]);
        } else if (IS_STRING(args[2])) {
            loraPath = AS_CSTRING(args[2]);
            if (argCount >= 4 && (IS_NUMBER(args[3]) || IS_INT(args[3]))) loraScale = (float)AS_NUMBER(args[3]);
            if (argCount >= 5 && IS_BOOL(args[4])) dynamicAxes = AS_BOOL(args[4]);
        } else if (IS_DICT(args[2])) {
            ObjDict* opt = AS_DICT(args[2]);
            Value val;
            if (dictGetByCString(opt, "lora", &val) && IS_STRING(val)) loraPath = AS_CSTRING(val);
            if (dictGetByCString(opt, "lora_scale", &val) && (IS_NUMBER(val) || IS_INT(val))) loraScale = (float)AS_NUMBER(val);
            if (dictGetByCString(opt, "dynamic", &val) && IS_BOOL(val)) dynamicAxes = AS_BOOL(val);
            if (dictGetByCString(opt, "dynamic_axes", &val) && IS_BOOL(val)) dynamicAxes = AS_BOOL(val);
        }
    }

    if (!convertRmdlToOnnxEx2(inPath, outPath, loraPath, loraScale, dynamicAxes)) {
        return NONE_VAL;
    }

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "status", OBJ_VAL(copyString("ok", 2)));
    dictSetByCString(d, "output_onnx", OBJ_VAL(copyString(outPath, (int)strlen(outPath))));
    dictSet(d, OBJ_VAL(copyString("lora_fused", 10)), BOOL_VAL(loraPath != NULL));
    dictSet(d, OBJ_VAL(copyString("dynamic_axes", 12)), BOOL_VAL(dynamicAxes));
    pop();
    return OBJ_VAL(d);
}

Value onnxFromRmdlNative(int argCount, Value* args) {
    return rmdlToOnnxNative(argCount, args);
}

Value onnxLoadNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("onnx.load(filepath) requires a string path.");
        return NONE_VAL;
    }
    const char* path = AS_CSTRING(args[0]);
    char err[256];
    Value m = onnxImportFile(path, err, sizeof(err));
    if (IS_NONE(m)) {
        runtimeError("Failed to load ONNX model '%s': %s", path, err[0] ? err : "unknown error");
        return NONE_VAL;
    }
    return m;
}

Value onnxToRmdlNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("onnx.to_rmdl(in_onnx, out_rmdl) requires input and output string paths.");
        return NONE_VAL;
    }
    const char* inPath = AS_CSTRING(args[0]);
    const char* outPath = AS_CSTRING(args[1]);
    const char* argv[] = { "rudy", "onnx-to-rmdl", inPath, "-o", outPath };
    int r = handleOnnxToRmdlCommand(5, argv);
    return BOOL_VAL(r == 0);
}
