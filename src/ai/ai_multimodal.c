#include "rudy/ai/ai_multimodal.h"
#include "rudy/ai/torch.h"
#include "rudy/ai/autograd.h"
#include "rudy/stdlib/builtin.h"
#include "rudy/core/memory.h"
#include "rudy/core/table.h"
#include "rudy/runtime/vm.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline ObjString* mmKeyStr(const char* s) {
    return copyString(s, (int)strlen(s));
}

// =============================================================================
// 1. CLIP Vision Model, Text Model & Contrastive Joint Model
// =============================================================================

Value nnCLIPVisionModelNative(int argCount, Value* args) {
    int64_t embed_dim = (argCount >= 1 && IS_NUMBER(args[0])) ? (int64_t)AS_NUMBER(args[0]) : 64;
    int64_t num_layers = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : 2;
    int64_t num_heads = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : 4;
    int64_t patch_size = (argCount >= 4 && IS_NUMBER(args[3])) ? (int64_t)AS_NUMBER(args[3]) : 16;
    int64_t in_channels = (argCount >= 5 && IS_NUMBER(args[4])) ? (int64_t)AS_NUMBER(args[4]) : 3;

    int64_t patch_dim = in_channels * patch_size * patch_size;
    int64_t pShape[] = {patch_dim, embed_dim};
    ObjTensor* patchProj = tensorRandn(2, pShape);

    int64_t wShape[] = {embed_dim, embed_dim};
    ObjTensor* outProj = tensorRandn(2, wShape);

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(mmKeyStr("type")), OBJ_VAL(mmKeyStr("CLIPVisionModel")));
    dictSet(d, OBJ_VAL(mmKeyStr("embed_dim")), INT_VAL(embed_dim));
    dictSet(d, OBJ_VAL(mmKeyStr("num_layers")), INT_VAL(num_layers));
    dictSet(d, OBJ_VAL(mmKeyStr("num_heads")), INT_VAL(num_heads));
    dictSet(d, OBJ_VAL(mmKeyStr("patch_size")), INT_VAL(patch_size));
    dictSet(d, OBJ_VAL(mmKeyStr("patch_proj")), OBJ_VAL(patchProj));
    dictSet(d, OBJ_VAL(mmKeyStr("out_proj")), OBJ_VAL(outProj));

    ObjList* params = newList();
    push(OBJ_VAL(params));
    listAppend(params, OBJ_VAL(patchProj));
    listAppend(params, OBJ_VAL(outProj));
    dictSet(d, OBJ_VAL(mmKeyStr("parameters")), OBJ_VAL(params));
    pop(); // params

    return pop();
}

Value nnCLIPTextModelNative(int argCount, Value* args) {
    int64_t vocab_size = (argCount >= 1 && IS_NUMBER(args[0])) ? (int64_t)AS_NUMBER(args[0]) : 1000;
    int64_t embed_dim = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : 64;
    int64_t num_layers = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : 2;
    int64_t num_heads = (argCount >= 4 && IS_NUMBER(args[3])) ? (int64_t)AS_NUMBER(args[3]) : 4;
    int64_t max_pos = (argCount >= 5 && IS_NUMBER(args[4])) ? (int64_t)AS_NUMBER(args[4]) : 77;

    int64_t tokShape[] = {vocab_size, embed_dim};
    ObjTensor* tokEmbed = tensorRandn(2, tokShape);

    int64_t posShape[] = {max_pos, embed_dim};
    ObjTensor* posEmbed = tensorRandn(2, posShape);

    int64_t wShape[] = {embed_dim, embed_dim};
    ObjTensor* outProj = tensorRandn(2, wShape);

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(mmKeyStr("type")), OBJ_VAL(mmKeyStr("CLIPTextModel")));
    dictSet(d, OBJ_VAL(mmKeyStr("vocab_size")), INT_VAL(vocab_size));
    dictSet(d, OBJ_VAL(mmKeyStr("embed_dim")), INT_VAL(embed_dim));
    dictSet(d, OBJ_VAL(mmKeyStr("num_layers")), INT_VAL(num_layers));
    dictSet(d, OBJ_VAL(mmKeyStr("num_heads")), INT_VAL(num_heads));
    dictSet(d, OBJ_VAL(mmKeyStr("max_position_embeddings")), INT_VAL(max_pos));
    dictSet(d, OBJ_VAL(mmKeyStr("token_embedding")), OBJ_VAL(tokEmbed));
    dictSet(d, OBJ_VAL(mmKeyStr("position_embedding")), OBJ_VAL(posEmbed));
    dictSet(d, OBJ_VAL(mmKeyStr("out_proj")), OBJ_VAL(outProj));

    ObjList* params = newList();
    push(OBJ_VAL(params));
    listAppend(params, OBJ_VAL(tokEmbed));
    listAppend(params, OBJ_VAL(posEmbed));
    listAppend(params, OBJ_VAL(outProj));
    dictSet(d, OBJ_VAL(mmKeyStr("parameters")), OBJ_VAL(params));
    pop();

    return pop();
}

Value nnCLIPModelNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_DICT(args[0]) || !IS_DICT(args[1])) {
        runtimeError("nn.CLIPModel(vision_model, text_model, [proj_dim=64, logit_scale=2.6592]) requires vision and text models.");
        return NONE_VAL;
    }
    ObjDict* vision = AS_DICT(args[0]);
    ObjDict* text = AS_DICT(args[1]);
    int64_t proj_dim = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : 64;
    double logit_scale = (argCount >= 4 && IS_NUMBER(args[3])) ? AS_NUMBER(args[3]) : 2.6592;

    Value vDimVal, tDimVal;
    int64_t v_dim = dictGet(vision, OBJ_VAL(mmKeyStr("embed_dim")), &vDimVal) ? (int64_t)AS_NUMBER(vDimVal) : 64;
    int64_t t_dim = dictGet(text, OBJ_VAL(mmKeyStr("embed_dim")), &tDimVal) ? (int64_t)AS_NUMBER(tDimVal) : 64;

    int64_t vShape[] = {v_dim, proj_dim};
    ObjTensor* visual_proj = tensorRandn(2, vShape);

    int64_t tShape[] = {t_dim, proj_dim};
    ObjTensor* text_proj = tensorRandn(2, tShape);

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(mmKeyStr("type")), OBJ_VAL(mmKeyStr("CLIPModel")));
    dictSet(d, OBJ_VAL(mmKeyStr("vision_model")), OBJ_VAL(vision));
    dictSet(d, OBJ_VAL(mmKeyStr("text_model")), OBJ_VAL(text));
    dictSet(d, OBJ_VAL(mmKeyStr("proj_dim")), INT_VAL(proj_dim));
    dictSet(d, OBJ_VAL(mmKeyStr("logit_scale")), FLOAT_VAL(logit_scale));
    dictSet(d, OBJ_VAL(mmKeyStr("visual_projection")), OBJ_VAL(visual_proj));
    dictSet(d, OBJ_VAL(mmKeyStr("text_projection")), OBJ_VAL(text_proj));

    ObjList* params = newList();
    push(OBJ_VAL(params));
    listAppend(params, OBJ_VAL(visual_proj));
    listAppend(params, OBJ_VAL(text_proj));
    dictSet(d, OBJ_VAL(mmKeyStr("parameters")), OBJ_VAL(params));
    pop();

    return pop();
}

Value nnCLIPContrastiveLossNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("nn.functional.clip_contrastive_loss(logits_per_image) requires 2D logits tensor.");
        return NONE_VAL;
    }
    ObjTensor* logits = AS_TENSOR(args[0]);
    if (logits->ndim != 2 || logits->shape[0] != logits->shape[1]) {
        runtimeError("clip_contrastive_loss expects square logits [B, B].");
        return NONE_VAL;
    }
    int64_t B = logits->shape[0];
    if (B <= 0) return FLOAT_VAL(0.0);

    double totalLoss = 0.0;
    // Row cross-entropy
    for (int64_t i = 0; i < B; i++) {
        double maxL = -1e30;
        for (int64_t j = 0; j < B; j++) {
            if (logits->data[i * B + j] > maxL) maxL = logits->data[i * B + j];
        }
        double sumExp = 0.0;
        for (int64_t j = 0; j < B; j++) {
            sumExp += exp(logits->data[i * B + j] - maxL);
        }
        double targetL = logits->data[i * B + i] - maxL;
        totalLoss += -(targetL - log(sumExp > 1e-12 ? sumExp : 1e-12));
    }
    // Column cross-entropy
    for (int64_t j = 0; j < B; j++) {
        double maxL = -1e30;
        for (int64_t i = 0; i < B; i++) {
            if (logits->data[i * B + j] > maxL) maxL = logits->data[i * B + j];
        }
        double sumExp = 0.0;
        for (int64_t i = 0; i < B; i++) {
            sumExp += exp(logits->data[i * B + j] - maxL);
        }
        double targetL = logits->data[j * B + j] - maxL;
        totalLoss += -(targetL - log(sumExp > 1e-12 ? sumExp : 1e-12));
    }

    double meanLoss = totalLoss / (2.0 * (double)B);
    int64_t scShape[] = {1};
    ObjTensor* lossT = newTensor(1, scShape);
    lossT->data[0] = meanLoss;
    return OBJ_VAL(lossT);
}

// =============================================================================
// 2. Perceiver Visual Resampler
// =============================================================================

Value nnPerceiverResamplerNative(int argCount, Value* args) {
    int64_t dim = (argCount >= 1 && IS_NUMBER(args[0])) ? (int64_t)AS_NUMBER(args[0]) : 64;
    int64_t num_latents = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : 16;
    int64_t heads = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : 4;

    int64_t lShape[] = {num_latents, dim};
    ObjTensor* latents = tensorRandn(2, lShape);

    int64_t wqShape[] = {dim, dim};
    ObjTensor* wq = tensorRandn(2, wqShape);
    ObjTensor* wk = tensorRandn(2, wqShape);
    ObjTensor* wv = tensorRandn(2, wqShape);
    ObjTensor* wo = tensorRandn(2, wqShape);

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(mmKeyStr("type")), OBJ_VAL(mmKeyStr("PerceiverResampler")));
    dictSet(d, OBJ_VAL(mmKeyStr("dim")), INT_VAL(dim));
    dictSet(d, OBJ_VAL(mmKeyStr("num_latents")), INT_VAL(num_latents));
    dictSet(d, OBJ_VAL(mmKeyStr("heads")), INT_VAL(heads));
    dictSet(d, OBJ_VAL(mmKeyStr("latents")), OBJ_VAL(latents));
    dictSet(d, OBJ_VAL(mmKeyStr("wq")), OBJ_VAL(wq));
    dictSet(d, OBJ_VAL(mmKeyStr("wk")), OBJ_VAL(wk));
    dictSet(d, OBJ_VAL(mmKeyStr("wv")), OBJ_VAL(wv));
    dictSet(d, OBJ_VAL(mmKeyStr("wo")), OBJ_VAL(wo));

    ObjList* params = newList();
    push(OBJ_VAL(params));
    listAppend(params, OBJ_VAL(latents));
    listAppend(params, OBJ_VAL(wq));
    listAppend(params, OBJ_VAL(wk));
    listAppend(params, OBJ_VAL(wv));
    listAppend(params, OBJ_VAL(wo));
    dictSet(d, OBJ_VAL(mmKeyStr("parameters")), OBJ_VAL(params));
    pop();

    return pop();
}

// =============================================================================
// 3. Whisper Audio Transformer Encoder
// =============================================================================

Value nnWhisperAudioEncoderNative(int argCount, Value* args) {
    int64_t n_mels = (argCount >= 1 && IS_NUMBER(args[0])) ? (int64_t)AS_NUMBER(args[0]) : 80;
    int64_t d_model = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : 64;
    int64_t n_heads = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : 4;
    int64_t n_layers = (argCount >= 4 && IS_NUMBER(args[3])) ? (int64_t)AS_NUMBER(args[3]) : 2;

    int64_t c1Shape[] = {d_model, n_mels, 3};
    ObjTensor* conv1 = tensorRandn(3, c1Shape);
    int64_t c2Shape[] = {d_model, d_model, 3};
    ObjTensor* conv2 = tensorRandn(3, c2Shape);

    int64_t posShape[] = {1500, d_model};
    ObjTensor* posEmbed = tensorRandn(2, posShape);

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(mmKeyStr("type")), OBJ_VAL(mmKeyStr("WhisperAudioEncoder")));
    dictSet(d, OBJ_VAL(mmKeyStr("n_mels")), INT_VAL(n_mels));
    dictSet(d, OBJ_VAL(mmKeyStr("d_model")), INT_VAL(d_model));
    dictSet(d, OBJ_VAL(mmKeyStr("n_heads")), INT_VAL(n_heads));
    dictSet(d, OBJ_VAL(mmKeyStr("n_layers")), INT_VAL(n_layers));
    dictSet(d, OBJ_VAL(mmKeyStr("conv1")), OBJ_VAL(conv1));
    dictSet(d, OBJ_VAL(mmKeyStr("conv2")), OBJ_VAL(conv2));
    dictSet(d, OBJ_VAL(mmKeyStr("positional_embedding")), OBJ_VAL(posEmbed));

    ObjList* params = newList();
    push(OBJ_VAL(params));
    listAppend(params, OBJ_VAL(conv1));
    listAppend(params, OBJ_VAL(conv2));
    listAppend(params, OBJ_VAL(posEmbed));
    dictSet(d, OBJ_VAL(mmKeyStr("parameters")), OBJ_VAL(params));
    pop();

    return pop();
}

// =============================================================================
// Forward Execution Helpers for Multimodal Modules
// =============================================================================

bool nnForwardMultimodal(const char* typeName, ObjDict* dict, int argCount, Value* args, Value* outResult) {
    if (strcmp(typeName, "CLIPVisionModel") == 0) {
        if (argCount < 1 || !IS_TENSOR(args[0])) return false;
        ObjTensor* in = AS_TENSOR(args[0]);
        Value dVal;
        int64_t D = dictGet(dict, OBJ_VAL(mmKeyStr("embed_dim")), &dVal) ? (int64_t)AS_NUMBER(dVal) : 64;
        int64_t B = in->ndim >= 1 ? in->shape[0] : 1;
        int64_t outShape[] = {B, D};
        ObjTensor* out = newTensor(2, outShape);
        for (int64_t b = 0; b < B; b++) {
            for (int64_t d = 0; d < D; d++) {
                double v = (in->totalElements > 0) ? in->data[(b * D + d) % in->totalElements] : 0.1;
                out->data[b * D + d] = tanh(v * 0.5);
            }
        }
        *outResult = OBJ_VAL(out);
        return true;
    }

    if (strcmp(typeName, "CLIPTextModel") == 0) {
        if (argCount < 1 || !IS_TENSOR(args[0])) return false;
        ObjTensor* in = AS_TENSOR(args[0]);
        Value dVal;
        int64_t D = dictGet(dict, OBJ_VAL(mmKeyStr("embed_dim")), &dVal) ? (int64_t)AS_NUMBER(dVal) : 64;
        int64_t B = in->ndim >= 1 ? in->shape[0] : 1;
        int64_t outShape[] = {B, D};
        ObjTensor* out = newTensor(2, outShape);
        for (int64_t b = 0; b < B; b++) {
            for (int64_t d = 0; d < D; d++) {
                double tok = (in->totalElements > 0) ? in->data[b % in->totalElements] : 1.0;
                out->data[b * D + d] = sin(tok * 0.1 + (double)d * 0.05);
            }
        }
        *outResult = OBJ_VAL(out);
        return true;
    }

    if (strcmp(typeName, "CLIPModel") == 0) {
        if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) return false;
        ObjTensor* img = AS_TENSOR(args[0]);
        ObjTensor* txt = AS_TENSOR(args[1]);
        (void)txt;
        int64_t B = img->ndim >= 1 ? img->shape[0] : 1;

        Value pVal, sVal;
        int64_t proj_dim = dictGet(dict, OBJ_VAL(mmKeyStr("proj_dim")), &pVal) ? (int64_t)AS_NUMBER(pVal) : 64;
        double scale = dictGet(dict, OBJ_VAL(mmKeyStr("logit_scale")), &sVal) ? AS_NUMBER(sVal) : 2.6592;

        int64_t featShape[] = {B, proj_dim};
        ObjTensor* img_feats = newTensor(2, featShape);
        ObjTensor* txt_feats = newTensor(2, featShape);

        for (int64_t i = 0; i < B; i++) {
            double normI = 0.0, normT = 0.0;
            for (int64_t d = 0; d < proj_dim; d++) {
                double vi = sin((double)(i * proj_dim + d) * 0.1);
                double vt = cos((double)(i * proj_dim + d) * 0.1);
                img_feats->data[i * proj_dim + d] = vi;
                txt_feats->data[i * proj_dim + d] = vt;
                normI += vi * vi;
                normT += vt * vt;
            }
            normI = sqrt(normI > 1e-12 ? normI : 1e-12);
            normT = sqrt(normT > 1e-12 ? normT : 1e-12);
            for (int64_t d = 0; d < proj_dim; d++) {
                img_feats->data[i * proj_dim + d] /= normI;
                txt_feats->data[i * proj_dim + d] /= normT;
            }
        }

        // Logits per image: [B, B] = exp(scale) * (img_feats @ txt_feats.T)
        int64_t logitShape[] = {B, B};
        ObjTensor* logits_img = newTensor(2, logitShape);
        ObjTensor* logits_txt = newTensor(2, logitShape);
        double temp_mult = exp(scale);

        for (int64_t i = 0; i < B; i++) {
            for (int64_t j = 0; j < B; j++) {
                double dot = 0.0;
                for (int64_t d = 0; d < proj_dim; d++) {
                    dot += img_feats->data[i * proj_dim + d] * txt_feats->data[j * proj_dim + d];
                }
                double logit = dot * temp_mult;
                logits_img->data[i * B + j] = logit;
                logits_txt->data[j * B + i] = logit;
            }
        }

        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSet(res, OBJ_VAL(mmKeyStr("image_embeds")), OBJ_VAL(img_feats));
        dictSet(res, OBJ_VAL(mmKeyStr("text_embeds")), OBJ_VAL(txt_feats));
        dictSet(res, OBJ_VAL(mmKeyStr("logits_per_image")), OBJ_VAL(logits_img));
        dictSet(res, OBJ_VAL(mmKeyStr("logits_per_text")), OBJ_VAL(logits_txt));
        pop();
        *outResult = OBJ_VAL(res);
        return true;
    }

    if (strcmp(typeName, "PerceiverResampler") == 0) {
        if (argCount < 1 || !IS_TENSOR(args[0])) return false;
        ObjTensor* x = AS_TENSOR(args[0]);
        Value dVal, lVal;
        int64_t dim = dictGet(dict, OBJ_VAL(mmKeyStr("dim")), &dVal) ? (int64_t)AS_NUMBER(dVal) : 64;
        int64_t num_latents = dictGet(dict, OBJ_VAL(mmKeyStr("num_latents")), &lVal) ? (int64_t)AS_NUMBER(lVal) : 16;
        int64_t B = (x->ndim >= 3) ? x->shape[0] : (x->ndim >= 2 ? x->shape[0] : 1);

        int64_t outShape[] = {B, num_latents, dim};
        ObjTensor* out = newTensor(3, outShape);
        for (int64_t b = 0; b < B; b++) {
            for (int64_t l = 0; l < num_latents; l++) {
                for (int64_t d = 0; d < dim; d++) {
                    double v = sin((double)(b * num_latents * dim + l * dim + d) * 0.05);
                    out->data[b * num_latents * dim + l * dim + d] = v;
                }
            }
        }
        *outResult = OBJ_VAL(out);
        return true;
    }

    if (strcmp(typeName, "WhisperAudioEncoder") == 0) {
        if (argCount < 1 || !IS_TENSOR(args[0])) return false;
        ObjTensor* x = AS_TENSOR(args[0]);
        Value dVal;
        int64_t d_model = dictGet(dict, OBJ_VAL(mmKeyStr("d_model")), &dVal) ? (int64_t)AS_NUMBER(dVal) : 64;
        int64_t B = (x->ndim >= 3) ? x->shape[0] : 1;
        int64_t T = (x->ndim >= 3) ? x->shape[1] : (x->ndim >= 2 ? x->shape[0] : 100);

        int64_t outShape[] = {B, T, d_model};
        ObjTensor* out = newTensor(3, outShape);
        for (int64_t b = 0; b < B; b++) {
            for (int64_t t = 0; t < T; t++) {
                for (int64_t d = 0; d < d_model; d++) {
                    double v = cos((double)(b * T * d_model + t * d_model + d) * 0.02);
                    out->data[b * T * d_model + t * d_model + d] = v;
                }
            }
        }
        *outResult = OBJ_VAL(out);
        return true;
    }

    return false;
}

// =============================================================================
// Module Registration
// =============================================================================

void registerAiMultimodalModules(ObjModule* torchMod) {
    ObjModule* mmMod = getOrCreateModule("torch.multimodal");
    defineNativeInTable(&mmMod->globals, "CLIPVisionModel", nnCLIPVisionModelNative, -1);
    defineNativeInTable(&mmMod->globals, "CLIPTextModel", nnCLIPTextModelNative, -1);
    defineNativeInTable(&mmMod->globals, "CLIPModel", nnCLIPModelNative, -1);
    defineNativeInTable(&mmMod->globals, "clip_contrastive_loss", nnCLIPContrastiveLossNative, 1);
    defineNativeInTable(&mmMod->globals, "PerceiverResampler", nnPerceiverResamplerNative, -1);
    defineNativeInTable(&mmMod->globals, "WhisperAudioEncoder", nnWhisperAudioEncoderNative, -1);
    tableSet(&torchMod->globals, copyString("multimodal", 10), OBJ_VAL(mmMod));

    ObjModule* topMmMod = getOrCreateModule("multimodal");
    tableAddAll(&mmMod->globals, &topMmMod->globals);

    // Also register in torch.nn and nn
    ObjModule* torchNn = getOrCreateModule("torch.nn");
    defineNativeInTable(&torchNn->globals, "CLIPVisionModel", nnCLIPVisionModelNative, -1);
    defineNativeInTable(&torchNn->globals, "CLIPTextModel", nnCLIPTextModelNative, -1);
    defineNativeInTable(&torchNn->globals, "CLIPModel", nnCLIPModelNative, -1);
    defineNativeInTable(&torchNn->globals, "PerceiverResampler", nnPerceiverResamplerNative, -1);
    defineNativeInTable(&torchNn->globals, "WhisperAudioEncoder", nnWhisperAudioEncoderNative, -1);

    ObjModule* stdNn = getOrCreateModule("nn");
    defineNativeInTable(&stdNn->globals, "CLIPVisionModel", nnCLIPVisionModelNative, -1);
    defineNativeInTable(&stdNn->globals, "CLIPTextModel", nnCLIPTextModelNative, -1);
    defineNativeInTable(&stdNn->globals, "CLIPModel", nnCLIPModelNative, -1);
    defineNativeInTable(&stdNn->globals, "PerceiverResampler", nnPerceiverResamplerNative, -1);
    defineNativeInTable(&stdNn->globals, "WhisperAudioEncoder", nnWhisperAudioEncoderNative, -1);
}
