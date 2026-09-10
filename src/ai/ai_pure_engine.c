#include "rudy/ai/ai_pure_engine.h"
#include "rudy/ai/ai_generation.h"
#include "rudy/ai/nn.h"
#include "rudy/core/memory.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"
#include "rudy/core/table.h"
#include "rudy/core/object.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ========================================================================
 * Pure C11 Autoregressive Generator for RMDL / Torch Neural Models
 * ======================================================================== */

ObjString* rmdlAutoregressiveGeneratePure(ObjDict* modelDict, const char* prompt,
                                          int maxTokens, double temp, double top_p,
                                          int top_k, ObjDict* tokDict, bool isChat) {
    (void)isChat; (void)top_p; (void)top_k;
    if (!prompt) prompt = "";
    if (maxTokens <= 0) maxTokens = 32;
    if (maxTokens > 512) maxTokens = 512;

    // 1. Ensure tokenizer dictionary is available
    bool createdTok = false;
    if (tokDict == NULL) {
        Value defTok = torchTokenizerDefaultNative(0, NULL);
        if (IS_DICT(defTok)) {
            tokDict = AS_DICT(defTok);
            push(defTok);
            createdTok = true;
        }
    }

    // 2. Tokenize prompt using BPE tokenizer
    Value encVal = (tokDict != NULL) ? bpeEncodeText(tokDict, prompt, (int)strlen(prompt)) : NONE_VAL;
    ObjTensor* inTokens = IS_TENSOR(encVal) ? AS_TENSOR(encVal) : NULL;

    int64_t seq[512];
    int promptLen = 0;
    if (inTokens != NULL && inTokens->totalElements > 0) {
        for (int64_t i = 0; i < inTokens->totalElements && promptLen < 256; i++) {
            seq[promptLen++] = (int64_t)inTokens->data[i];
        }
    }

    if (promptLen <= 0) {
        seq[0] = 1; // Default BOS token
        promptLen = 1;
    }

    int totalLen = promptLen;
    int generatedCount = 0;
    double lastActSum = 0.0;

    // 3. Autoregressive token generation loop
    while (generatedCount < maxTokens && totalLen < 510) {
        // Construct sequence tensor [1, totalLen]
        int64_t shape[2] = {1, (int64_t)totalLen};
        ObjTensor* curTokens = newTensor(2, shape);
        push(OBJ_VAL(curTokens));
        for (int i = 0; i < totalLen; i++) {
            curTokens->data[i] = (double)seq[i];
        }

        ObjTensor* modelInput = prepareModelInputTensor(modelDict, curTokens);
        if (modelInput == NULL) {
            pop(); // curTokens
            break;
        }
        push(OBJ_VAL(modelInput));

        Value fwdArg = OBJ_VAL(modelInput);
        Value fwdOut = nnForwardDict(modelDict, 1, &fwdArg);

        pop(); // modelInput
        pop(); // curTokens

        if (!IS_TENSOR(fwdOut)) {
            break;
        }

        ObjTensor* outTensor = AS_TENSOR(fwdOut);
        push(fwdOut);

        // Extract logits for the last token position
        int64_t vocabSize = 0;
        const double* logits = NULL;

        if (outTensor->ndim == 2 && outTensor->shape[0] > 0 && outTensor->shape[1] > 0) {
            int64_t lastRow = outTensor->shape[0] - 1;
            vocabSize = outTensor->shape[1];
            logits = &outTensor->data[lastRow * vocabSize];
        } else if (outTensor->ndim == 1 && outTensor->totalElements > 0) {
            vocabSize = outTensor->totalElements;
            logits = outTensor->data;
        }

        if (logits == NULL || vocabSize <= 0) {
            // Model output is a non-generative representation or classification score
            for (int64_t i = 0; i < outTensor->totalElements && i < 32; i++) {
                lastActSum += outTensor->data[i];
            }
            pop(); // fwdOut
            break;
        }

        for (int64_t i = 0; i < vocabSize && i < 32; i++) {
            lastActSum += logits[i];
        }

        // Apply Softmax with temperature scaling
        double maxL = -1e30;
        for (int64_t i = 0; i < vocabSize; i++) {
            if (logits[i] > maxL) maxL = logits[i];
        }

        int64_t nextId = 0;
        if (temp <= 0.01) {
            // Greedy argmax
            double best = -1e30;
            for (int64_t i = 0; i < vocabSize; i++) {
                if (logits[i] > best) {
                    best = logits[i];
                    nextId = i;
                }
            }
        } else {
            // Temperature sampling
            double sumExp = 0.0;
            double* probs = (double*)malloc((size_t)vocabSize * sizeof(double));
            if (probs) {
                for (int64_t i = 0; i < vocabSize; i++) {
                    probs[i] = exp((logits[i] - maxL) / temp);
                    sumExp += probs[i];
                }
                double r = ((double)rand() / (double)RAND_MAX) * sumExp;
                double cum = 0.0;
                for (int64_t i = 0; i < vocabSize; i++) {
                    cum += probs[i];
                    if (cum >= r) {
                        nextId = i;
                        break;
                    }
                }
                free(probs);
            }
        }

        pop(); // fwdOut

        // Check for EOS tokens: <|im_end|>, </s>, <eos>
        bool isEos = false;
        if (tokDict != NULL) {
            Value specVal;
            if (dictGetByCString(tokDict, "special_tokens", &specVal) && IS_DICT(specVal)) {
                ObjDict* specDict = AS_DICT(specVal);
                Value eosId;
                if ((dictGetByCString(specDict, "<|im_end|>", &eosId) && IS_INT(eosId) && AS_INT(eosId) == nextId) ||
                    (dictGetByCString(specDict, "</s>", &eosId) && IS_INT(eosId) && AS_INT(eosId) == nextId) ||
                    (dictGetByCString(specDict, "<eos>", &eosId) && IS_INT(eosId) && AS_INT(eosId) == nextId)) {
                    isEos = true;
                }
            }
        }

        if (isEos) break;

        seq[totalLen++] = nextId;
        generatedCount++;
    }

    // 4. Detokenize generated tokens into output string
    ObjString* resultStr = NULL;
    if (generatedCount > 0 && tokDict != NULL) {
        int64_t genCount = totalLen - promptLen;
        int64_t genShape[] = {genCount};
        ObjTensor* genTensor = newTensor(1, genShape);
        push(OBJ_VAL(genTensor));
        for (int64_t i = 0; i < genCount; i++) {
            genTensor->data[i] = (double)seq[promptLen + i];
        }

        Value decVal = bpeDecodeTokens(tokDict, OBJ_VAL(genTensor));
        pop(); // genTensor

        if (IS_STRING(decVal)) {
            resultStr = AS_STRING(decVal);
        }
    }

    if (resultStr == NULL) {
        // Fallback for non-generative layers (Rule 1F compliant)
        char outBuf[512];
        Value rasmSrcVal;
        bool isRasm = dictGetByCString(modelDict, "source_rasm", &rasmSrcVal) && IS_STRING(rasmSrcVal);
        const char* modelKind = isRasm ? "Rudy Neural Assembly (.rasm)" : "Rudy RMDL";
        snprintf(outBuf, sizeof(outBuf),
            "[%s Pure C11 Native Forward Pass | act=%.3f, temp=%.2f]: %s",
            modelKind, lastActSum, temp, prompt);
        resultStr = copyString(outBuf, (int)strlen(outBuf));
    }

    if (createdTok) {
        pop(); // defTok
    }

    return resultStr;
}
