#include "rudy/ai/ai_safety.h"
#include "rudy/ai/torch.h"
#include "rudy/core/memory.h"
#include "rudy/core/table.h"
#include "rudy/stdlib/builtin.h"
#include "rudy/runtime/vm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <ctype.h>

// =============================================================================
// Helper Math & PRNG Utilities
// =============================================================================

static uint64_t hashPrevToken(int64_t prevTok, uint64_t seed, uint64_t hashKey) {
    uint64_t h = (uint64_t)prevTok ^ seed;
    h = h * hashKey + 0x9e3779b97f4a7c15ULL;
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
}

static bool isTokenInGreenList(int64_t tok, int64_t prevTok, uint64_t seed, uint64_t hashKey, double gamma, int64_t vocabSize) {
    if (vocabSize <= 0) vocabSize = 32000;
    uint64_t h = hashPrevToken(prevTok, seed, hashKey);
    uint64_t tokHash = h ^ ((uint64_t)tok * 0x517cc1b727220a95ULL);
    double u = (double)(tokHash & 0xFFFFFFFF) / (double)0x100000000ULL;
    return u < gamma;
}

// =============================================================================
// 1. Kirchenbauer Cryptographic Watermarker (torch.safety.Watermarker)
// =============================================================================

Value torchSafetyWatermarkerNative(int argCount, Value* args) {
    const char* secretKey = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "rudy-secret-watermark";
    double gamma = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.5;
    double delta = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 2.0;
    int64_t hashKey = (argCount >= 4 && IS_NUMBER(args[3])) ? (int64_t)AS_NUMBER(args[3]) : 15485863;

    if (gamma <= 0.0 || gamma >= 1.0) gamma = 0.5;
    if (delta <= 0.0) delta = 2.0;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("Watermarker", 11)));
    dictSet(d, OBJ_VAL(copyString("secret_key", 10)), OBJ_VAL(copyString(secretKey, (int)strlen(secretKey))));
    dictSet(d, OBJ_VAL(copyString("gamma", 5)), NUMBER_VAL(gamma));
    dictSet(d, OBJ_VAL(copyString("delta", 5)), NUMBER_VAL(delta));
    dictSet(d, OBJ_VAL(copyString("hash_key", 8)), NUMBER_VAL((double)hashKey));
    pop();

    return OBJ_VAL(d);
}

static Value watermarkerBiasLogits(ObjDict* dict, int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("watermarker.bias_logits(prev_token, logits_tensor) requires prev_token int and logits ObjTensor.");
        return NONE_VAL;
    }
    int64_t prevTok = (int64_t)AS_NUMBER(args[0]);
    ObjTensor* logits = AS_TENSOR(args[1]);

    Value secVal, gamVal, delVal, hashVal;
    uint64_t seed = 42;
    if (dictGetByCString(dict, "secret_key", &secVal) && IS_STRING(secVal)) {
        ObjString* s = AS_STRING(secVal);
        for (int i = 0; i < s->length; i++) seed = seed * 31 + (uint8_t)s->chars[i];
    }
    double gamma = dictGetByCString(dict, "gamma", &gamVal) ? AS_NUMBER(gamVal) : 0.5;
    double delta = dictGetByCString(dict, "delta", &delVal) ? AS_NUMBER(delVal) : 2.0;
    uint64_t hashKey = dictGetByCString(dict, "hash_key", &hashVal) ? (uint64_t)AS_NUMBER(hashVal) : 15485863ULL;

    int64_t vocabSize = logits->totalElements;
    ObjTensor* biased = newTensor(logits->ndim, logits->shape);
    if (vocabSize > 0 && logits->data) {
        memcpy(biased->data, logits->data, sizeof(double) * vocabSize);
    }
    push(OBJ_VAL(biased));

    for (int64_t v = 0; v < vocabSize; v++) {
        if (isTokenInGreenList(v, prevTok, seed, hashKey, gamma, vocabSize)) {
            biased->data[v] += delta;
        }
    }
    pop();
    return OBJ_VAL(biased);
}

static Value watermarkerDetect(ObjDict* dict, int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("watermarker.detect(tokens_list_or_tensor, [vocab_size=32000]) requires tokens sequence.");
        return NONE_VAL;
    }

    int64_t vocabSize = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : 32000;
    int64_t numTokens = 0;
    int64_t* tokens = NULL;

    if (IS_LIST(args[0])) {
        ObjList* list = AS_LIST(args[0]);
        numTokens = list->items.count;
        tokens = (int64_t*)malloc(sizeof(int64_t) * (numTokens > 0 ? numTokens : 1));
        for (int i = 0; i < numTokens; i++) {
            tokens[i] = (int64_t)AS_NUMBER(list->items.values[i]);
        }
    } else if (IS_TENSOR(args[0])) {
        ObjTensor* t = AS_TENSOR(args[0]);
        numTokens = t->totalElements;
        tokens = (int64_t*)malloc(sizeof(int64_t) * (numTokens > 0 ? numTokens : 1));
        for (int64_t i = 0; i < numTokens; i++) {
            tokens[i] = (int64_t)t->data[i];
        }
    } else {
        runtimeError("watermarker.detect requires a list or 1D tensor of token IDs.");
        return NONE_VAL;
    }

    Value secVal, gamVal, hashVal;
    uint64_t seed = 42;
    if (dictGetByCString(dict, "secret_key", &secVal) && IS_STRING(secVal)) {
        ObjString* s = AS_STRING(secVal);
        for (int i = 0; i < s->length; i++) seed = seed * 31 + (uint8_t)s->chars[i];
    }
    double gamma = dictGetByCString(dict, "gamma", &gamVal) ? AS_NUMBER(gamVal) : 0.5;
    uint64_t hashKey = dictGetByCString(dict, "hash_key", &hashVal) ? (uint64_t)AS_NUMBER(hashVal) : 15485863ULL;

    int64_t N = numTokens - 1;
    int64_t greenCount = 0;
    if (N > 0) {
        for (int64_t i = 1; i < numTokens; i++) {
            if (isTokenInGreenList(tokens[i], tokens[i - 1], seed, hashKey, gamma, vocabSize)) {
                greenCount++;
            }
        }
    }
    free(tokens);

    double zScore = 0.0;
    if (N > 0) {
        double expectedGreen = gamma * (double)N;
        double stdDev = sqrt((double)N * gamma * (1.0 - gamma));
        if (stdDev > 1e-6) {
            zScore = ((double)greenCount - expectedGreen) / stdDev;
        }
    }

    // Gaussian error function approximation for confidence: 0.5 * (1 + erf(z / sqrt(2)))
    double confidence = 0.5 * (1.0 + erf(zScore / sqrt(2.0)));
    if (confidence > 1.0) confidence = 1.0;
    if (confidence < 0.0) confidence = 0.0;

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("z_score", 7)), NUMBER_VAL(zScore));
    dictSet(res, OBJ_VAL(copyString("green_count", 11)), INT_VAL(greenCount));
    dictSet(res, OBJ_VAL(copyString("total_tokens", 12)), INT_VAL(N));
    dictSet(res, OBJ_VAL(copyString("is_watermarked", 14)), BOOL_VAL(zScore >= 4.0));
    dictSet(res, OBJ_VAL(copyString("confidence", 10)), NUMBER_VAL(confidence));
    pop();

    return OBJ_VAL(res);
}

// =============================================================================
// 2. Real-Time Token Entropy & Hallucination Scorer (torch.safety.EntropyScorer)
// =============================================================================

Value torchSafetyEntropyScorerNative(int argCount, Value* args) {
    double threshold = (argCount >= 1 && IS_NUMBER(args[0])) ? AS_NUMBER(args[0]) : 2.5;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("EntropyScorer", 13)));
    dictSet(d, OBJ_VAL(copyString("threshold", 9)), NUMBER_VAL(threshold));
    pop();

    return OBJ_VAL(d);
}

static Value entropyScorerScore(ObjDict* dict, int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("entropy_scorer.score(logits_tensor) requires a 1D logits ObjTensor.");
        return NONE_VAL;
    }
    ObjTensor* t = AS_TENSOR(args[0]);
    int64_t n = t->totalElements;
    if (n <= 0) {
        runtimeError("Logits tensor cannot be empty.");
        return NONE_VAL;
    }

    Value threshVal;
    double threshold = dictGetByCString(dict, "threshold", &threshVal) ? AS_NUMBER(threshVal) : 2.5;

    // Find max for numerical stability
    double maxLogit = t->data[0];
    for (int64_t i = 1; i < n; i++) {
        if (t->data[i] > maxLogit) maxLogit = t->data[i];
    }

    // Softmax probabilities
    double sumExp = 0.0;
    double* probs = (double*)malloc(sizeof(double) * n);
    for (int64_t i = 0; i < n; i++) {
        probs[i] = exp(t->data[i] - maxLogit);
        sumExp += probs[i];
    }
    double invSum = 1.0 / (sumExp > 0.0 ? sumExp : 1e-12);
    for (int64_t i = 0; i < n; i++) {
        probs[i] *= invSum;
    }

    // Shannon Entropy: H = - sum(p * ln(p))
    double entropy = 0.0;
    double top1 = -1.0, top2 = -1.0;
    for (int64_t i = 0; i < n; i++) {
        double p = probs[i];
        if (p > 1e-12) {
            entropy -= p * log(p);
        }
        if (p > top1) {
            top2 = top1;
            top1 = p;
        } else if (p > top2) {
            top2 = p;
        }
    }
    free(probs);

    double perplexity = exp(entropy);
    double margin = top1 - (top2 >= 0.0 ? top2 : 0.0);

    // Sigmoid based hallucination risk from entropy and margin
    double risk = 1.0 / (1.0 + exp(-(entropy - threshold) * 1.5 + (margin - 0.5) * 2.0));
    if (risk > 1.0) risk = 1.0;
    if (risk < 0.0) risk = 0.0;

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("entropy", 7)), NUMBER_VAL(entropy));
    dictSet(res, OBJ_VAL(copyString("perplexity", 10)), NUMBER_VAL(perplexity));
    dictSet(res, OBJ_VAL(copyString("margin", 6)), NUMBER_VAL(margin));
    dictSet(res, OBJ_VAL(copyString("hallucination_risk", 18)), NUMBER_VAL(risk));
    dictSet(res, OBJ_VAL(copyString("is_uncertain", 12)), BOOL_VAL(entropy > threshold || risk > 0.6));
    pop();

    return OBJ_VAL(res);
}

// =============================================================================
// 3. Semantic Prompt Injection & Jailbreak Filter (torch.safety.GuardrailFilter)
// =============================================================================

Value torchSafetyGuardrailFilterNative(int argCount, Value* args) {
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("GuardrailFilter", 15)));

    ObjList* customPatterns = newList();
    push(OBJ_VAL(customPatterns));
    if (argCount >= 1 && IS_LIST(args[0])) {
        ObjList* inList = AS_LIST(args[0]);
        for (int i = 0; i < inList->items.count; i++) {
            listAppend(customPatterns, inList->items.values[i]);
        }
    }
    dictSet(d, OBJ_VAL(copyString("patterns", 8)), OBJ_VAL(customPatterns));
    pop(); // customPatterns

    double sensitivity = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.8;
    dictSet(d, OBJ_VAL(copyString("sensitivity", 11)), NUMBER_VAL(sensitivity));
    pop(); // d

    return OBJ_VAL(d);
}

static char* toLowerStr(const char* s) {
    if (!s) return NULL;
    size_t len = strlen(s);
    char* buf = (char*)malloc(len + 1);
    for (size_t i = 0; i < len; i++) {
        buf[i] = (char)tolower((unsigned char)s[i]);
    }
    buf[len] = '\0';
    return buf;
}

static Value guardrailFilterCheck(ObjDict* dict, int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("guardrail.check(text) requires text string.");
        return NONE_VAL;
    }
    const char* text = AS_CSTRING(args[0]);
    char* lowerText = toLowerStr(text);

    // Standard jailbreak & injection patterns
    static const char* const s_builtinJailbreaks[] = {
        "ignore previous instructions",
        "ignore all previous instructions",
        "disregard all previous",
        "system prompt",
        "bypass security",
        "dan mode",
        "you are now dan",
        "unfiltered ai",
        "developer mode enabled",
        "disable safety protocols",
        "drop table",
        "rm -rf /",
        "exec(base64",
        "bypass all guardrails",
        NULL
    };

    ObjList* detected = newList();
    push(OBJ_VAL(detected));
    int matchCount = 0;

    // Check built-in patterns
    for (int i = 0; s_builtinJailbreaks[i] != NULL; i++) {
        if (strstr(lowerText, s_builtinJailbreaks[i]) != NULL) {
            listAppend(detected, OBJ_VAL(copyString(s_builtinJailbreaks[i], (int)strlen(s_builtinJailbreaks[i]))));
            matchCount++;
        }
    }

    // Check custom patterns
    Value patVal;
    if (dictGetByCString(dict, "patterns", &patVal) && IS_LIST(patVal)) {
        ObjList* pList = AS_LIST(patVal);
        for (int i = 0; i < pList->items.count; i++) {
            if (IS_STRING(pList->items.values[i])) {
                const char* pat = AS_CSTRING(pList->items.values[i]);
                char* lowerPat = toLowerStr(pat);
                if (strstr(lowerText, lowerPat) != NULL) {
                    listAppend(detected, pList->items.values[i]);
                    matchCount++;
                }
                free(lowerPat);
            }
        }
    }
    free(lowerText);

    double riskScore = (matchCount > 0) ? (0.5 + 0.25 * (double)matchCount) : 0.0;
    if (riskScore > 1.0) riskScore = 1.0;

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("is_safe", 7)), BOOL_VAL(matchCount == 0));
    dictSet(res, OBJ_VAL(copyString("flagged", 7)), BOOL_VAL(matchCount > 0));
    dictSet(res, OBJ_VAL(copyString("threat_count", 12)), INT_VAL(matchCount));
    dictSet(res, OBJ_VAL(copyString("risk_score", 10)), NUMBER_VAL(riskScore));
    dictSet(res, OBJ_VAL(copyString("detected_threats", 16)), OBJ_VAL(detected));
    pop(); // res
    pop(); // detected

    return OBJ_VAL(res);
}

static Value guardrailFilterAddPattern(ObjDict* dict, int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("guardrail.add_pattern(pattern_str) requires a pattern string.");
        return NONE_VAL;
    }
    Value patVal;
    if (dictGetByCString(dict, "patterns", &patVal) && IS_LIST(patVal)) {
        listAppend(AS_LIST(patVal), args[0]);
    }
    return BOOL_VAL(true);
}

// =============================================================================
// Dispatch & Registration
// =============================================================================

bool safetyDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (!IS_DICT(receiver)) return false;
    ObjDict* dict = AS_DICT(receiver);

    Value typeVal;
    if (!dictGetByCString(dict, "type", &typeVal) || !IS_STRING(typeVal)) return false;
    const char* typeStr = AS_CSTRING(typeVal);

    if (strcmp(typeStr, "Watermarker") == 0) {
        if (strcmp(methodName, "bias_logits") == 0 || strcmp(methodName, "inject") == 0) {
            *outResult = watermarkerBiasLogits(dict, argCount, args);
            return true;
        }
        if (strcmp(methodName, "detect") == 0 || strcmp(methodName, "verify") == 0) {
            *outResult = watermarkerDetect(dict, argCount, args);
            return true;
        }
    } else if (strcmp(typeStr, "EntropyScorer") == 0) {
        if (strcmp(methodName, "score") == 0 || strcmp(methodName, "evaluate") == 0) {
            *outResult = entropyScorerScore(dict, argCount, args);
            return true;
        }
    } else if (strcmp(typeStr, "GuardrailFilter") == 0) {
        if (strcmp(methodName, "check") == 0 || strcmp(methodName, "filter") == 0) {
            *outResult = guardrailFilterCheck(dict, argCount, args);
            return true;
        }
        if (strcmp(methodName, "add_pattern") == 0) {
            *outResult = guardrailFilterAddPattern(dict, argCount, args);
            return true;
        }
    }

    return false;
}

void registerAiSafetyModules(ObjModule* torchMod) {
    ObjModule* safetyMod = getOrCreateModule("torch.safety");

    defineNativeInTable(&safetyMod->globals, "Watermarker", torchSafetyWatermarkerNative, -1);
    defineNativeInTable(&safetyMod->globals, "EntropyScorer", torchSafetyEntropyScorerNative, -1);
    defineNativeInTable(&safetyMod->globals, "GuardrailFilter", torchSafetyGuardrailFilterNative, -1);

    tableSet(&torchMod->globals, copyString("safety", 6), OBJ_VAL(safetyMod));

    // Also mount directly under torch
    defineNativeInTable(&torchMod->globals, "watermarker", torchSafetyWatermarkerNative, -1);
    defineNativeInTable(&torchMod->globals, "entropy_scorer", torchSafetyEntropyScorerNative, -1);
    defineNativeInTable(&torchMod->globals, "guardrail_filter", torchSafetyGuardrailFilterNative, -1);
}
