#ifndef RUDY_AI_SAFETY_H
#define RUDY_AI_SAFETY_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

// =============================================================================
// AI Safety, Cryptographic Watermarking & Guardrails (torch.safety)
// =============================================================================

// Kirchenbauer / Aaronson Cryptographic Watermarker
Value torchSafetyWatermarkerNative(int argCount, Value* args);

// Real-Time Token Entropy, Perplexity & Hallucination Confidence Scorer
Value torchSafetyEntropyScorerNative(int argCount, Value* args);

// Semantic Prompt Injection & Jailbreak Guardrail Filter
Value torchSafetyGuardrailFilterNative(int argCount, Value* args);

// Method dispatch helper for safety objects
bool safetyDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);

// Module registration under torchMod
void registerAiSafetyModules(ObjModule* torchMod);

#endif // RUDY_AI_SAFETY_H
