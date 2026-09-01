#ifndef RUDY_EDGE_SERVICES_H
#define RUDY_EDGE_SERVICES_H

#include "rudy/common.h"
#include "rudy/value.h"
#include "rudy/object.h"

// Cloudflare R2 Object Storage
Value edgeR2Native(int argc, Value* args);
bool edgeR2DispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);

// Cloudflare Vectorize Vector Database
Value edgeVectorizeNative(int argc, Value* args);
bool edgeVectorizeDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);

// Cloudflare Workers AI Inference
Value edgeAiNative(int argc, Value* args);
bool edgeAiDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);

// Edge Rate Limiting and ETag Middlewares
Value edgeRateLimitNative(int argc, Value* args);
Value edgeEtagNative(int argc, Value* args);

#endif // RUDY_EDGE_SERVICES_H
